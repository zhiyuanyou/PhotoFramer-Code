#!/usr/bin/env python3
"""
CLIP Similarity Analyzer - Comprehensive Analysis Tool

This script analyzes CLIP similarity between image pairs across multiple similarity ranges,
provides statistics, and optionally visualizes samples from specified ranges.
"""

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import os
import json
import random
import numpy as np
import re
import argparse
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm


def extract_mos_from_filename(filename):
    """Extract MOS value from filename like '_mos4.5.jpg'"""
    match = re.search(r'_mos(\d+\.?\d*)', filename)
    if match:
        return float(match.group(1))
    return 0.0


def load_clip_model():
    """Load CLIP model and preprocessing function."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP model on {device}...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = model.to(device)
    return model, processor, device


def compute_similarity(img1_path, img2_path, model, processor, device):
    """Compute CLIP similarity between two images."""
    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
        return None
    
    try:
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')
        
        inputs1 = processor(images=img1, return_tensors="pt").to(device)
        inputs2 = processor(images=img2, return_tensors="pt").to(device)
        
        with torch.no_grad():
            emb1 = model.get_image_features(**inputs1)
            emb2 = model.get_image_features(**inputs2)
            
            emb1 = F.normalize(emb1, dim=-1)
            emb2 = F.normalize(emb2, dim=-1)
            
            similarity = torch.cosine_similarity(emb1, emb2).item()
        
        return similarity
    except Exception as e:
        return None


def visualize_image_pair(img1_path, img2_path, img1_mos, img2_mos, similarity, output_path):
    """Create a visualization of two images side by side with their MOS scores and similarity."""
    try:
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')
        
        target_size = (256, 256)
        img1 = img1.resize(target_size, Image.Resampling.LANCZOS)
        img2 = img2.resize(target_size, Image.Resampling.LANCZOS)
        
        combined = Image.new('RGB', (532, 316), color='white')
        combined.paste(img1, (0, 30))
        combined.paste(img2, (276, 30))
        
        draw = ImageDraw.Draw(combined)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        except:
            font = ImageFont.load_default()
        
        draw.text((10, 5), f"MOS: {img1_mos:.2f}", fill='black', font=font)
        draw.text((286, 5), f"MOS: {img2_mos:.2f}", fill='black', font=font)
        draw.text((200, 290), f"CLIP Similarity: {similarity:.4f}", fill='blue', font=font)
        
        combined.save(output_path, quality=95)
        return True
    except Exception as e:
        print(f"Error creating visualization: {e}")
        return False


def get_range_name(sim_range):
    """Generate a descriptive name for a similarity range."""
    min_val, max_val = sim_range
    if min_val == 0:
        return f"below_{max_val}"
    elif max_val == 1:
        return f"{min_val}_to_1.0"
    else:
        return f"{min_val}_to_{max_val}"


def analyze_similarity_ranges(json_file, data_root, similarity_ranges, vis_samples, 
                             max_samples=5000, max_visualize=100):
    """
    Analyze image pairs across multiple similarity ranges.
    
    Args:
        json_file: Path to the JSON file containing image pairs
        data_root: Root directory of image data
        similarity_ranges: List of [min, max] similarity ranges
        vis_samples: List of booleans indicating which ranges to visualize
        max_samples: Maximum number of samples to analyze
        max_visualize: Maximum number of samples to visualize per range
    """
    
    # Load CLIP model
    model, processor, device = load_clip_model()
    
    # Load training pairs
    print(f"Loading data from {json_file}")
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Convert to list format
    all_pairs = []
    for img_name, ratios in data.items():
        for ratio, pairs_list in ratios.items():
            for pair in pairs_list:
                if len(pair) >= 2:
                    img1_mos = extract_mos_from_filename(pair[0])
                    img2_mos = extract_mos_from_filename(pair[1])
                    all_pairs.append({
                        'img_name': img_name,
                        'ratio': ratio,
                        'img1': pair[0],
                        'img2': pair[1],
                        'img1_mos': img1_mos,
                        'img2_mos': img2_mos
                    })
    
    print(f"Total pairs in dataset: {len(all_pairs)}")
    
    # Sample pairs for analysis
    sampled_pairs = random.sample(all_pairs, min(max_samples, len(all_pairs)))
    print(f"Analyzing {len(sampled_pairs)} sampled pairs...")
    
    # Initialize data structures for each range
    range_data = {}
    for i, sim_range in enumerate(similarity_ranges):
        range_name = get_range_name(sim_range)
        range_data[i] = {
            'name': range_name,
            'range': sim_range,
            'count': 0,
            'pairs': [],
            'visualize': vis_samples[i] if i < len(vis_samples) else False
        }
    
    total_processed = 0
    all_similarities = []
    
    # Process each pair
    for item in tqdm(sampled_pairs, desc="Processing pairs"):
        img1_path = os.path.join(data_root, item['img1'])
        img2_path = os.path.join(data_root, item['img2'])
        
        similarity = compute_similarity(img1_path, img2_path, model, processor, device)
        if similarity is not None:
            total_processed += 1
            all_similarities.append(similarity)
            
            # Check which range this similarity falls into
            for i, sim_range in enumerate(similarity_ranges):
                min_sim, max_sim = sim_range
                if min_sim <= similarity < max_sim or (max_sim == 1 and similarity == 1.0):
                    range_data[i]['count'] += 1
                    if range_data[i]['visualize']:
                        range_data[i]['pairs'].append({
                            'img1_path': img1_path,
                            'img2_path': img2_path,
                            'img1_mos': item['img1_mos'],
                            'img2_mos': item['img2_mos'],
                            'similarity': similarity,
                            'mos_diff': abs(item['img1_mos'] - item['img2_mos'])
                        })
                    break
    
    # Print statistics
    print(f"\n📊 CLIP相似度区间统计结果")
    print(f"=" * 60)
    print(f"分析样本数: {total_processed}")
    print(f"总数据集估计: {len(all_pairs)} pairs")
    print(f"")
    
    for i, data in range_data.items():
        count = data['count']
        percentage = (count / total_processed) * 100 if total_processed > 0 else 0
        estimated_total = int((count / total_processed) * len(all_pairs)) if total_processed > 0 else 0
        
        range_str = f"[{data['range'][0]}, {data['range'][1]})"
        if data['range'][1] == 1:
            range_str = f"[{data['range'][0]}, {data['range'][1]}]"
        
        print(f"相似度 {range_str:<12}: {count:>4} pairs ({percentage:5.1f}%) | 估计总数: {estimated_total:>6} pairs")
    
    # Overall statistics
    if all_similarities:
        print(f"\n📈 整体统计:")
        print(f"最小相似度: {min(all_similarities):.4f}")
        print(f"最大相似度: {max(all_similarities):.4f}")
        print(f"平均相似度: {np.mean(all_similarities):.4f}")
        print(f"中位数相似度: {np.median(all_similarities):.4f}")
    
    # Visualization
    for i, data in range_data.items():
        if data['visualize'] and data['pairs']:
            print(f"\n�� 正在可视化 {data['name']} 范围的样本...")
            
            # Sort pairs by similarity
            data['pairs'].sort(key=lambda x: x['similarity'])
            
            # Create output directory
            output_dir = f"similarity_samples_{data['name']}"
            os.makedirs(output_dir, exist_ok=True)
            
            # Generate statistics for this range
            similarities = [p['similarity'] for p in data['pairs']]
            mos_diffs = [p['mos_diff'] for p in data['pairs']]
            
            print(f"  范围内统计:")
            print(f"    最小相似度: {min(similarities):.4f}")
            print(f"    最大相似度: {max(similarities):.4f}")
            print(f"    平均相似度: {np.mean(similarities):.4f}")
            print(f"    平均MOS差异: {np.mean(mos_diffs):.4f}")
            
            # Visualize samples
            visualize_count = min(max_visualize, len(data['pairs']))
            print(f"    可视化样本数: {visualize_count}")
            
            success_count = 0
            for j in range(visualize_count):
                pair = data['pairs'][j]
                output_path = os.path.join(
                    output_dir,
                    f"{data['name']}_{j+1:03d}_sim{pair['similarity']:.4f}_mos{pair['img1_mos']:.2f}vs{pair['img2_mos']:.2f}.jpg"
                )
                
                if visualize_image_pair(
                    pair['img1_path'], pair['img2_path'],
                    pair['img1_mos'], pair['img2_mos'],
                    pair['similarity'], output_path
                ):
                    success_count += 1
            
            print(f"    成功生成: {success_count}/{visualize_count} 张可视化图像")
            print(f"    保存目录: {output_dir}/")


def parse_similarity_ranges(ranges_str):
    """Parse similarity ranges from string format like '[[0,0.8],[0.8,0.9],[0.9,1]]'"""
    try:
        # Remove spaces and evaluate as Python literal
        ranges_str = ranges_str.replace(' ', '')
        ranges = eval(ranges_str)
        
        # Validate format
        if not isinstance(ranges, list):
            raise ValueError("Ranges must be a list")
        
        for r in ranges:
            if not isinstance(r, list) or len(r) != 2:
                raise ValueError("Each range must be a list of two numbers")
            if not all(isinstance(x, (int, float)) for x in r):
                raise ValueError("Range values must be numbers")
            if r[0] >= r[1]:
                raise ValueError("Range minimum must be less than maximum")
        
        return ranges
    except Exception as e:
        raise ValueError(f"Invalid similarity ranges format: {e}")


def parse_vis_samples(vis_str):
    """Parse visualization samples from string format like '[True,True,False]'"""
    try:
        # Remove spaces and evaluate as Python literal
        vis_str = vis_str.replace(' ', '')
        vis_list = eval(vis_str)
        
        if not isinstance(vis_list, list):
            raise ValueError("vis_samples must be a list")
        
        if not all(isinstance(x, bool) for x in vis_list):
            raise ValueError("All vis_samples values must be boolean")
        
        return vis_list
    except Exception as e:
        raise ValueError(f"Invalid vis_samples format: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='CLIP Similarity Analyzer - Comprehensive Analysis Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default analysis (3 ranges, visualize first 2)
  python vis_clip_similarity.py
  
  # Custom ranges
  python vis_clip_similarity.py --similarity_ranges "[[0,0.7],[0.7,0.85],[0.85,1]]"
  
  # Visualize only the middle range
  python vis_clip_similarity.py --vis_samples "[False,True,False]"
  
  # Analyze more samples
  python vis_clip_similarity.py --max_samples 10000
        """
    )
    
    parser.add_argument('--json_file', type=str,
                       default='your_absolute_dataset_path/CPCDataset/metas/train_pairs_mos_99k.json',
                       help='Path to training pairs JSON file')
    parser.add_argument('--data_root', type=str,
                       default='your_absolute_dataset_path/CPCDataset/crops_x4',
                       help='Root directory of the image data')
    parser.add_argument('--similarity_ranges', type=str,
                       default='[[0,0.8],[0.8,0.9],[0.9,1]]',
                       help='Similarity ranges as list of [min,max] pairs')
    parser.add_argument('--vis_samples', type=str,
                       default='[True,True,False]',
                       help='Which ranges to visualize as list of booleans')
    parser.add_argument('--max_samples', type=int, default=5000,
                       help='Maximum number of samples to analyze')
    parser.add_argument('--max_visualize', type=int, default=100,
                       help='Maximum number of samples to visualize per range')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    try:
        # Parse arguments
        similarity_ranges = parse_similarity_ranges(args.similarity_ranges)
        vis_samples = parse_vis_samples(args.vis_samples)
        
        print("=== CLIP Similarity Analyzer ===")
        print(f"Similarity ranges: {similarity_ranges}")
        print(f"Visualization: {vis_samples}")
        print(f"Max samples: {args.max_samples}")
        print(f"Max visualize per range: {args.max_visualize}")
        print("")
        
        # Run analysis
        analyze_similarity_ranges(
            args.json_file,
            args.data_root,
            similarity_ranges,
            vis_samples,
            args.max_samples,
            args.max_visualize
        )
        
        print(f"\n✅ 分析完成!")
        
    except ValueError as e:
        print(f"❌ 参数错误: {e}")
        return 1
    except Exception as e:
        print(f"❌ 运行错误: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    main()
