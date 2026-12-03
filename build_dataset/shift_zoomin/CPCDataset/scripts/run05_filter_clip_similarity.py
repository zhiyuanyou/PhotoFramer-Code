#!/usr/bin/env python3
import torch
import torch.nn.functional as F
from PIL import Image
import os
import json
import argparse
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import time


def load_clip_model():
    """Load CLIP model and preprocessing function with multi-GPU support."""
    print(f"Loading CLIP model...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    # Use DataParallel for multi-GPU
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = torch.nn.DataParallel(model)
    model = model.cuda().half().eval()
    print(f"Model loaded with half precision on {torch.cuda.device_count()} GPU(s)")
    return model, processor


def load_image_safe(img_path):
    return Image.open(img_path).convert('RGB')


def compute_similarity_batch(image_pairs, model, processor, batch_size=128):
    similarities = []
    total_batches = (len(image_pairs) + batch_size - 1) // batch_size
    processed_pairs = 0
    start_time = time.time()
    
    # Create progress bar
    pbar = tqdm(total=len(image_pairs))
    
    # Process in batches
    for batch_idx in range(0, len(image_pairs), batch_size):
        batch_pairs = image_pairs[batch_idx:batch_idx + batch_size]
        batch_similarities = []
        
        # Load images for this batch
        batch_images1 = []
        batch_images2 = []
        valid_indices = []
        
        # Use thread pool for faster I/O (more workers for multi-GPU)
        with ThreadPoolExecutor(max_workers=16) as executor:
            # Load first images
            future_imgs1 = [executor.submit(load_image_safe, pair[0]) for pair in batch_pairs]
            # Load second images
            future_imgs2 = [executor.submit(load_image_safe, pair[1]) for pair in batch_pairs]
            
            # Collect results
            for j, (future1, future2) in enumerate(zip(future_imgs1, future_imgs2)):
                img1 = future1.result()
                img2 = future2.result()
                
                if img1 is not None and img2 is not None:
                    batch_images1.append(img1)
                    batch_images2.append(img2)
                    valid_indices.append(batch_idx + j)
                else:
                    batch_similarities.append(None)
        
        # Process valid images if any
        if batch_images1:
            # Process both sets of images
            inputs1 = processor(images=batch_images1, return_tensors="pt", padding=True)
            inputs2 = processor(images=batch_images2, return_tensors="pt", padding=True)
            
            # Move to device and convert to half precision
            inputs1 = {k: v.cuda().half() if v.dtype == torch.float32 else v.cuda() 
                      for k, v in inputs1.items()}
            inputs2 = {k: v.cuda().half() if v.dtype == torch.float32 else v.cuda() 
                      for k, v in inputs2.items()}
            
            # Compute embeddings in batch
            with torch.no_grad():
                # Handle DataParallel model
                if hasattr(model, 'module'):
                    embeddings1 = model.module.get_image_features(**inputs1)
                    embeddings2 = model.module.get_image_features(**inputs2)
                else:
                    embeddings1 = model.get_image_features(**inputs1)
                    embeddings2 = model.get_image_features(**inputs2)
                
                # Normalize embeddings
                embeddings1 = F.normalize(embeddings1, dim=-1)
                embeddings2 = F.normalize(embeddings2, dim=-1)
                
                # Compute cosine similarities
                batch_sims = torch.cosine_similarity(embeddings1, embeddings2, dim=-1)
                batch_sims = batch_sims.cpu().float().numpy()
            
            # Insert similarities at correct positions
            sim_idx = 0
            for j in range(len(batch_pairs)):
                if len(batch_similarities) <= j:
                    batch_similarities.append(None)
                
                if batch_idx + j in valid_indices:
                    batch_similarities[j] = float(batch_sims[sim_idx])
                    sim_idx += 1
        else:
            # No valid images in batch, fill with None
            while len(batch_similarities) < len(batch_pairs):
                batch_similarities.append(None)
        
        similarities.extend(batch_similarities)
        processed_pairs += len(batch_pairs)
        
        # Update progress bar with detailed info
        elapsed_time = time.time() - start_time
        current_speed = processed_pairs / elapsed_time if elapsed_time > 0 else 0
        
        pbar.set_postfix({
            'batch': f"{batch_idx//batch_size + 1}/{total_batches}",
            'speed': f"{current_speed:.1f} pairs/s",
            'valid': f"{len(batch_images1)}/{len(batch_pairs)}"
        })
        pbar.update(len(batch_pairs))
    
    pbar.close()
    return similarities


def filter_pairs_by_clip_similarity(input_json, data_root, output_json, similarity_threshold=0.8, batch_size=128, test_mode=False):    
    model, processor = load_clip_model()
    
    print(f"Loading data from {input_json}")
    with open(input_json, 'r') as f:
        original_data = json.load(f)

    all_pairs = []
    pair_metadata = []

    print("Loading and collecting image pairs...")
    total_images = len(original_data)
    
    with tqdm(total=total_images) as load_pbar:
        for img_name, ratios in original_data.items():
            for ratio, pairs_list in ratios.items():
                for pair in pairs_list:
                    if len(pair) >= 2:
                        img1_path = os.path.join(data_root, pair[0])
                        img2_path = os.path.join(data_root, pair[1])
                        all_pairs.append((img1_path, img2_path))
                        pair_metadata.append({
                            'img_name': img_name,
                            'ratio': ratio,
                            'pair': pair
                        })
            
            load_pbar.set_postfix(pairs=len(all_pairs))
            load_pbar.update(1)
    
    # Test mode: limit to first 1000 pairs
    if test_mode and len(all_pairs) > 1000:
        all_pairs = all_pairs[:1000]
        pair_metadata = pair_metadata[:1000]
        print(f"🧪 Test mode: limiting to first 1000 pairs")
    
    original_count = len(all_pairs)
    print(f"Original dataset contains {original_count} pairs")
    print(f"Using batch size: {batch_size}")
    print(f"Filtering pairs with CLIP similarity < {similarity_threshold}")
    
    start_time = time.time()
    print(f"Computing CLIP similarities for {original_count} pairs...")
    
    similarities = compute_similarity_batch(all_pairs, model, processor, batch_size)
    
    compute_time = time.time() - start_time
    print(f"Similarity computation completed in {compute_time:.1f} seconds")
    print(f"Average time per pair: {compute_time/original_count*1000:.2f} ms")
    
    # Filter data based on similarities
    print("Filtering and reconstructing data structure...")
    filtered_data = {}
    total_kept = 0
    total_removed = 0
    total_errors = 0

    for i, (similarity, metadata) in enumerate(zip(similarities, pair_metadata)):
        if similarity is None:
            total_errors += 1
            continue
        
        if similarity >= similarity_threshold:
            # Keep this pair
            img_name = metadata['img_name']
            ratio = metadata['ratio']
            pair = metadata['pair']
            
            if img_name not in filtered_data:
                filtered_data[img_name] = {}
            if ratio not in filtered_data[img_name]:
                filtered_data[img_name][ratio] = []
            
            filtered_data[img_name][ratio].append(pair)
            total_kept += 1
        else:
            total_removed += 1

    # Count filtered pairs
    filtered_count = 0
    for img_name, ratios in filtered_data.items():
        for ratio, pairs_list in ratios.items():
            filtered_count += len(pairs_list)
    
    # Print statistics
    print(f"\n📊 过滤统计结果:")
    print(f"原始图像对数量: {original_count}")
    print(f"处理错误数量: {total_errors}")
    print(f"保留图像对数量: {total_kept}")
    print(f"删除图像对数量: {total_removed}")
    print(f"最终数据集大小: {filtered_count}")
    print(f"过滤后保留比例: {filtered_count/original_count*100:.1f}%")
    print(f"总处理时间: {compute_time:.1f} 秒")
    print(f"处理速度: {original_count/compute_time:.1f} pairs/sec")
    
    # Generate output filename with count
    if '{num}' in output_json:
        num_k = int(filtered_count / 1000)
        output_json = output_json.replace('{num}', str(num_k))

    with open(output_json, 'w') as f:
        json.dump(filtered_data, f, indent=2, ensure_ascii=False)

    print(f"✅ 过滤完成! 最终文件: {output_json}")


def main():
    parser = argparse.ArgumentParser(
        description='Filter Image Pairs by CLIP Similarity (Multi-GPU Optimized)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default filtering (similarity >= 0.8, batch_size=128)
  python run05_filter_clip_similarity.py
  
  # Larger batch size for 8 GPUs
  python run05_filter_clip_similarity.py --batch_size 256
  
  # Custom threshold
  python run05_filter_clip_similarity.py --threshold 0.75
  
  # Custom paths
  python run05_filter_clip_similarity.py --input custom_input.json --output custom_output.json
        """
    )
    
    parser.add_argument('--input', type=str,
                       default='your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_11k.json',
                       help='Path to input JSON file')
    parser.add_argument('--data_root', type=str,
                       default='your_absolute_dataset_path/CPCDataset/crops_x4_rotate',
                       help='Root directory of image data')
    parser.add_argument('--output', type=str,
                       default='your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_clip0.8_{num}k.json',
                       help='Path to output JSON file (use {num} for auto numbering)')
    parser.add_argument('--threshold', type=float, default=0.8,
                       help='Minimum CLIP similarity threshold (default: 0.8)')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for GPU processing (default: 128, recommended 128-512 for multi-GPU)')
    parser.add_argument('--test', action='store_true',
                       help='Test mode: only process first 1000 pairs')
    
    args = parser.parse_args()

    # Show GPU information
    num_gpus = torch.cuda.device_count()
    total_memory = 0
    print(f"🚀 发现 {num_gpus} 张GPU:")
    for i in range(num_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
        total_memory += gpu_memory
        print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
    print(f"   总显存: {total_memory:.1f}GB")
    
    print("\n=== CLIP Similarity Filter (Multi-GPU Optimized) ===")
    print(f"输入文件: {args.input}")
    print(f"数据根目录: {args.data_root}")
    print(f"输出文件: {args.output}")
    print(f"相似度阈值: {args.threshold}")
    print(f"批处理大小: {args.batch_size}")
    if args.test:
        print("🧪 测试模式: 只处理前1000个pairs")
    
    # Run filtering
    filter_pairs_by_clip_similarity(
        args.input,
        args.data_root, 
        args.output,
        args.threshold,
        args.batch_size,
        args.test
    )


if __name__ == "__main__":
    main() 
