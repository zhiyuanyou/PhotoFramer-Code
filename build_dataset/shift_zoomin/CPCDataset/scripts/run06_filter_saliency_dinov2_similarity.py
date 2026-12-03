#!/usr/bin/env python3
import os
import sys
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from transformers import pipeline, Dinov2Model, AutoImageProcessor
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import argparse

class SaliencyDINOv2Extractor:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """Initialize U²-Net saliency model and DINOv2 feature extractor"""
        self.device = device
        print(f"Using device: {device}")
        
        # Load U²-Net saliency model
        print("Loading U²-Net saliency model...")
        self.saliency_model = pipeline("image-segmentation", 
                                     model="briaai/RMBG-1.4",
                                     trust_remote_code=True)
        print("✅ U²-Net loaded")
        
        # Load DINOv2 model
        print("Loading DINOv2 model...")
        self.dinov2_processor = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
        self.dinov2_model = Dinov2Model.from_pretrained('facebook/dinov2-base')
        self.dinov2_model = self.dinov2_model.to(device)
        self.dinov2_model.eval()
        print("✅ DINOv2 loaded")
    
    def extract_saliency_mask(self, image_path):
        """Extract saliency mask using U²-Net"""
        # Load image
        image = Image.open(image_path).convert("RGB")
        
        # Extract saliency
        result = self.saliency_model(image)
        
        # Handle result format
        if isinstance(result, list) and len(result) > 0:
            result = result[0]
        
        if hasattr(result, 'convert') and result.mode == "RGBA":
            # Extract alpha channel as saliency
            saliency_mask = np.array(result)[:, :, 3] / 255.0
        else:
            # Convert to grayscale
            gray = result.convert("L") if hasattr(result, 'convert') else result
            saliency_mask = np.array(gray) / 255.0
        
        return saliency_mask, image
    
    def extract_dinov2_features(self, image):
        """Extract DINOv2 feature maps"""
        # Preprocess image for DINOv2
        inputs = self.dinov2_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Forward pass
        with torch.no_grad():
            outputs = self.dinov2_model(**inputs)
        
        # Get feature map from last hidden state
        # DINOv2 outputs: [batch_size, num_patches + 1, hidden_size]
        # We exclude the CLS token (first token) and reshape to spatial
        features = outputs.last_hidden_state[:, 1:, :]  # Remove CLS token
        
        batch_size, num_patches, hidden_size = features.shape
        
        # Reshape to spatial feature map
        # DINOv2-base uses 14x14 patches for 224x224 input
        patch_size = int(np.sqrt(num_patches))
        feature_map = features.reshape(batch_size, patch_size, patch_size, hidden_size)
        feature_map = feature_map.squeeze(0)  # Remove batch dimension
        
        return feature_map
    
    def compute_masked_features(self, feature_map, saliency_mask):
        """Compute mask-weighted average of features"""
        # Resize saliency mask to match feature map spatial dimensions
        h, w, d = feature_map.shape
        mask_resized = cv2.resize(saliency_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Convert to torch tensor
        feature_tensor = feature_map.float()  # Already a tensor [H, W, D]
        mask_tensor = torch.from_numpy(mask_resized).float().to(feature_tensor.device)    # [H, W]
        
        # Apply mask weighting
        # Expand mask to feature dimensions: [H, W, 1] -> [H, W, D]
        mask_expanded = mask_tensor.unsqueeze(-1).expand_as(feature_tensor)
        weighted_features = feature_tensor * mask_expanded
        
        # Compute weighted average
        mask_sum = mask_tensor.sum()
        if mask_sum > 0:
            # Sum over spatial dimensions, normalize by mask sum
            final_feature = weighted_features.sum(dim=(0, 1)) / mask_sum
        else:
            # Fallback: if no salient region, use global average
            final_feature = feature_tensor.mean(dim=(0, 1))
        
        return final_feature.cpu().numpy()
    
    def extract_image_features(self, image_path):
        """Extract saliency-weighted DINOv2 features from an image"""
        # Step 1: Extract saliency mask
        saliency_mask, image = self.extract_saliency_mask(image_path)
        
        # Step 2: Extract DINOv2 features
        feature_map = self.extract_dinov2_features(image)
        
        # Step 3: Compute mask-weighted features
        final_features = self.compute_masked_features(feature_map, saliency_mask)
        
        return final_features
    
    def compute_similarity(self, features1, features2):
        """Compute cosine similarity between two feature vectors"""
        # Reshape for sklearn cosine_similarity
        feat1 = features1.reshape(1, -1)
        feat2 = features2.reshape(1, -1)
        
        # Compute cosine similarity
        similarity = cosine_similarity(feat1, feat2)[0, 0]
        
        return similarity

def load_pairs_data(json_path):
    """Load pairs data from JSON file"""
    print(f"Loading pairs data from: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Count total pairs
    total_pairs = sum(len(pairs) for ratios in data.values() for pairs in ratios.values())
    print(f"Found {total_pairs} pairs total")
    
    return data

def filter_pairs_by_similarity(pairs_data, data_root, similarity_threshold=0.6, test_mode=False):
    """Filter pairs based on saliency-weighted DINOv2 similarity"""
    print(f"Filtering pairs with similarity threshold: {similarity_threshold}")
    
    # Initialize extractor
    extractor = SaliencyDINOv2Extractor()
    
    filtered_data = {}
    total_processed = 0
    total_kept = 0
    
    # For test mode visualization
    test_results = []
    
    # Process each image group
    for image_id, ratios in tqdm(pairs_data.items(), desc="Processing image groups"):
        filtered_data[image_id] = {}
        
        for ratio, pairs_list in ratios.items():
            filtered_pairs = []
            
            for pair in tqdm(pairs_list, desc=f"Processing {ratio} pairs", leave=False):
                img1_path, img2_path = pair
                
                # Full paths
                img1_full = os.path.join(data_root, img1_path)
                img2_full = os.path.join(data_root, img2_path)
                
                total_processed += 1
                
                # Extract features for both images  
                features1, mask1 = extractor.extract_image_features(img1_full), None
                features2, mask2 = extractor.extract_image_features(img2_full), None
                
                # For test mode, also extract masks for visualization
                if test_mode:
                    mask1, _ = extractor.extract_saliency_mask(img1_full)
                    mask2, _ = extractor.extract_saliency_mask(img2_full)
                
                # Compute similarity
                similarity = extractor.compute_similarity(features1, features2)
                
                # Store test results for visualization
                if test_mode:
                    test_results.append({
                        'img1_path': img1_full,
                        'img2_path': img2_full,
                        'mask1': mask1,
                        'mask2': mask2,
                        'similarity': similarity,
                        'kept': similarity >= similarity_threshold
                    })
                
                # Keep pair if similarity >= threshold
                if similarity >= similarity_threshold:
                    filtered_pairs.append(pair)
                    total_kept += 1
            
            # Only keep ratio if it has pairs
            if filtered_pairs:
                filtered_data[image_id][ratio] = filtered_pairs
        
        # Only keep image_id if it has ratios
        if not filtered_data[image_id]:
            del filtered_data[image_id]
    
    print(f"\nFiltering Results:")
    print(f"  Total processed: {total_processed}")
    print(f"  Total kept: {total_kept}")
    print(f"  Removed: {total_processed - total_kept} ({(1 - total_kept/total_processed)*100:.1f}%)")
    
    return filtered_data, test_results if test_mode else None

def save_filtered_data(filtered_data, output_path):
    """Save filtered data to JSON file"""
    # Count pairs in filtered data
    total_pairs = sum(len(pairs) for ratios in filtered_data.values() for pairs in ratios.values())
    
    # Generate output filename with count
    base_path = output_path.replace('_{num}k', f'_{round(total_pairs/1000)}k')
    
    # Save filtered data
    with open(base_path, 'w') as f:
        json.dump(filtered_data, f, indent=2)
    
    print(f"✅ Saved {total_pairs} filtered pairs to: {base_path}")
    return base_path

def create_test_visualization(test_results, output_dir):
    """Create visualization for test mode results"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Categorize results by similarity ranges
    categories = {
        'kept_high': {'range': '0.6-1.0 (kept)', 'results': []},
        'removed_medium': {'range': '0.4-0.6 (removed)', 'results': []}, 
        'removed_low': {'range': '0.0-0.4 (removed)', 'results': []}
    }
    
    for result in test_results:
        sim = result['similarity']
        if result['kept']:
            categories['kept_high']['results'].append(result)
        elif sim >= 0.4:
            categories['removed_medium']['results'].append(result)
        else:
            categories['removed_low']['results'].append(result)
    
    print(f"\n📊 Test Mode Visualization:")
    for cat_name, cat_data in categories.items():
        count = len(cat_data['results'])
        print(f"   {cat_data['range']}: {count} pairs")
    
    # Create visualizations for each category
    for cat_name, cat_data in categories.items():
        if not cat_data['results']:
            continue
            
        cat_dir = os.path.join(output_dir, cat_name)
        os.makedirs(cat_dir, exist_ok=True)
        
        # Take up to 5 samples from each category
        samples = cat_data['results'][:5]
        
        for i, result in enumerate(samples):
            create_pair_visualization(result, cat_dir, i+1)
    
    print(f"✅ Test visualizations saved to: {output_dir}")

def create_pair_visualization(result, output_dir, index):
    """Create visualization for a single pair"""
    img1 = Image.open(result['img1_path']).convert('RGB')
    img2 = Image.open(result['img2_path']).convert('RGB')
    
    # Convert masks to PIL images
    mask1 = Image.fromarray((result['mask1'] * 255).astype(np.uint8))
    mask2 = Image.fromarray((result['mask2'] * 255).astype(np.uint8))
    
    # Resize for display
    display_size = (200, 200)
    img1_resized = img1.resize(display_size)
    img2_resized = img2.resize(display_size)
    mask1_resized = mask1.resize(display_size)
    mask2_resized = mask2.resize(display_size)
    
    # Create 4-panel visualization
    panel_width = display_size[0]
    panel_height = display_size[1]
    comparison_width = panel_width * 4 + 30
    comparison_height = panel_height + 80
    
    comparison = Image.new('RGB', (comparison_width, comparison_height), 'white')
    
    # Paste images
    comparison.paste(img1_resized, (0, 60))
    comparison.paste(mask1_resized, (panel_width + 10, 60))
    comparison.paste(img2_resized, (panel_width * 2 + 20, 60))
    comparison.paste(mask2_resized, (panel_width * 3 + 30, 60))
    
    # Add text info
    draw = ImageDraw.Draw(comparison)
    font = ImageFont.load_default()
    
    # Title with similarity score and status
    sim = result['similarity']
    status = "KEPT" if result['kept'] else "REMOVED"
    title = f"Similarity: {sim:.3f} - {status}"
    draw.text((10, 10), title, fill='black', font=font)
    
    # Labels
    labels = ['Image 1', 'Mask 1', 'Image 2', 'Mask 2']
    for i, label in enumerate(labels):
        x = i * (panel_width + 10) + 10
        draw.text((x, 40), label, fill='black', font=font)
    
    # Save
    output_path = os.path.join(output_dir, f'pair_{index}_sim{sim:.3f}.png')
    comparison.save(output_path)
    return output_path

def main():
    parser = argparse.ArgumentParser(description='Filter pairs by saliency-weighted DINOv2 similarity')
    parser.add_argument('--input_json', type=str,
                       default='your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_clip0.8_9k.json',
                       help='Input pairs JSON file')
    parser.add_argument('--data_root', type=str,
                       default='your_absolute_dataset_path/CPCDataset/crops_x4_rotate',
                       help='Root directory for image data')
    parser.add_argument('--output_json', type=str,
                       default='your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_clip0.8_dino0.6_{num}k.json',
                       help='Output filtered pairs JSON file')
    parser.add_argument('--similarity_threshold', type=float, default=0.6,
                       help='Similarity threshold for filtering (pairs below this will be removed)')
    parser.add_argument('--test_mode', action='store_true',
                       help='Test mode: process only first 100 pairs')
    
    args = parser.parse_args()
    
    print("=== Saliency-weighted DINOv2 Pair Filtering ===")
    print(f"Input JSON: {args.input_json}")
    print(f"Data root: {args.data_root}")
    print(f"Output JSON: {args.output_json}")
    print(f"Similarity threshold: {args.similarity_threshold}")
    if args.test_mode:
        print("Test mode: 100 pairs")
    print("")
    
    # Load pairs data
    pairs_data = load_pairs_data(args.input_json)
    
    # Test mode: limit data
    if args.test_mode:
        print("🧪 Test mode: limiting to first 100 pairs")
        limited_data = {}
        pair_count = 0
        
        for image_id, ratios in pairs_data.items():
            limited_data[image_id] = {}
            for ratio, pairs_list in ratios.items():
                limited_pairs = []
                for pair in pairs_list:
                    if pair_count >= 100:
                        break
                    limited_pairs.append(pair)
                    pair_count += 1
                if limited_pairs:
                    limited_data[image_id][ratio] = limited_pairs
                if pair_count >= 100:
                    break
            if pair_count >= 100:
                break
        
        pairs_data = limited_data
        print(f"Limited to {pair_count} pairs for testing")
    
    # Filter pairs by similarity
    if args.test_mode:
        filtered_data, test_results = filter_pairs_by_similarity(pairs_data, args.data_root, args.similarity_threshold, test_mode=True)
        
        # Create test visualization
        vis_dir = os.path.join(os.path.dirname(args.output_json), 'test_visualization')
        create_test_visualization(test_results, vis_dir)
    else:
        filtered_data, _ = filter_pairs_by_similarity(pairs_data, args.data_root, args.similarity_threshold, test_mode=False)
    
    # Save filtered data
    output_path = save_filtered_data(filtered_data, args.output_json)
    
    print(f"\n🎉 Filtering complete!")
    print(f"📁 Results saved to: {output_path}")
    
    if args.test_mode:
        print(f"📊 Test visualizations saved to: {vis_dir}")

if __name__ == "__main__":
    main() 