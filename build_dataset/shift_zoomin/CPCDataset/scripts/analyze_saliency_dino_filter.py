#!/usr/bin/env python3
import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from transformers import pipeline, Dinov2Model, AutoImageProcessor
from sklearn.metrics.pairwise import cosine_similarity
import random
from tqdm import tqdm

class SaliencyDINOv2Validator:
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
        try:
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
        except Exception as e:
            print(f"Error extracting saliency for {image_path}: {e}")
            return None, None
    
    def extract_dinov2_features(self, image):
        """Extract DINOv2 feature maps"""
        try:
            # Preprocess image for DINOv2
            inputs = self.dinov2_processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Forward pass
            with torch.no_grad():
                outputs = self.dinov2_model(**inputs)
            
            # Get feature map from last hidden state
            features = outputs.last_hidden_state[:, 1:, :]  # Remove CLS token
            
            batch_size, num_patches, hidden_size = features.shape
            
            # Reshape to spatial feature map
            patch_size = int(np.sqrt(num_patches))
            feature_map = features.reshape(batch_size, patch_size, patch_size, hidden_size)
            feature_map = feature_map.squeeze(0)  # Remove batch dimension
            
            return feature_map
        except Exception as e:
            print(f"Error extracting DINOv2 features: {e}")
            return None
    
    def compute_masked_features(self, feature_map, saliency_mask):
        """Compute mask-weighted average of features"""
        try:
            # Resize saliency mask to match feature map spatial dimensions
            h, w, d = feature_map.shape
            mask_resized = cv2.resize(saliency_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # Convert to torch tensor
            feature_tensor = feature_map.float()
            mask_tensor = torch.from_numpy(mask_resized).float().to(feature_tensor.device)
            
            # Apply mask weighting
            mask_expanded = mask_tensor.unsqueeze(-1).expand_as(feature_tensor)
            weighted_features = feature_tensor * mask_expanded
            
            # Compute weighted average
            mask_sum = mask_tensor.sum()
            if mask_sum > 0:
                final_feature = weighted_features.sum(dim=(0, 1)) / mask_sum
            else:
                final_feature = feature_tensor.mean(dim=(0, 1))
            
            return final_feature.cpu().numpy()
        except Exception as e:
            print(f"Error computing masked features: {e}")
            return None
    
    def extract_image_features(self, image_path):
        """Extract saliency-weighted DINOv2 features from an image"""
        # Step 1: Extract saliency mask
        saliency_mask, image = self.extract_saliency_mask(image_path)
        if saliency_mask is None or image is None:
            return None
        
        # Step 2: Extract DINOv2 features
        feature_map = self.extract_dinov2_features(image)
        if feature_map is None:
            return None
        
        # Step 3: Compute mask-weighted features
        final_features = self.compute_masked_features(feature_map, saliency_mask)
        
        return final_features
    
    def compute_similarity(self, features1, features2):
        """Compute cosine similarity between two feature vectors"""
        if features1 is None or features2 is None:
            return None
        
        # Reshape for sklearn cosine_similarity
        feat1 = features1.reshape(1, -1)
        feat2 = features2.reshape(1, -1)
        
        # Compute cosine similarity
        similarity = cosine_similarity(feat1, feat2)[0, 0]
        
        return similarity

def sample_pairs_from_json(json_path, base_image_dir, n_samples=20):
    """Sample pairs from JSON file"""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        all_pairs = []
        for img_id, ratios in data.items():
            for ratio, pair_list in ratios.items():
                for pair in pair_list:
                    if len(pair) == 2:
                        # Convert relative paths to absolute paths
                        img1_path = os.path.join(base_image_dir, pair[0])
                        img2_path = os.path.join(base_image_dir, pair[1])
                        
                        # Check if both images exist
                        if os.path.exists(img1_path) and os.path.exists(img2_path):
                            all_pairs.append((img1_path, img2_path, pair))
        
        print(f"Found {len(all_pairs)} valid pairs in {json_path}")
        
        # Sample random pairs
        sampled_pairs = random.sample(all_pairs, min(n_samples, len(all_pairs)))
        return sampled_pairs
    except Exception as e:
        print(f"Error sampling from {json_path}: {e}")
        return []

def sample_excluded_pairs(dino_json_path, all_json_path, base_image_dir, n_samples=20):
    """Sample pairs that are in all_json but not in dino_json (should have similarity < 0.6)"""
    try:
        # Load both JSONs
        with open(dino_json_path, 'r') as f:
            dino_data = json.load(f)
        with open(all_json_path, 'r') as f:
            all_data = json.load(f)
        
        # Convert to sets of pairs for easy comparison
        def extract_pair_set(data):
            pairs = set()
            for img_id, ratios in data.items():
                for ratio, pair_list in ratios.items():
                    for pair in pair_list:
                        if len(pair) == 2:
                            pairs.add(tuple(sorted(pair)))  # Sort for consistent comparison
            return pairs
        
        dino_pairs = extract_pair_set(dino_data)
        all_pairs = extract_pair_set(all_data)
        
        # Find excluded pairs (in all_pairs but not in dino_pairs)
        excluded_pairs = all_pairs - dino_pairs
        print(f"Found {len(excluded_pairs)} excluded pairs (should have similarity < 0.6)")
        
        # Convert back to full paths and sample
        valid_excluded = []
        for pair in excluded_pairs:
            img1_path = os.path.join(base_image_dir, pair[0])
            img2_path = os.path.join(base_image_dir, pair[1])
            
            if os.path.exists(img1_path) and os.path.exists(img2_path):
                valid_excluded.append((img1_path, img2_path, pair))
        
        sampled_pairs = random.sample(valid_excluded, min(n_samples, len(valid_excluded)))
        return sampled_pairs
    except Exception as e:
        print(f"Error sampling excluded pairs: {e}")
        return []

def validate_similarity_threshold():
    """Validate saliency-weighted DINOv2 similarity threshold"""
    
    # Configuration
    base_image_dir = "your_absolute_dataset_path/CPCDataset/crops_x4"
    json_files = {
        "dino_0.6_train": "your_absolute_dataset_path/CPCDataset/metas/train_pairs_mos_clip0.8_dino0.6_80k.json",
        "dino_0.6_test": "your_absolute_dataset_path/CPCDataset/metas/test_pairs_mos_clip0.8_dino0.6_8k.json",
        "all_train": "your_absolute_dataset_path/CPCDataset/metas/train_pairs_mos_clip0.8_90k.json",
        "all_test": "your_absolute_dataset_path/CPCDataset/metas/test_pairs_mos_clip0.8_9k.json"
    }
    
    n_samples = 20  # Number of pairs to sample from each category
    
    print("Initializing saliency-weighted DINOv2 validator...")
    validator = SaliencyDINOv2Validator()
    
    results = {}
    
    # Test 1: Sample from dino_0.6 files (should all be >= 0.6)
    print(f"\n{'='*60}")
    print("TEST 1: Validating DINO >= 0.6 files")
    print(f"{'='*60}")
    
    for file_type in ["dino_0.6_train", "dino_0.6_test"]:
        print(f"\nProcessing {file_type}...")
        
        sampled_pairs = sample_pairs_from_json(json_files[file_type], base_image_dir, n_samples)
        if not sampled_pairs:
            continue
        
        similarities = []
        successful_computations = 0
        
        for i, (img1_path, img2_path, original_pair) in enumerate(tqdm(sampled_pairs, desc="Computing similarities")):
            
            # Extract features for both images
            features1 = validator.extract_image_features(img1_path)
            features2 = validator.extract_image_features(img2_path)
            
            # Compute similarity
            similarity = validator.compute_similarity(features1, features2)
            
            if similarity is not None:
                similarities.append(similarity)
                successful_computations += 1
                print(f"  Pair {i+1}: {similarity:.4f}")
            else:
                print(f"  Pair {i+1}: Failed")
        
        if similarities:
            results[file_type] = {
                'similarities': similarities,
                'mean': np.mean(similarities),
                'std': np.std(similarities),
                'min': np.min(similarities),
                'max': np.max(similarities),
                'above_0.6': sum(1 for s in similarities if s >= 0.6),
                'below_0.6': sum(1 for s in similarities if s < 0.6),
                'total_computed': len(similarities)
            }
            
            stats = results[file_type]
            print(f"\nResults for {file_type}:")
            print(f"  Successfully computed: {successful_computations}/{len(sampled_pairs)}")
            print(f"  Mean similarity: {stats['mean']:.4f} ± {stats['std']:.4f}")
            print(f"  Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
            print(f"  Above 0.6: {stats['above_0.6']}/{stats['total_computed']} ({stats['above_0.6']/stats['total_computed']*100:.1f}%)")
            print(f"  Below 0.6: {stats['below_0.6']}/{stats['total_computed']} ({stats['below_0.6']/stats['total_computed']*100:.1f}%)")
    
    # Test 2: Sample excluded pairs (should be < 0.6)
    print(f"\n{'='*60}")
    print("TEST 2: Validating excluded pairs (should be < 0.6)")
    print(f"{'='*60}")
    
    test_cases = [
        ("excluded_train", json_files["dino_0.6_train"], json_files["all_train"]),
        ("excluded_test", json_files["dino_0.6_test"], json_files["all_test"])
    ]
    
    for test_name, dino_file, all_file in test_cases:
        print(f"\nProcessing {test_name}...")
        
        excluded_pairs = sample_excluded_pairs(dino_file, all_file, base_image_dir, n_samples)
        if not excluded_pairs:
            continue
        
        similarities = []
        successful_computations = 0
        
        for i, (img1_path, img2_path, original_pair) in enumerate(tqdm(excluded_pairs, desc="Computing similarities")):
            
            # Extract features for both images
            features1 = validator.extract_image_features(img1_path)
            features2 = validator.extract_image_features(img2_path)
            
            # Compute similarity
            similarity = validator.compute_similarity(features1, features2)
            
            if similarity is not None:
                similarities.append(similarity)
                successful_computations += 1
                print(f"  Pair {i+1}: {similarity:.4f}")
            else:
                print(f"  Pair {i+1}: Failed")
        
        if similarities:
            results[test_name] = {
                'similarities': similarities,
                'mean': np.mean(similarities),
                'std': np.std(similarities),
                'min': np.min(similarities),
                'max': np.max(similarities),
                'above_0.6': sum(1 for s in similarities if s >= 0.6),
                'below_0.6': sum(1 for s in similarities if s < 0.6),
                'total_computed': len(similarities)
            }
            
            stats = results[test_name]
            print(f"\nResults for {test_name}:")
            print(f"  Successfully computed: {successful_computations}/{len(excluded_pairs)}")
            print(f"  Mean similarity: {stats['mean']:.4f} ± {stats['std']:.4f}")
            print(f"  Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
            print(f"  Above 0.6: {stats['above_0.6']}/{stats['total_computed']} ({stats['above_0.6']/stats['total_computed']*100:.1f}%)")
            print(f"  Below 0.6: {stats['below_0.6']}/{stats['total_computed']} ({stats['below_0.6']/stats['total_computed']*100:.1f}%)")
    
    # Final summary
    print(f"\n{'='*60}")
    print("VALIDATION SUMMARY")
    print(f"{'='*60}")
    
    for test_name, stats in results.items():
        expected_above_0_6 = not test_name.startswith('excluded')
        actual_above_0_6_rate = stats['above_0.6'] / stats['total_computed']
        
        print(f"\n{test_name.upper()}:")
        print(f"  Expected: {'≥ 0.6' if expected_above_0_6 else '< 0.6'}")
        print(f"  Actual: {actual_above_0_6_rate*100:.1f}% above 0.6")
        
        if expected_above_0_6:
            if actual_above_0_6_rate > 0.8:  # Allow some tolerance
                print(f"  ✅ VALIDATION PASSED: Most pairs are above 0.6 threshold")
            else:
                print(f"  ❌ VALIDATION FAILED: Too many pairs below 0.6 threshold")
        else:
            if actual_above_0_6_rate < 0.5:  # Should have more below 0.6
                print(f"  ✅ VALIDATION PASSED: Most pairs are below 0.6 threshold")
            else:
                print(f"  ⚠️  WARNING: Too many excluded pairs still above 0.6")

if __name__ == "__main__":
    random.seed(42)  # For reproducible sampling
    validate_similarity_threshold() 