#!/usr/bin/env python3
"""
Simple script to process FLMS dataset into {img: [box]} format
"""

import scipy.io
import json


def process_flms_crops():
    """Process FLMS dataset into simple {img: [box]} format"""
    
    mat_file = "your_absolute_dataset_path/FLMS/release_data/500_image_dataset.mat"
    output_file = "your_absolute_dataset_path/FLMS/metas/flms_crops.json"
    
    print("🚀 Processing FLMS to simple format...")
    
    # Load the dataset
    data = scipy.io.loadmat(mat_file)
    img_gt = data['img_gt']
    
    # Process to simple format
    result = {}
    total_boxes = 0
    valid_boxes = 0
    
    num_error = 0
    for i in range(img_gt.shape[0]):
        entry = img_gt[i, 0]
        
        # Extract filename and bboxes
        filename = entry[0].item()
        bbox_array = entry[1]
        
        # Convert valid bboxes to list (x1, y1, x2, y2 format)
        boxes = []
        for bbox in bbox_array:
            h_min, w_min, h_max, w_max = bbox
            total_boxes += 1
            
            # Only keep valid boxes
            if h_min >= 0 and w_min >= 0 and h_max > h_min and w_max > w_min:
                # Convert to x1, y1, x2, y2 format: [w_min, h_min, w_max, h_max]
                boxes.append([int(w_min), int(h_min), int(w_max), int(h_max)])
                valid_boxes += 1
            elif h_min == -1 and w_min == -1 and h_max == -1 and w_max == -1:
                print(f"Invalid box: {bbox}")
            else:
                num_error += 1
                print(f"Invalid box: {bbox}, {h_min}, {w_min}, {h_max}, {w_max}")
        
        result[filename] = boxes
    
    # Save result
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"✅ Saved to: {output_file}")
    print(f"📊 Statistics:")
    print(f"   Images: {len(result)}")
    print(f"   Total boxes: {total_boxes}")
    print(f"   Valid boxes: {valid_boxes}")
    print(f"   Average boxes per image: {valid_boxes / len(result):.2f}")
    print(f"   Number of errors: {num_error}")


if __name__ == "__main__":
    process_flms_crops() 