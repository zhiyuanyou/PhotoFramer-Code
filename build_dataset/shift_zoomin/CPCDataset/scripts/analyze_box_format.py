import os
import json
import numpy as np
from glob import glob
from collections import Counter


def load_boxes_data(txt_dir):
    """Load boxes data from txt files"""
    txt_files = glob(os.path.join(txt_dir, "*.txt"))
    
    all_boxes = []
    file_info = []
    
    print(f"Found {len(txt_files)} txt files")
    
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                # Read the JSON string (it's wrapped in quotes)
                content = f.read().strip()
                data = json.loads(json.loads(content))
            
            bboxes = data.get('bboxes', [])
            scores = data.get('scores', [])
            
            # Store file info
            file_info.append({
                'filename': os.path.basename(txt_file),
                'num_boxes': len(bboxes),
                'bboxes': bboxes,
                'scores': scores
            })
            
            # Add to all boxes
            all_boxes.extend(bboxes)
            
        except Exception as e:
            print(f"Error processing {txt_file}: {e}")
    
    return all_boxes, file_info


def analyze_box_format(all_boxes):
    """Analyze box format to determine if it's x1y1x2y2 or xywh"""
    
    print(f"\nAnalyzing {len(all_boxes)} boxes...")
    
    # Convert to numpy array for easier analysis
    boxes_array = np.array(all_boxes)
    
    # Basic statistics
    print(f"Box shape: {boxes_array.shape}")
    print(f"Min values per dimension: {np.min(boxes_array, axis=0)}")
    print(f"Max values per dimension: {np.max(boxes_array, axis=0)}")
    print(f"Mean values per dimension: {np.mean(boxes_array, axis=0)}")
    
    # Test for x1y1x2y2 format
    x1y1x2y2_valid = 0
    xywh_valid = 0
    
    format_analysis = {
        'x1y1x2y2_violations': [],
        'xywh_violations': [],
        'x1y1x2y2_valid_count': 0,
        'xywh_valid_count': 0
    }
    
    for i, box in enumerate(all_boxes):
        x1, y1, x2, y2 = box
        
        # Check x1y1x2y2 format constraints
        x1y1x2y2_valid_box = True
        if x2 <= x1:  # x2 should be greater than x1
            x1y1x2y2_valid_box = False
            format_analysis['x1y1x2y2_violations'].append(f"Box {i}: x2({x2}) <= x1({x1})")
        if y2 <= y1:  # y2 should be greater than y1
            x1y1x2y2_valid_box = False
            format_analysis['x1y1x2y2_violations'].append(f"Box {i}: y2({y2}) <= y1({y1})")
        
        if x1y1x2y2_valid_box:
            format_analysis['x1y1x2y2_valid_count'] += 1
        
        # Check xywh format constraints (assume reasonable values)
        # For xywh: x, y are coordinates, w, h are positive dimensions
        x, y, w, h = box
        xywh_valid_box = True
        if w <= 0:  # width should be positive
            xywh_valid_box = False
            format_analysis['xywh_violations'].append(f"Box {i}: w({w}) <= 0")
        if h <= 0:  # height should be positive
            xywh_valid_box = False
            format_analysis['xywh_violations'].append(f"Box {i}: h({h}) <= 0")
        if x < 0 or y < 0:  # coordinates should be non-negative
            xywh_valid_box = False
            format_analysis['xywh_violations'].append(f"Box {i}: negative coords x({x}), y({y})")
        
        if xywh_valid_box:
            format_analysis['xywh_valid_count'] += 1
    
    return format_analysis


def print_format_analysis(format_analysis, total_boxes):
    """Print detailed format analysis"""
    
    print("\n" + "="*80)
    print("BOX FORMAT ANALYSIS")
    print("="*80)
    
    x1y1x2y2_valid = format_analysis['x1y1x2y2_valid_count']
    xywh_valid = format_analysis['xywh_valid_count']
    
    print(f"Total boxes analyzed: {total_boxes}")
    print(f"\nX1Y1X2Y2 format validity:")
    print(f"  Valid boxes: {x1y1x2y2_valid}/{total_boxes} ({x1y1x2y2_valid/total_boxes*100:.1f}%)")
    print(f"  Violations: {len(format_analysis['x1y1x2y2_violations'])}")
    
    print(f"\nXYWH format validity:")
    print(f"  Valid boxes: {xywh_valid}/{total_boxes} ({xywh_valid/total_boxes*100:.1f}%)")
    print(f"  Violations: {len(format_analysis['xywh_violations'])}")
    
    # Show some violations (limited)
    if format_analysis['x1y1x2y2_violations']:
        print(f"\nFirst 10 X1Y1X2Y2 violations:")
        for violation in format_analysis['x1y1x2y2_violations'][:10]:
            print(f"  {violation}")
        if len(format_analysis['x1y1x2y2_violations']) > 10:
            print(f"  ... and {len(format_analysis['x1y1x2y2_violations'])-10} more")
    
    if format_analysis['xywh_violations']:
        print(f"\nFirst 10 XYWH violations:")
        for violation in format_analysis['xywh_violations'][:10]:
            print(f"  {violation}")
        if len(format_analysis['xywh_violations']) > 10:
            print(f"  ... and {len(format_analysis['xywh_violations'])-10} more")
    
    # Conclusion
    print(f"\nCONCLUSION:")
    if x1y1x2y2_valid > xywh_valid:
        print(f"📍 Boxes are most likely in X1Y1X2Y2 format")
        print(f"   {x1y1x2y2_valid/total_boxes*100:.1f}% of boxes are valid in this format")
    elif xywh_valid > x1y1x2y2_valid:
        print(f"📍 Boxes are most likely in XYWH format")
        print(f"   {xywh_valid/total_boxes*100:.1f}% of boxes are valid in this format")
    else:
        print(f"📍 Format is ambiguous - need manual inspection")


def show_sample_boxes(all_boxes, file_info):
    """Show sample boxes for manual inspection"""
    
    print(f"\nSAMPLE BOXES (first 10):")
    print("-" * 60)
    print(f"{'Index':<6} {'Box Values':<20} {'X1Y1X2Y2?':<12} {'XYWH?':<8}")
    print("-" * 60)
    
    for i, box in enumerate(all_boxes[:10]):
        x1, y1, x2, y2 = box
        
        # Check x1y1x2y2 validity
        x1y1x2y2_ok = (x2 > x1) and (y2 > y1)
        
        # Check xywh validity (interpreting as x, y, w, h)
        x, y, w, h = box
        xywh_ok = (w > 0) and (h > 0) and (x >= 0) and (y >= 0)
        
        print(f"{i:<6} {str(box):<20} {'✓' if x1y1x2y2_ok else '✗':<12} {'✓' if xywh_ok else '✗':<8}")


def analyze_dimensions(all_boxes):
    """Analyze box dimensions to get more insights"""
    
    boxes_array = np.array(all_boxes)
    
    print(f"\nDIMENSION ANALYSIS:")
    print("-" * 40)
    
    # Assume x1y1x2y2 format and calculate width/height
    widths_x1y1x2y2 = boxes_array[:, 2] - boxes_array[:, 0]  # x2 - x1
    heights_x1y1x2y2 = boxes_array[:, 3] - boxes_array[:, 1]  # y2 - y1
    
    print(f"If X1Y1X2Y2 format:")
    print(f"  Widths  - Min: {np.min(widths_x1y1x2y2):6.1f}, Max: {np.max(widths_x1y1x2y2):6.1f}, Mean: {np.mean(widths_x1y1x2y2):6.1f}")
    print(f"  Heights - Min: {np.min(heights_x1y1x2y2):6.1f}, Max: {np.max(heights_x1y1x2y2):6.1f}, Mean: {np.mean(heights_x1y1x2y2):6.1f}")
    
    # Count negative dimensions (invalid for x1y1x2y2)
    negative_widths = np.sum(widths_x1y1x2y2 <= 0)
    negative_heights = np.sum(heights_x1y1x2y2 <= 0)
    print(f"  Negative/zero widths: {negative_widths}")
    print(f"  Negative/zero heights: {negative_heights}")
    
    # Assume xywh format
    widths_xywh = boxes_array[:, 2]  # w
    heights_xywh = boxes_array[:, 3]  # h
    
    print(f"\nIf XYWH format:")
    print(f"  Widths  - Min: {np.min(widths_xywh):6.1f}, Max: {np.max(widths_xywh):6.1f}, Mean: {np.mean(widths_xywh):6.1f}")
    print(f"  Heights - Min: {np.min(heights_xywh):6.1f}, Max: {np.max(heights_xywh):6.1f}, Mean: {np.mean(heights_xywh):6.1f}")
    
    # Count negative dimensions (invalid for xywh)
    negative_widths_xywh = np.sum(widths_xywh <= 0)
    negative_heights_xywh = np.sum(heights_xywh <= 0)
    print(f"  Negative/zero widths: {negative_widths_xywh}")
    print(f"  Negative/zero heights: {negative_heights_xywh}")


def main():
    txt_dir = "your_absolute_dataset_path/CPCDataset/CollectedAnnotationsRaw"
    
    print(f"Loading boxes data from: {txt_dir}")
    all_boxes, file_info = load_boxes_data(txt_dir)
    
    if not all_boxes:
        print("No boxes found!")
        return
    
    # Analyze format
    format_analysis = analyze_box_format(all_boxes)
    
    # Print results
    print_format_analysis(format_analysis, len(all_boxes))
    
    # Show samples
    show_sample_boxes(all_boxes, file_info)
    
    # Dimension analysis
    analyze_dimensions(all_boxes)
    
    # File statistics
    print(f"\nFILE STATISTICS:")
    print("-" * 40)
    num_boxes_per_file = [info['num_boxes'] for info in file_info]
    print(f"Files processed: {len(file_info)}")
    print(f"Boxes per file - Min: {min(num_boxes_per_file)}, Max: {max(num_boxes_per_file)}, Mean: {np.mean(num_boxes_per_file):.1f}")


if __name__ == "__main__":
    main() 