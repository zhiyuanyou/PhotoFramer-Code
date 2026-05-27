#!/usr/bin/env python3
import json
from pathlib import Path
from PIL import Image


def process_one_scene(scene_path, output_dir=None):
    """
    Process one scene following the rules from process_dl3dv.py

    This is copied from Ziwen Chen's code here: https://github.com/arthurhero/Long-LRM/blob/main/data/prosess_dl3dv.py
    
    Args:
        scene_path: Path to one scene folder
        output_dir: Optional output directory (if None, uses scene_path)
    
    Returns:
        bool: True if successful, False otherwise
    """
    scene_path = Path(scene_path)
    if output_dir is None:
        output_dir = scene_path
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing: {scene_path}")
    
    # Read transforms.json
    json_file = scene_path / 'transforms.json'
    if not json_file.exists():
        print(f"Warning: transforms.json not found in {scene_path}")
        return False
    
    json_data = json.load(open(json_file, 'r'))
    
    # Extract camera parameters
    w_ = json_data['w']
    h_ = json_data['h']

    # Skip vertical videos
    if h_ > w_:
        raise ValueError(f"Vertical videos are not supported: {scene_path}, {h_}, {w_}")
    
    num_frames = len(json_data['frames'])
    print(f"num_frames: {num_frames}")

    # Create undistort folder
    resize_dir = output_dir / 'images_540'
    if resize_dir.exists():
        resize_images = list(resize_dir.glob('*.jpg'))
        if len(resize_images) == num_frames:
            print(f"Skipping undistort folder: {scene_path}, num_frames: {num_frames}")
            return True

    resize_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num_frames):
        frame = json_data['frames'][i]
        file_path = 'images_4/' + frame['file_path'].split('/')[-1]

        # Load and resize image
        image_path = scene_path / file_path
        if not image_path.exists():
            print(f"Warning: Image not found: {image_path}")
            continue

        output_image_path = resize_dir / frame['file_path'].split('/')[-1].replace('.png', '.jpg')
        image = Image.open(str(image_path)).convert('RGB')
        assert image.height == 540 and image.width == 960
        image.save(str(output_image_path), quality=95, optimize=True)

    print(f"Successfully processed {scene_path}")
    return True


def convert_folder(folder_path, output_dir=None):
    """
    Convert a single DL3DV folder to standard format.
    
    Args:
        folder_path: Path to the folder containing nerfstudio/ subfolder
        output_dir: Optional output directory (if None, uses folder_path)
    """
    folder_path = Path(folder_path)
       
    # Process the scene following process_dl3dv.py rules
    success = process_one_scene(folder_path, output_dir)
        
    return success


def main():
    """Main function to convert all DL3DV benchmark data."""
    # Define paths
    current_dir = Path(__file__).parent
    data_example_dir = current_dir.parent
    benchmark_dir = data_example_dir / 'dl3dv_benchmark'
    
    # Optional: Define different input and output directories
    input_dir = benchmark_dir  # Can be changed to different input directory
    output_base_dir = data_example_dir / 'dl3dv_processed'  # Different output directory
    
    if not input_dir.exists():
        print(f"Error: {input_dir} does not exist")
        return
    
    print("Starting DL3DV format conversion...")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_base_dir}")
    
    # Convert each folder
    converted_count = 0
    for item in input_dir.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            print(f"Processing {item.name}...")
            
            # Create output directory for this scene
            scene_output_dir = output_base_dir / item.name
            scene_output_dir.mkdir(parents=True, exist_ok=True)
            
            if convert_folder(item, scene_output_dir):
                converted_count += 1
    
    print(f"Converted {converted_count} folders")
    
    print("Conversion completed successfully!")


if __name__ == "__main__":
    main() 