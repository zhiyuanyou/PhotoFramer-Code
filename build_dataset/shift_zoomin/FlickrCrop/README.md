# Build the FlickrCrop dataset

[English](README.md) · [中文](README_ZN.md)

Complete steps 1 and 2 of the [reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md) to download the archives and annotations, set `CODE` and `DATA`, and configure script paths. Run the commands below from the repository root.

## Build crops and pair manifests

1. **Shift.** Place the ranking JSON under `$DATA/FlickrCrop`, restricted to release IDs if needed. `run01` writes `filtered_5vs0_ranking_annotation.json`; `run02` produces `filtered_5vs0_valid.json` for both `run03` and `run04`. Use `crops_x4_rotate/` for both scripts.

   ```bash
   s="$CODE/FlickrCrop/scripts"
   python "$s/run01_filter_ranking_annotations.py"
   python "$s/run02_filter_valid_pairs.py"
   python "$s/run03_crop_shift.py"
   python "$s/run04_create_shift_pairs.py"
   ```

2. **Zoom-in.** Set `run06` to the two official crop annotation JSONs. Pass its actual `train_boxes_zoomin_small0.5_*.json` and `test_boxes_zoomin_small0.5_*.json` to both `run07` and `run08`. Use `crops_x4_zoomin/` for both.

   ```bash
   python "$s/run06_create_flickr_large_boxes.py"
   python "$s/run07_crop_zoomin.py"
   python "$s/run08_create_zoomin_pairs.py"
   ```

   The published build recipe uses the script's default merged Zoom-in training manifest. To preserve the official train/test boundary, run `run08` separately with one box-pair manifest at a time and name its outputs by split.

After building the pairs, return to [step 4 of the reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md#4-generate-and-merge-pair-instructions) to label and merge the editing instructions.

## Script reference

| Script | Inputs and outputs |
| --- | --- |
| [`run01_filter_ranking_annotations.py`](scripts/run01_filter_ranking_annotations.py) | Shift branch. Read `ranking_annotation.json` and extract preferred and disfavored crop pairs with a unanimous 5–0 vote. |
| [`run02_filter_valid_pairs.py`](scripts/run02_filter_valid_pairs.py) | Shift branch. Filter by aspect ratio, overlap, containment, and box dimensions. Write `filtered_5vs0_valid.json`. |
| [`run03_crop_shift.py`](scripts/run03_crop_shift.py) | Shift branch. Crop preferred and disfavored boxes and generate rotated variants in `crops_x4_rotate/`. |
| [`run04_create_shift_pairs.py`](scripts/run04_create_shift_pairs.py) | Shift branch. Map the retained boxes to generated crop files and write `train_shift_rotate_*.json`. |
| [`run05_label_shift_text.py`](scripts/run05_label_shift_text.py) | Optional Shift labeler. Use local Qwen2.5-VL to generate per-pair instruction JSON. |
| [`run06_create_flickr_large_boxes.py`](scripts/run06_create_flickr_large_boxes.py) | Zoom-in branch. Use the official train and test crop JSON files to form large-box and small-box pairs. Keep pairs with an area ratio below 50%. |
| [`run07_crop_zoomin.py`](scripts/run07_crop_zoomin.py) | Zoom-in branch. Crop the smaller regions from the upscaled images into `crops_x4_zoomin/`. |
| [`run08_create_zoomin_pairs.py`](scripts/run08_create_zoomin_pairs.py) | Zoom-in branch. Merge both box-pair manifests and use the actual crop files to write `train_zoomin_*.json`. |
| [`run09_label_zoomin_text.py`](scripts/run09_label_zoomin_text.py) | Optional Zoom-in labeler. Generate per-pair instruction JSON from the pair manifest. |

### How the scripts fit together

- Steps 1–5 and 6–9 are independent. Shift uses the ranking annotations. Zoom-in uses `cropping_training_set.json` and `cropping_testing_set.json`.
- Step 8 merges both Zoom-in box-pair manifests into one training manifest by default. To run a separate test split, preserve the original split and generate the two manifests separately.
- The Zoom-in labeler defaults to a historical manifest filename containing `pairs`. Point it at the actual step 8 output and check `inst_dir` in the shared merge config.

### Auxiliary scripts

- Analysis and checking: [`analyze_crop_format.py`](scripts/analyze_crop_format.py)
- Visualization: [`vis_crops.py`](scripts/vis_crops.py), [`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
- Modules imported by the build scripts: [`utils_rotate.py`](scripts/utils_rotate.py)
