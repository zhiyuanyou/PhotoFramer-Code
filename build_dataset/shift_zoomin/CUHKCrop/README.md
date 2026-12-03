# Build the CUHKCrop dataset

[English](README.md) · [中文](README_ZN.md)

Complete steps 1 and 2 of the [reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md) to download the archives and annotations, set `CODE` and `DATA`, and configure script paths. Run the commands below from the repository root.

## Build crops and pair manifests

1. Put `Cropping parameters.txt` in the CUHKCrop build directory. Set `run01`'s TXT and image paths. It writes `cuhk_crop_with_class.json` beside the TXT.
2. Set `run02`'s `input_json_path` to that JSON. Set `run03`'s `json_path` to the `boxes_zoomin_small0.5_*.json` written by `run02`. Both `run03` and `run04` should use the same `crops_x4/`.

   ```bash
   s="$CODE/CUHKCrop/scripts"
   python "$s/run01_parse_crop_txt.py"
   python "$s/run02_create_image_box_pairs.py"
   python "$s/run03_crop_imgs.py"
   python "$s/run04_create_zoomin_pairs.py"
   ```

   Use the generated `train_zoomin_*.json` for labeling.

After building the pairs, return to [step 4 of the reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md#4-generate-and-merge-pair-instructions) to label and merge the editing instructions.

## Script reference

| Script | Inputs and outputs |
| --- | --- |
| [`run01_parse_crop_txt.py`](scripts/run01_parse_crop_txt.py) | Extract image categories and crop boxes from `Cropping parameters.txt` into `cuhk_crop_with_class.json`. |
| [`run02_create_image_box_pairs.py`](scripts/run02_create_image_box_pairs.py) | Use image dimensions to find larger boxes with the same aspect ratio. Keep pairs whose small box covers less than 50% of the larger box, and write `boxes_zoomin_small0.5_*.json`. |
| [`run03_crop_imgs.py`](scripts/run03_crop_imgs.py) | Read candidate boxes and crop the smaller regions from the upscaled originals into `crops_x4/`. |
| [`run04_create_zoomin_pairs.py`](scripts/run04_create_zoomin_pairs.py) | Scan generated crops and group them by original image and aspect ratio. Write `train_zoomin_*.json`. |
| [`run05_label_zoomin_text.py`](scripts/run05_label_zoomin_text.py) | Optional labeler. Read the pair manifest and generate per-pair instruction JSON. |

### How the scripts fit together

- The historical input for step 2 is `metas/boxes_cuhkcrop.json`. Point it at `cuhk_crop_with_class.json` from step 1. Give step 3 the file actually produced by step 2.
- Step 5 defaults to `train_zoomin_pairs_51.json`. Point it at the actual output of step 4. This labeler uses an OpenAI-compatible service. The shared labeler described in the reproduction guide is also available.

### Auxiliary scripts

- Visualization: [`vis_crops.py`](scripts/vis_crops.py), [`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
