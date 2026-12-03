# Build the SACD dataset

[English](README.md) · [中文](README_ZN.md)

Complete steps 1 and 2 of the [reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md) to download the archives and annotations, set `CODE` and `DATA`, and configure script paths. Run the commands below from the repository root.

## Build crops and pair manifests

1. Configure `run01` with the official split JSONs, staged `annotations/` and release image paths. It merges official train and val while keeping test separate.
2. Set the train and test input variables in `run02` and `run03` to the actual `*_boxes_zoomin_small0.5_*.json` outputs. Use the same `crops_x4/` in both.

   ```bash
   s="$CODE/SACD/scripts"
   python "$s/run01_create_best_box_pairs.py"
   python "$s/run02_crop_imgs.py"
   python "$s/run03_create_zoomin_pairs.py"
   ```

   Keep the train and test Zoom-in pair manifests separate.

After building the pairs, return to [step 4 of the reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md#4-generate-and-merge-pair-instructions) to label and merge the editing instructions.

## Script reference

| Script | Inputs and outputs |
| --- | --- |
| [`run01_create_best_box_pairs.py`](scripts/run01_create_best_box_pairs.py) | Read per-image annotations and the official splits. Combine train and val, use `best_box` as the smaller box, and retain pairs with an area ratio below 50%. |
| [`run02_crop_imgs.py`](scripts/run02_crop_imgs.py) | Read the train and test box pairs separately. Crop the upscaled originals into `crops_x4/`. |
| [`run03_create_zoomin_pairs.py`](scripts/run03_create_zoomin_pairs.py) | Use the box pairs and generated crop files to export separate `train_zoomin_*.json` and `test_zoomin_*.json` manifests. |
| [`run04_label_zoomin_text.py`](scripts/run04_label_zoomin_text.py) | Optional legacy Zoom-in labeler. Generate instructions as flat per-pair JSON files. |
| [`run05_gen_human_select_eval.py`](scripts/run05_gen_human_select_eval.py) | Optional. Export a human evaluation subset from the labeled test manifest using a list of selected samples. |
| [`run06_sample_train_good.py`](scripts/run06_sample_train_good.py) | Optional. Sample a high-quality subset of the generated training pairs. |

### How the scripts fit together

- Prepare the official `train.json`, `val.json`, and `test.json` files and the per-image crop annotations. Give steps 2 and 3 the actual step 1 outputs. The filename suffix depends on the number of valid box pairs.
- Use the shared labeler for merge-compatible instructions. The legacy step 4 reads the test manifest by default and writes flat `{image}_{ratio}_{index}.json` files. The shared merger expects `{image}/{ratio}/{source}-{target}.json`.

### Auxiliary scripts

- Analysis and checking: [`analyze_annotations.py`](scripts/analyze_annotations.py), [`analyze_area_overlap.py`](scripts/analyze_area_overlap.py), [`analyze_box_patterns.py`](scripts/analyze_box_patterns.py), [`analyze_coordinate_format.py`](scripts/analyze_coordinate_format.py)
- Visualization: [`vis_crop_and_best_boxes.py`](scripts/vis_crop_and_best_boxes.py), [`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
- Comparisons: [`compare_box_types.py`](scripts/compare_box_types.py)
