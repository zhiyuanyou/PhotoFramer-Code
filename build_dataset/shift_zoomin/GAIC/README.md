# Build the GAIC dataset

[English](README.md) · [中文](README_ZN.md)

Complete steps 1 and 2 of the [reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md) to download the archives and annotations, set `CODE` and `DATA`, and configure script paths. Run the commands below from the repository root.

## Build crops and pair manifests

1. Set `run01`'s `root_dir` to the parent directory `$DATA` and its hard-coded output paths to `$DATA/GAIC/metas`. With the flat low-resolution view and split annotation folders prepared, run:

   ```bash
   s="$CODE/GAIC/scripts"
   python "$s/run01_gen_mos_meta.py"
   ```

   It combines the official train and val annotations and samples the final test set by image. Keep both generated `{train,test}_gaic_*k.json` files and use this same split for both tasks.
2. Run `python "$s/run02_crop_imgs.py"` once per split. Set `json_path` to that split's MOS file, `hr_dir` to the release's split `results_x4/`, and `save_dir` to `crops_x4_rotate/`. Keep both runs in that crop directory. The cropper accepts the release's JPEG files.
3. **Shift.** Set `run03`'s `training` toggle and the corresponding `json_path` to the split you want. Run `python "$s/run03_gen_shift_pair.py"` once with `training=True` for train and once with `False` for test.
4. **Zoom-in.** For each split set `run05`'s `json_path` to the MOS file, `images_dir` to the flat low-resolution view, `crop_dir` to `crops_x4_rotate/`, and `output_filename_template` to the corresponding train or test prefix. Run `python "$s/run05_create_zoomin_pairs.py"`.

After building the pairs, return to [step 4 of the reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md#4-generate-and-merge-pair-instructions) to label and merge the editing instructions.

## Script reference

| Script | Inputs and outputs |
| --- | --- |
| [`run01_gen_mos_meta.py`](scripts/run01_gen_mos_meta.py) | Read scored crop annotations, normalize MOS and box metadata, and split by image. Write `{train,test}_gaic_*k.json`. |
| [`run02_crop_imgs.py`](scripts/run02_crop_imgs.py) | Use the MOS metadata to crop candidates from the upscaled originals. Write crops to `crops_x4_rotate/`. |
| [`run03_gen_shift_pair.py`](scripts/run03_gen_shift_pair.py) | Pair crops with different MOS for Shift training. In test mode, merge pairs that share the same low-quality input (LQ). |
| [`run04_label_shift_text.py`](scripts/run04_label_shift_text.py) | Optional Shift labeler. Use local Qwen2.5-VL to generate per-pair instruction JSON. |
| [`run05_create_zoomin_pairs.py`](scripts/run05_create_zoomin_pairs.py) | Use MOS metadata, originals, and existing crops to form large-box and small-box pairs for Zoom-in. Write `{split}_zoomin_*.json`. |
| [`run06_label_zoomin_text.py`](scripts/run06_label_zoomin_text.py) | Optional Zoom-in labeler. Use local Qwen2.5-VL to generate per-pair instruction JSON. |
| [`run07_gen_human_select_eval.py`](scripts/run07_gen_human_select_eval.py) | Optional. Use a list of selected samples to export a human evaluation subset from the labeled test manifest. |
| [`run08_keep_only_test_lq.py`](scripts/run08_keep_only_test_lq.py) | Optional. Use MOS to select a smaller test subset of distinct LQ inputs. |
| [`run09_sample_train_good.py`](scripts/run09_sample_train_good.py) | Optional. Sample a high-quality subset of the generated training pairs. |

### How the scripts fit together

- Obtain the crop scores from the original GAIC annotations. The released images are organized under `train/val/test`, and `run01` expects a flat image lookup directory. Match each image to its annotation when preparing that directory. `run01` combines validation with training, then samples images so that the final test set is about 10%. It moves the remaining original test images into training.
- `run02` originally reads PNG files from `SR/results_x4_png`. The release uses JPG files. Set `hr_dir` to the released `results_x4` directory and the script will find the JPG files. Run it for each split you need.
- `run05` also uses the flat image directory to look up original dimensions. It defaults to the test MOS manifest and reads from `crops_x4_rotate/`. `run06` still defaults to the older `crops_x4/`, `*_zoomin_pairs_*.json`, and `instruct_texts/` paths. Before labeling and merging, point them at the actual crop directory, pair manifest, and instruction output directory.

### Auxiliary scripts

- Analysis and checking: [`analyze_sample_iaa_meta.py`](scripts/analyze_sample_iaa_meta.py)
- Visualization: [`vis_box.py`](scripts/vis_box.py), [`vis_crops.py`](scripts/vis_crops.py), [`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py), [`vis_low_clip_sim.py`](scripts/vis_low_clip_sim.py), [`vis_low_dinov2_sim.py`](scripts/vis_low_dinov2_sim.py), [`vis_low_iou.py`](scripts/vis_low_iou.py), [`vis_low_sam_sim.py`](scripts/vis_low_sam_sim.py)
- Statistics: [`statis_mos.py`](scripts/statis_mos.py), [`statis_ratio.py`](scripts/statis_ratio.py)
- Comparisons: [`compare_sr_dimensions.py`](scripts/compare_sr_dimensions.py)
- Module imported by the build scripts: [`utils_rotate.py`](scripts/utils_rotate.py)
