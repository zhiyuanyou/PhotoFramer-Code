# Build CPCDataset

[English](README.md) · [中文](README_ZN.md)

Complete steps 1 and 2 of the [reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md) to download the archives and annotations, set `CODE` and `DATA`, and configure script paths. Run the commands below from the repository root.

## Build crops and pair manifests

1. Set `input_dir` in `run01` to `$DATA/CPCDataset/CollectedAnnotationsRaw` and `save_dir` to `$DATA/CPCDataset/mos_pred_polynomial`. Set the polynomial output in `run02` to `$DATA/CPCDataset/metas/mos_optim_polynomial.json`.

   ```bash
   d="$DATA/CPCDataset"; s="$CODE/CPCDataset/scripts"
   python "$s/run01_optim_mos_polynomial.py"
   python "$s/run02_gen_mos_optim.py" --input_dir "$d/CollectedAnnotationsRaw" \
     --mos_dir "$d/mos_pred_polynomial"
   python "$s/run03_crop_imgs.py"
   python "$s/run04_gen_raw_pair.py"
   ```

   `run03` reads `mos_optim_polynomial.json` and writes `crops_x4_rotate/`. `run04` writes raw training and test pairs. If there are vote files for images outside the release, the cropper skips those without a corresponding 4× image.
2. For **Shift**, run CLIP (0.8) then saliency-weighted DINOv2 (0.6) for each split. Set `raw` to the actual `run04` output for the split. These stages need access to the CLIP, RMBG-1.4 and DINOv2 weights referenced in the scripts.

   ```bash
   split=train
   raw="$d/metas/train_shift_rotate_98k.json"
   python "$s/run05_filter_clip_similarity.py" --input "$raw" \
     --data_root "$d/crops_x4_rotate" --output "$d/metas/${split}_shift_clip.json"
   python "$s/run06_filter_saliency_dinov2_similarity.py" \
     --input_json "$d/metas/${split}_shift_clip.json" --data_root "$d/crops_x4_rotate" \
     --output_json "$d/metas/${split}_shift_clip_dino.json"
   ```

   Repeat with `split=test` and its raw manifest. Optionally set `run07`'s test input to the DINOv2 output and merge duplicate test inputs.
3. For **Zoom-in**, set `run08`'s `json_path` to the raw pair manifest from `run04` for each split. Set `images_dir` to the released low-resolution images and `output_filename_template` to `train_zoomin_{num}.json` or `test_zoomin_{num}.json`. Run `python "$s/run08_create_zoomin_pairs.py"`. It selects unrotated high-MOS crops from those pairs. Both tasks use `crops_x4_rotate/`.

After building the pairs, return to [step 4 of the reproduction guide](../../REPRODUCE_SHIFT_ZOOMIN.md#4-generate-and-merge-pair-instructions) to label and merge the editing instructions.

## Script reference

| Script | Inputs and outputs |
| --- | --- |
| [`run01_optim_mos_polynomial.py`](scripts/run01_optim_mos_polynomial.py) | Fit per-image polynomial MOS from the original votes. Write the results to `mos_pred_polynomial/`. |
| [`run02_gen_mos_optim.py`](scripts/run02_gen_mos_optim.py) | Merge fitted MOS with the original annotations to produce `mos_optim_polynomial.json`. |
| [`run03_crop_imgs.py`](scripts/run03_crop_imgs.py) | Crop candidate boxes from the upscaled originals and generate rotated variants in `crops_x4_rotate/`. |
| [`run04_gen_raw_pair.py`](scripts/run04_gen_raw_pair.py) | Use MOS and box geometry to form Shift/Rotate pairs. Split train and test by image. |
| [`run05_filter_clip_similarity.py`](scripts/run05_filter_clip_similarity.py) | Shift branch. Filter the pair manifest at a CLIP similarity threshold of 0.8. |
| [`run06_filter_saliency_dinov2_similarity.py`](scripts/run06_filter_saliency_dinov2_similarity.py) | Shift branch. Filter the CLIP output again at a DINOv2 similarity threshold of 0.6 on salient regions. |
| [`run07_merge_same_lq.py`](scripts/run07_merge_same_lq.py) | Shift test branch. Merge pairs with the same low-quality input (LQ). |
| [`run08_create_zoomin_pairs.py`](scripts/run08_create_zoomin_pairs.py) | Zoom-in branch. Extract unique boxes with MOS ≥ 4. Find larger boxes with the same aspect ratio and keep pairs whose small box covers less than 50% of the larger box. |
| [`run09_label_zoomin_text.py`](scripts/run09_label_zoomin_text.py) | Optional Zoom-in labeler. Use local Qwen2.5-VL to generate per-pair instruction JSON. |
| [`run10_gen_human_select_eval.py`](scripts/run10_gen_human_select_eval.py) | Optional. Export a human evaluation subset from the labeled test manifest using a list of selected samples. |
| [`run11_keep_only_test_lq.py`](scripts/run11_keep_only_test_lq.py) | Optional. Use MOS to select a smaller test subset of distinct LQ inputs. |
| [`run12_sample_train_good.py`](scripts/run12_sample_train_good.py) | Optional. Sample a high-quality subset of the generated training pairs. |

### How the scripts fit together

- Prepare `CollectedAnnotationsRaw/`, the originals, and the upscaled images. Shared configuration keys and historical server paths use `CPC`. The current code and data directories use `CPCDataset`.
- The linear fit and mean MOS are comparison runs. The cropper reads the polynomial output by default. Check the aggregation script’s input directory and output selection.
- Zoom-in defaults to the historical `test_pairs_mos_11k.json`. Point it at the raw Shift manifest from this run. The script skips crops with a `_rot…` suffix. For labeling, replace the historical `*_zoomin_pairs_*.json` input with the generated `*_zoomin_*.json`.
- Generate Shift instructions with the shared labeler. Use the DINOv2-filtered manifest for training. LQ merging applies to the test branch.

### Auxiliary scripts

- Analysis and checking: [`analyze_anchor_pickle.py`](scripts/analyze_anchor_pickle.py), [`analyze_annotation_consensus.py`](scripts/analyze_annotation_consensus.py), [`analyze_box_format.py`](scripts/analyze_box_format.py), [`analyze_clip_filter.py`](scripts/analyze_clip_filter.py), [`analyze_mos_distribution.py`](scripts/analyze_mos_distribution.py), [`analyze_pair_integrity.py`](scripts/analyze_pair_integrity.py), [`analyze_saliency_dino_filter.py`](scripts/analyze_saliency_dino_filter.py)
- Visualization: [`vis_clip_similarity.py`](scripts/vis_clip_similarity.py), [`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py), [`vis_pairs.py`](scripts/vis_pairs.py), [`vis_saliency_dinov2_similarity.py`](scripts/vis_saliency_dinov2_similarity.py)
- Statistics: [`statis_mos_mean.py`](scripts/statis_mos_mean.py), [`statis_ratio.py`](scripts/statis_ratio.py)
- Comparisons: [`compare_fit_mos_linear.py`](scripts/compare_fit_mos_linear.py), [`compare_mos_srcc_plcc.py`](scripts/compare_mos_srcc_plcc.py), [`compare_polynomial_linear.py`](scripts/compare_polynomial_linear.py)
- Modules imported by the build scripts: [`utils_rotate.py`](scripts/utils_rotate.py)
