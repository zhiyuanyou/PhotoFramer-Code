# Build Unsplash Viewchange data

[English](README.md) · [中文](README_ZN.md)

These scripts apply the reverse editor to Unsplash photos and build forward-editing pairs. Read the [Viewchange guide](../../REPRODUCE_VIEWCHANGE.md) first, prepare the inputs below, and point each script at the data and outputs for this run.

## Build steps

Run `python scripts/runNN_….py` from this directory. Numbers follow the processing order. Run a branch or optional step only when that output is needed. Shell wrappers call the Python file of the same name; check their paths before running.

| Script | Inputs and outputs |
| --- | --- |
| [`run01_download_dataset.py`](scripts/run01_download_dataset.py) | Read image URLs from the Unsplash metadata and download them into a size-named directory. |
| [`run02_filter_viewnum.py`](scripts/run02_filter_viewnum.py) | Optional. Select a candidate subset from the view-count metadata and write a separate directory. |
| [`run03_filter_art.py`](scripts/run03_filter_art.py) | Mark artwork images from metadata keywords and write `filter_art.json`. |
| [`run04_eval_deqa.py`](scripts/run04_eval_deqa.py) | Compute DeQA scores for the candidate originals. |
| [`run05_eval_size.py`](scripts/run05_eval_size.py) | Record the candidate original sizes. |
| [`run06_gen_dist_meta.py`](scripts/run06_gen_dist_meta.py) | Group originals by aspect ratio and write `test_dist_*.json` for reverse inference. |
| [`run07_gen_pair_meta.py`](scripts/run07_gen_pair_meta.py) | Join the manifest with the generated reverse edits and write `pairs_*.json`. |
| [`run08_filter_pairs_by_scores.py`](scripts/run08_filter_pairs_by_scores.py) | Filter pairs with DeQA, size, composition score, and the artwork marks. |
| [`run09_split_pairs.py`](scripts/run09_split_pairs.py) | Split the filtered pairs into train and test manifests. |
| [`run10_label_text.py`](scripts/run10_label_text.py) | Optional helper. Write per-image TXT descriptions with a local Qwen2.5-VL. |
| [`run11_filter_vggt.py`](scripts/run11_filter_vggt.py) | Use `your_absolute_model_path/VGGT/VGGT-1B` to list view pairs with insufficient geometric overlap. |
| [`run12_convert_to_ir_json.py`](scripts/run12_convert_to_ir_json.py) | Optional. Change each non-IR target filename to the matching `_orig.jpg`. |
| [`run13_gen_meta_filter_vggt.py`](scripts/run13_gen_meta_filter_vggt.py) | Apply the step 11 exclusion list to the IR or non-IR instruction manifest from the same batch. |
| [`run14_sample_train_good.py`](scripts/run14_sample_train_good.py) | Optional. Sample a high-quality training subset. |
| [`run15_gen_human_select_eval.py`](scripts/run15_gen_human_select_eval.py) | Optional. Export a test subset from a human selection list. |

## Inputs and how the steps connect

- The external inputs are Unsplash images and the TSV metadata under `contents/`. View-count filtering writes a separate directory. Later scripts still read `images_1024/` by default. When using the view-count subset, point the score files and the candidate manifest at that same subset.
- Reverse inference must generate the images between steps 6 and 7. Step 8 also needs an external `composition_score.json` plus the size, DeQA, and artwork marks. Update sample counts in manifest filenames to match the actual outputs.
- Step 4 labels the step 9 split with the shared labeler. `pair[0]` is `<stem>_edit.jpg` in the inference directory, so `img_dir_1` is that directory. `pair[1]` is still the original Unsplash filename, so `img_dir_2` is the original image directory. The checked-in Unsplash config points both directories at an inference directory and uses manifests named `filter_ir`. Use that setting only after step 12 changes `pair[1]` to `<stem>_orig.jpg` in the same directory. Step 11 loads `your_absolute_model_path/VGGT/VGGT-1B`. When IR filenames are needed, run step 12 first, then let step 13 apply the exclusion list to that manifest. Step 12 defaults to a historical input; point it at this batch before running.
- The human-evaluation subset needs an additional list of selected images.
- Reverse editing uses the repository [inference entry](../../../eval/composition/gen_images_gedit.py) and the [Unsplash example config](../../../data/configs/test_view_reverse_unsplash.yaml). Set that config's metadata, image, and output directories to this run.
- Shared entry points are the [pair labeler](../../common/label_text.py) and the [instruction merger](../../common/add_instruct_to_meta.py), using the [label config](../../common/cfg_label_text.yaml) and the [merge config](../../common/cfg_add_instruct.yaml). Model inference needs the corresponding weights and runtime.

## Auxiliary scripts

- Visualization: [`vis_comp_bins.py`](scripts/vis_comp_bins.py), [`vis_deqa_bins.py`](scripts/vis_deqa_bins.py), [`vis_lq_reverse.py`](scripts/vis_lq_reverse.py), [`vis_size_bins.py`](scripts/vis_size_bins.py), [`vis_vggt_filtered_pairs.py`](scripts/vis_vggt_filtered_pairs.py)
