# Build DL3DV Viewchange data

[English](README.md) · [中文](README_ZN.md)

These scripts build reverse-editing pairs from DL3DV scene frames. Read the [Viewchange guide](../../REPRODUCE_VIEWCHANGE.md) first, prepare the inputs below, and point each script at the data and outputs for this run.

## Build steps

Run `python scripts/runNN_….py` from this directory. Numbers follow the processing order. Run a branch or optional step only when that output is needed. Shell wrappers call the Python file of the same name; check their paths before running.

| Script | Inputs and outputs |
| --- | --- |
| [`run01_download_hashes.py`](scripts/run01_download_hashes.py) / [`run01_download_hashes.sh`](scripts/run01_download_hashes.sh) | List scene hashes for a Hugging Face subset and write `hashes_<subset>.txt`. |
| [`run02_download.py`](scripts/run02_download.py) / [`run02_download.sh`](scripts/run02_download.sh) | Download and extract scenes from the hash list. Write camera parameters and resized frames. |
| [`run03_dl3dv_format_converter.py`](scripts/run03_dl3dv_format_converter.py) | Optional local converter. Read `transforms.json` and frames from an existing scene and write `images_540/`. |
| [`run04_gen_raw_pairs.py`](scripts/run04_gen_raw_pairs.py) | Read per-scene composition and IAA scores and form high-score and low-score candidate pairs. |
| [`run05_filter_vggt.py`](scripts/run05_filter_vggt.py) | Estimate geometric overlap with VGGT and write the pairs to remove for each scene. |
| [`run06_gen_pairs_json.py`](scripts/run06_gen_pairs_json.py) | Combine the per-scene filters and camera parameters into `pairs_vggt_*.json`. |
| [`run07_gen_pairs_reverse.py`](scripts/run07_gen_pairs_reverse.py) | Reverse-training branch. Swap each pair to `[good, poor]`. |
| [`run08_split_by_scene.py`](scripts/run08_split_by_scene.py) | Split train and test by scene. Deduplicate the test set by input frame. |
| [`run09_eval_deqa.py`](scripts/run09_eval_deqa.py) | Score paired images with DeQA and write `deqa_score.json`. |
| [`run10_eval_size.py`](scripts/run10_eval_size.py) | Record paired-image sizes and write `size_score.json`. |
| [`run11_filter_viewchange_by_scores.py`](scripts/run11_filter_viewchange_by_scores.py) | Filter labeled forward train and test manifests by score and size. |

## Inputs and how the steps connect

- Downloading scenes requires Hugging Face access. The download scripts delete the raw download directory after processing a scene, so point them at a separate staging directory. The optional converter is for scenes you already have. It writes `images_540/`, which is a different path from the `images_4/` written by the download scripts.
- Pairing needs per-scene `eval_score.json` and `eval_score_iaa.json` whose filenames match the chosen frame directory. Geometric filtering needs the VGGT code, a GPU, and weights at `your_absolute_model_path/VGGT/VGGT-1B`.
- Reverse training uses step 7. Step 8 reads a historical reverse-pair name by default. The first item of a reverse pair is the good frame. A forward task can pass the step 6 manifest, whose first item is the poor frame.
- Shared labeling and merging use the `viewchange` or `viewchange_reverse` config according to pair order. Step 11 reads forward train and test manifests that already contain instructions. Also point the historical pair manifests in steps 9 and 10 at the files from this run.
- Shared entry points are the [pair labeler](../../common/label_text.py) and the [instruction merger](../../common/add_instruct_to_meta.py), using the [label config](../../common/cfg_label_text.yaml) and the [merge config](../../common/cfg_add_instruct.yaml). Model inference needs the corresponding weights and runtime.

## Auxiliary scripts

- [`statis_scene_resolution.py`](scripts/statis_scene_resolution.py): count scene resolutions and missing camera parameters.
- [`maintain_delete_scenes.py`](scripts/maintain_delete_scenes.py): delete scene directories listed in a manifest. Use it only for separate data maintenance.
- [`analyze_collect_refine_targets.py`](scripts/analyze_collect_refine_targets.py): collect unique high-quality frames from a pair manifest for a separate refine experiment.
- [`compare_prepare_refined_images.py`](scripts/compare_prepare_refined_images.py): fill in the image directory for those high-quality frames in a comparison experiment.
- [`vis_sample_viewchange_pairs.py`](scripts/vis_sample_viewchange_pairs.py): copy a sample of labeled pairs for inspection.
- Visualization: [`vis_deqa_bins.py`](scripts/vis_deqa_bins.py), [`vis_filter_pairs.py`](scripts/vis_filter_pairs.py), [`vis_pairs.py`](scripts/vis_pairs.py), [`vis_raw_pairs.py`](scripts/vis_raw_pairs.py), [`vis_size_bins.py`](scripts/vis_size_bins.py)
- Qwen comparison: [`compare_orig_edit_qwen.py`](scripts/compare_orig_edit_qwen.py)
