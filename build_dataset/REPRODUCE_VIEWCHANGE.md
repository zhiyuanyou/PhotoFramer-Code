# Reproduce the PhotoFramer Viewchange workflow

[English](REPRODUCE_VIEWCHANGE.md) · [中文](REPRODUCE_VIEWCHANGE_ZN.md) · [Overview](README.md)

We release the [Viewchange construction scripts](viewchange/) and describe the full workflow below so researchers can reproduce it with their own source data and model checkpoints. First, train a reverse editor on good and poor frames from the same DL3DV scene. Then apply that editor to well-composed Unsplash photos to generate poorly composed views for forward training.

| Stage | Source | Training pair in manifest order |
| --- | --- | --- |
| Train a reverse editor that worsens composition | Real frames from the same DL3DV scene | `[good frame, poor frame]` |
| Build data for a forward editor that improves composition | An Unsplash photo and its reverse-edited version | `[generated poor image, original good image]` |

The [training loader](../data/composition_datasets/interleave_t2i_dataset.py) reads `pair[0]` as input and `pair[1]` as target.

## 1. Train the reverse editor on DL3DV

1. Follow the [DL3DV source instructions](viewchange/DL3DV/README.md) to prepare scene frames, `transforms.json`, and per-frame composition and IAA scores (`eval_score.json` and `eval_score_iaa.json`). Match the frame filenames in the score lists to the scene's `images_4/` directory. Place the VGGT weights at `your_absolute_model_path/VGGT/VGGT-1B`.
2. [Sample candidate pairs](viewchange/DL3DV/scripts/run04_gen_raw_pairs.py) using the mean of the two scores to pick high- and low-scoring frames within a scene. The script removes nearby frames within each group. [VGGT](viewchange/DL3DV/scripts/run05_filter_vggt.py) lists pairs with insufficient overlap. [Aggregate](viewchange/DL3DV/scripts/run06_gen_pairs_json.py) the remaining pairs in `[poor, good]` order.
3. [Reverse the pairs](viewchange/DL3DV/scripts/run07_gen_pairs_reverse.py) to `[good, poor]` and [split by scene](viewchange/DL3DV/scripts/run08_split_by_scene.py) to avoid scene overlap. Test pairs are deduplicated by input good frame within each scene and aspect-ratio group. Both scripts accept explicit input and output paths.
4. Run the [shared labeler](common/label_text.py) and [instruction merger](common/add_instruct_to_meta.py) in `viewchange_reverse` mode. Set the DL3DV entries in the [label config](common/cfg_label_text.yaml) and [merge config](common/cfg_add_instruct.yaml) to the manifests from step 3 and the same instruction directory. The result has entries of the form `{"pair": [good, poor], "text": ...}`.
5. Set `json_path` and `img_dir_1` in the [reverse training config](../data/configs/train_view_reverse.yaml) to the merged training manifest and scene root. Set the GPU count, model directory, and outputs for your environment, then run the [training launcher](../scripts/finetune_view_reverse.sh) from the repository root. Use the resulting checkpoint in stage 2. The separate DL3DV forward score filter is optional for other experiments.

## 2. Generate forward training pairs from Unsplash

1. Follow the [Unsplash source instructions](viewchange/Unsplash/README.md). Generate a [candidate manifest](viewchange/Unsplash/scripts/run06_gen_dist_meta.py) grouped by aspect ratio, with entries of the form `{"pair": [good, null], "text": null}`.
2. In the [reverse inference config](../data/configs/test_view_reverse_unsplash.yaml), set `json_paths`, `orig_dirs`, and `output_dirs`. Point `model_path` at the checkpoint from stage 1 and `pretrained_path` at the base model. An EMA checkpoint must contain `ema.safetensors`. Run from the repository root.

   ```sh
   python eval/composition/gen_images_gedit.py --config_file data/configs/test_view_reverse_unsplash.yaml
   ```

   For each input the editor writes `<stem>_edit.jpg` (generated poor composition) and `<stem>_orig.jpg` (good composition resized for inference).
3. Run the [pairing script](viewchange/Unsplash/scripts/run07_gen_pair_meta.py) with `--input`, `--edit-dir`, and `--output` to write `[generated poor, original good]` pairs. [Filter by score](viewchange/Unsplash/scripts/run08_filter_pairs_by_scores.py) using the DeQA, size, composition, and artwork metadata keyed by original filename, then [split into train and test](viewchange/Unsplash/scripts/run09_split_pairs.py).
4. Label the step 3 split manifests with the shared labeler in `viewchange` mode, then merge the instructions. In these manifests `pair[0]` is `<stem>_edit.jpg` in the inference directory and `pair[1]` is still the original Unsplash filename. Set `img_dir_1` to that inference directory, `img_dir_2` to the original Unsplash image directory, and `meta_paths` to the step 3 train and test manifests. The checked-in `viewchange.Unsplash` entry in the [label config](common/cfg_label_text.yaml) points both directories at an inference directory and names manifests `filter_ir`. Those paths apply only after step 12 changes `pair[1]` to `<stem>_orig.jpg` in that same directory. Do not reuse them in step 4. The Unsplash single-image description script can provide separate TXT descriptions.
5. For optional VGGT and IR post-processing, [VGGT](viewchange/Unsplash/scripts/run11_filter_vggt.py) loads `your_absolute_model_path/VGGT/VGGT-1B`, compares `_edit.jpg` with `_orig.jpg` in the inference directory, and lists pairs to remove. The [IR manifest converter](viewchange/Unsplash/scripts/run12_convert_to_ir_json.py) changes the target reference to `_orig.jpg`. After that conversion both files are in the inference directory, so set both `img_dir_1` and `img_dir_2` to that directory. Prepare any pixel restoration or enhancement separately. [Apply the exclusions](viewchange/Unsplash/scripts/run13_gen_meta_filter_vggt.py) to the matching instruction manifest, whether its target names are `_orig.jpg` or the original filenames, then point the [forward training config](../data/configs/train_shift_zoomin_view.yaml) at the resulting manifest and image roots.
