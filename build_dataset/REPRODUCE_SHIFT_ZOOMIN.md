# Rebuild the PhotoFramer Shift and Zoom-in datasets

[English](REPRODUCE_SHIFT_ZOOMIN.md) · [中文](REPRODUCE_SHIFT_ZOOMIN_ZN.md) · [Overview](README.md)

This guide starts from upstream crop annotations and the images in the **Datasets-PhotoFramer** release. It ends with cropped images, image-pair manifests, and instruction manifests for PhotoFramer training. Build any source independently. The [Viewchange workflow](REPRODUCE_VIEWCHANGE.md) is provided as a research reference and is outside the scope of this release.

## 1. Download the inputs

From the **Datasets-PhotoFramer** release, download `<dataset>/images.tar` and `<dataset>/results_x4.tar` for each dataset you want to build. After extraction, `images/` is the low-resolution coordinate reference and `results_x4/` supplies the pixels for the generated crops. Keep both at their released sizes and preserve relative paths, including the GAIC split directories. The optional `texts.tar` contains the per-image descriptions used by HYPIR for super-resolution. Pair-level edit instructions are generated in step 4.

Download the archives from [Datasets-PhotoFramer on Hugging Face](https://huggingface.co/datasets/zhiyuanyou/Datasets-PhotoFramer).

```bash
python -m pip install huggingface_hub
export PHOTOFRAMER_DATASET_REPO='zhiyuanyou/Datasets-PhotoFramer'
export ARCHIVES="$PWD/downloads/Datasets-PhotoFramer-archives"
export RELEASE="$PWD/downloads/Datasets-PhotoFramer"

hf download "$PHOTOFRAMER_DATASET_REPO" --repo-type dataset \
  --include '*/images.tar' '*/results_x4.tar' 'SHA256SUMS' --local-dir "$ARCHIVES"
(cd "$ARCHIVES" && sha256sum --ignore-missing -c SHA256SUMS)

for dataset in CPCDataset CUHKCrop FLMS FlickrCrop GAIC SACD; do
  [ -f "$ARCHIVES/$dataset/results_x4.tar" ] || continue
  mkdir -p "$RELEASE/$dataset"
  tar -xf "$ARCHIVES/$dataset/images.tar" -C "$RELEASE/$dataset"
  tar -xf "$ARCHIVES/$dataset/results_x4.tar" -C "$RELEASE/$dataset"
done
```

For a single dataset, replace the leading `*` in both download patterns with its exact directory name. To download descriptions too, add `'*/texts.tar'` to the include list and extract the desired archives with `tar -xf` into their respective dataset directories. The checksum command shown uses GNU coreutils.

Download the annotations separately from the original authors. Use the image IDs and coordinate system that correspond to the PhotoFramer release.

| Release directory | Task | Upstream download | Files to retain |
| --- | --- | --- | --- |
| `CPCDataset` | Shift and Zoom-in | [CPCDataset.tar.gz](https://drive.google.com/file/d/1TMvuCSONEN1_9y7KnzKgy_7_fSFTHzyO/view) from [Good View Hunting](https://www3.cs.stonybrook.edu/~cvl/projects/wei2018goods/VPN_CVPR2018s.html) | The per-image vote files in `CollectedAnnotationsRaw/*.txt`. |
| `CUHKCrop` | Zoom-in | [CUHK Image Cropping author page](https://personal.ie.cuhk.edu.hk/~ccloy/downloads_cuhk_crop_dataset.html) → `cuhk_cropping.zip` | `Cropping parameters.txt`. Use the four-line-per-image variant with three photographer boxes, as required by the parser. A single-box annotation export requires conversion or a different parser. |
| `FLMS` | Zoom-in | [FLMS ground-truth archive, release_data.tar](https://fangchen.org/proj_page/FLMS_mm14/data/radomir500_gt/release_data.tar) | `release_data/500_image_dataset.mat`. |
| `FlickrCrop` | Shift and Zoom-in | [Flickr Cropping Dataset, official repository](https://github.com/yiling-chen/flickr-cropping-dataset#download-the-dataset) | `ranking_annotation.json` for Shift. `cropping_training_set.json` and `cropping_testing_set.json` for Zoom-in. |
| `GAIC` | Shift and Zoom-in | [Grid Anchor-based Image Cropping, journal version](https://drive.google.com/file/d/1tDdQqDe8dMoMIVi9Z0WWI5vtRViy01nR/view?usp=sharing) from the [authors' repository](https://github.com/HuiZeng/Grid-Anchor-based-Image-Cropping-Pytorch#usage) | `annotations/{train,val,test}/*.txt` with crop coordinates and scores. Match the annotation IDs to the released images in each split. |
| `SACD` | Zoom-in | [Subject-Aware Composition Dataset, SACD.zip](https://cg.cs.tsinghua.edu.cn/SACD/) | `train.json`, `val.json`, `test.json`, and the per-image annotation JSONs containing `best_box`. |

The table lists the author-distributed archives. Access to the archive binaries can depend on the hosting service. Use the release's `images/` when calculating crop geometry. If you recover a missing low-resolution image from an upstream archive, first check that its dimensions and crop coordinates agree with the corresponding released 4× image.

## 2. Prepare a local build tree

Run the commands in this guide from the repository root. On a machine with a CUDA-enabled PyTorch installation, install the dataset-building dependencies:

```bash
python -m pip install pillow numpy scipy matplotlib tqdm scikit-learn \
  opencv-python pyyaml easydict 'transformers==4.49.0' qwen-vl-utils accelerate
export CODE="$PWD/build_dataset/shift_zoomin"
export DATA="$PWD/photoframer-build"
mkdir -p "$DATA"
for dataset in CPCDataset CUHKCrop FLMS FlickrCrop GAIC SACD; do
  [ -d "$RELEASE/$dataset/results_x4" ] || continue
  mkdir -p "$DATA/$dataset/metas"
  ln -s "$RELEASE/$dataset/results_x4" "$DATA/$dataset/results_x4"
  if [ "$dataset" != GAIC ]; then
    ln -s "$RELEASE/$dataset/images" "$DATA/$dataset/images"
  fi
done
```

Run the link commands once in a fresh build tree. Extract the annotation files into the corresponding `$DATA/<dataset>/` locations from the table. Keep upstream archives and generated outputs separate. Use fresh crop directories when rebuilding with different settings, since some crop scripts reuse existing files.

**Set local paths before running.** The numbered scripts retain defaults from the original training environment. For the scripts you run, replace `/mnt/localssd/Data-IAA/<dataset>` with the absolute path under `$DATA`, use `CPCDataset` in place of the historical filesystem name `CPC`, and map `SR/results_x4` or `SR/results_x4_png` to the linked `results_x4`. Set any relative paths called out below explicitly. After each step, set the next script's manifest variable to the file actually written. A historical numeric suffix such as `_51` is a result count, and your output can have a different suffix.

### Match annotations to the released images

The release can contain fewer images than the upstream annotation archive. Keep annotations for the intersection with the release. For flat image directories, match by basename as the scripts do. For GAIC, match by split and basename.

- **GAIC** needs a flat view of the low-resolution images for MOS and Zoom-in. Keep the released super-resolution hierarchy for cropping. Create the following views after staging the upstream annotations in `$DATA/GAIC/annotations`. Use the flat super-resolution view later for labeling and training GAIC Zoom-in because that manifest writes bare filenames.

  ```bash
  python - <<'PY'
  import os
  from pathlib import Path

  release = Path(os.environ["RELEASE"]) / "GAIC"
  work = Path(os.environ["DATA"]) / "GAIC"
  for source, name in [("images", "images"), ("results_x4", "results_x4_flat")]:
      output = work / name
      output.mkdir(exist_ok=True)
      for split in ("train", "val", "test"):
          for image in sorted((release / source / split).glob("*.jpg")):
              link = output / image.name
              if link.is_symlink() and link.resolve() == image.resolve():
                  continue
              if link.exists() or link.is_symlink():
                  raise ValueError(f"Duplicate GAIC filename: {image.name}")
              link.symlink_to(image.resolve())
  PY
  ```

  Each staged GAIC annotation must have its matching JPG in the release. If the upstream archive covers additional IDs, copy only matching annotations into the work tree, keeping their train/val/test paths.

- **FlickrCrop**. If the upstream ranking JSON includes images outside the release, filter its top-level list to records whose URL stem exists in `results_x4`. The Shift cropper looks up `<URL stem>.jpg`. The Zoom-in scripts use the annotation's image basename; if the released extension differs, use a local filename alias with the same stem and expected extension for the low-resolution and super-resolution lookups. Pillow reads the underlying image format.
- **SACD**. Stage only annotation JSONs whose filename prefix before the first underscore matches a released `<id>.jpg` in both image directories. Keep the official split files intact.
- **FLMS**. The MATLAB conversion exports records for the full archive. Filter its output to JPEG basenames present in both released image directories, as shown below.

## 3. Build crops and pair manifests

Commands use the numbered Python scripts and assume the path edits in step 2 are done. A Shift pair is `[lower-quality crop, higher-quality crop]`. A Zoom-in pair is `[4× original, target crop]`; the loader extracts the matching larger region from the original. Preserve filenames that encode box coordinates and keep each manifest with its crop directory.

### CPCDataset · Shift and Zoom-in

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

### CUHKCrop · Zoom-in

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

### FLMS · Zoom-in

1. Set the MAT path in `run01` to `$DATA/FLMS/release_data/500_image_dataset.mat` and its output to `$DATA/FLMS/metas/flms_crops.json`.

   ```bash
   d="$DATA/FLMS"; s="$CODE/FLMS/scripts"
   python "$s/run01_gen_flms_crops.py"
   python - "$d" <<'PY'
   import json
   import sys
   from pathlib import Path

   root = Path(sys.argv[1])
   annotations = json.loads((root / "metas/flms_crops.json").read_text())
   matched = {
       name: boxes for name, boxes in annotations.items()
       if (root / "images" / name).is_file() and (root / "results_x4" / name).is_file()
   }
   if not matched:
       raise ValueError("No released images match the FLMS annotation names")
   (root / "metas/flms_crops_release.json").write_text(json.dumps(matched, indent=2))
   PY
   ```

2. Point `run02`'s `input_json` at `flms_crops_release.json`. Its `flms_zoom_pairs.json` feeds `run03`. Use the same `crops_x4/` for `run03` and `run04`.

   ```bash
   python "$s/run02_create_flms_crop_pairs.py"
   python "$s/run03_crop_imgs.py"
   python "$s/run04_create_zoomin_pairs.py"
   ```

### FlickrCrop · Shift and Zoom-in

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

### GAIC · Shift and Zoom-in

1. Set `run01`'s `root_dir` to the parent directory `$DATA` and its hard-coded output paths to `$DATA/GAIC/metas`. With the flat low-resolution view and split annotation folders prepared, run:

   ```bash
   s="$CODE/GAIC/scripts"
   python "$s/run01_gen_mos_meta.py"
   ```

   It combines the official train and val annotations and samples the final test set by image. Keep both generated `{train,test}_gaic_*k.json` files and use this same split for both tasks.
2. Run `python "$s/run02_crop_imgs.py"` once per split. Set `json_path` to that split's MOS file, `hr_dir` to the release's split `results_x4/`, and `save_dir` to `crops_x4_rotate/`. Keep both runs in that crop directory. The cropper accepts the release's JPEG files.
3. **Shift.** Set `run03`'s `training` toggle and the corresponding `json_path` to the split you want. Run `python "$s/run03_gen_shift_pair.py"` once with `training=True` for train and once with `False` for test.
4. **Zoom-in.** For each split set `run05`'s `json_path` to the MOS file, `images_dir` to the flat low-resolution view, `crop_dir` to `crops_x4_rotate/`, and `output_filename_template` to the corresponding train or test prefix. Run `python "$s/run05_create_zoomin_pairs.py"`.

### SACD · Zoom-in

1. Configure `run01` with the official split JSONs, staged `annotations/` and release image paths. It merges official train and val while keeping test separate.
2. Set the train and test input variables in `run02` and `run03` to the actual `*_boxes_zoomin_small0.5_*.json` outputs. Use the same `crops_x4/` in both.

   ```bash
   s="$CODE/SACD/scripts"
   python "$s/run01_create_best_box_pairs.py"
   python "$s/run02_crop_imgs.py"
   python "$s/run03_create_zoomin_pairs.py"
   ```

   Keep the train and test Zoom-in pair manifests separate.

## 4. Generate and merge pair instructions

Use a CUDA machine with enough memory for one copy per visible GPU of the [Qwen2.5-VL-32B-Instruct weights](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct), or supply a compatible local checkpoint. Download the weights with `hf download Qwen/Qwen2.5-VL-32B-Instruct --local-dir /absolute/models/Qwen2.5-VL-32B-Instruct` and select the GPU(s) with `CUDA_VISIBLE_DEVICES` if needed. Run [the shared labeler](common/label_text.py) for each task and dataset. The older dataset-specific labeling scripts may write different formats.

Copy and edit [the labeling config](common/cfg_label_text.yaml) and [the merge config](common/cfg_add_instruct.yaml). For example, the two configs below show a **single FLMS Zoom-in training run**. Replace `/absolute/build` and the sample-count suffix with your actual paths.

`label.yaml`:

```yaml
zoomin:
  FLMS:
    img_dir_1: /absolute/build/FLMS/results_x4
    img_dir_2: /absolute/build/FLMS/crops_x4
    save_dir: /absolute/build/FLMS/instruct_zoomin_texts
    meta_paths:
      - /absolute/build/FLMS/metas/train_zoomin_686.json
```

`merge.yaml`:

```yaml
zoomin:
  FLMS:
    train:
      inst_dir: /absolute/build/FLMS/instruct_zoomin_texts
      meta_path: /absolute/build/FLMS/metas/train_zoomin_686.json
      save_path: /absolute/build/FLMS/metas/train_zoomin_instruct_686.json
```

```bash
python build_dataset/common/label_text.py --config label.yaml --mode zoomin \
  --dataset FLMS --model-path /absolute/models/Qwen2.5-VL-32B-Instruct
python build_dataset/common/add_instruct_to_meta.py --config merge.yaml \
  --mode zoomin --dataset FLMS --split train
```

For Shift, set the mode and YAML key to `shift`, use the corresponding Shift crop directory as `img_dir_1`, and omit `img_dir_2`. For Zoom-in, use the 4× image root as `img_dir_1` (`results_x4_flat` for GAIC) and its Zoom-in crop root as `img_dir_2`. Use `CPC` for CPCDataset if starting from the shipped YAML keys. For test, supply the test manifest and use `--split test`; keep train and test manifests separate.

The final grouped JSON contains entries such as `{"pair": ["source.jpg", "target.jpg"], "text": "..."}`. Check that every image path resolves relative to its configured root, every pair has text, and those roots match the ones used during labeling. Point [the Shift/Zoom-in training configuration](../data/configs/train_shift_zoomin.yaml) at the newly generated instruction manifests and image roots. If building only a subset of sources, remove the corresponding unused image-root and JSON entries together. Historical train/test counts are useful as a reference and can vary with the input subset, filters, or model versions.
