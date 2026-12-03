# Rebuild the PhotoFramer Shift and Zoom-in datasets

[English](REPRODUCE_SHIFT_ZOOMIN.md) · [中文](REPRODUCE_SHIFT_ZOOMIN_ZN.md) · [Overview](README.md)

This guide starts from upstream crop annotations and the images in the **Datasets-PhotoFramer** release. It ends with cropped images, image-pair manifests, and instruction manifests for PhotoFramer training. Build any source independently.

## 1. Download the inputs

Download the required datasets from [Datasets-PhotoFramer on Hugging Face](https://huggingface.co/datasets/zhiyuanyou/Datasets-PhotoFramer), then extract the archives directly under `your_absolute_dataset_path`. The layout should be:

```text
your_absolute_dataset_path/
├── GAIC/
│   ├── images/
│   └── results_x4/
├── CPCDataset/
│   ├── images/
│   └── results_x4/
├── CUHKCrop/
│   ├── images/
│   └── results_x4/
├── FLMS/
│   ├── images/
│   └── results_x4/
├── FlickrCrop/
│   ├── images/
│   └── results_x4/
└── SACD/
    ├── images/
    └── results_x4/
```

Here, `images/` is the low-resolution coordinate reference and `results_x4/` supplies the pixels for generated crops. Keep both at their released sizes and preserve relative paths, including the GAIC split directories. `texts.tar` is only used by HYPIR to generate the super-resolved `results_x4` images; this composition-dataset build uses the existing `results_x4` and does not require downloading or extracting `texts.tar`. Step 4 generates the pair-level edit instructions separately.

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
export DATA="your_absolute_dataset_path"
mkdir -p "$DATA"
for dataset in CPCDataset CUHKCrop FLMS FlickrCrop GAIC SACD; do
  [ -d "$DATA/$dataset/results_x4" ] || continue
  mkdir -p "$DATA/$dataset/metas"
done
```

After confirming that each dataset's `images/` and `results_x4/` directories are in place, run the directory-initialization command once. Extract the annotation files into the corresponding `your_absolute_dataset_path/<dataset>/` locations from the table. Use fresh crop directories when rebuilding with different settings, since some crop scripts reuse existing files.

**Set local paths before running.** Scripts, configs, and `$DATA` above use the placeholder `your_absolute_dataset_path`. Replace it with the absolute path of the build directory. Released super-resolution images are JPEG files in `results_x4`. Each dataset README names the relative paths to set. After each step, set the next script's manifest variable to the file actually written. A historical numeric suffix such as `_51` is a result count, and your output can have a different suffix.

### Match annotations to the released images

The release can contain fewer images than the upstream annotation archive. Keep annotations for the intersection with the release. For flat image directories, match by basename as the scripts do. For GAIC, match by split and basename.

- **GAIC** keeps both `images/` and `results_x4/` in the released `train/val/test` layout. Stage annotations at `your_absolute_dataset_path/GAIC/annotations/{train,val,test}` so each file matches `images/<split>/<id>.jpg`. `run01` records that split in the MOS metadata. `run04` reads low-resolution dimensions from the same split and writes each Zoom-in source as `<split>/<filename>` under `results_x4`, so `img_dir_1` stays the released `results_x4` root. If the upstream archive covers additional IDs, copy only annotations whose JPG exists in the matching split.

- **FlickrCrop**. If the upstream ranking JSON includes images outside the release, filter its top-level list to records whose URL stem exists in `results_x4`. Shift and Zoom-in look up that stem and accept `.jpg`, `.jpeg`, `.png`, or `.webp` when the released extension differs from the annotation URL.
- **SACD**. Stage only annotation JSONs whose filename prefix before the first underscore matches a released `<id>.jpg` in both image directories. Keep the official split files intact.
- **FLMS**. The MATLAB conversion exports records for the full archive. Filter it as shown in the [FLMS instructions](shift_zoomin/FLMS/README.md), keeping only JPEG basenames present in both `images/` and `results_x4/`.

## 3. Build crops and pair manifests

After configuring the paths in step 2, open your dataset’s README from the table below and run the numbered scripts in the order shown there. A Shift pair is `[lower-quality crop, higher-quality crop]`. A Zoom-in pair is `[4× original, target crop]`; the loader extracts the matching larger region from the original. Preserve filenames that encode box coordinates and keep each manifest with its crop directory.

| Dataset | Tasks |
| --- | --- |
| [GAIC](shift_zoomin/GAIC/README.md) | Shift and Zoom-in |
| [CPCDataset](shift_zoomin/CPCDataset/README.md) | Shift and Zoom-in |
| [SACD](shift_zoomin/SACD/README.md) | Zoom-in |
| [CUHKCrop](shift_zoomin/CUHKCrop/README.md) | Zoom-in |
| [FlickrCrop](shift_zoomin/FlickrCrop/README.md) | Shift and Zoom-in |
| [FLMS](shift_zoomin/FLMS/README.md) | Zoom-in |

## 4. Generate and merge pair instructions

Use a CUDA machine with enough memory for one copy per visible GPU of the [Qwen2.5-VL-32B-Instruct weights](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct), or supply a compatible local checkpoint. Download the weights with `hf download Qwen/Qwen2.5-VL-32B-Instruct --local-dir your_absolute_model_path/VLM/Qwen2.5-VL-32B-Instruct` and select the GPU(s) with `CUDA_VISIBLE_DEVICES` if needed. Run [the shared labeler](common/label_text.py) for each task and dataset.

Copy and edit [the labeling config](common/cfg_label_text.yaml) and [the merge config](common/cfg_add_instruct.yaml). For example, the two configs below show a **single FLMS Zoom-in training run**. Replace `your_absolute_dataset_path` and the sample-count suffix with your actual paths.

`label.yaml`:

```yaml
zoomin:
  FLMS:
    img_dir_1: your_absolute_dataset_path/FLMS/results_x4
    img_dir_2: your_absolute_dataset_path/FLMS/crops_x4
    save_dir: your_absolute_dataset_path/FLMS/instruct_zoomin_texts
    meta_paths:
      - your_absolute_dataset_path/FLMS/metas/train_zoomin_686.json
```

`merge.yaml`:

```yaml
zoomin:
  FLMS:
    train:
      inst_dir: your_absolute_dataset_path/FLMS/instruct_zoomin_texts
      meta_path: your_absolute_dataset_path/FLMS/metas/train_zoomin_686.json
      save_path: your_absolute_dataset_path/FLMS/metas/train_zoomin_instruct_686.json
```

```bash
python build_dataset/common/label_text.py --config label.yaml --mode zoomin \
  --dataset FLMS --model-path your_absolute_model_path/VLM/Qwen2.5-VL-32B-Instruct
python build_dataset/common/add_instruct_to_meta.py --config merge.yaml \
  --mode zoomin --dataset FLMS --split train
```

For Shift, set the mode and YAML key to `shift`, use the corresponding Shift crop directory as `img_dir_1`, and omit `img_dir_2`. For Zoom-in, use the 4× image root as `img_dir_1` and its Zoom-in crop root as `img_dir_2`. For GAIC this root is the released `results_x4` directory, including its split folders. The CPCDataset YAML key is `CPCDataset`. For test, supply the test manifest and use `--split test`; keep train and test manifests separate.

The final grouped JSON contains entries such as `{"pair": ["source.jpg", "target.jpg"], "text": "..."}`. Check that every image path resolves relative to its configured root, every pair has text, and those roots match the ones used during labeling. Point [the Shift/Zoom-in training configuration](../data/configs/train_shift_zoomin.yaml) at the newly generated instruction manifests and image roots. If building only a subset of sources, remove the corresponding unused image-root and JSON entries together. Historical train/test counts are useful as a reference and can vary with the input subset, filters, or model versions.
