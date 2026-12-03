# 复现 PhotoFramer 的 Shift 和 Zoom-in 数据集

[English](REPRODUCE_SHIFT_ZOOMIN.md) · [中文](REPRODUCE_SHIFT_ZOOMIN_ZN.md) · [总览](README_ZN.md)

本指南使用上游裁剪标注及发布的图像，生成 PhotoFramer 训练所需的裁剪图、图像配对清单和编辑指令清单。六个数据来源可独立构建。[Viewchange 流程](REPRODUCE_VIEWCHANGE_ZN.md)供研究参考。

## 1. 下载输入文件

从 **Datasets-PhotoFramer** 下载每个待构建数据来源的 `<dataset>/images.tar` 和 `<dataset>/results_x4.tar`。解包后的 `images/` 是低分辨率坐标参考，`results_x4/` 提供生成裁剪图所需的像素。保留发布时的分辨率与相对路径，包括 GAIC 的拆分目录。可选的 `texts.tar` 包含 HYPIR 超分所用的逐图描述，第 4 步会生成逐对编辑指令。

从 [Hugging Face 上的 Datasets-PhotoFramer](https://huggingface.co/datasets/zhiyuanyou/Datasets-PhotoFramer) 下载归档。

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

只下载一个数据集时，将两个下载匹配式开头的 `*` 换成对应的目录名。需要逐图描述时，加入 `'*/texts.tar'` 并以 `tar -xf` 解包到相应的数据集目录。校验命令使用 GNU coreutils。

从原始作者处单独下载标注，使用与 PhotoFramer 发布包一致的图像 ID 和坐标系。

| 发布目录 | 任务 | 上游下载 | 所需文件 |
| --- | --- | --- | --- |
| `CPCDataset` | Shift 和 Zoom-in | [CPCDataset.tar.gz](https://drive.google.com/file/d/1TMvuCSONEN1_9y7KnzKgy_7_fSFTHzyO/view) from [Good View Hunting](https://www3.cs.stonybrook.edu/~cvl/projects/wei2018goods/VPN_CVPR2018s.html) | 保留 `CollectedAnnotationsRaw/*.txt` 中的逐图投票标注。 |
| `CUHKCrop` | Zoom-in | [CUHK Image Cropping author page](https://personal.ie.cuhk.edu.hk/~ccloy/downloads_cuhk_crop_dataset.html) → `cuhk_cropping.zip` | 保留 `Cropping parameters.txt`。解析器需要每图四行且包含三位摄影师的裁剪框。单框版本需转换或使用其他解析器。 |
| `FLMS` | Zoom-in | [FLMS ground-truth archive, release_data.tar](https://fangchen.org/proj_page/FLMS_mm14/data/radomir500_gt/release_data.tar) | 保留 `release_data/500_image_dataset.mat`。 |
| `FlickrCrop` | Shift 和 Zoom-in | [Flickr Cropping Dataset, official repository](https://github.com/yiling-chen/flickr-cropping-dataset#download-the-dataset) | Shift 用 `ranking_annotation.json`。Zoom-in 用 `cropping_training_set.json` 和 `cropping_testing_set.json`。 |
| `GAIC` | Shift 和 Zoom-in | [Grid Anchor-based Image Cropping, journal version](https://drive.google.com/file/d/1tDdQqDe8dMoMIVi9Z0WWI5vtRViy01nR/view?usp=sharing) from the [authors' repository](https://github.com/HuiZeng/Grid-Anchor-based-Image-Cropping-Pytorch#usage) | 保留含坐标和分数的 `annotations/{train,val,test}/*.txt`。按拆分对齐已发布图像的 ID。 |
| `SACD` | Zoom-in | [Subject-Aware Composition Dataset, SACD.zip](https://cg.cs.tsinghua.edu.cn/SACD/) | 保留 `train.json`、`val.json`、`test.json`，以及含 `best_box` 的逐图标注 JSON。 |

表中列出作者发布的归档，实际下载取决于对应托管服务。裁剪几何以发布包的 `images/` 为准。若从上游归档补充低分辨率图，请先检查其尺寸及裁剪坐标与对应的 4 倍超分图是否匹配。

## 2. 准备本地构建目录

在仓库根目录运行本文的命令。使用支持 CUDA 的 PyTorch 环境，安装数据构建依赖。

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

在新构建目录中执行一次符号链接命令。按表格将标注解包到对应的 `$DATA/<dataset>/`。上游归档和生成文件分开保存。调整设置重新构建时使用新的裁剪目录，部分脚本会复用已存在的裁剪。

**运行前配置本地路径。** 编号脚本保留了原训练环境的默认路径。对需要运行的脚本，将 `/mnt/localssd/Data-IAA/<dataset>` 替换为 `$DATA` 下的绝对路径。历史目录名 `CPC` 改用 `CPCDataset`，`SR/results_x4` 或 `SR/results_x4_png` 改为链接后的 `results_x4`。按下文设置各步骤中提到的相对路径。每步结束后，将下一个脚本的清单变量指向实际输出。`_51` 等数字后缀来自历史样本数，会随构建结果变化。

### 将标注与发布图像对齐

发布图像可能只是上游数据的子集。保留有发布图像的标注。平铺目录按文件名匹配，GAIC 按拆分和文件名匹配。

- **GAIC** 的 MOS 与 Zoom-in 步骤需要平铺的低分辨率目录，裁剪仍使用发布的超分图目录层级。将上游标注放到 `$DATA/GAIC/annotations` 后，创建以下平铺视图。GAIC Zoom-in 清单使用不带目录的文件名，标注和训练时使用平铺的超分图。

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

  每份 GAIC 标注应有对应的发布 JPG。如果上游包含额外 ID，只复制匹配的标注，并保留 train/val/test 层级。

- **FlickrCrop**。如果上游排序 JSON 包括未发布的图像，过滤顶层列表，只保留 URL 文件名主干在 `results_x4` 中出现的记录。Shift 裁剪脚本查找 `<URL 文件名主干>.jpg`。Zoom-in 使用标注里的文件名。扩展名不同时，给原图和超分图建立文件名主干相同、扩展名符合脚本预期的本地别名，Pillow 会按文件内容识别格式。
- **SACD**。只准备文件名首个下划线之前的 ID 在两个图像目录都有 `<id>.jpg` 的标注 JSON。保留官方拆分文件。
- **FLMS**。MATLAB 转换会导出全量记录，按下文过滤到两个发布图像目录中都存在的 JPEG 文件名。

## 3. 生成裁剪图和配对清单

完成第 2 步的路径配置后，运行以下编号脚本。Shift 配对是 `[低质量裁剪, 高质量裁剪]`。Zoom-in 配对是 `[4 倍超分原图, 目标裁剪]`，加载器会在超分原图上取出对应的更大区域。保留带裁剪坐标的文件名，配对清单与对应裁剪目录一起使用。

### CPCDataset · Shift 和 Zoom-in

1. 将 `run01` 的 `input_dir` 设置为 `$DATA/CPCDataset/CollectedAnnotationsRaw`，`save_dir` 设置为 `$DATA/CPCDataset/mos_pred_polynomial`。将 `run02` 的多项式拟合结果路径设置为 `$DATA/CPCDataset/metas/mos_optim_polynomial.json`。

   ```bash
   d="$DATA/CPCDataset"; s="$CODE/CPCDataset/scripts"
   python "$s/run01_optim_mos_polynomial.py"
   python "$s/run02_gen_mos_optim.py" --input_dir "$d/CollectedAnnotationsRaw" \
     --mos_dir "$d/mos_pred_polynomial"
   python "$s/run03_crop_imgs.py"
   python "$s/run04_gen_raw_pair.py"
   ```

   `run03` 读取 `mos_optim_polynomial.json` 并写入 `crops_x4_rotate/`。`run04` 生成原始 train/test 配对。裁剪脚本会跳过没有对应 4 倍图的记录。
2. **Shift**。每个拆分先做 CLIP（0.8）筛选，再做显著性加权的 DINOv2（0.6）筛选。将 `raw` 指向该拆分实际的 `run04` 产物。需要脚本引用的 CLIP、RMBG-1.4 和 DINOv2 权重。

   ```bash
   split=train
   raw="$d/metas/train_shift_rotate_98k.json"
   python "$s/run05_filter_clip_similarity.py" --input "$raw" \
     --data_root "$d/crops_x4_rotate" --output "$d/metas/${split}_shift_clip.json"
   python "$s/run06_filter_saliency_dinov2_similarity.py" \
     --input_json "$d/metas/${split}_shift_clip.json" --data_root "$d/crops_x4_rotate" \
     --output_json "$d/metas/${split}_shift_clip_dino.json"
   ```

   改用 `split=test` 及对应的原始清单再运行一次。可选地，将 `run07` 的测试输入指向 DINOv2 产物，合并重复的测试输入。
3. **Zoom-in**。分别把 `run08` 的 `json_path` 指向 `run04` 实际生成的原始配对清单，`images_dir` 指向发布的低分辨率图，把 `output_filename_template` 设置为 `train_zoomin_{num}.json` 或 `test_zoomin_{num}.json`。运行 `python "$s/run08_create_zoomin_pairs.py"`，提取未旋转的高 MOS 裁剪。两个任务都使用 `crops_x4_rotate/`。

### CUHKCrop · Zoom-in

1. 将 `Cropping parameters.txt` 放到 CUHKCrop 构建目录，并设置 `run01` 的 TXT 和图片路径。它会在 TXT 旁写出 `cuhk_crop_with_class.json`。
2. 将 `run02` 的 `input_json_path` 指向该 JSON，然后让 `run03` 的 `json_path` 读取 `run02` 输出的 `boxes_zoomin_small0.5_*.json`。`run03` 和 `run04` 使用同一个 `crops_x4/`。

   ```bash
   s="$CODE/CUHKCrop/scripts"
   python "$s/run01_parse_crop_txt.py"
   python "$s/run02_create_image_box_pairs.py"
   python "$s/run03_crop_imgs.py"
   python "$s/run04_create_zoomin_pairs.py"
   ```

   使用生成的 `train_zoomin_*.json` 做指令标注。

### FLMS · Zoom-in

1. 将 `run01` 的 MAT 路径设置为 `$DATA/FLMS/release_data/500_image_dataset.mat`，输出设为 `$DATA/FLMS/metas/flms_crops.json`。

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

2. 将 `run02` 的 `input_json` 指向 `flms_crops_release.json`，随后将其输出的 `flms_zoom_pairs.json` 交给 `run03`。`run03` 和 `run04` 使用同一个 `crops_x4/`。

   ```bash
   python "$s/run02_create_flms_crop_pairs.py"
   python "$s/run03_crop_imgs.py"
   python "$s/run04_create_zoomin_pairs.py"
   ```

### FlickrCrop · Shift 和 Zoom-in

1. **Shift**。将排序 JSON 放到 `$DATA/FlickrCrop`，按需过滤到已发布的 ID。`run01` 生成 `filtered_5vs0_ranking_annotation.json`，`run02` 生成 `filtered_5vs0_valid.json` 供 `run03` 和 `run04` 使用。两者都使用 `crops_x4_rotate/`。

   ```bash
   s="$CODE/FlickrCrop/scripts"
   python "$s/run01_filter_ranking_annotations.py"
   python "$s/run02_filter_valid_pairs.py"
   python "$s/run03_crop_shift.py"
   python "$s/run04_create_shift_pairs.py"
   ```

2. **Zoom-in**。将 `run06` 指向两份官方裁剪标注 JSON，并将实际产出的 `train_boxes_zoomin_small0.5_*.json` 和 `test_boxes_zoomin_small0.5_*.json` 交给 `run07` 和 `run08`。两者都使用 `crops_x4_zoomin/`。

   ```bash
   python "$s/run06_create_flickr_large_boxes.py"
   python "$s/run07_crop_zoomin.py"
   python "$s/run08_create_zoomin_pairs.py"
   ```

   此构建流程使用脚本默认的合并训练清单。若要保留官方 train/test 边界，将 `run08` 的输入每次设为一份框对清单，分别运行并按拆分命名输出。

### GAIC · Shift 和 Zoom-in

1. 将 `run01` 的 `root_dir` 设为父目录 `$DATA`，将脚本中的固定输出路径设到 `$DATA/GAIC/metas`。准备好平铺低分辨率目录和分拆分标注后运行。

   ```bash
   s="$CODE/GAIC/scripts"
   python "$s/run01_gen_mos_meta.py"
   ```

   脚本合并官方 train 和 val 标注，再按图像抽取最终测试集。保留两份 `{train,test}_gaic_*k.json`，在两个任务中使用同一拆分。
2. 每个拆分各运行一次 `python "$s/run02_crop_imgs.py"`。让 `json_path` 指向该拆分的 MOS 清单，`hr_dir` 指向保留拆分层级的 `results_x4/`，`save_dir` 指向同一个 `crops_x4_rotate/`。裁剪脚本支持发布包的 JPEG。
3. **Shift**。将 `run03` 的 `training` 和相应的 `json_path` 设为欲处理的拆分。运行 `python "$s/run03_gen_shift_pair.py"`，训练集使用 `training=True`，测试集使用 `False`。
4. **Zoom-in**。分别将 `run05` 的 `json_path` 指向对应的 MOS 清单，`images_dir` 指向平铺的低分辨率图，`crop_dir` 指向 `crops_x4_rotate/`，并将 `output_filename_template` 设成对应的 train 或 test 前缀。运行 `python "$s/run05_create_zoomin_pairs.py"`。

### SACD · Zoom-in

1. 给 `run01` 配置官方拆分 JSON、已筛选的 `annotations/` 和发布图像路径。它会合并官方 train 和 val，并保留独立的 test。
2. 将 `run02` 和 `run03` 的 train/test 输入设置为实际输出的 `*_boxes_zoomin_small0.5_*.json`，使用同一个 `crops_x4/`。

   ```bash
   s="$CODE/SACD/scripts"
   python "$s/run01_create_best_box_pairs.py"
   python "$s/run02_crop_imgs.py"
   python "$s/run03_create_zoomin_pairs.py"
   ```

   分开保存 train 和 test 的 Zoom-in 配对清单。

## 4. 生成并合并逐对编辑指令

使用 CUDA 机器，每张可见 GPU 需有足够显存加载一份 [Qwen2.5-VL-32B-Instruct 权重](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct)，也可以使用兼容的本地 checkpoint。运行 `hf download Qwen/Qwen2.5-VL-32B-Instruct --local-dir /absolute/models/Qwen2.5-VL-32B-Instruct` 下载权重，按需用 `CUDA_VISIBLE_DEVICES` 选择 GPU。对每个任务和数据集运行[共享标注器](common/label_text.py)。旧的独立标注脚本可能使用其他输出格式。

复制并编辑[标注配置](common/cfg_label_text.yaml)和[合并配置](common/cfg_add_instruct.yaml)。下面以 **FLMS 的 Zoom-in 训练集**为例，用实际目录与样本数替换 `/absolute/build` 和数字后缀。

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

Shift 使用 `shift` 模式和 YAML 键，以对应的 Shift 裁剪目录为 `img_dir_1`，省略 `img_dir_2`。Zoom-in 使用 4 倍超分图根目录作为 `img_dir_1`，GAIC 使用 `results_x4_flat`，并以 Zoom-in 裁剪目录为 `img_dir_2`。沿用仓库示例配置时，CPCDataset 的键仍为 `CPC`。测试时传入测试清单并指定 `--split test`，分别保存 train 和 test。

最终 JSON 中的记录形如 `{"pair": ["source.jpg", "target.jpg"], "text": "..."}`。检查每条路径都能相对各自的图像根目录解析，每对都有指令，并且图像根目录与标注时一致。将[训练配置](../data/configs/train_shift_zoomin.yaml)指向新生成的指令清单和图像目录。仅构建部分来源时，同时移除未使用的图像根目录和 JSON 条目。样本数会随图像子集、筛选条件和模型版本而变化。
