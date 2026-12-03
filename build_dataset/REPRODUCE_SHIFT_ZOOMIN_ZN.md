# 复现 PhotoFramer 的 Shift 和 Zoom-in 数据集

[English](REPRODUCE_SHIFT_ZOOMIN.md) · [中文](REPRODUCE_SHIFT_ZOOMIN_ZN.md) · [总览](README_ZN.md)

本指南使用上游裁剪标注及发布的图像，生成 PhotoFramer 训练所需的裁剪图、图像配对清单和编辑指令清单。六个数据来源可独立构建。

## 1. 下载输入文件

从 [Hugging Face 上的 Datasets-PhotoFramer](https://huggingface.co/datasets/zhiyuanyou/Datasets-PhotoFramer) 下载需要的数据集，并将归档直接解压到 `your_absolute_dataset_path`。目录结构应为：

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

其中 `images/` 是低分辨率坐标参考，`results_x4/` 提供生成裁剪图所需的像素。保留发布时的分辨率与相对路径，包括 GAIC 的拆分目录。`texts.tar` 仅用于通过 HYPIR 生成 `results_x4` 超分图；本构图数据集构建流程直接使用已有的 `results_x4`，不需要下载或解压 `texts.tar`。逐对编辑指令由第 4 步另行生成。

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
export DATA="your_absolute_dataset_path"
mkdir -p "$DATA"
for dataset in CPCDataset CUHKCrop FLMS FlickrCrop GAIC SACD; do
  [ -d "$DATA/$dataset/results_x4" ] || continue
  mkdir -p "$DATA/$dataset/metas"
done
```

确认各数据集的 `images/` 和 `results_x4/` 已经放在上述目录后，运行一次目录初始化命令。按表格将标注解包到对应的 `your_absolute_dataset_path/<dataset>/`。调整设置重新构建时使用新的裁剪目录，部分脚本会复用已存在的裁剪。

**运行前配置本地路径。** 脚本、配置和上面的 `$DATA` 都写着占位符 `your_absolute_dataset_path`。把它换成构建目录的绝对路径。发布的超分图是 `results_x4` 中的 JPEG。各数据集 README 会写明需要改的相对路径。每步结束后，将下一个脚本的清单变量指向实际输出。`_51` 等数字后缀来自历史样本数，会随构建结果变化。

### 将标注与发布图像对齐

发布图像可能只是上游数据的子集。保留有发布图像的标注。平铺目录按文件名匹配，GAIC 按拆分和文件名匹配。

- **GAIC** 的 `images/` 和 `results_x4/` 都保留发布时的 `train/val/test` 层级。标注放到 `your_absolute_dataset_path/GAIC/annotations/{train,val,test}`，使每份标注对应 `images/<split>/<id>.jpg`。`run01` 会把该拆分写入 MOS 清单。`run04` 从同一拆分读取低分辨率尺寸，并把 Zoom-in 源图写成 `results_x4` 下的 `<split>/<filename>`，因此 `img_dir_1` 直接指向发布的 `results_x4` 根目录。上游包含额外 ID 时，只复制对应拆分里存在 JPG 的标注。

- **FlickrCrop**。如果上游排序 JSON 包括未发布的图像，过滤顶层列表，只保留 URL 文件名主干在 `results_x4` 中出现的记录。Shift 和 Zoom-in 按这个主干查找图像；发布图扩展名与标注 URL 不同时，接受 `.jpg`、`.jpeg`、`.png` 或 `.webp`。
- **SACD**。只准备文件名首个下划线之前的 ID 在两个图像目录都有 `<id>.jpg` 的标注 JSON。保留官方拆分文件。
- **FLMS**。MATLAB 转换会导出全量记录。按 [FLMS 说明](shift_zoomin/FLMS/README_ZN.md) 过滤，只保留 `images/` 和 `results_x4/` 中都存在的 JPEG 文件名。

## 3. 生成裁剪图和配对清单

完成第 2 步的路径配置后，从下表打开对应数据集的 README，按其中的顺序运行编号脚本。Shift 配对是 `[低质量裁剪, 高质量裁剪]`。Zoom-in 配对是 `[4 倍超分原图, 目标裁剪]`，加载器会在超分原图上取出对应的更大区域。保留带裁剪坐标的文件名，配对清单与对应裁剪目录一起使用。

| 数据集 | 任务 |
| --- | --- |
| [GAIC](shift_zoomin/GAIC/README_ZN.md) | Shift 和 Zoom-in |
| [CPCDataset](shift_zoomin/CPCDataset/README_ZN.md) | Shift 和 Zoom-in |
| [SACD](shift_zoomin/SACD/README_ZN.md) | Zoom-in |
| [CUHKCrop](shift_zoomin/CUHKCrop/README_ZN.md) | Zoom-in |
| [FlickrCrop](shift_zoomin/FlickrCrop/README_ZN.md) | Shift 和 Zoom-in |
| [FLMS](shift_zoomin/FLMS/README_ZN.md) | Zoom-in |

## 4. 生成并合并逐对编辑指令

使用 CUDA 机器，每张可见 GPU 需有足够显存加载一份 [Qwen2.5-VL-32B-Instruct 权重](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct)，也可以使用兼容的本地 checkpoint。运行 `hf download Qwen/Qwen2.5-VL-32B-Instruct --local-dir your_absolute_model_path/VLM/Qwen2.5-VL-32B-Instruct` 下载权重，按需用 `CUDA_VISIBLE_DEVICES` 选择 GPU。对每个任务和数据集运行[共享标注器](common/label_text.py)。

复制并编辑[标注配置](common/cfg_label_text.yaml)和[合并配置](common/cfg_add_instruct.yaml)。下面以 **FLMS 的 Zoom-in 训练集**为例，用实际目录与样本数替换 `your_absolute_dataset_path` 和数字后缀。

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

Shift 使用 `shift` 模式和 YAML 键，以对应的 Shift 裁剪目录为 `img_dir_1`，省略 `img_dir_2`。Zoom-in 使用 4 倍超分图根目录作为 `img_dir_1`，并以 Zoom-in 裁剪目录为 `img_dir_2`。GAIC 的这个根目录就是带拆分文件夹的发布版 `results_x4`。CPCDataset 的 YAML 键是 `CPCDataset`。测试时传入测试清单并指定 `--split test`，分别保存 train 和 test。

最终 JSON 中的记录形如 `{"pair": ["source.jpg", "target.jpg"], "text": "..."}`。检查每条路径都能相对各自的图像根目录解析，每对都有指令，并且图像根目录与标注时一致。将[训练配置](../data/configs/train_shift_zoomin.yaml)指向新生成的指令清单和图像目录。仅构建部分来源时，同时移除未使用的图像根目录和 JSON 条目。样本数会随图像子集、筛选条件和模型版本而变化。
