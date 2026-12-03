# CUHKCrop 数据集构建

[English](README.md) · [中文](README_ZN.md)

先按[总复现指南](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md)的第 1、2 步下载发布归档与原始标注，设置 `CODE`、`DATA` 和各脚本路径。以下命令从仓库根目录运行。

## 生成裁剪图和配对清单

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

配对完成后，回到[总复现指南的第 4 步](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md#4-生成并合并逐对编辑指令)，用共享脚本生成和合并编辑指令。

## 脚本速查

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_parse_crop_txt.py`](scripts/run01_parse_crop_txt.py) | 从 `Cropping parameters.txt` 提取图片类别和裁剪框，输出 `cuhk_crop_with_class.json`。 |
| [`run02_create_image_box_pairs.py`](scripts/run02_create_image_box_pairs.py) | 按图片尺寸推导同宽高比的大框，筛选小框面积低于大框 50% 的候选，输出 `boxes_zoomin_small0.5_*.json`。 |
| [`run03_crop_imgs.py`](scripts/run03_crop_imgs.py) | 读取候选框，从超分原图裁剪小框，写入 `crops_x4/`。 |
| [`run04_create_zoomin_pairs.py`](scripts/run04_create_zoomin_pairs.py) | 扫描实际裁出的图片，按原图及宽高比分组，导出 `train_zoomin_*.json`。 |
| [`run05_label_zoomin_text.py`](scripts/run05_label_zoomin_text.py) | 可选的标注入口。读取配对清单，生成逐对指令 JSON。 |

### 脚本衔接

- 第 2 步的历史默认输入是 `metas/boxes_cuhkcrop.json`。将其指向第 1 步的 `cuhk_crop_with_class.json`。第 3 步应读取第 2 步实际写出的文件。
- 第 5 步仍预设 `train_zoomin_pairs_51.json`，应改用第 4 步的实际清单。标注使用 OpenAI 兼容服务，也可以改用下方的共享标注脚本。

### 辅助脚本

- 可视化：[`vis_crops.py`](scripts/vis_crops.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
