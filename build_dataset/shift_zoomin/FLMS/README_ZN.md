# FLMS 数据集构建

[English](README.md) · [中文](README_ZN.md)

先按[总复现指南](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md)的第 1、2 步下载发布归档与原始标注，设置 `CODE`、`DATA` 和各脚本路径。以下命令从仓库根目录运行。

## 生成裁剪图和配对清单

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

配对完成后，回到[总复现指南的第 4 步](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md#4-生成并合并逐对编辑指令)，用共享脚本生成和合并编辑指令。

## 脚本速查

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_gen_flms_crops.py`](scripts/run01_gen_flms_crops.py) | 用 SciPy 读取 `release_data/500_image_dataset.mat`，导出 `flms_crops.json`。 |
| [`run02_create_flms_crop_pairs.py`](scripts/run02_create_flms_crop_pairs.py) | 结合原图尺寸构造同宽高比的大框并按面积比筛选，输出 `flms_zoom_pairs.json`。 |
| [`run03_crop_imgs.py`](scripts/run03_crop_imgs.py) | 读取框对，从超分原图裁剪小框，写入 `crops_x4/`。 |
| [`run04_create_zoomin_pairs.py`](scripts/run04_create_zoomin_pairs.py) | 扫描裁剪文件，按原图与宽高比生成 `train_zoomin_*.json`。 |
| [`run05_label_zoomin_text.py`](scripts/run05_label_zoomin_text.py) | 可选的标注入口。根据配对清单生成逐对指令 JSON。 |

### 脚本衔接

- MATLAB 原始标注和超分图都是外部输入。前两步需要 SciPy/Pillow，生成筛选预览需要 Matplotlib。
- 第 5 步仍预设 `train_zoomin_pairs_686.json`，应改用第 4 步的实际清单。标注使用 OpenAI 兼容服务，也可以改用下方的共享标注脚本。

### 辅助脚本

- 可视化：[`vis_crops.py`](scripts/vis_crops.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)、[`vis_zoom_pairs.py`](scripts/vis_zoom_pairs.py)
