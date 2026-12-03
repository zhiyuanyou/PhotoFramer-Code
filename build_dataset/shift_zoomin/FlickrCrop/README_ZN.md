# FlickrCrop 数据集构建

[English](README.md) · [中文](README_ZN.md)

先按[总复现指南](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md)的第 1、2 步下载发布归档与原始标注，设置 `CODE`、`DATA` 和各脚本路径。以下命令从仓库根目录运行。

## 生成裁剪图和配对清单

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

配对完成后，回到[总复现指南的第 4 步](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md#4-生成并合并逐对编辑指令)，用共享脚本生成和合并编辑指令。

## 脚本速查

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_filter_ranking_annotations.py`](scripts/run01_filter_ranking_annotations.py) | Shift 分支。读取 `ranking_annotation.json`，提取 5 比 0 一致投票的优劣框对。 |
| [`run02_filter_valid_pairs.py`](scripts/run02_filter_valid_pairs.py) | Shift 分支。根据宽高比、重叠、包含关系及框尺寸筛选，输出 `filtered_5vs0_valid.json`。 |
| [`run03_crop_shift.py`](scripts/run03_crop_shift.py) | Shift 分支。从超分图裁出优劣框和旋转变体，写入 `crops_x4_rotate/`。 |
| [`run04_create_shift_pairs.py`](scripts/run04_create_shift_pairs.py) | Shift 分支。把筛选后的框对映射到裁剪文件，导出 `train_shift_rotate_*.json`。 |
| [`run05_label_shift_text.py`](scripts/run05_label_shift_text.py) | 可选的 Shift 标注入口。用本地 Qwen2.5-VL 生成逐对指令 JSON。 |
| [`run06_create_flickr_large_boxes.py`](scripts/run06_create_flickr_large_boxes.py) | Zoom-in 分支。从官方裁剪训练与测试 JSON 构造大小框对，保留面积比低于 50% 的组合。 |
| [`run07_crop_zoomin.py`](scripts/run07_crop_zoomin.py) | Zoom-in 分支。从超分图裁出小框，写入 `crops_x4_zoomin/`。 |
| [`run08_create_zoomin_pairs.py`](scripts/run08_create_zoomin_pairs.py) | Zoom-in 分支。合并两个框对清单，按实际裁剪文件生成 `train_zoomin_*.json`。 |
| [`run09_label_zoomin_text.py`](scripts/run09_label_zoomin_text.py) | 可选的 Zoom-in 标注入口。根据配对清单生成逐对指令 JSON。 |

### 脚本衔接

- 第 1–5 步与第 6–9 步各自独立。Shift 使用排序标注；Zoom-in 使用 `cropping_training_set.json` 和 `cropping_testing_set.json`。
- 第 8 步按原有实现把两份 Zoom-in 框对合并成一份训练清单。若做独立测试，需分别生成两个清单并保持原来的拆分。
- Zoom-in 标注脚本默认使用带 `pairs` 的旧清单名。把它指向第 8 步实际产物，并核对共享合并配置中的 `inst_dir`。

### 辅助脚本

- 分析与校验：[`analyze_crop_format.py`](scripts/analyze_crop_format.py)
- 可视化：[`vis_crops.py`](scripts/vis_crops.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
- 被构建脚本导入的模块：[`utils_rotate.py`](scripts/utils_rotate.py)
