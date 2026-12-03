# SACD 数据集构建

[English](README.md) · [中文](README_ZN.md)

先按[总复现指南](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md)的第 1、2 步下载发布归档与原始标注，设置 `CODE`、`DATA` 和各脚本路径。以下命令从仓库根目录运行。

## 生成裁剪图和配对清单

1. 给 `run01` 配置官方拆分 JSON、已筛选的 `annotations/` 和发布图像路径。它会合并官方 train 和 val，并保留独立的 test。
2. 将 `run02` 和 `run03` 的 train/test 输入设置为实际输出的 `*_boxes_zoomin_small0.5_*.json`，使用同一个 `crops_x4/`。

   ```bash
   s="$CODE/SACD/scripts"
   python "$s/run01_create_best_box_pairs.py"
   python "$s/run02_crop_imgs.py"
   python "$s/run03_create_zoomin_pairs.py"
   ```

   分开保存 train 和 test 的 Zoom-in 配对清单。

配对完成后，回到[总复现指南的第 4 步](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md#4-生成并合并逐对编辑指令)，用共享脚本生成和合并编辑指令。

## 脚本速查

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_create_best_box_pairs.py`](scripts/run01_create_best_box_pairs.py) | 读取逐图标注与官方拆分，合并 train 和 val，以 `best_box` 为小框，保留面积比低于 50% 的大小框对。 |
| [`run02_crop_imgs.py`](scripts/run02_crop_imgs.py) | 分别读取训练与测试框对，从超分原图裁剪，写入 `crops_x4/`。 |
| [`run03_create_zoomin_pairs.py`](scripts/run03_create_zoomin_pairs.py) | 根据框对和实际裁剪文件导出独立的 `train_zoomin_*.json` 和 `test_zoomin_*.json`。 |
| [`run04_label_zoomin_text.py`](scripts/run04_label_zoomin_text.py) | 可选的旧版 Zoom-in 标注入口。逐对生成扁平指令 JSON。 |
| [`run05_gen_human_select_eval.py`](scripts/run05_gen_human_select_eval.py) | 可选。根据已选样本清单从含指令的测试元数据导出人工评测子集。 |
| [`run06_sample_train_good.py`](scripts/run06_sample_train_good.py) | 可选。从构建后的训练配对中抽取高质量子集。 |

### 脚本衔接

- 准备官方 `train.json`、`val.json`、`test.json` 及逐图裁剪标注。第 2 和第 3 步应读取第 1 步的实际文件，文件名后缀随有效框对数量变化。
- 建议使用共享脚本生成可合并的指令。第 4 步的旧版默认只读取测试清单，并按 `{image}_{ratio}_{index}.json` 扁平保存；共享合并器要求 `{image}/{ratio}/{source}-{target}.json`。

### 辅助脚本

- 分析与校验：[`analyze_annotations.py`](scripts/analyze_annotations.py)、[`analyze_area_overlap.py`](scripts/analyze_area_overlap.py)、[`analyze_box_patterns.py`](scripts/analyze_box_patterns.py)、[`analyze_coordinate_format.py`](scripts/analyze_coordinate_format.py)
- 可视化：[`vis_crop_and_best_boxes.py`](scripts/vis_crop_and_best_boxes.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
- 对照实验：[`compare_box_types.py`](scripts/compare_box_types.py)
