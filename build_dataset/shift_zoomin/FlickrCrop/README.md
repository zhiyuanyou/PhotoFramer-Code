# FlickrCrop 数据集构建

## 输入和运行顺序

原图和超分图分别来自 `Datasets-PhotoFramer/FlickrCrop/images/` 与 `results_x4/`。当前数据包中的 `texts/` 是逐图文本。训练指令是下游以图对为单位生成的 JSON。原始标注以及新生成的 `metas/` 和裁剪目录需另行指定。

从本目录运行 `python scripts/runNN_….py`。编号按处理阶段排列；有分支时只运行所需分支。脚本保留历史服务器路径及按样本数命名的默认清单。运行前应将输入、输出目录和清单名对齐到本次实际产物。含相对路径的脚本按运行时的工作目录解析。使用本地模型的步骤需要对应权重与 GPU，使用 API 的步骤需要配置服务和凭据。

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

## 脚本衔接

- 第 1–5 步与第 6–9 步各自独立。Shift 使用排序标注；Zoom-in 使用 `cropping_training_set.json` 和 `cropping_testing_set.json`。
- 第 8 步按原有实现把两份 Zoom-in 框对合并成一份训练清单。若做独立测试，需分别生成两个清单并保持原来的拆分。
- Zoom-in 标注脚本默认使用带 `pairs` 的旧清单名。把它指向第 8 步实际产物，并核对共享合并配置中的 `inst_dir`。
- 也可使用 [共享标注脚本](../../common/label_text.py) 生成逐对指令。先将 [标注配置](../../common/cfg_label_text.yaml) 和 [合并配置](../../common/cfg_add_instruct.yaml) 中的图像、配对清单、指令目录及输出清单指向本次产物。指令生成后，按需对 train 或 test 运行合并。例如从本目录合并 Zoom-in 训练清单：

```sh
python ../../common/add_instruct_to_meta.py --config ../../common/cfg_add_instruct.yaml --mode zoomin --dataset FlickrCrop --split train
```

## 辅助脚本

- 分析与校验：[`analyze_crop_format.py`](scripts/analyze_crop_format.py)
- 可视化：[`vis_crops.py`](scripts/vis_crops.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
- 被构建脚本导入的模块：[`utils_rotate.py`](scripts/utils_rotate.py)
