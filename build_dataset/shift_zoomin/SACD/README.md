# SACD 数据集构建

## 输入和运行顺序

原图和超分图分别来自 `Datasets-PhotoFramer/SACD/images/` 与 `results_x4/`。当前数据包中的 `texts/` 是逐图文本。训练指令是下游以图对为单位生成的 JSON。原始标注以及新生成的 `metas/` 和裁剪目录需另行指定。

从本目录运行 `python scripts/runNN_….py`。编号按处理阶段排列；有分支时只运行所需分支。脚本保留历史服务器路径及按样本数命名的默认清单。运行前应将输入、输出目录和清单名对齐到本次实际产物。含相对路径的脚本按运行时的工作目录解析。使用本地模型的步骤需要对应权重与 GPU，使用 API 的步骤需要配置服务和凭据。

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_create_best_box_pairs.py`](scripts/run01_create_best_box_pairs.py) | 读取逐图标注与官方拆分，合并 train 和 val，以 `best_box` 为小框，保留面积比低于 50% 的大小框对。 |
| [`run02_crop_imgs.py`](scripts/run02_crop_imgs.py) | 分别读取训练与测试框对，从超分原图裁剪，写入 `crops_x4/`。 |
| [`run03_create_zoomin_pairs.py`](scripts/run03_create_zoomin_pairs.py) | 根据框对和实际裁剪文件导出独立的 `train_zoomin_*.json` 和 `test_zoomin_*.json`。 |
| [`run04_label_zoomin_text.py`](scripts/run04_label_zoomin_text.py) | 可选的旧版 Zoom-in 标注入口。逐对生成扁平指令 JSON。 |
| [`run05_gen_human_select_eval.py`](scripts/run05_gen_human_select_eval.py) | 可选。根据已选样本清单从含指令的测试元数据导出人工评测子集。 |
| [`run06_sample_train_good.py`](scripts/run06_sample_train_good.py) | 可选。从构建后的训练配对中抽取高质量子集。 |

## 脚本衔接

- 准备官方 `train.json`、`val.json`、`test.json` 及逐图裁剪标注。第 2 和第 3 步应读取第 1 步的实际文件，文件名后缀随有效框对数量变化。
- 建议使用共享脚本生成可合并的指令。第 4 步的旧版默认只读取测试清单，并按 `{image}_{ratio}_{index}.json` 扁平保存；共享合并器要求 `{image}/{ratio}/{source}-{target}.json`。
- 也可使用 [共享标注脚本](../../common/label_text.py) 生成逐对指令。先将 [标注配置](../../common/cfg_label_text.yaml) 和 [合并配置](../../common/cfg_add_instruct.yaml) 中的图像、配对清单、指令目录及输出清单指向本次产物。指令生成后，按需对 train 或 test 运行合并。例如从本目录合并 Zoom-in 训练清单：

```sh
python ../../common/add_instruct_to_meta.py --config ../../common/cfg_add_instruct.yaml --mode zoomin --dataset SACD --split train
```

## 辅助脚本

- 分析与校验：[`analyze_annotations.py`](scripts/analyze_annotations.py)、[`analyze_area_overlap.py`](scripts/analyze_area_overlap.py)、[`analyze_box_patterns.py`](scripts/analyze_box_patterns.py)、[`analyze_coordinate_format.py`](scripts/analyze_coordinate_format.py)
- 可视化：[`vis_crop_and_best_boxes.py`](scripts/vis_crop_and_best_boxes.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
- 对照实验：[`compare_box_types.py`](scripts/compare_box_types.py)
