# CPCDataset 数据集构建

## 输入和运行顺序

原图和超分图分别来自 `Datasets-PhotoFramer/CPCDataset/images/` 与 `results_x4/`。当前数据包中的 `texts/` 是逐图文本。训练指令是下游以图对为单位生成的 JSON。原始标注以及新生成的 `metas/` 和裁剪目录需另行指定。

从本目录运行 `python scripts/runNN_….py`。编号按处理阶段排列；有分支时只运行所需分支。脚本保留历史服务器路径及按样本数命名的默认清单。运行前应将输入、输出目录和清单名对齐到本次实际产物。含相对路径的脚本按运行时的工作目录解析。使用本地模型的步骤需要对应权重与 GPU，使用 API 的步骤需要配置服务和凭据。

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_optim_mos_polynomial.py`](scripts/run01_optim_mos_polynomial.py) | 从原始投票拟合逐图多项式 MOS，写入 `mos_pred_polynomial/`。 |
| [`run02_gen_mos_optim.py`](scripts/run02_gen_mos_optim.py) | 合并拟合结果及原始标注，生成 `mos_optim_polynomial.json`。 |
| [`run03_crop_imgs.py`](scripts/run03_crop_imgs.py) | 从超分原图裁剪候选框并生成旋转变体，写入 `crops_x4_rotate/`。 |
| [`run04_gen_raw_pair.py`](scripts/run04_gen_raw_pair.py) | 按 MOS 和框的几何约束构造 Shift/Rotate 对，按图切分训练与测试。 |
| [`run05_filter_clip_similarity.py`](scripts/run05_filter_clip_similarity.py) | Shift 分支。读取配对 JSON，以 CLIP 相似度 0.8 过滤。 |
| [`run06_filter_saliency_dinov2_similarity.py`](scripts/run06_filter_saliency_dinov2_similarity.py) | Shift 分支。读取 CLIP 过滤结果，以显著性区域上的 DINOv2 相似度 0.6 再过滤。 |
| [`run07_merge_same_lq.py`](scripts/run07_merge_same_lq.py) | Shift 测试分支。合并重复的低质量输入（LQ）。 |
| [`run08_create_zoomin_pairs.py`](scripts/run08_create_zoomin_pairs.py) | Zoom-in 分支。从配对记录提取 MOS ≥ 4 的唯一裁剪框，构造同宽高比的大框，并保留小框面积低于大框 50% 的组合。 |
| [`run09_label_zoomin_text.py`](scripts/run09_label_zoomin_text.py) | 可选的 Zoom-in 标注入口。用本地 Qwen2.5-VL 生成逐对指令 JSON。 |
| [`run10_gen_human_select_eval.py`](scripts/run10_gen_human_select_eval.py) | 可选。根据已选样本清单从含指令的测试元数据导出人工评测子集。 |
| [`run11_keep_only_test_lq.py`](scripts/run11_keep_only_test_lq.py) | 可选。按 MOS 缩减不同 LQ 的测试子集。 |
| [`run12_sample_train_good.py`](scripts/run12_sample_train_good.py) | 可选。从构建后的训练配对中抽取高质量子集。 |

## 脚本衔接

- 准备 `CollectedAnnotationsRaw/`、原图和超分图。共享配置的键及旧服务器路径使用 `CPC`，这里的代码目录和当前数据目录使用 `CPCDataset`。
- 线性 MOS 拟合和均值统计是对照实验。多项式产物才是裁剪脚本默认读取的元数据。检查聚合脚本的输入目录及输出选择。
- Zoom-in 的默认清单是旧版 `test_pairs_mos_11k.json`。可将输入指向本次构建的原始 Shift 配对清单，脚本会跳过带 `_rot…` 后缀的记录。标注时将 `*_zoomin_pairs_*.json` 的旧默认值指向实际生成的 `*_zoomin_*.json`。
- Shift 指令由共享标注脚本生成。训练配对用 DINOv2 过滤后的清单；合并 LQ 是测试分支。
- 也可使用 [共享标注脚本](../../common/label_text.py) 生成逐对指令。先将 [标注配置](../../common/cfg_label_text.yaml) 和 [合并配置](../../common/cfg_add_instruct.yaml) 中的图像、配对清单、指令目录及输出清单指向本次产物。指令生成后，按需对 train 或 test 运行合并。例如从本目录合并 Zoom-in 训练清单：

```sh
python ../../common/add_instruct_to_meta.py --config ../../common/cfg_add_instruct.yaml --mode zoomin --dataset CPC --split train
```

## 辅助脚本

- 分析与校验：[`analyze_anchor_pickle.py`](scripts/analyze_anchor_pickle.py)、[`analyze_annotation_consensus.py`](scripts/analyze_annotation_consensus.py)、[`analyze_box_format.py`](scripts/analyze_box_format.py)、[`analyze_clip_filter.py`](scripts/analyze_clip_filter.py)、[`analyze_mos_distribution.py`](scripts/analyze_mos_distribution.py)、[`analyze_pair_integrity.py`](scripts/analyze_pair_integrity.py)、[`analyze_saliency_dino_filter.py`](scripts/analyze_saliency_dino_filter.py)
- 可视化：[`vis_clip_similarity.py`](scripts/vis_clip_similarity.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)、[`vis_pairs.py`](scripts/vis_pairs.py)、[`vis_saliency_dinov2_similarity.py`](scripts/vis_saliency_dinov2_similarity.py)
- 统计：[`statis_mos_mean.py`](scripts/statis_mos_mean.py)、[`statis_ratio.py`](scripts/statis_ratio.py)
- 对照实验：[`compare_fit_mos_linear.py`](scripts/compare_fit_mos_linear.py)、[`compare_mos_srcc_plcc.py`](scripts/compare_mos_srcc_plcc.py)、[`compare_polynomial_linear.py`](scripts/compare_polynomial_linear.py)
- 被构建脚本导入的模块：[`utils_rotate.py`](scripts/utils_rotate.py)
