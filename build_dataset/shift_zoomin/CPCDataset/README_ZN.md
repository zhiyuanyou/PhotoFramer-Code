# CPCDataset 数据集构建

[English](README.md) · [中文](README_ZN.md)

先按[总复现指南](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md)的第 1、2 步下载发布归档与原始标注，设置 `CODE`、`DATA` 和各脚本路径。以下命令从仓库根目录运行。

## 生成裁剪图和配对清单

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

配对完成后，回到[总复现指南的第 4 步](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md#4-生成并合并逐对编辑指令)，用共享脚本生成和合并编辑指令。

## 脚本速查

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

### 脚本衔接

- 准备 `CollectedAnnotationsRaw/`、原图和超分图。共享配置的键及旧服务器路径使用 `CPC`，这里的代码目录和当前数据目录使用 `CPCDataset`。
- 线性 MOS 拟合和均值统计是对照实验。多项式产物才是裁剪脚本默认读取的元数据。检查聚合脚本的输入目录及输出选择。
- Zoom-in 的默认清单是旧版 `test_pairs_mos_11k.json`。可将输入指向本次构建的原始 Shift 配对清单，脚本会跳过带 `_rot…` 后缀的记录。标注时将 `*_zoomin_pairs_*.json` 的旧默认值指向实际生成的 `*_zoomin_*.json`。
- Shift 指令由共享标注脚本生成。训练配对用 DINOv2 过滤后的清单；合并 LQ 是测试分支。

### 辅助脚本

- 分析与校验：[`analyze_anchor_pickle.py`](scripts/analyze_anchor_pickle.py)、[`analyze_annotation_consensus.py`](scripts/analyze_annotation_consensus.py)、[`analyze_box_format.py`](scripts/analyze_box_format.py)、[`analyze_clip_filter.py`](scripts/analyze_clip_filter.py)、[`analyze_mos_distribution.py`](scripts/analyze_mos_distribution.py)、[`analyze_pair_integrity.py`](scripts/analyze_pair_integrity.py)、[`analyze_saliency_dino_filter.py`](scripts/analyze_saliency_dino_filter.py)
- 可视化：[`vis_clip_similarity.py`](scripts/vis_clip_similarity.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)、[`vis_pairs.py`](scripts/vis_pairs.py)、[`vis_saliency_dinov2_similarity.py`](scripts/vis_saliency_dinov2_similarity.py)
- 统计：[`statis_mos_mean.py`](scripts/statis_mos_mean.py)、[`statis_ratio.py`](scripts/statis_ratio.py)
- 对照实验：[`compare_fit_mos_linear.py`](scripts/compare_fit_mos_linear.py)、[`compare_mos_srcc_plcc.py`](scripts/compare_mos_srcc_plcc.py)、[`compare_polynomial_linear.py`](scripts/compare_polynomial_linear.py)
- 被构建脚本导入的模块：[`utils_rotate.py`](scripts/utils_rotate.py)
