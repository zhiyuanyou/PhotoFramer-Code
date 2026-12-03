# GAIC 数据集构建

[English](README.md) · [中文](README_ZN.md)

先按[总复现指南](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md)的第 1、2 步下载发布归档与原始标注，设置 `CODE`、`DATA` 和各脚本路径。以下命令从仓库根目录运行。

## 生成裁剪图和配对清单

1. 将 `run01` 的 `root_dir` 设为 `your_absolute_dataset_path`，将脚本中的固定输出路径设到 `your_absolute_dataset_path/GAIC/metas`。低分辨率图保留在 `images/{train,val,test}`，标注放在对应拆分目录后运行。

   ```bash
   s="$CODE/GAIC/scripts"
   python "$s/run01_gen_mos_meta.py"
   ```

   脚本合并官方 train 和 val 标注，再按图像抽取最终测试集。保留两份 `{train,test}_gaic_*k.json`，在两个任务中使用同一拆分。
2. 每个拆分各运行一次 `python "$s/run02_crop_imgs.py"`。让 `json_path` 指向该拆分的 MOS 清单，`hr_dir` 指向保留拆分层级的 `results_x4/`，`save_dir` 指向同一个 `crops_x4_rotate/`。裁剪脚本支持发布包的 JPEG。
3. **Shift**。将 `run03` 的 `training` 和相应的 `json_path` 设为欲处理的拆分。运行 `python "$s/run03_gen_shift_pair.py"`，训练集使用 `training=True`，测试集使用 `False`。
4. **Zoom-in**。分别将 `run04` 的 `json_path` 指向对应的 MOS 清单，`images_dir` 指向带 `train/val/test` 的 `images/`，`hr_dir` 指向发布的 `results_x4/`，`crop_dir` 指向 `crops_x4_rotate/`，并将 `output_filename_template` 设成对应的 train 或 test 前缀。运行 `python "$s/run04_create_zoomin_pairs.py"`。

配对完成后，回到[总复现指南的第 4 步](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md#4-生成并合并逐对编辑指令)，用共享脚本生成和合并编辑指令。

## 脚本速查

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_gen_mos_meta.py`](scripts/run01_gen_mos_meta.py) | 读取带评分的裁剪标注，规范 MOS 与框信息并按图划分，写入 `{train,test}_gaic_*k.json`。 |
| [`run02_crop_imgs.py`](scripts/run02_crop_imgs.py) | 根据 MOS 元数据从超分原图裁剪候选，写入 `crops_x4_rotate/`。 |
| [`run03_gen_shift_pair.py`](scripts/run03_gen_shift_pair.py) | Shift 分支。配对不同 MOS 的裁剪图，生成训练配对；切换到测试配置后可生成合并 LQ 的测试配对。 |
| [`run04_create_zoomin_pairs.py`](scripts/run04_create_zoomin_pairs.py) | Zoom-in 分支。结合 MOS 元数据、原图及裁剪产物构造大小框对，输出 `{split}_zoomin_*.json`。 |
| [`run05_gen_human_select_eval.py`](scripts/run05_gen_human_select_eval.py) | 可选。根据已选样本清单从含指令的测试元数据导出人工评测子集。 |
| [`run06_keep_only_test_lq.py`](scripts/run06_keep_only_test_lq.py) | 可选。按 MOS 缩减不同 LQ 的测试子集。 |
| [`run07_sample_train_good.py`](scripts/run07_sample_train_good.py) | 可选。从构建后的训练配对中抽取高质量子集。 |

### 脚本衔接

- 原始裁剪评分来自 GAIC 标注，需另外提供。低分辨率图和超分图都保留 `train/val/test`。第 1 步按标注拆分查找 `images/<split>/<id>.jpg`。它把 val 并入 train，再按图抽样，使最终测试集约占 10%，并把剩余测试图并入 train。清单里的图像路径仍保留原来的拆分。
- 第 2 步按第 1 步写入的拆分打开 `results_x4/<split>/<id>.jpg`。按需要运行训练和测试两个拆分。
- 第 4 步从 `images/<split>/` 读取原图尺寸，并检查 `results_x4` 下的同一相对路径。清单中的源图路径就是这个 `<split>/<filename>`。它默认使用测试 MOS 清单并读取 `crops_x4_rotate/`。标注和合并使用共享脚本，并指向该裁剪目录和配对清单。

### 辅助脚本

- 分析与校验：[`analyze_sample_iaa_meta.py`](scripts/analyze_sample_iaa_meta.py)
- 可视化：[`vis_box.py`](scripts/vis_box.py)、[`vis_crops.py`](scripts/vis_crops.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)、[`vis_low_clip_sim.py`](scripts/vis_low_clip_sim.py)、[`vis_low_dinov2_sim.py`](scripts/vis_low_dinov2_sim.py)、[`vis_low_iou.py`](scripts/vis_low_iou.py)、[`vis_low_sam_sim.py`](scripts/vis_low_sam_sim.py)
- 统计：[`statis_mos.py`](scripts/statis_mos.py)、[`statis_ratio.py`](scripts/statis_ratio.py)
- 对照实验：[`compare_sr_dimensions.py`](scripts/compare_sr_dimensions.py)
- 被构建脚本导入的模块：[`utils_rotate.py`](scripts/utils_rotate.py)
