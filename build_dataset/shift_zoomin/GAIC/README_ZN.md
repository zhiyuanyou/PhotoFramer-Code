# GAIC 数据集构建

[English](README.md) · [中文](README_ZN.md)

先按[总复现指南](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md)的第 1、2 步下载发布归档与原始标注，设置 `CODE`、`DATA` 和各脚本路径。以下命令从仓库根目录运行。

## 生成裁剪图和配对清单

1. 将 `run01` 的 `root_dir` 设为父目录 `$DATA`，将脚本中的固定输出路径设到 `$DATA/GAIC/metas`。准备好平铺的低分辨率图像目录和按拆分组织的标注后运行。

   ```bash
   s="$CODE/GAIC/scripts"
   python "$s/run01_gen_mos_meta.py"
   ```

   脚本合并官方 train 和 val 标注，再按图像抽取最终测试集。保留两份 `{train,test}_gaic_*k.json`，在两个任务中使用同一拆分。
2. 每个拆分各运行一次 `python "$s/run02_crop_imgs.py"`。让 `json_path` 指向该拆分的 MOS 清单，`hr_dir` 指向保留拆分层级的 `results_x4/`，`save_dir` 指向同一个 `crops_x4_rotate/`。裁剪脚本支持发布包的 JPEG。
3. **Shift**。将 `run03` 的 `training` 和相应的 `json_path` 设为欲处理的拆分。运行 `python "$s/run03_gen_shift_pair.py"`，训练集使用 `training=True`，测试集使用 `False`。
4. **Zoom-in**。分别将 `run05` 的 `json_path` 指向对应的 MOS 清单，`images_dir` 指向平铺的低分辨率图，`crop_dir` 指向 `crops_x4_rotate/`，并将 `output_filename_template` 设成对应的 train 或 test 前缀。运行 `python "$s/run05_create_zoomin_pairs.py"`。

配对完成后，回到[总复现指南的第 4 步](../../REPRODUCE_SHIFT_ZOOMIN_ZN.md#4-生成并合并逐对编辑指令)，用共享脚本生成和合并编辑指令。

## 脚本速查

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_gen_mos_meta.py`](scripts/run01_gen_mos_meta.py) | 读取带评分的裁剪标注，规范 MOS 与框信息并按图划分，写入 `{train,test}_gaic_*k.json`。 |
| [`run02_crop_imgs.py`](scripts/run02_crop_imgs.py) | 根据 MOS 元数据从超分原图裁剪候选，写入 `crops_x4_rotate/`。 |
| [`run03_gen_shift_pair.py`](scripts/run03_gen_shift_pair.py) | Shift 分支。配对不同 MOS 的裁剪图，生成训练配对；切换到测试配置后可生成合并 LQ 的测试配对。 |
| [`run04_label_shift_text.py`](scripts/run04_label_shift_text.py) | 可选的 Shift 标注入口。用本地 Qwen2.5-VL 生成逐对指令 JSON。 |
| [`run05_create_zoomin_pairs.py`](scripts/run05_create_zoomin_pairs.py) | Zoom-in 分支。结合 MOS 元数据、原图及裁剪产物构造大小框对，输出 `{split}_zoomin_*.json`。 |
| [`run06_label_zoomin_text.py`](scripts/run06_label_zoomin_text.py) | 可选的 Zoom-in 标注入口。用本地 Qwen2.5-VL 生成逐对指令 JSON。 |
| [`run07_gen_human_select_eval.py`](scripts/run07_gen_human_select_eval.py) | 可选。根据已选样本清单从含指令的测试元数据导出人工评测子集。 |
| [`run08_keep_only_test_lq.py`](scripts/run08_keep_only_test_lq.py) | 可选。按 MOS 缩减不同 LQ 的测试子集。 |
| [`run09_sample_train_good.py`](scripts/run09_sample_train_good.py) | 可选。从构建后的训练配对中抽取高质量子集。 |

### 脚本衔接

- 原始裁剪评分来自 GAIC 标注，需另外提供。当前图像按 `train/val/test` 分目录，第 1 步的旧图像查找路径没有拆分目录层级，需按标注对应关系核对路径。第 1 步把 val 并入 train，再按图抽样，使最终测试集约占 10%，并把剩余测试图并入 train。
- 第 2 步历史默认从 `SR/results_x4_png` 读取 PNG。当前数据包的 `results_x4` 使用 JPG，将 `hr_dir` 改为发布数据的 `results_x4` 即可，脚本会查找 JPG。按需要运行训练和测试两个拆分。
- 第 5 步也用平铺路径读取原图尺寸。它默认使用测试 MOS 清单并读取 `crops_x4_rotate/`。第 6 步有旧的 `crops_x4/`、`*_zoomin_pairs_*.json` 和 `instruct_texts/` 默认值。标注和合并前，让路径分别指向实际裁剪目录、配对清单及指令输出目录。

### 辅助脚本

- 分析与校验：[`analyze_sample_iaa_meta.py`](scripts/analyze_sample_iaa_meta.py)
- 可视化：[`vis_box.py`](scripts/vis_box.py)、[`vis_crops.py`](scripts/vis_crops.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)、[`vis_low_clip_sim.py`](scripts/vis_low_clip_sim.py)、[`vis_low_dinov2_sim.py`](scripts/vis_low_dinov2_sim.py)、[`vis_low_iou.py`](scripts/vis_low_iou.py)、[`vis_low_sam_sim.py`](scripts/vis_low_sam_sim.py)
- 统计：[`statis_mos.py`](scripts/statis_mos.py)、[`statis_ratio.py`](scripts/statis_ratio.py)
- 对照实验：[`compare_sr_dimensions.py`](scripts/compare_sr_dimensions.py)
- 被构建脚本导入的模块：[`utils_rotate.py`](scripts/utils_rotate.py)
