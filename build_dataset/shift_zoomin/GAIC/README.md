# GAIC 数据集构建

## 输入和运行顺序

原图和超分图分别来自 `Datasets-PhotoFramer/GAIC/images/` 与 `results_x4/`。当前数据包中的 `texts/` 是逐图文本。训练指令是下游以图对为单位生成的 JSON。原始标注以及新生成的 `metas/` 和裁剪目录需另行指定。

从本目录运行 `python scripts/runNN_….py`。编号按处理阶段排列；有分支时只运行所需分支。脚本保留历史服务器路径及按样本数命名的默认清单。运行前应将输入、输出目录和清单名对齐到本次实际产物。含相对路径的脚本按运行时的工作目录解析。使用本地模型的步骤需要对应权重与 GPU，使用 API 的步骤需要配置服务和凭据。

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_gen_mos_meta.py`](scripts/run01_gen_mos_meta.py) | 读取评分类裁剪标注，规范 MOS 与框信息并按图划分，写入 `{train,test}_gaic_*k.json`。 |
| [`run02_crop_imgs.py`](scripts/run02_crop_imgs.py) | 根据 MOS 元数据从超分原图裁剪候选，写入 `crops_x4_rotate/`。 |
| [`run03_gen_shift_pair.py`](scripts/run03_gen_shift_pair.py) | Shift 分支。配对不同 MOS 的裁剪图，生成训练配对；切换到测试配置后可生成合并 LQ 的测试配对。 |
| [`run04_label_shift_text.py`](scripts/run04_label_shift_text.py) | 可选的 Shift 标注入口。用本地 Qwen2.5-VL 生成逐对指令 JSON。 |
| [`run05_create_zoomin_pairs.py`](scripts/run05_create_zoomin_pairs.py) | Zoom-in 分支。结合 MOS 元数据、原图及裁剪产物构造大小框对，输出 `{split}_zoomin_*.json`。 |
| [`run06_label_zoomin_text.py`](scripts/run06_label_zoomin_text.py) | 可选的 Zoom-in 标注入口。用本地 Qwen2.5-VL 生成逐对指令 JSON。 |
| [`run07_gen_human_select_eval.py`](scripts/run07_gen_human_select_eval.py) | 可选。根据已选样本清单从含指令的测试元数据导出人工评测子集。 |
| [`run08_keep_only_test_lq.py`](scripts/run08_keep_only_test_lq.py) | 可选。按 MOS 缩减不同 LQ 的测试子集。 |
| [`run09_sample_train_good.py`](scripts/run09_sample_train_good.py) | 可选。从构建后的训练配对中抽取高质量子集。 |

## 脚本衔接

- 原始裁剪评分来自 GAIC 标注，需另外提供。当前图像按 `train/val/test` 分目录，第 1 步的旧图像查找路径没有拆分目录层级，需按标注对应关系核对路径。第 1 步把 val 并入 train，再按图抽样，使最终测试集约占 10%，并把剩余测试图并入 train。
- 第 2 步历史默认从 `SR/results_x4_png` 读取 PNG。当前数据包的 `results_x4` 使用 JPG，将 `hr_dir` 改为发布数据的 `results_x4` 即可，脚本会查找 JPG。按需要运行训练和测试两个拆分。
- 第 5 步也用平铺路径读取原图尺寸。它默认使用测试 MOS 清单并读取 `crops_x4_rotate/`。第 6 步有旧的 `crops_x4/`、`*_zoomin_pairs_*.json` 和 `instruct_texts/` 默认值。标注和合并前，让路径分别指向实际裁剪目录、配对清单及指令输出目录。
- 也可使用 [共享标注脚本](../../common/label_text.py) 生成逐对指令。先将 [标注配置](../../common/cfg_label_text.yaml) 和 [合并配置](../../common/cfg_add_instruct.yaml) 中的图像、配对清单、指令目录及输出清单指向本次产物。指令生成后，按需对 train 或 test 运行合并。例如从本目录合并 Zoom-in 训练清单：

```sh
python ../../common/add_instruct_to_meta.py --config ../../common/cfg_add_instruct.yaml --mode zoomin --dataset GAIC --split train
```

## 辅助脚本

- 分析与校验：[`analyze_sample_iaa_meta.py`](scripts/analyze_sample_iaa_meta.py)
- 可视化：[`vis_box.py`](scripts/vis_box.py)、[`vis_crops.py`](scripts/vis_crops.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)、[`vis_low_clip_sim.py`](scripts/vis_low_clip_sim.py)、[`vis_low_dinov2_sim.py`](scripts/vis_low_dinov2_sim.py)、[`vis_low_iou.py`](scripts/vis_low_iou.py)、[`vis_low_sam_sim.py`](scripts/vis_low_sam_sim.py)
- 统计：[`statis_mos.py`](scripts/statis_mos.py)、[`statis_ratio.py`](scripts/statis_ratio.py)
- 对照实验：[`compare_sr_dimensions.py`](scripts/compare_sr_dimensions.py)
- 被构建脚本导入的模块：[`utils_rotate.py`](scripts/utils_rotate.py)
