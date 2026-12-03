# DL3DV Viewchange 构建

[English](README.md) · [中文](README_ZN.md)

本目录提供从 DL3DV 场景帧构建反向编辑训练图对的脚本。先阅读 [Viewchange 复现指南](../../REPRODUCE_VIEWCHANGE_ZN.md)了解完整流程，再准备下列外部输入，并将脚本路径指向实际数据和产物。

## 构建步骤

从本目录运行 `python scripts/runNN_….py`。编号按处理阶段排列，分支和可选步骤按需求执行；Shell 文件封装同名 Python 入口，运行前先核对其中的路径参数。

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_download_hashes.py`](scripts/run01_download_hashes.py) / [`run01_download_hashes.sh`](scripts/run01_download_hashes.sh) | 列出指定 Hugging Face 子集的场景哈希，生成 `hashes_<subset>.txt`。 |
| [`run02_download.py`](scripts/run02_download.py) / [`run02_download.sh`](scripts/run02_download.sh) | 读取哈希清单，下载并解压场景，输出相机参数及缩小的帧图。 |
| [`run03_dl3dv_format_converter.py`](scripts/run03_dl3dv_format_converter.py) | 可选的本地转换入口。已有场景时读取 `transforms.json` 和帧图，生成 `images_540/`。 |
| [`run04_gen_raw_pairs.py`](scripts/run04_gen_raw_pairs.py) | 读取逐场景构图与 IAA 评分，构造高分与低分候选帧对。 |
| [`run05_filter_vggt.py`](scripts/run05_filter_vggt.py) | 用 VGGT 估计视角间几何重叠，输出逐场景应剔除的图对。 |
| [`run06_gen_pairs_json.py`](scripts/run06_gen_pairs_json.py) | 结合逐场景过滤结果及相机参数，汇总为 `pairs_vggt_*.json`。 |
| [`run07_gen_pairs_reverse.py`](scripts/run07_gen_pairs_reverse.py) | 反向训练分支。交换汇总清单中每对图片的顺序，得到 `[good, poor]`。 |
| [`run08_split_by_scene.py`](scripts/run08_split_by_scene.py) | 按场景拆分训练和测试；测试集按输入帧去重。 |
| [`run09_eval_deqa.py`](scripts/run09_eval_deqa.py) | 对配对图像打 DeQA 分数，生成 `deqa_score.json`。 |
| [`run10_eval_size.py`](scripts/run10_eval_size.py) | 记录配对图像尺寸，生成 `size_score.json`。 |
| [`run11_filter_viewchange_by_scores.py`](scripts/run11_filter_viewchange_by_scores.py) | 按分数和尺寸过滤已有指令的正向 train/test 清单。 |

## 外部输入和步骤衔接

- 获取场景需要相应的 Hugging Face 数据访问权限。下载脚本在处理场景后会清理原始下载目录，因此参数应指向独立的暂存目录。独立转换器适用于已有场景，输出 `images_540/`，与下载脚本生成的 `images_4/` 路径不同。
- 配对需要逐场景 `eval_score.json` 和 `eval_score_iaa.json`。请先准备与选定帧目录对应的评分文件。几何筛选需要 VGGT 代码、GPU，以及放在 `your_absolute_model_path/VGGT/VGGT-1B` 的权重。
- 反向任务走第 7 步。第 8 步默认读取历史反向配对名。反向清单的首项是 good 帧。正向任务可传入第 6 步产物，首项则是 poor 帧。
- 共享标注与合并使用 `viewchange` 或 `viewchange_reverse` 配置，取决于配对方向。第 11 步读取已经合并指令的正向 train/test 清单。第 9、10 步的历史默认配对清单也应改为此次使用的版本。
- 共享入口为 [逐对标注](../../common/label_text.py) 和 [合并指令](../../common/add_instruct_to_meta.py)，分别使用 [标注配置](../../common/cfg_label_text.yaml) 和 [合并配置](../../common/cfg_add_instruct.yaml)。模型推理需要相应的权重与运行环境。

## 辅助脚本

- [`statis_scene_resolution.py`](scripts/statis_scene_resolution.py)：统计场景分辨率及缺失的相机参数。
- [`maintain_delete_scenes.py`](scripts/maintain_delete_scenes.py)：按清单删除场景目录。仅用于独立的数据维护。
- [`analyze_collect_refine_targets.py`](scripts/analyze_collect_refine_targets.py)：从配对清单提取去重的高质量帧，供单独的 refine 实验。
- [`compare_prepare_refined_images.py`](scripts/compare_prepare_refined_images.py)：为对照实验补齐高质量帧对应的图像目录。
- [`vis_sample_viewchange_pairs.py`](scripts/vis_sample_viewchange_pairs.py)：抽样复制已标注图对供人工查看。
- 可视化：[`vis_deqa_bins.py`](scripts/vis_deqa_bins.py)、[`vis_filter_pairs.py`](scripts/vis_filter_pairs.py)、[`vis_pairs.py`](scripts/vis_pairs.py)、[`vis_raw_pairs.py`](scripts/vis_raw_pairs.py)、[`vis_size_bins.py`](scripts/vis_size_bins.py)
- Qwen 对照：[`compare_orig_edit_qwen.py`](scripts/compare_orig_edit_qwen.py)
