# Unsplash Viewchange 构建

本目录提供将反向模型应用到 Unsplash、生成正向编辑训练图对的脚本。先阅读 [Viewchange 复现指南](../../REPRODUCE_VIEWCHANGE_ZN.md)了解完整流程，再准备下列外部输入，并将脚本路径指向实际数据和产物。

## 构建步骤

从本目录运行 `python scripts/runNN_….py`。编号按处理阶段排列，分支和可选步骤按需求执行；Shell 文件封装同名 Python 入口，运行前先核对其中的路径参数。

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_download_dataset.py`](scripts/run01_download_dataset.py) | 从 Unsplash 元数据读取图像 URL，下载到按尺寸命名的目录。 |
| [`run02_filter_viewnum.py`](scripts/run02_filter_viewnum.py) | 可选。从浏览量元数据抽出候选子集，输出独立目录。 |
| [`run03_filter_art.py`](scripts/run03_filter_art.py) | 用元数据关键词标记艺术类图像，导出 `filter_art.json`。 |
| [`run04_eval_deqa.py`](scripts/run04_eval_deqa.py) | 计算候选原图的 DeQA 分数。 |
| [`run05_eval_size.py`](scripts/run05_eval_size.py) | 记录候选原图尺寸。 |
| [`run06_gen_dist_meta.py`](scripts/run06_gen_dist_meta.py) | 按原图宽高比生成待反向推理的 `test_dist_*.json`。 |
| [`run07_gen_pair_meta.py`](scripts/run07_gen_pair_meta.py) | 结合清单和实际反向生成图，输出 `pairs_*.json`。 |
| [`run08_filter_pairs_by_scores.py`](scripts/run08_filter_pairs_by_scores.py) | 根据 DeQA、尺寸、构图评分及艺术类标记过滤配对。 |
| [`run09_split_pairs.py`](scripts/run09_split_pairs.py) | 把过滤后的候选配对拆为训练和测试清单。 |
| [`run10_label_text.py`](scripts/run10_label_text.py) | 可选辅助入口。用本地 Qwen2.5-VL 生成逐图 TXT 描述。 |
| [`run11_filter_vggt.py`](scripts/run11_filter_vggt.py) | 用 VGGT 从带指令的配对中找出几何重叠不足、应剔除的视角对。 |
| [`run12_gen_meta_filter_vggt.py`](scripts/run12_gen_meta_filter_vggt.py) | 将 VGGT 排除清单应用到已有指令清单。 |
| [`run13_convert_to_ir_json.py`](scripts/run13_convert_to_ir_json.py) | 可选的格式转换。将非 IR 清单图片引用改为 IR 约定。 |
| [`run14_sample_train_good.py`](scripts/run14_sample_train_good.py) | 可选。抽取高质量训练子集。 |
| [`run15_gen_human_select_eval.py`](scripts/run15_gen_human_select_eval.py) | 可选。按人工选择清单导出测试子集。 |

## 外部输入和步骤衔接

- 外部输入是 Unsplash 图像及 `contents/` 中的 TSV 格式元数据。浏览量过滤输出独立目录，后续脚本仍默认读 `images_1024/`。使用浏览量子集时把评分及候选清单输入指向同一个子集。
- 第 6 步与第 7 步之间需用反向编辑模型生成实际图片。第 8 步还需要外部构图评分 `composition_score.json`，以及尺寸、DeQA 和艺术类标记。清单文件名中的样本数应按实际产物更新。
- 训练用逐对指令由共享标注器生成，再用共享脚本合并到配对清单。第 11 步读取非 IR 版本，第 12 步还需要同批次的 IR 指令清单。第 13 步可从适配的非 IR 版本生成 IR 清单；当前默认输入是历史 VGGT 结果。若用它准备第 12 步的输入，先将输入和输出配置改为同一批次的完整指令清单。
- 人工评测子集需要额外提供已选图片清单。
- 反向编辑使用仓库的 [推理入口](../../../eval/composition/gen_images_gedit.py) 与 [Unsplash 的示例配置](../../../data/configs/test_view_reverse_unsplash.yaml)。将配置的元数据、图片和输出目录设置为此次运行路径。
- 共享入口为 [逐对标注](../../common/label_text.py) 和 [合并指令](../../common/add_instruct_to_meta.py)，分别使用 [标注配置](../../common/cfg_label_text.yaml) 和 [合并配置](../../common/cfg_add_instruct.yaml)。模型推理需要相应的权重与运行环境。

## 辅助脚本

- 可视化：[`vis_comp_bins.py`](scripts/vis_comp_bins.py)、[`vis_deqa_bins.py`](scripts/vis_deqa_bins.py)、[`vis_lq_reverse.py`](scripts/vis_lq_reverse.py)、[`vis_size_bins.py`](scripts/vis_size_bins.py)、[`vis_vggt_filtered_pairs.py`](scripts/vis_vggt_filtered_pairs.py)
