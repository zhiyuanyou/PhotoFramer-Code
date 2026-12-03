# Viewchange 数据构建

[English](REPRODUCE_VIEWCHANGE.md) · [中文](REPRODUCE_VIEWCHANGE_ZN.md) · [总览](README_ZN.md)

我们公开了 [Viewchange 数据构建脚本](viewchange/)，并在本文中记录完整流程，便于研究者准备原始数据和模型权重后复现。先用 DL3DV 同一场景中的好构图与差构图训练反向模型，再将该模型用于构图良好的 Unsplash 照片，生成差构图视图，供正向训练使用。

训练与标注代码都把清单中 `pair[0]` 当输入、`pair[1]` 当目标。交换两项会改变学习方向。可在 [训练数据加载器](../data/composition_datasets/interleave_t2i_dataset.py) 中核对。

| 数据来源 | 用法 | 清单中的输入与目标 |
| --- | --- | --- |
| DL3DV 同场景真实帧 | 训练反向模型，使构图变差 | `[真实 good, 真实 poor]` |
| Unsplash 好构图与反向模型生成图 | 训练正向模型，改善构图 | `[生成 poor, 原始 good]` |

## 1. 从 DL3DV 构建反向训练数据

1. 按 [DL3DV 说明](viewchange/DL3DV/README_ZN.md) 准备场景帧、`transforms.json`、逐帧构图分数 `eval_score.json` 和 IAA 分数 `eval_score_iaa.json`。配对脚本使用 `<scene>/images_4/`，使用独立转换器时须对齐帧目录和标注里的文件名。VGGT 权重放在 `your_absolute_model_path/VGGT/VGGT-1B`。
2. [候选采样](viewchange/DL3DV/scripts/run04_gen_raw_pairs.py) 对构图分与 IAA 分取平均，在同一场景选择高低分帧，并排除间隔过近的同组帧。[VGGT](viewchange/DL3DV/scripts/run05_filter_vggt.py) 输出重叠不足的排除清单。[汇总](viewchange/DL3DV/scripts/run06_gen_pairs_json.py) 从候选中去掉这些图对，输出 `[poor, good]`。
3. [交换图对](viewchange/DL3DV/scripts/run07_gen_pairs_reverse.py) 得到 `[good, poor]`，再用 [按场景划分](viewchange/DL3DV/scripts/run08_split_by_scene.py) 生成 train/test，避免同一场景横跨两个集合。测试集按场景和宽高比分组，对同一输入 good 帧只保留一个目标。两步都支持指定输入和输出，直接使用上一步的实际文件名。
4. 用 [共享标注器](common/label_text.py) 的 `viewchange_reverse` 模式生成图对指令，再用 [共享合并器](common/add_instruct_to_meta.py) 按拆分写出 `{"pair": [good, poor], "text": ...}`。在 [标注配置](common/cfg_label_text.yaml) 和 [合并配置](common/cfg_add_instruct.yaml) 中，使 DL3DV 条目引用第 3 步实际产物及同一个指令目录。
5. 将 [反向训练配置](../data/configs/train_view_reverse.yaml) 的 `json_path` 指向合并后的训练清单，`img_dir_1` 指向场景目录。从仓库根目录运行 [反向训练入口](../scripts/finetune_view_reverse.sh)，得到供下一阶段使用的 checkpoint。训练脚本中的 GPU 数量、模型目录和输出目录按环境设置。

DL3DV 的正向评分筛选是单独的用途。生成本流程的反向 checkpoint 时，使用第 4 步的反向指令清单。

## 2. 在 Unsplash 上生成正向训练数据

1. 按 [Unsplash 说明](viewchange/Unsplash/README_ZN.md) 准备原图和元数据。用 [候选清单](viewchange/Unsplash/scripts/run06_gen_dist_meta.py) 记录原图路径及宽高比，条目格式为 `{"pair": [good, null], "text": null}`。
2. 在 [反向推理配置](../data/configs/test_view_reverse_unsplash.yaml) 中设置 `json_paths`、`orig_dirs` 和 `output_dirs`。将 `model_path` 指向 DL3DV 阶段产出的 checkpoint，将 `pretrained_path` 指向基础模型；读取 EMA 时 checkpoint 中需要有 `ema.safetensors`。从仓库根目录调用 [推理入口](../eval/composition/gen_images_gedit.py)：

   ```sh
   python eval/composition/gen_images_gedit.py --config_file data/configs/test_view_reverse_unsplash.yaml
   ```

   推理对原图应用降低构图质量的指令，写出 `<原图名>_edit.jpg`（poor）和 `<原图名>_orig.jpg`（推理尺寸下的 good）。
3. 用 [配对脚本](viewchange/Unsplash/scripts/run07_gen_pair_meta.py) 的 `--input`、`--edit-dir` 和 `--output` 指向推理清单、输出图像目录和新清单。它写出 `[生成 poor, 原始 good]`，并兼容历史推理文件名。使用 [评分过滤](viewchange/Unsplash/scripts/run08_filter_pairs_by_scores.py) 读取与原图文件名对应的 DeQA、尺寸、构图分和艺术类标记，再用 [拆分脚本](viewchange/Unsplash/scripts/run09_split_pairs.py) 生成 train/test。
4. 用共享标注器的 `viewchange` 模式标注第 3 步的拆分清单，再用共享合并器写回指令。这一步的 `pair[0]` 是推理目录中的 `<原图名>_edit.jpg`，`pair[1]` 仍是 Unsplash 原图文件名。把 `img_dir_1` 设为本次推理输出目录，`img_dir_2` 设为原始 Unsplash 图片目录，`meta_paths` 设为第 3 步的 train/test 清单。[标注配置](common/cfg_label_text.yaml) 里现成的 `viewchange.Unsplash` 把两个目录都指到推理输出，清单名含 `filter_ir`。那是第 12 步把 `pair[1]` 改成同一推理目录中的 `<原图名>_orig.jpg` 之后的设置，第 4 步不要沿用。Unsplash 自带的单图描述脚本输出 TXT，可用于查看图片描述。
5. 按需要进行 VGGT 与 IR 后处理。[VGGT](viewchange/Unsplash/scripts/run11_filter_vggt.py) 读取 `your_absolute_model_path/VGGT/VGGT-1B`，对同一推理目录的 `_edit.jpg` 和 `_orig.jpg` 计算重叠，输出**应剔除**的图对。[IR 清单转换](viewchange/Unsplash/scripts/run12_convert_to_ir_json.py) 只改引用，将目标文件名换成对应的 `_orig.jpg`。转换之后两个文件都在推理目录，此时 `img_dir_1` 和 `img_dir_2` 都指向该目录。需要恢复或增强像素的图像版本须提前准备。[VGGT 应用脚本](viewchange/Unsplash/scripts/run13_gen_meta_filter_vggt.py) 将排除清单应用到同一批次、已经换成 `_orig.jpg` 或仍使用原图文件名的指令清单。调整 [正向训练配置](../data/configs/train_shift_zoomin_view.yaml) 的图像根目录和元数据路径，指向实际保留的图对。
