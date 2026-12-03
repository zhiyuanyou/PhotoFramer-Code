# CUHKCrop 数据集构建

## 输入和运行顺序

原图和超分图分别来自 `Datasets-PhotoFramer/CUHKCrop/images/` 与 `results_x4/`。当前数据包中的 `texts/` 是逐图文本。训练指令是下游以图对为单位生成的 JSON。原始标注以及新生成的 `metas/` 和裁剪目录需另行指定。

从本目录运行 `python scripts/runNN_….py`。编号按处理阶段排列；有分支时只运行所需分支。脚本保留历史服务器路径及按样本数命名的默认清单。运行前应将输入、输出目录和清单名对齐到本次实际产物。含相对路径的脚本按运行时的工作目录解析。使用本地模型的步骤需要对应权重与 GPU，使用 API 的步骤需要配置服务和凭据。

| 脚本 | 输入与产物 |
| --- | --- |
| [`run01_parse_crop_txt.py`](scripts/run01_parse_crop_txt.py) | 从 `Cropping parameters.txt` 提取图片类别和裁剪框，输出 `cuhk_crop_with_class.json`。 |
| [`run02_create_image_box_pairs.py`](scripts/run02_create_image_box_pairs.py) | 按图片尺寸推导同宽高比的大框，筛选小框面积低于大框 50% 的候选，输出 `boxes_zoomin_small0.5_*.json`。 |
| [`run03_crop_imgs.py`](scripts/run03_crop_imgs.py) | 读取候选框，从超分原图裁剪小框，写入 `crops_x4/`。 |
| [`run04_create_zoomin_pairs.py`](scripts/run04_create_zoomin_pairs.py) | 扫描实际裁出的图片，按原图及宽高比分组，导出 `train_zoomin_*.json`。 |
| [`run05_label_zoomin_text.py`](scripts/run05_label_zoomin_text.py) | 可选的标注入口。读取配对清单，生成逐对指令 JSON。 |

## 脚本衔接

- 第 2 步的历史默认输入是 `metas/boxes_cuhkcrop.json`。将其指向第 1 步的 `cuhk_crop_with_class.json`。第 3 步应读取第 2 步实际写出的文件。
- 第 5 步仍预设 `train_zoomin_pairs_51.json`，应改用第 4 步的实际清单。标注使用 OpenAI 兼容服务，也可以改用下方的共享标注脚本。
- 也可使用 [共享标注脚本](../../common/label_text.py) 生成逐对指令。先将 [标注配置](../../common/cfg_label_text.yaml) 和 [合并配置](../../common/cfg_add_instruct.yaml) 中的图像、配对清单、指令目录及输出清单指向本次产物。指令生成后，按需对 train 或 test 运行合并。例如从本目录合并 Zoom-in 训练清单：

```sh
python ../../common/add_instruct_to_meta.py --config ../../common/cfg_add_instruct.yaml --mode zoomin --dataset CUHKCrop --split train
```

## 辅助脚本

- 可视化：[`vis_crops.py`](scripts/vis_crops.py)、[`vis_large_small_pairs.py`](scripts/vis_large_small_pairs.py)
