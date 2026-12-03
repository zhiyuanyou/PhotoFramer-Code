# PhotoFramer 数据集构建

[English](README.md) · [中文](README_ZN.md)

[Datasets-PhotoFramer](https://huggingface.co/datasets/zhiyuanyou/Datasets-PhotoFramer) 提供构建 **Shift** 和 **Zoom-in** 所需的图像。我们也公开了 **Viewchange** 的数据构建代码和流程说明，供研究复现参考。

**推荐的复现方式**是将 [Shift 和 Zoom-in 复现指南](REPRODUCE_SHIFT_ZOOMIN_ZN.md) 交给 Claude Code、Codex 或 Cursor 之类的代码 agent，让它按 README 下载数据、配置本地路径，并逐步运行构建脚本。

| 指南 | 内容 |
| --- | --- |
| [Shift 和 Zoom-in 复现指南](REPRODUCE_SHIFT_ZOOMIN_ZN.md) · [English](REPRODUCE_SHIFT_ZOOMIN.md) | 下载发布归档和上游标注，生成裁剪图、图像配对和训练清单。 |
| [Viewchange 复现指南](REPRODUCE_VIEWCHANGE_ZN.md) · [English](REPRODUCE_VIEWCHANGE.md) | 从 DL3DV 采样好构图与差构图，使用公开脚本训练反向模型，并将其应用到 Unsplash。 |

## Shift 和 Zoom-in 数据来源

| 数据来源 | 支持的任务 |
| --- | --- |
| [GAIC](shift_zoomin/GAIC/README_ZN.md) | Shift 和 Zoom-in |
| [CPCDataset](shift_zoomin/CPCDataset/README_ZN.md) | Shift 和 Zoom-in |
| [SACD](shift_zoomin/SACD/README_ZN.md) | Zoom-in |
| [CUHKCrop](shift_zoomin/CUHKCrop/README_ZN.md) | Zoom-in |
| [FlickrCrop](shift_zoomin/FlickrCrop/README_ZN.md) | Shift 和 Zoom-in |
| [FLMS](shift_zoomin/FLMS/README_ZN.md) | Zoom-in |

每个数据来源都有用于确定裁剪坐标的 `images.tar`，以及用于实际裁剪的 `results_x4.tar`。`texts.tar` 只用于 HYPIR 生成这些超分图，构建构图数据集时不需要。裁剪或排序标注请从复现指南所列的原始来源获取。图像配对生成后，用[共享标注器](common/label_text.py)和[合并脚本](common/add_instruct_to_meta.py)加入编辑指令。
