# Build the PhotoFramer datasets

[English](README.md) · [中文](README_ZN.md)

[Datasets-PhotoFramer](https://huggingface.co/datasets/zhiyuanyou/Datasets-PhotoFramer) provides the image inputs for building **Shift** and **Zoom-in**. The **Viewchange** code documents the separate research workflow.

| Guide | What it covers |
| --- | --- |
| [Reproduce Shift and Zoom-in](REPRODUCE_SHIFT_ZOOMIN.md) · [中文](REPRODUCE_SHIFT_ZOOMIN_ZN.md) | Download the released archives and upstream annotations, generate crops and image pairs, and build training manifests. |
| [Reproduce Viewchange](REPRODUCE_VIEWCHANGE.md) · [中文](REPRODUCE_VIEWCHANGE_ZN.md) | Sample good and poor views from DL3DV, train a reverse model, and apply it to Unsplash. Research reference. |

## Shift and Zoom-in sources

| Source | Supported tasks |
| --- | --- |
| [GAIC](shift_zoomin/GAIC/README.md) | Shift and Zoom-in |
| [CPCDataset](shift_zoomin/CPCDataset/README.md) | Shift and Zoom-in |
| [SACD](shift_zoomin/SACD/README.md) | Zoom-in |
| [CUHKCrop](shift_zoomin/CUHKCrop/README.md) | Zoom-in |
| [FlickrCrop](shift_zoomin/FlickrCrop/README.md) | Shift and Zoom-in |
| [FLMS](shift_zoomin/FLMS/README.md) | Zoom-in |

Each source has an `images.tar` archive for crop coordinates and a `results_x4.tar` archive for cropping. The optional `texts.tar` contains HYPIR prompts. Get the crop or ranking annotations from the original providers listed in the guide. Use the [shared labeler](common/label_text.py) and [merge script](common/add_instruct_to_meta.py) to add editing instructions to the generated pairs.
