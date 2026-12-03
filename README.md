<div align="center">

  <h1>PhotoFramer: Multi-modal Image Composition Instruction</h1> 

<div>
    <a href="https://zhiyuanyou.github.io/" target="_blank">Zhiyuan You</a>,
    <a href="https://kewang0622.github.io/" target="_blank">Ke Wang</a>,
    <a href="https://sites.google.com/site/hezhangsprinter" target="_blank">He Zhang</a>,
    <a href="https://caixin98.github.io/" target="_blank">Xin Cai</a>,
    <a href="https://www.jasongt.com/" target="_blank">Jinjin Gu</a>,
    <a href="https://tianfan.info/" target="_blank">Tianfan Xue</a><sup>#</sup>,
    <a href="https://xpixel.group/2010/01/20/chaodong.html" target="_blank">Chao Dong</a><sup>#</sup>,
    <a href="https://ztzhang.info/" target="_blank">Zhoutong Zhang</a>
</div>

<div><sup>#</sup>Corresponding author</div>

<div>
  <a href="https://zhiyuanyou.github.io/photoframer/" target="_blank"><strong>Homepage</strong></a> | 
  <a href="https://huggingface.co/zhiyuanyou/PhotoFramer-preview" target="_blank"><strong>Model Weights (preview)</strong></a> | 
  <a href="https://arxiv.org/abs/2512.00993" target="_blank"><strong>Paper</strong></a>
</div>

<h2>Composition Instruction Task Paradigm</h2>
<div style="width: 100%; text-align: center; margin:auto;">
      <img style="width: 85%" src="assets/task.jpg">
</div>

<h2>Composition Instruction Results</h2>
<div style="width: 100%; text-align: center; margin:auto;">
      <img style="width: 85%" src="assets/teaser.jpg">
</div>
</div>


## 🛠️ Setup

- Setup environment. 

```bash
git clone git@github.com:zhiyuanyou/PhotoFramer-Code.git
cd PhotoFramer-Code
conda create -n photoframer python=3.10 -y
conda activate photoframer
pip install -r requirements.txt
pip install flash_attn==2.5.8 --no-build-isolation
```

- Download pretrained Bagel weights from [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT), then arrange the folders as follows.

```
|-- PhotoFramer-Code
  |-- ModelZoo
    |-- BAGEL-7B-MoT
```

- Download pretrained [PhotoFramer-preview](https://huggingface.co/zhiyuanyou/PhotoFramer-preview) weights, then arrange the folders as follows.

```
|-- PhotoFramer-Code
  |-- ModelZoo
    |-- PhotoFramer-preview
```


## 📦 Datasets

See the dataset construction overview in [English](build_dataset/README.md) or [中文](build_dataset/README_ZN.md).

- **Shift and Zoom-in**. Download the image archives from [Datasets-PhotoFramer](https://huggingface.co/datasets/zhiyuanyou/Datasets-PhotoFramer). The [build guide](build_dataset/REPRODUCE_SHIFT_ZOOMIN.md) shows how to obtain the upstream annotations, build image pairs, and generate training instructions.
- **Viewchange**. We release the construction code and a [step-by-step workflow](build_dataset/REPRODUCE_VIEWCHANGE.md) for research and reproduction.

## 💪🏻 Training & Inference

### Training

The training setup requires **at least 8 NVIDIA A100 GPUs**. The [launcher](scripts/finetune_unified.sh) uses one node, one process per GPU, and a single FSDP replica sharded across all selected GPUs.

1. Complete the environment setup above and download the pretrained BAGEL-7B-MoT weights.
2. Build the Shift and Zoom-in training manifests. In [`train_shift_zoomin.yaml`](data/configs/train_shift_zoomin.yaml), set `json_path` to the generated manifests and `img_dir_1` and `img_dir_2` to their image roots. For Shift, set `img_dir_1` to the crop directory. For Zoom-in, set `img_dir_1` to the 4× image root and `img_dir_2` to the target crop directory. Keep each list aligned by dataset.
3. Launch training from the repository root.

   ```bash
   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
     NUM_GPUS=8 \
     DATASET_CONFIG=data/configs/train_shift_zoomin.yaml \
     MODEL_PATH=./ModelZoo/BAGEL-7B-MoT \
     RESULTS_DIR=./results/shift_zoomin \
     bash scripts/finetune_unified.sh
   ```

| Launcher parameter | Default | Purpose |
| --- | --- | --- |
| `NUM_GPUS` | `8` | Sets both the number of local processes and the FSDP shard count. Match it to the number of visible GPUs. |
| `DATASET_CONFIG` | `data/configs/train_shift_zoomin.yaml` | Dataset YAML with the manifests and image roots. |
| `MODEL_PATH` | `ModelZoo/BAGEL-7B-MoT` | Local BAGEL model directory used to load the model configuration and assets. |
| `RESUME_FROM` | `$MODEL_PATH` | Directory containing the EMA weights used for initialization. The launcher starts a fresh fine-tuning run with model weights only. |
| `RESULTS_DIR` | `results/shift_zoomin` | Directory for logs and the saved dataset configuration. |
| `CHECKPOINT_DIR` | `$RESULTS_DIR/checkpoints` | Directory for saved checkpoints. |
| `MASTER_PORT` | `29500` | Local rendezvous port. Change it if another job uses the same port. |
| `LR` | `2e-5` | Learning rate. |
| `NUM_WORKERS` | `4` | DataLoader workers per process. |

The launcher saves a checkpoint at step 10 and then every 500 steps.

### Inference

```
# Args: <config.yaml> <shard_id> <total_shards> <gpu_id>

sh scripts/infer.sh test_images/configs/test_local.yaml 0 1 0
```

- The results of the three tasks are saved in `test_images/results/shift`, `test_images/results/zoomin`, and `test_images/results/viewchange/`, respectively. 

- Under each directory, there are three types of files, _i.e._, `*_orig.jpg` (original image), `*_edit.jpg` (editted image, _i.e._, good-composition example), and `*_reason.txt` (text instruction).

- Try `tools/vis_results_load.html` to better view the results. 


## 🤝 Acknowledgement

This work is based on [Bagel](https://github.com/ByteDance-Seed/Bagel). Sincerely thanks for this awesome work.


## ⭐️ Citation

If you find our work useful for your research and applications, please cite using the BibTeX:

```bibtex
@inproceedings{photoframer,
    title={PhotoFramer: Multi-modal Image Composition Instruction},
    author={You, Zhiyuan and Wang, Ke and Zhang, He and Cai, Xin and Gu, Jinjin and Xue, Tianfan and Dong, Chao and Zhang, Zhoutong},
    booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition},
    year={2026}
}
```
