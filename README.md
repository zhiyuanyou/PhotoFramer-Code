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


## 💪🏻 Training & Inference

### Datasets

We first release the dataset construction scripts in [build_dataset](./build_dataset).

Please note that these scripts are still rough and are mainly intended for users who would like to construct their own training datasets. We will further clean up and reorganize them in future updates.

### Training

We will update this part after we release the training datasets.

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
