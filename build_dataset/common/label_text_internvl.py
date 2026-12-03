import argparse
import json
import multiprocessing as mp
import os
import random
random.seed(131)
import re
import time
import torch
import torchvision.transforms as T
import yaml

from easydict import EasyDict
from multiprocessing import Process, Queue, Value
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from prompt_label_text import get_zoomin_prompt, get_shift_prompt


# 设置multiprocessing启动方法
if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)


def get_response(model, tokenizer, img_orig, img_crop, prompt):
    pixel_values = torch.cat((img_orig, img_crop), dim=0)
    generation_config = dict(max_new_tokens=1024, do_sample=True)
    response, history = model.chat(
        tokenizer, pixel_values, prompt, generation_config, 
        history=None, return_history=True
    )
    return response


def build_transform(input_size):
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def process_image(image, input_size=448, max_num=12):
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


def get_resolution(resolution, ratio):
    # format: [h, w]
    if resolution == 512:
        resolution_dict = {
            "1x1": [512, 512],
            "7x6_h>w": [592, 512],
            "7x6_h<w": [512, 592],
            "4x3_h>w": [688, 512],
            "4x3_h<w": [512, 688],
            "3x2_h>w": [768, 512],
            "3x2_h<w": [512, 768],
            "16x9_h>w": [912, 512],
            "16x9_h<w": [512, 912],
            "2x1_h>w": [1024, 512],
            "2x1_h<w": [512, 1024],
        }
        return resolution_dict[ratio]
    else:
        raise ValueError(f"Resolution {resolution} not supported")


def parse_filename(filename):
    # {image_name}_x4_{ratio}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg
    pattern = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)\.jpg'
    match = re.match(pattern, filename)
    assert match
    image_name, ratio, x1, y1, x2, y2, mos = match.groups()
    box = [int(x1), int(y1), int(x2), int(y2)]
    return image_name, ratio, box, float(mos)


def calculate_large_box(small_box, img_width, img_height):
    """计算与小box同宽高比的最大box，触及图像边缘且包含small box"""
    left, top, right, bottom = small_box
    box_w = right - left
    box_h = bottom - top
    box_ratio = box_h / box_w
    
    # 计算大box尺寸：选择能放入图像的最大尺寸
    if img_height / box_ratio <= img_width:
        # 高度铺满
        w_large = img_height / box_ratio
        h_large = img_height
    else:
        # 宽度铺满
        w_large = img_width
        h_large = img_width * box_ratio
    
    # 以图像中心为基准定位大box
    x1_large = (img_width - w_large) / 2
    y1_large = (img_height - h_large) / 2
    
    # 调整位置确保包含小box
    if left < x1_large:
        x1_large = left
    elif right > x1_large + w_large:
        x1_large = right - w_large
        
    if top < y1_large:
        y1_large = top
    elif bottom > y1_large + h_large:
        y1_large = bottom - h_large
    
    # 确保在图像范围内
    x1_large = max(0, min(x1_large, img_width - w_large))
    y1_large = max(0, min(y1_large, img_height - h_large))
    
    x2_large = x1_large + w_large
    y2_large = y1_large + h_large
    
    return [int(x1_large), int(y1_large), int(x2_large), int(y2_large)]


def worker_one_sample(model, tokenizer, sample_info, mode, save_dir, orig_dir, crop_dir, resolution, idx_sample, time_start):
    if mode == "shift":
        assert orig_dir is None, f"orig_dir should be None for shift mode, but got {orig_dir}"
        orig_dir = crop_dir

    img_name, ratio, pair_list = sample_info
    num_pairs = len(pair_list)
    for idx_pair in range(num_pairs):
        idx_sample.value += 1
        img_name_1 = os.path.splitext(os.path.basename(pair_list[idx_pair][0]))[0]
        img_name_2 = os.path.splitext(os.path.basename(pair_list[idx_pair][1]))[0]
        save_json = os.path.join(save_dir, img_name, ratio, f"{img_name_1}-{img_name_2}.json")
        os.makedirs(os.path.dirname(save_json), exist_ok=True)
        if os.path.exists(save_json):
            print(f"Skipping {save_json} because it already exists")
            continue

        img_orig_path = os.path.join(orig_dir, pair_list[idx_pair][0])
        img_crop_path = os.path.join(crop_dir, pair_list[idx_pair][1])
        assert os.path.exists(img_orig_path)
        assert os.path.exists(img_crop_path)

        img_orig = Image.open(img_orig_path).convert("RGB")
        img_crop = Image.open(img_crop_path).convert("RGB")

        if mode == "zoomin":
            _, _, box, _ = parse_filename(os.path.basename(img_crop_path))
            box_x4 = [box[0] * 4, box[1] * 4, box[2] * 4, box[3] * 4]
            box_large = calculate_large_box(box_x4, img_orig.width, img_orig.height)
            img_orig = img_orig.crop(box_large)
            prompt = get_zoomin_prompt()
        elif mode == "shift":
            prompt = get_shift_prompt()

        h, w = get_resolution(resolution, ratio)
        img_orig = img_orig.resize((w, h), Image.Resampling.LANCZOS)
        img_crop = img_crop.resize((w, h), Image.Resampling.LANCZOS)
        img_orig = process_image(img_orig).to(torch.bfloat16).cuda()
        img_crop = process_image(img_crop).to(torch.bfloat16).cuda()

        response = get_response(model, tokenizer, img_orig, img_crop, prompt)
        time_spent = time.time() - time_start
        hours = int(time_spent // 3600)
        minutes = int((time_spent % 3600) // 60)
        seconds = int(time_spent % 60)
        time_spent_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        print(f"Time spent: {time_spent_str} " + "=" * 50 + f"[{str(idx_sample.value).zfill(5)}]" + "=" * 50)
        print(f"{pair_list[idx_pair]}")
        print(f"{response}")

        output = {
            "pair": pair_list[idx_pair],
            "text": response,
        }
        with open(save_json, "w") as f:
            json.dump(output, f, indent=4)


def worker_process(gpu_id, samples_queue, model_path, mode, save_dir, orig_dir, crop_dir, resolution, idx_sample, time_start):
    """每个GPU上运行的工作进程"""
    print(f"Worker on GPU {gpu_id} starting...")    
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    
    print(f"Loading model on GPU {gpu_id}...")
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        load_in_8bit=False,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True,
        device_map=device,
    ).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)

    processed_samples = 0    
    while True:
        sample_info = samples_queue.get(timeout=10)
        if sample_info is None:
            break
        worker_one_sample(model, tokenizer, sample_info, mode, save_dir, orig_dir, crop_dir, resolution, idx_sample, time_start)
        processed_samples += 1

    print(f"GPU {gpu_id}: Worker finished. Processed {processed_samples} samples.")


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="cfg_label_text.yaml")
parser.add_argument("--mode", type=str, default=None)
parser.add_argument("--dataset", type=str, default=None)


if __name__ == "__main__":
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))
    if args.mode == "zoomin":
        config = config.zoomin
    elif args.mode == "shift":
        config = config.shift

    cfg_dataset = config[args.dataset]
    orig_dir = cfg_dataset.get("orig_dir", None)
    crop_dir = cfg_dataset.crop_dir
    save_dir = cfg_dataset.save_dir
    meta_paths = cfg_dataset.meta_paths
    os.makedirs(save_dir, exist_ok=True)
    data = {}
    for json_file in meta_paths:
        with open(json_file, "r") as f:
            data.update(json.load(f))
    print(f"Loaded {len(data)} images with multiple ratios")

    model_path = "your_absolute_model_path/VLM/InternVL3_5-30B-A3B"
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} GPUs available")
    resolution = 512

    total_tasks = 0
    for img_name in data:
        for ratio in data[img_name]:
            total_tasks += 1

    print(f"Total tasks: {total_tasks}")
    print(f"Starting multi-GPU processing with {num_gpus} GPUs...")

    start_time = time.time()    
    samples_queue = Queue()    
    idx_sample = Value('i', 0)
    
    processes = []
    for i in range(num_gpus):
        p = Process(target=worker_process, args=(i, samples_queue, model_path, args.mode, save_dir, orig_dir, crop_dir, resolution, idx_sample, start_time))
        p.start()
        processes.append(p)
    
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            samples_queue.put((img_name, ratio, pair_list))

    print(f"Added {total_tasks} tasks to queue")

    for _ in range(num_gpus):
        samples_queue.put(None)

    for p in processes:
        p.join()

    total_time = time.time() - start_time
    print(f"All processes completed in {total_time:.2f} seconds")
    print(f"Average time per task: {total_time/total_tasks:.2f} seconds")
