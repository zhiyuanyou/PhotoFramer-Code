import argparse
import base64
import json
import multiprocessing as mp
import os
import random
random.seed(131)
import re
import time
import torch
import glob

from io import BytesIO
from multiprocessing import Process, Queue, Value
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


prompt = (
    "The first image and the second image are two images of the same scene. "
    "Determine which image has a better composition. "
    "First, output \"First\" or \"Second\" to indicate the image with a better composition. "
    "Then, provide specific and detailed reasons for the decision. "
    "Keep the paragraph concise and under 100 words."
)

# 设置multiprocessing启动方法
if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)


def get_response(model, processor, img_orig, img_edit, prompt):
    img_orig_url = encode_image_from_pil(img_orig)
    img_edit_url = encode_image_from_pil(img_edit)

    messages=[
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are an expert in image composition."}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image": img_orig_url,
                },
                {
                    "type": "image_url", 
                    "image": img_edit_url,
                },
                {"type": "text", "text": prompt},
            ],
        },
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=512, temperature=0.5)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    return output_text


def encode_image_from_pil(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    url = f"data:image/png;base64,{b64}"
    return url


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


def worker_one_sample(model, processor, sample_info, save_dir, resolution, idx_sample, time_start):
    orig_path, edit_path = sample_info

    idx_sample.value += 1
    img_name_1 = os.path.splitext(os.path.basename(orig_path))[0]
    img_name_2 = os.path.splitext(os.path.basename(edit_path))[0]
    save_json = os.path.join(save_dir, f"{img_name_1}-{img_name_2}.json")
    os.makedirs(os.path.dirname(save_json), exist_ok=True)
    if os.path.exists(save_json):
        print(f"Skipping {save_json} because it already exists")
        return

    assert os.path.exists(orig_path)
    assert os.path.exists(edit_path)

    img_orig = Image.open(orig_path).convert("RGB")
    img_edit = Image.open(edit_path).convert("RGB")

    h, w = get_resolution(resolution, "16x9_h<w")
    img_orig = img_orig.resize((w, h), Image.Resampling.LANCZOS)
    img_edit = img_edit.resize((w, h), Image.Resampling.LANCZOS)

    response = get_response(model, processor, img_orig, img_edit, prompt)
    time_spent = time.time() - time_start
    hours = int(time_spent // 3600)
    minutes = int((time_spent % 3600) // 60)
    seconds = int(time_spent % 60)
    time_spent_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    print(f"Time spent: {time_spent_str} " + "=" * 50 + f"[{str(idx_sample.value).zfill(5)}]" + "=" * 50)
    print(f"{orig_path} {edit_path}")
    print(f"{response}")

    output = {
        "orig_path": orig_path,
        "edit_path": edit_path,
        "text": response,
    }
    with open(save_json, "w") as f:
        json.dump(output, f, indent=4)


def worker_process(gpu_id, samples_queue, model_path, save_dir, resolution, idx_sample, time_start):
    """每个GPU上运行的工作进程"""
    print(f"Worker on GPU {gpu_id} starting...")    
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    
    print(f"Loading model on GPU {gpu_id}...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        device_map=device,
        trust_remote_code=True
    )

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    processed_samples = 0    
    while True:
        sample_info = samples_queue.get(timeout=10)
        if sample_info is None:
            break
        worker_one_sample(model, processor, sample_info, save_dir, resolution, idx_sample, time_start)
        processed_samples += 1

    print(f"GPU {gpu_id}: Worker finished. Processed {processed_samples} samples.")


if __name__ == "__main__":
    save_dir = "your_absolute_dataset_path/DL3DV/compare_orig_edit_qwen_reverse"
    os.makedirs(save_dir, exist_ok=True)

    root_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg_refine"
    orig_paths = sorted(glob.glob(os.path.join(root_dir, "*_orig.jpg")))
    edit_paths = sorted(glob.glob(os.path.join(root_dir, "*_edit.jpg")))
    text_paths = sorted(glob.glob(os.path.join(root_dir, "*_reason.txt")))
    assert len(orig_paths) == len(edit_paths) == len(text_paths)

    model_path = "your_absolute_model_path/VLM/Qwen2.5-VL-32B-Instruct"
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} GPUs available")
    resolution = 512

    total_tasks = 0
    for orig_path, edit_path, text_path in zip(orig_paths, edit_paths, text_paths):
        total_tasks += 1

    print(f"Total tasks: {total_tasks}")
    print(f"Starting multi-GPU processing with {num_gpus} GPUs...")

    start_time = time.time()    
    samples_queue = Queue()    
    idx_sample = Value('i', 0)
    
    processes = []
    for i in range(num_gpus):
        p = Process(target=worker_process, args=(i, samples_queue, model_path, save_dir, resolution, idx_sample, start_time))
        p.start()
        processes.append(p)

    for orig_path, edit_path, text_path in zip(orig_paths, edit_paths, text_paths):
        orig_name = os.path.splitext(os.path.basename(orig_path))[0].replace("_orig", "")
        edit_name = os.path.splitext(os.path.basename(edit_path))[0].replace("_edit", "")
        text_name = os.path.splitext(os.path.basename(text_path))[0].replace("_reason", "")
        assert orig_name == edit_name == text_name
        samples_queue.put((orig_path, edit_path))

    print(f"Added {total_tasks} tasks to queue")

    for _ in range(num_gpus):
        samples_queue.put(None)

    for p in processes:
        p.join()

    total_time = time.time() - start_time
    print(f"All processes completed in {total_time:.2f} seconds")
    print(f"Average time per task: {total_time/total_tasks:.2f} seconds")
