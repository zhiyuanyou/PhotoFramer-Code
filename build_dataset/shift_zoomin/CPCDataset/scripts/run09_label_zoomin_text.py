import base64
import json
import multiprocessing as mp
import os
import re
import time
import torch

from io import BytesIO
from multiprocessing import Process, Queue, Value, Lock
from PIL import Image
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor


# 设置multiprocessing启动方法
if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)


base_prompt = (
    "The first image is a large image. "
    "The second image is a reframed version of it, showing improved composition and aesthetics. "
    "Write a paragraph describing how to change the framing of the large image to enhance the composition. "
    "Provide specific and detailed reasons for the change. "
    "Assume only the large image is given. "
    "Do not refer to \"first\" or \"second\" image. "
    "Keep the paragraph concise and under 100 words."
)

"""
# Examples:
# (
#     "To enhance the composition, zoom in to tightly frame the lighthouse and the surrounding greenery on the slope. "
#     "Exclude the tall metal pole on the right and the construction equipment at the bottom, as they distract from the subject. "
#     "Center the lighthouse slightly off to the right to follow the rule of thirds, while preserving the diagonal flow of the hill to maintain depth and visual interest. "
#     "This crop draws focus to the architectural and natural elements, creating a cleaner, more balanced, and aesthetically pleasing image."
# ),
# (
#     "Zoom in to center the clock tower and upper rooflines while excluding the distracting overhead wires and transformer elements on the far left and right. "
#     "This crop emphasizes the contrast between the geometric structure of the building and the soft arc of the rainbow in the background. "
#     "Keeping the tower slightly off-center aligns with the rule of thirds, and tightening the frame draws the viewer's eye directly to the clock and the atmospheric lighting. "
#     "The simplified composition enhances visual clarity and highlights the harmony between industrial architecture and natural phenomena."
# ),
"""

examples = [
    (
        "Zoom in to center the clock tower and upper rooflines while excluding the distracting overhead wires and transformer elements on the far left and right. "
        "This crop emphasizes the contrast between the geometric structure of the building and the soft arc of the rainbow in the background. "
        "Keeping the tower slightly off-center aligns with the rule of thirds, and tightening the frame draws the viewer's eye directly to the clock and the atmospheric lighting. "
        "The simplified composition enhances visual clarity and highlights the harmony between industrial architecture and natural phenomena."
    ),
    (
        "Framing closer around the lighthouse and its surrounding greenery enhances visual focus and eliminates distractions. "
        "Removing the tall pole on the right and the construction equipment below helps declutter the frame. "
        "Placing the lighthouse slightly to the right aligns with the rule of thirds, while the diagonal slope of the hill adds depth and directional flow. "
        "This refined framing highlights the harmony between the man-made structure and the natural setting, resulting in a cleaner, more balanced, and visually compelling composition."
    ),
]

prompt = base_prompt + "\n\n" + "Two examples are given for reference:\n" + "\n".join(examples)


def get_response(model, processor, img_orig, img_crop, prompt):
    img_orig_url = encode_image_from_pil(img_orig)
    img_crop_url = encode_image_from_pil(img_crop)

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
                    "image": img_crop_url,
                },
                {"type": "text", "text": prompt},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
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


def worker_one_sample(model, processor, sample_info, save_dir, orig_dir, crop_dir, resolution, idx_sample, prompt, time_start):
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

        image_name, _, box, mos = parse_filename(os.path.basename(img_crop_path))                
        box_x4 = [box[0] * 4, box[1] * 4, box[2] * 4, box[3] * 4]
        box_large = calculate_large_box(box_x4, img_orig.width, img_orig.height)
        img_orig = img_orig.crop(box_large)

        h, w = get_resolution(resolution, ratio)
        img_orig = img_orig.resize((w, h), Image.Resampling.LANCZOS)
        img_crop = img_crop.resize((w, h), Image.Resampling.LANCZOS)

        try:
            response = get_response(model, processor, img_orig, img_crop, prompt)
            time_spent = time.time() - time_start
            hours = int(time_spent // 3600)
            minutes = int((time_spent % 3600) // 60)
            seconds = int(time_spent % 60)
            time_spent_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            print(f"Time spent: {time_spent_str} " + "=" * 50 + f"[{str(idx_sample.value).zfill(5)}]" + "=" * 50)
            print(f"{pair_list[idx_pair]}")
            print(f"{response}")
        except Exception as e:
            print(f"{save_json} Error: {e}")
            continue

        output = {
            "pair": pair_list[idx_pair],
            "text": response,
        }
        with open(save_json, "w") as f:
            json.dump(output, f, indent=4)


def worker_process(gpu_id, samples_queue, model_path, save_dir, orig_dir, crop_dir, resolution, idx_sample, prompt, time_start):
    """每个GPU上运行的工作进程"""
    print(f"Worker on GPU {gpu_id} starting...")
    
    # 设置当前进程使用的GPU
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    
    # 加载模型到指定GPU
    print(f"Loading model on GPU {gpu_id}...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        device_map=device,
        trust_remote_code=True
    )
    
    # 加载处理器
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    
    processed_samples = 0
    
    while True:
        try:
            # 从队列中获取任务（一个sample）
            sample_info = samples_queue.get(timeout=10)
            if sample_info is None:  # 结束信号
                break
                
            worker_one_sample(model, processor, sample_info, save_dir, orig_dir, crop_dir, resolution, idx_sample, prompt, time_start)
            processed_samples += 1
                
        except Exception as e:
            if "timeout" not in str(e).lower():
                print(f"GPU {gpu_id}: Worker error: {e}")
            break
    
    print(f"GPU {gpu_id}: Worker finished. Processed {processed_samples} samples.")


if __name__ == "__main__":
    # 模型路径
    model_path = "/mnt/localssd/ModelZoo/VLM/Qwen2.5-VL-32B-Instruct"
    
    # 检查可用GPU数量
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} GPUs available")
    
    if num_gpus == 0:
        print("No GPUs found! Exiting...")
        exit(1)

    resolution = 512
    save_dir = "/mnt/localssd/Data-IAA/CPC/instruct_zoomin_texts"
    os.makedirs(save_dir, exist_ok=True)

    orig_dir = "/mnt/localssd/Data-IAA/CPC/SR/results_x4"
    crop_dir = "/mnt/localssd/Data-IAA/CPC/crops_x4_rotate"

    json_files = [
        "/mnt/localssd/Data-IAA/CPC/metas/train_zoomin_pairs_mos_5k.json",
        "/mnt/localssd/Data-IAA/CPC/metas/test_zoomin_pairs_mos_664.json",
    ]

    data = {}
    for json_file in json_files:
        with open(json_file, "r") as f:
            data.update(json.load(f))

    print(f"Loaded {len(data)} images with multiple ratios")
    
    # 统计总任务数
    total_tasks = 0
    for img_name in data:
        for ratio in data[img_name]:
            total_tasks += 1

    print(f"Total tasks: {total_tasks}")
    print(f"Starting multi-GPU processing with {num_gpus} GPUs...")

    start_time = time.time()
    
    # 创建一个队列来存储任务
    samples_queue = Queue()
    
    # 创建一个共享计数器
    idx_sample = Value('i', 0)
    
    # 启动工作进程
    processes = []
    for i in range(num_gpus):
        p = Process(target=worker_process, args=(i, samples_queue, model_path, save_dir, orig_dir, crop_dir, resolution, idx_sample, prompt, start_time))
        p.start()
        processes.append(p)
    
    # 将任务添加到队列中
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            samples_queue.put((img_name, ratio, pair_list))
    
    print(f"Added {total_tasks} tasks to queue")
    
    # 发送结束信号
    for _ in range(num_gpus):
        samples_queue.put(None)
    
    # 等待所有进程完成
    for p in processes:
        p.join()
    
    total_time = time.time() - start_time
    print(f"All processes completed in {total_time:.2f} seconds")
    print(f"Average time per task: {total_time/total_tasks:.2f} seconds")
