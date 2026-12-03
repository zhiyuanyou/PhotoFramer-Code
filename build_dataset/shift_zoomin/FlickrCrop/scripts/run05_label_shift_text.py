import base64
import json
import multiprocessing as mp
import os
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
    "The first image is an original image. "
    "The second image is a adjusted version of it, showing improved composition and aesthetics. "
    "Write a paragraph describing how to change the framing of the original image to enhance the composition. "
    "Provide specific and detailed reasons for the change. "
    "Assume only the original image is given. "
    "Do not refer to \"first\" or \"second\" image. "
    "Keep the paragraph concise and under 100 words."
)

examples = [
    (
        "Straighten the tilted horizon to restore visual stability and a natural sense of balance. "
        "Reframe the shot to place the fishing boat slightly off-center, aligning it with the rule of thirds for stronger focal emphasis. "
        "Preserve the distant vessels and dramatic cloud textures, which add depth and atmosphere. "
        "Removing the extreme diagonal tilt reduces disorientation and allows the viewer's eye to travel calmly across the scene. "
        "This adjustment creates a more harmonious, grounded, and visually coherent composition while maintaining the openness of the seascape."
    ),
    (
        "Shift the framing to include more space above the train and to the right, capturing the sky and distant landscape. "
        "This adjustment enhances the sense of depth and balance, while also highlighting the full length and direction of the train's movement. "
        "Including the distant village and soft horizon adds visual interest and narrative context. "
        "The wider view prevents the locomotive from feeling cramped at the edge and emphasizes the scale and linear motion of the composition, resulting in a more open, engaging, and visually satisfying image."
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


def worker_one_sample(model, processor, sample_info, save_dir, crop_dir, resolution, idx_sample, prompt, time_start):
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

        img_orig_path = os.path.join(crop_dir, pair_list[idx_pair][0])
        img_crop_path = os.path.join(crop_dir, pair_list[idx_pair][1])
        assert os.path.exists(img_orig_path)
        assert os.path.exists(img_crop_path)

        img_orig = Image.open(img_orig_path).convert("RGB")
        img_crop = Image.open(img_crop_path).convert("RGB")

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


def worker_process(gpu_id, samples_queue, model_path, save_dir, crop_dir, resolution, idx_sample, prompt, time_start):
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

            worker_one_sample(model, processor, sample_info, save_dir, crop_dir, resolution, idx_sample, prompt, time_start)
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
    save_dir = "/mnt/localssd/Data-IAA/FlickrCrop/instruct_shift_texts"
    os.makedirs(save_dir, exist_ok=True)

    crop_dir = "/mnt/localssd/Data-IAA/FlickrCrop/crops_x4_rotate"

    json_file = "/mnt/localssd/Data-IAA/FlickrCrop/metas/train_shift_rotate_487.json"

    with open(json_file, "r") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} images")
    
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
        p = Process(target=worker_process, args=(i, samples_queue, model_path, save_dir, crop_dir, resolution, idx_sample, prompt, start_time))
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
