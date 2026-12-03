import base64
import json
import multiprocessing as mp
import os
import time
import torch

from io import BytesIO
from multiprocessing import Process, Queue, Value
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


# 设置multiprocessing启动方法
if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)


def get_response(model, processor, img_input, prompt):
    img_input_url = encode_image_from_pil(img_input)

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
                    "image": img_input_url,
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


def worker_one_sample(model, processor, sample_info, save_dir, img_dir, resolution, idx_sample, time_start):
    _, ratio, pair_list = sample_info
    assert len(pair_list) == 1, f"Only one pair is supported, but got {len(pair_list)}"
    edit_path = os.path.join(img_dir, pair_list[0][0])
    orig_path = edit_path.replace("_edit.jpg", "_orig.jpg")

    for img_path in [edit_path, orig_path]:
        idx_sample.value += 1
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        save_path = os.path.join(save_dir, img_name + ".txt")
        if os.path.exists(save_path):
            print(f"Skipping {save_path} because it already exists")
            continue
        
        assert os.path.exists(img_path)
        img_input = Image.open(img_path).convert("RGB")

        prompt = "Describe this image with less around 100 words and without breaks."
        h, w = get_resolution(resolution, ratio)
        img_input = img_input.resize((w, h), Image.Resampling.LANCZOS)

        response = get_response(model, processor, img_input, prompt)
        time_spent = time.time() - time_start
        hours = int(time_spent // 3600)
        minutes = int((time_spent % 3600) // 60)
        seconds = int(time_spent % 60)
        time_spent_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        print(f"Time spent: {time_spent_str} " + "=" * 50 + f"[{str(idx_sample.value).zfill(5)}]" + "=" * 50)
        print(f"{img_path}")
        print(f"{response}")
        with open(save_path, "w") as fw:
            fw.write(response)


def worker_process(gpu_id, samples_queue, model_path, save_dir, img_dir, resolution, idx_sample, time_start):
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
        worker_one_sample(model, processor, sample_info, save_dir, img_dir, resolution, idx_sample, time_start)
        processed_samples += 1

    print(f"GPU {gpu_id}: Worker finished. Processed {processed_samples} samples.")


if __name__ == "__main__":
    img_dir = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/Unsplash_viewchange_reverse"
    save_dir = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/Unsplash_viewchange_reverse_text"
    meta_paths = [
        "your_absolute_dataset_path/Unsplash/metas/train_pairs_filter_10k.json",
        "your_absolute_dataset_path/Unsplash/metas/test_pairs_filter_1k.json",
    ]
    os.makedirs(save_dir, exist_ok=True)
    data = {}
    for json_file in meta_paths:
        with open(json_file, "r") as f:
            data.update(json.load(f))
    print(f"Loaded {len(data)} images with multiple ratios")

    model_path = "your_absolute_model_path/VLM/Qwen2.5-VL-32B-Instruct"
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
        p = Process(target=worker_process, args=(i, samples_queue, model_path, save_dir, img_dir, resolution, idx_sample, start_time))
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
