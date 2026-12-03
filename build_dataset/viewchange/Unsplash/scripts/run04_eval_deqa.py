import os
import json
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM
from PIL import Image


def list_image_paths(root_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    paths = []
    for entry in os.scandir(root_dir):
        if entry.is_file():
            _, ext = os.path.splitext(entry.name)
            if ext.lower() in exts:
                paths.append(entry.path)
    paths.sort()
    return paths


def to_python_floats(scores):
    if isinstance(scores, torch.Tensor):
        return scores.detach().float().cpu().view(-1).tolist()
    if isinstance(scores, (list, tuple)):
        out = []
        for s in scores:
            if isinstance(s, torch.Tensor):
                out.append(float(s.detach().cpu().item()))
            else:
                out.append(float(s))
        return out
    return [float(scores)]


def main():
    images_dir = "your_absolute_dataset_path/Unsplash/images_1024"
    output_json = "your_absolute_dataset_path/Unsplash/metas/deqa_score.json"
    batch_size = 16

    torch.backends.cudnn.benchmark = True

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    print(f"[rank {rank}/{world_size}] local_rank={local_rank}, device=cuda:{local_rank}")

    model = AutoModelForCausalLM.from_pretrained(
        "your_absolute_model_path/IQA/DeQA-Score-Mix3",
        trust_remote_code=True,
        attn_implementation="eager",
        torch_dtype=torch.float16,
    )
    model.to("cuda")

    image_paths = list_image_paths(images_dir)
    if world_size > 1:
        # Shard dataset across ranks for data-parallel inference
        image_paths = image_paths[rank::world_size]
    print(f"[rank {rank}] num_images={len(image_paths)}")
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    results = {}

    model.eval()
    with torch.inference_mode():
        total_images = len(image_paths)
        num_batches = (total_images + batch_size - 1) // batch_size
        print(f"[rank {rank}] start inference: total_images={total_images}, batch_size={batch_size}, num_batches={num_batches}")
        for b, start in enumerate(range(0, total_images, batch_size), 1):
            end = min(start + batch_size, total_images)
            print(f"[rank {rank}] batch {b}/{num_batches}: indices {start}:{end}")
            batch_paths = image_paths[start:start + batch_size]
            batch_images = []
            names = []
            for p in batch_paths:
                img = Image.open(p).convert("RGB")
                batch_images.append(img)
                names.append(os.path.basename(p))

            scores = model.score(batch_images)
            scores = to_python_floats(scores)
            for name, s in zip(names, scores):
                results[name] = float(s)

    if world_size > 1:
        # Gather dicts to rank 0
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, results)
        if rank == 0:
            merged = {}
            for d in gathered:
                if d:
                    merged.update(d)
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(merged, f, ensure_ascii=False, indent=2, sort_keys=True)
        dist.destroy_process_group()
    else:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
