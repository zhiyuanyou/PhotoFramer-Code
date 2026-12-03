import os
import json
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM
from PIL import Image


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
    images_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
    pair_json = "your_absolute_dataset_path/DL3DV/metas/pairs_vggt_15k.json"
    with open(pair_json, "r") as f:
        pair_data = json.load(f)
    best_paths = set()
    for img_name in pair_data:
        for ratio in pair_data[img_name]:
            pair_list = pair_data[img_name][ratio]
            for pair in pair_list:
                best_paths.add(pair[1])
    image_paths = sorted(list(best_paths))
    print(f"num_images={len(image_paths)}")

    output_json = "your_absolute_dataset_path/DL3DV/metas/deqa_score.json"
    batch_size = 64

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

    if world_size > 1:
        # Shard dataset across ranks for data-parallel inference
        image_paths = image_paths[rank::world_size]
    print(f"[rank {rank}] num_images={len(image_paths)}")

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
                img = Image.open(os.path.join(images_dir, p)).convert("RGB")
                batch_images.append(img)
                names.append(p)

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
