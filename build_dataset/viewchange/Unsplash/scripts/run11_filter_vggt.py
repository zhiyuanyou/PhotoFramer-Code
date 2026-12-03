import json
import os
import numpy as np
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


def _gather_depth_bilinear(depth_map, u, v):
    H, W = depth_map.shape
    u0 = torch.floor(u)
    v0 = torch.floor(v)
    u1 = u0 + 1
    v1 = v0 + 1

    u0_cl = torch.clamp(u0, 0, W - 1).long()
    v0_cl = torch.clamp(v0, 0, H - 1).long()
    u1_cl = torch.clamp(u1, 0, W - 1).long()
    v1_cl = torch.clamp(v1, 0, H - 1).long()

    du = (u - u0).clamp(0, 1)
    dv = (v - v0).clamp(0, 1)

    d00 = depth_map[v0_cl, u0_cl]
    d10 = depth_map[v0_cl, u1_cl]
    d01 = depth_map[v1_cl, u0_cl]
    d11 = depth_map[v1_cl, u1_cl]

    d0 = d00 * (1 - du) + d10 * du
    d1 = d01 * (1 - du) + d11 * du
    d = d0 * (1 - dv) + d1 * dv
    return d


def _compute_overlap_mask(world_points_src_flat, valid_src_flat, extrinsic_tgt, intrinsic_tgt, depth_tgt, use_bilinear=True):
    from vggt.utils.geometry import project_world_points_to_cam

    device = world_points_src_flat.device
    H, W = depth_tgt.shape

    img_tgt, cam_tgt = project_world_points_to_cam(
        world_points_src_flat,
        extrinsic_tgt[None],
        intrinsic_tgt[None],
    )
    img_tgt = img_tgt[0]
    z_tgt = cam_tgt[0, 2]

    in_front = z_tgt > 0

    u = img_tgt[:, 0]
    v = img_tgt[:, 1]
    in_bounds = (u >= 0) & (u <= (W - 1)) & (v >= 0) & (v <= (H - 1))

    # Sample target depth just to ensure target depth is valid (>0)
    if use_bilinear:
        d_sample = _gather_depth_bilinear(depth_tgt, u, v)
    else:
        u_nn = torch.round(u).long().clamp(0, W - 1)
        v_nn = torch.round(v).long().clamp(0, H - 1)
        d_sample = depth_tgt[v_nn, u_nn]

    valid_tgt_depth = d_sample > 0

    # Geometric + target depth availability check
    overlap_mask = valid_src_flat & in_front & in_bounds & valid_tgt_depth
    return overlap_mask


def compute_overlap_counts(pose_enc, depth, world_points, image_size_hw=None, use_bilinear=True,
                           depth_conf=None, world_points_conf=None, depth_conf_thre=None, world_points_conf_thre=None):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    assert pose_enc.shape[-2] == 2 and pose_enc.shape[-1] == 9, "pose_enc must be [2, 9] or [B,2,9] on the last two dims"

    if image_size_hw is None:
        H, W = depth.shape[-2], depth.shape[-1]
        image_size_hw = (H, W)
    else:
        H, W = image_size_hw

    if pose_enc.dim() == 2:
        pose_enc_b = pose_enc.unsqueeze(0)
    elif pose_enc.dim() == 3 and pose_enc.shape[0] == 1:
        pose_enc_b = pose_enc
    else:
        pose_enc_b = pose_enc[:1]

    extrinsics, intrinsics = pose_encoding_to_extri_intri(pose_enc_b, image_size_hw=image_size_hw)
    device = depth.device
    dtype = depth.dtype
    extrinsics = extrinsics[0].to(device=device, dtype=dtype)
    intrinsics = intrinsics[0].to(device=device, dtype=dtype)

    valid1 = (depth[0] > 0)
    valid2 = (depth[1] > 0)
    # Source pixel confidence gating (depth_conf is guaranteed)
    valid1 = valid1 & (depth_conf[0] >= depth_conf_thre)
    valid2 = valid2 & (depth_conf[1] >= depth_conf_thre)
    if world_points_conf is not None:
        valid1 = valid1 & (world_points_conf[0] >= world_points_conf_thre)
        valid2 = valid2 & (world_points_conf[1] >= world_points_conf_thre)

    N = H * W
    P1 = world_points[0].reshape(N, 3)
    P2 = world_points[1].reshape(N, 3)
    valid1_flat = valid1.reshape(N)
    valid2_flat = valid2.reshape(N)

    overlap_mask_1to2 = _compute_overlap_mask(P1, valid1_flat, extrinsics[1], intrinsics[1], depth[1], use_bilinear)
    overlap_from_cam1 = int(overlap_mask_1to2.sum().item())
    only_cam1 = int(valid1_flat.sum().item()) - overlap_from_cam1

    overlap_mask_2to1 = _compute_overlap_mask(P2, valid2_flat, extrinsics[0], intrinsics[0], depth[0], use_bilinear)
    overlap_from_cam2 = int(overlap_mask_2to1.sum().item())
    only_cam2 = int(valid2_flat.sum().item()) - overlap_from_cam2

    return {
        "overlap_from_cam1": overlap_from_cam1,
        "overlap_from_cam2": overlap_from_cam2,
        "only_cam1": only_cam1,
        "only_cam2": only_cam2,
        "overlap_est": int(min(overlap_from_cam1, overlap_from_cam2)),
    }


def filter_vggt(model, image_names, device, dtype, use_point_map):
    images = load_and_preprocess_images(image_names).to(device)

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            images = images[None]  # add batch dimension
            aggregated_tokens_list, ps_idx = model.aggregator(images)
                    
        # Predict Cameras
        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        # Extrinsic and intrinsic matrices, following OpenCV convention (camera from world)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])

        # Predict Depth Maps
        depth_map, depth_conf = model.depth_head(aggregated_tokens_list, images, ps_idx)

        # Predict Point Maps
        point_map, point_conf = model.point_head(aggregated_tokens_list, images, ps_idx)
            
        # Construct 3D Points from Depth Maps and Cameras
        # which usually leads to more accurate 3D points than point map branch
        point_map_by_unprojection = unproject_depth_map_to_point_map(depth_map.squeeze(0), 
                                                                    extrinsic.squeeze(0), 
                                                                    intrinsic.squeeze(0))

        # Compute overlap statistics between the two views
        pose_enc = pose_enc[0]  # [B, S, 9] -> [S, 9]
        depth = depth_map[0, ..., 0]  # [B, S, H, W, 1] -> [S, H, W]

        conf_thre = 50
        depth_conf = depth_conf[0]  # [B, S, H, W] -> [S, H, W]
        depth_conf_thre = np.percentile(depth_conf.cpu().numpy(), conf_thre)

        if use_point_map:
            world_points = point_map[0]  # [B, S, H, W, 3] -> [S, H, W, 3]
            world_points_conf = point_conf[0]  # [B, S, H, W] -> [S, H, W]
            world_points_conf_thre = np.percentile(world_points_conf.cpu().numpy(), conf_thre)
        else:
            # no batch dimension, [S, H, W, 3] -> [S, H, W, 3]
            world_points = torch.tensor(point_map_by_unprojection).to(device).to(point_map.dtype)
            world_points_conf = None
            world_points_conf_thre = None

        counts = compute_overlap_counts(
            pose_enc=pose_enc,
            depth=depth,
            world_points=world_points,
            image_size_hw=None,          # infer from depth
            use_bilinear=True,
            depth_conf=depth_conf,
            world_points_conf=world_points_conf,
            depth_conf_thre=depth_conf_thre,
            world_points_conf_thre=world_points_conf_thre,
        )
        return counts


def main():
    import threading
    import queue as queue_lib

    filter_pairs = []
    filter_pairs_lock = threading.Lock()
    edit_dir = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/Unsplash_viewchange_reverse"
    meta_json = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/metas/train_viewchange_instruct_filter_10k.json"
    save_json = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/metas/pairs_filter_vggt_{num}.json"
    with open(meta_json, "r") as f:
        data_dict = json.load(f)
    
    pairs = []
    for img_name in data_dict:
        for ratio in data_dict[img_name]:
            pair_list = data_dict[img_name][ratio]
            assert len(pair_list) == 1
            pair = pair_list[0]["pair"]
            img_orig_name = pair[0].replace("_edit.jpg", "_orig.jpg")
            img_edit_path = os.path.join(edit_dir, pair[0])
            img_orig_path = os.path.join(edit_dir, img_orig_name)
            pairs.append([img_edit_path, img_orig_path])

    # Task queue of scenes
    task_queue = queue_lib.Queue()
    for pair in pairs:
        task_queue.put(pair)

    total_pairs = len(pairs)
    processed = 0
    processed_lock = threading.Lock()
    print_every = 10

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if num_gpus == 0:
        print("No CUDA devices found. Running on CPU with a single worker.")
        num_workers = 1
    else:
        num_workers = num_gpus

    def worker(worker_idx: int):
        nonlocal processed
        if num_gpus > 0:
            device = f"cuda:{worker_idx}"
            major_cc = torch.cuda.get_device_capability(worker_idx)[0]
            dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
        else:
            device = "cpu"
            dtype = torch.float32

        use_point_map = False

        # Initialize the model on this device
        model = VGGT.from_pretrained("your_absolute_model_path/VGGT/VGGT-1B").to(device)
        model.eval()

        while True:
            try:
                pair = task_queue.get_nowait()
            except queue_lib.Empty:
                break

            counts = filter_vggt(model, pair, device, dtype, use_point_map)

            total_cam1 = counts['overlap_from_cam1'] + counts['only_cam1']
            total_cam2 = counts['overlap_from_cam2'] + counts['only_cam2']
            ratio_cam1 = counts['overlap_from_cam1'] / total_cam1 if total_cam1 > 0 else 0.0
            ratio_cam2 = counts['overlap_from_cam2'] / total_cam2 if total_cam2 > 0 else 0.0
            if (ratio_cam1 + ratio_cam2 < 0.6 or ratio_cam1 < 0.1 or ratio_cam2 < 0.1):
                with filter_pairs_lock:
                    print(f"[worker {worker_idx}] filter pair: {pair} | r1={ratio_cam1:.3f}, r2={ratio_cam2:.3f}")
                    filter_pairs.append(pair)

            task_queue.task_done()

            with processed_lock:
                processed += 1
                if total_pairs > 0 and (processed % print_every == 0 or processed == total_pairs):
                    print(f"[progress] {processed}/{total_pairs} ({processed/total_pairs:.1%})")

    threads = []
    for i in range(num_workers):
        t = threading.Thread(target=worker, args=(i,), daemon=True)
        t.start()
        threads.append(t)

    task_queue.join()
    for t in threads:
        t.join(timeout=0.1)

    filter_pairs = sorted(filter_pairs, key=lambda x: x[0])
    num_pairs = len(filter_pairs)
    num_pairs_str = str(round(num_pairs / 1000)) + "k" if num_pairs > 1000 else str(num_pairs)
    save_json = save_json.format(num=num_pairs_str)
    with open(save_json, "w") as fw:
        json.dump(filter_pairs, fw, indent=2)


if __name__ == "__main__":
    main()
