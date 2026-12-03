import json
import os
import shutil


if __name__ == "__main__":
    json_path = "your_absolute_dataset_path/DL3DV/metas/pairs_vggt_15k.json"
    with open(json_path, 'r') as f:
        data = json.load(f)

    out = {}
    for scene_id, scene_val in data.items():
        layouts_out = {}
        for ratio, pairs_list in scene_val.items():
            goods = []
            for item in pairs_list:
                assert len(item) == 2
                goods.append(item[1])
            goods_unique = set(goods)
            layouts_out[ratio] = goods_unique
        if layouts_out:
            out[scene_id] = layouts_out

    orig_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg_refine"
    save_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg_good_refine"
    os.makedirs(save_dir, exist_ok=True)
    for scene_id, scene_val in out.items():
        for ratio, goods_unique in scene_val.items():
            for good in goods_unique:
                orig_path = os.path.join(orig_dir, f"{scene_id}_{ratio}_{os.path.splitext(os.path.basename(good))[0]}_edit.jpg")
                assert os.path.exists(orig_path)
                new_path = os.path.join(save_dir, good)
                os.makedirs(os.path.dirname(new_path), exist_ok=True)
                shutil.copy(orig_path, new_path)
