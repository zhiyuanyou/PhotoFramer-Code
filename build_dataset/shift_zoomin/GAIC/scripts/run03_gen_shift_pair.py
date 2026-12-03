import glob
import json
import os
import random
random.seed(131)
import re
from collections import defaultdict


def parse_mos(crop_name):
    crop_name = os.path.basename(crop_name)
    pattern1 = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)\.jpg'
    pattern2 = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)_rot([\-0-9.]+)\.jpg'
    match = re.match(pattern1, crop_name)
    if match:
        mos = match.group(7)
    else:
        match = re.match(pattern2, crop_name)
        assert match, f"Invalid crop name: {crop_name}"
        mos = match.group(7)
    return float(mos)


def extract_per_image_pairs(ratio_dict, mos_diff_thre=0.6):
    pool_LQ_GT = []
    pool_MQ23_GT = []
    pool_MQ34_GT = []

    for img_name in ratio_dict:
        for ratio in ratio_dict[img_name]:
            crops = ratio_dict[img_name][ratio]
            mos_dict = {crop: parse_mos(crop) for crop in crops}

            GT = [c for c in crops if mos_dict[c] >= 4.0]
            LQ = [c for c in crops if mos_dict[c] < 2.0]
            MQ2_3 = [c for c in crops if 2.0 <= mos_dict[c] < 3.0]
            MQ3_4 = [c for c in crops if 3.0 <= mos_dict[c] < 4.0]

            pool_LQ_GT.extend([(img_name, ratio, lq, gt) for lq in LQ for gt in GT])
            pool_MQ23_GT.extend([(img_name, ratio, mq, gt) for mq in MQ2_3 for gt in GT])
            pool_MQ34_GT.extend([
                (img_name, ratio, mq, gt) for mq in MQ3_4 for gt in GT
                if mos_dict[gt] - mos_dict[mq] >= mos_diff_thre
            ])

    return pool_LQ_GT, pool_MQ23_GT, pool_MQ34_GT


def sample_and_organize(pairs_LQ_GT, pairs_MQ23_GT, pairs_MQ34_GT):
    sampled = []
    num_lq_gt = len(pairs_LQ_GT)
    sampled += pairs_LQ_GT
    sampled += random.sample(pairs_MQ23_GT, min(len(pairs_MQ23_GT), num_lq_gt // 2))
    sampled += random.sample(pairs_MQ34_GT, min(len(pairs_MQ34_GT), num_lq_gt // 4))

    pair_dict = defaultdict(lambda: defaultdict(list))
    for img_name, ratio, a, b in sampled:
        pair_dict[img_name][ratio].append([a, b])
    return pair_dict, len(sampled)


def post_process(pair_dict):
    """
    如果多个pair的第一张图一样，则合并这些pair
    """
    processed_count = 0
    merged_count = 0

    for img_name in pair_dict:
        for ratio_type in pair_dict[img_name]:
            pairs = pair_dict[img_name][ratio_type]
            if len(pairs) <= 1:
                continue

            # 创建一个字典，key是第一张图，value是[第二张图, MOS分数]的列表
            first_image_dict = {}

            for pair in pairs:
                assert len(pair) == 2
                first_img, second_img = pair

                # 解析第二张图的MOS分数
                mos_score = parse_mos(second_img)

                if first_img not in first_image_dict:
                    first_image_dict[first_img] = []
                first_image_dict[first_img].append((second_img, mos_score))

            # 处理有重复第一张图的情况
            new_pairs = []
            for first_img, second_img_list in first_image_dict.items():
                if len(second_img_list) == 1:
                    # 只有一个pair，保持原格式
                    new_pairs.append([first_img, second_img_list[0][0]])
                else:
                    # 有多个pair使用相同的第一张图，随机选择一个第二张图作为pair的第二张图
                    processed_count += len(second_img_list)
                    merged_count += 1
                    second_img_mos = random.choice(second_img_list)
                    new_pairs.append([first_img, second_img_mos[0]])

                    # 打印合并信息
                    print(f"合并 {img_name}/{ratio_type} 的 {len(second_img_list)} 个相同第一张图的pairs:")
                    print(f"第一张图: {first_img}, 第二张图: {second_img_mos[0]}")

            # 更新pairs列表
            pair_dict[img_name][ratio_type] = new_pairs

    if merged_count > 0:
        print(f"\n后处理完成: 处理了 {processed_count} 个重复pairs，合并为 {merged_count} 个unique pairs")
    else:
        print("\n后处理完成: 没有发现重复的第一张图pairs")


if __name__ == "__main__":
    crop_dir = "your_absolute_dataset_path/GAIC/crops_x4_rotate"
    training = False
    if training:
        json_path = "your_absolute_dataset_path/GAIC/metas/train_gaic_259k.json"
        save_json = "your_absolute_dataset_path/GAIC/metas/train_shift_rotate_{num}k.json"
    else:
        json_path = "your_absolute_dataset_path/GAIC/metas/test_gaic_29k.json"
        save_json = "your_absolute_dataset_path/GAIC/metas/test_shift_rotate_mergelq_{num}k.json"

    with open(json_path) as fr:
        metas = json.load(fr)

    # 按image分组
    ratio_dict = dict()
    for meta in metas:
        img_path = meta["image"]
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        x1, y1, x2, y2 = meta["box"]
        ratio_tag = meta["ratio_tag"]
        mos = meta["mos_norm_global"]

        crop_name = f"{img_name}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}*.jpg"
        crop_path = os.path.join(img_name, ratio_tag, crop_name)
        crop_paths = glob.glob(os.path.join(crop_dir, crop_path))
        assert len(crop_paths) == 1, f"Crop not found: {crop_path}"
        crop_path = crop_paths[0].replace(crop_dir, "")
        crop_path = crop_path[1:] if crop_path.startswith("/") else crop_path

        if img_name not in ratio_dict:
            ratio_dict[img_name] = {ratio_tag: [crop_path]}
        else:
            if ratio_tag not in ratio_dict[img_name]:
                ratio_dict[img_name][ratio_tag] = [crop_path]
            else:
                ratio_dict[img_name][ratio_tag].append(crop_path)

    # Step 1: 构建每张图中的三类pair（GT对LQ、MQ）
    pairs_LQ_GT, pairs_MQ23_GT, pairs_MQ34_GT = extract_per_image_pairs(ratio_dict)

    # Step 2: 在全局控制数量比例进行采样
    pair_dict, num_total = sample_and_organize(pairs_LQ_GT, pairs_MQ23_GT, pairs_MQ34_GT)

    # Step 3: 测试集后处理
    if not training:
        post_process(pair_dict)
        # 重新计算合并后的总pairs数量
        num_total = 0
        for img_name in pair_dict:
            for ratio_type in pair_dict[img_name]:
                num_total += len(pair_dict[img_name][ratio_type])

    print(f"Total sampled pairs: {num_total}")
    num_total = round(num_total / 1000)
    with open(save_json.format(num=num_total), "w") as fw:
        json.dump(pair_dict, fw, indent=2)
