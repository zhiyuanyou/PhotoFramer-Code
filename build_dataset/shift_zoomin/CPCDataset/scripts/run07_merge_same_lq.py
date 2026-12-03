import json
import os
import random
random.seed(131)
from collections import defaultdict


def parse_mos(crop_name):
    """从文件名中解析MOS分数"""
    return float(crop_name.split("_rot")[0].split('_mos')[-1].replace('.jpg', ''))


def post_process(pair_dict):
    """如果多个pair的第一张图一样，则合并这些pair"""
    processed_count = 0
    merged_count = 0
    
    for img_name in pair_dict:
        for ratio_type in pair_dict[img_name]:
            if ratio_type == "resolution":
                continue
                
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
                    # 有多个pair使用相同的第一张图
                    processed_count += len(second_img_list)
                    merged_count += 1
                    
                    second_img = random.choice(second_img_list)[0]
                    new_pairs.append([first_img, second_img])
                    
                    # 打印合并信息
                    print(f"合并 {img_name}/{ratio_type} 的 {len(second_img_list)} 个相同第一张图的pairs:")
                    print(f"第一张图: {first_img}, 第二张图: {second_img}")

            # 更新pairs列表
            pair_dict[img_name][ratio_type] = new_pairs
    
    if merged_count > 0:
        print(f"\n后处理完成: 处理了 {processed_count} 个重复pairs，合并为 {merged_count} 个unique pairs")
    else:
        print("\n后处理完成: 没有发现重复的第一张图pairs")
    
    return pair_dict


def analyze_duplicates(pair_dict):
    """分析重复的第一张图像统计"""
    total_pairs = 0
    duplicate_first_images = 0
    duplicate_pairs = 0
    
    print("=== 分析重复第一张图像 ===")
    
    for img_name in pair_dict:
        for ratio_type in pair_dict[img_name]:
            if ratio_type == "resolution":
                continue
                
            pairs = pair_dict[img_name][ratio_type]
            total_pairs += len(pairs)
            
            # 统计第一张图像出现次数
            first_img_count = defaultdict(int)
            for pair in pairs:
                if len(pair) == 2:
                    first_img = pair[0]
                    first_img_count[first_img] += 1
            
            # 计算重复情况
            for first_img, count in first_img_count.items():
                if count > 1:
                    duplicate_first_images += 1
                    duplicate_pairs += count
    
    print(f"总pairs数: {total_pairs}")
    print(f"重复的第一张图像数: {duplicate_first_images}")
    print(f"涉及的重复pairs数: {duplicate_pairs}")
    print(f"重复比例: {duplicate_pairs/total_pairs*100:.1f}%")


def main():
    """主函数"""
    input_file = "your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_clip0.8_dino0.6_9k.json"
    output_file = "your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_clip0.8_dino0.6_mergelq_{num}k.json"
    
    print(f"=== 处理CPC重复Pairs ===")
    print(f"输入文件: {os.path.basename(input_file)}")
    print(f"输出文件: {os.path.basename(output_file)}")
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"❌ 错误: 输入文件不存在 - {input_file}")
        return
    
    # 加载数据
    print("\n📂 加载数据...")
    with open(input_file, 'r') as f:
        pair_dict = json.load(f)
    
    print(f"原始数据: {len(pair_dict)} 张图像")
    
    # 分析重复情况
    analyze_duplicates(pair_dict)
    
    # 执行后处理
    print(f"\n🔄 执行后处理...")
    processed_pair_dict = post_process(pair_dict)
    
    # 重新计算总pairs数量
    total_pairs_after = 0
    for img_name in processed_pair_dict:
        for ratio_type in processed_pair_dict[img_name]:
            if ratio_type == "resolution":
                continue
            total_pairs_after += len(processed_pair_dict[img_name][ratio_type])
    
    print(f"\n📊 处理后统计:")
    print(f"最终pairs数: {total_pairs_after}")
    
    # 保存处理后的数据
    print(f"\n💾 保存结果...")
    num_total = round(total_pairs_after / 1000)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file.format(num=num_total), 'w') as f:
        json.dump(processed_pair_dict, f, indent=2)
    
    print(f"✅ 处理完成！结果已保存到: {output_file}")


if __name__ == "__main__":
    main() 
