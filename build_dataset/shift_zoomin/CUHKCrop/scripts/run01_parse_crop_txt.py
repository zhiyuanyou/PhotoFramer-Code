import json
import os

def parse_cropping_with_class(txt_path, images_dir, output_json_path=None):
    """
    解析CUHK Crop数据，按新格式组织：
    {
        "1116.jpg": {
            "boxes": [[left, top, right, bottom], [left, top, right, bottom], [left, top, right, bottom]],
            "class": "animal"
        }
    }
    """
    
    crop_data = {}
    missing_images = []
    processed_count = 0
    
    with open(txt_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines()]
    
    # 每4行为一组：文件名 + 3个摄影师标注
    for i in range(0, len(lines), 4):
        if i + 3 >= len(lines):
            break
            
        # 提取文件名和类别
        image_path = lines[i]
        # 处理路径分隔符（可能是 \ 或 /）
        path_parts = image_path.replace('\\', '/').split('/')
        
        if len(path_parts) >= 2:
            class_name = path_parts[0]  # 类别名
            filename = path_parts[1]    # 文件名
        else:
            # 如果没有类别路径，设为unknown
            class_name = "unknown"
            filename = os.path.basename(image_path)
        
        # 验证图像文件是否存在
        image_file_path = os.path.join(images_dir, filename)
        if not os.path.exists(image_file_path):
            missing_images.append(filename)
            continue
        
        # 提取3个摄影师的标注
        boxes = []
        
        for j in range(1, 4):  # 第2, 3, 4行
            box_line = lines[i + j]
            if box_line.strip():  # 确保不是空行
                coords = [int(x) for x in box_line.split()]
                if len(coords) == 4:
                    top, bottom, left, right = coords
                    # 转换为标准格式 [left, top, right, bottom]
                    box = [left, top, right, bottom]
                    boxes.append(box)
        
        if len(boxes) == 3:  # 确保有3个摄影师的标注
            crop_data[filename] = {
                "boxes": boxes,
                "class": class_name
            }
            processed_count += 1
    
    print(f"解析完成: {processed_count} 张图像")
    print(f"每张图像有 3 个摄影师标注")
    
    if missing_images:
        print(f"⚠️  未找到 {len(missing_images)} 个图像文件:")
        for img in missing_images[:10]:  # 只显示前10个
            print(f"  - {img}")
        if len(missing_images) > 10:
            print(f"  ... 还有 {len(missing_images) - 10} 个文件")
    
    # 统计类别分布
    class_counts = {}
    for data in crop_data.values():
        class_name = data["class"]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    print(f"\n类别分布:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count} 张图像")
    
    # 保存JSON文件
    if output_json_path is None:
        output_json_path = os.path.join(os.path.dirname(txt_path), 'cuhk_crop_with_class.json')
    
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(crop_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ JSON文件已保存: {output_json_path}")
    
    # 显示几个示例
    print(f"\n示例数据:")
    sample_keys = list(crop_data.keys())[:3]
    for key in sample_keys:
        data = crop_data[key]
        print(f"\n{key} (类别: {data['class']}):")
        for i, box in enumerate(data['boxes']):
            print(f"  摄影师{i+1}: [left={box[0]}, top={box[1]}, right={box[2]}, bottom={box[3]}]")
    
    return crop_data

def verify_image_files(crop_data, images_dir):
    """验证所有图像文件是否存在"""
    print(f"\n=== 验证图像文件 ===")
    print(f"图像目录: {images_dir}")
    
    existing_count = 0
    missing_count = 0
    
    for filename in crop_data.keys():
        image_path = os.path.join(images_dir, filename)
        if os.path.exists(image_path):
            existing_count += 1
        else:
            missing_count += 1
            print(f"❌ 缺失: {filename}")
    
    print(f"\n✓ 找到图像: {existing_count} 个")
    print(f"❌ 缺失图像: {missing_count} 个")
    print(f"📊 成功率: {existing_count/(existing_count+missing_count)*100:.1f}%")

if __name__ == "__main__":
    txt_path = "your_absolute_dataset_path/CUHKCrop/Cropping parameters.txt"
    images_dir = "your_absolute_dataset_path/CUHKCrop/images"
    
    print("=== CUHK Crop 数据解析（带类别信息）===")
    print("原始格式: [top, bottom, left, right] (MATLAB)")
    print("输出格式: [left, top, right, bottom] (标准)")
    print()
    
    crop_data = parse_cropping_with_class(txt_path, images_dir)
    verify_image_files(crop_data, images_dir)
    
    print(f"\n✓ 解析完成！")
    print(f"✓ 输出文件: your_absolute_dataset_path/CUHKCrop/cuhk_crop_with_class.json")
    print(f"\n新格式示例:")
    print('"1116.jpg": {')
    print('  "boxes": [[339, 309, 783, 832], [2, 1, 900, 1199], [1, 157, 900, 1005]],')
    print('  "class": "animal"')
    print('}') 