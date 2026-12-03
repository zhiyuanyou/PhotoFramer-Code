import base64
import json
import os
import re
from io import BytesIO
from openai import OpenAI
from PIL import Image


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
        "To enhance the composition, reframe the image so that key visual elements align along the diagonal axis from corner to corner. "
        "Position the clock slightly off-center, allowing the cherubs to naturally follow a downward-left to upward-right flow. "
        "This diagonal arrangement introduces dynamic tension and guides the viewer's gaze across the frame. "
        "Avoid placing the bright overhead light at the top center, as it disrupts the directional flow. "
        "Emphasizing the diagonal structure strengthens visual movement and adds depth, resulting in a more balanced and compelling composition."
    ),
    (
        "Framing closer around the lighthouse and its surrounding greenery enhances visual focus and eliminates distractions. "
        "Removing the tall pole on the right and the construction equipment below helps declutter the frame. "
        "Placing the lighthouse slightly to the right aligns with the rule of thirds, while the diagonal slope of the hill adds depth and directional flow. "
        "This refined framing highlights the harmony between the man-made structure and the natural setting, resulting in a cleaner, more balanced, and visually compelling composition."
    ),
]

prompt = base_prompt + "\n\n" + "Two examples are given for reference:\n" + "\n".join(examples)


def get_response(client, img_orig, img_crop, prompt):
    img_orig_url = encode_image_from_pil(img_orig)
    img_crop_url = encode_image_from_pil(img_crop)

    completion = client.chat.completions.create(
        model="qwen-vl-max-2025-08-13", # 此处以qwen-vl-max-latest为例，可按需更换模型名称。模型列表：https://help.aliyun.com/zh/model-studio/models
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
                        "image_url": {
                            "url": img_orig_url,
                        },
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": img_crop_url,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ],
        temperature=0.6,
    )
    response = completion.choices[0].message.content
    return response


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


if __name__ == "__main__":
    resolution = 512
    save_dir = "/mnt/localssd/Data-IAA/CUHKCrop/instruct_texts"
    os.makedirs(save_dir, exist_ok=True)

    orig_dir = "/mnt/localssd/Data-IAA/CUHKCrop/SR/results_x4"
    crop_dir = "/mnt/localssd/Data-IAA/CUHKCrop/crops_x4"

    json_file = "/mnt/localssd/Data-IAA/CUHKCrop/metas/train_zoomin_pairs_51.json"
    with open(json_file, "r") as f:
        data = json.load(f)

    client = OpenAI(
        api_key="",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    idx_sample = 0
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            num_pairs = len(pair_list)
            for idx_pair in range(num_pairs):
                idx_sample += 1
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

                image_name, ratio, box, mos = parse_filename(os.path.basename(img_crop_path))                
                box_x4 = [box[0] * 4, box[1] * 4, box[2] * 4, box[3] * 4]
                box_large = calculate_large_box(box_x4, img_orig.width, img_orig.height)
                img_orig = img_orig.crop(box_large)

                h, w = get_resolution(resolution, ratio)
                img_orig = img_orig.resize((w, h), Image.Resampling.LANCZOS)
                img_crop = img_crop.resize((w, h), Image.Resampling.LANCZOS)

                try:
                    response = get_response(client, img_orig, img_crop, prompt)
                    print("=" * 50 + f"[{str(idx_sample).zfill(5)}]" + "=" * 50)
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
