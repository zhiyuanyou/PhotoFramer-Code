import json
import os


if __name__ == "__main__":
    json_path = "/mnt/localssd/Data-IAA/NextCam/metas/test_dist_7k.json"
    edit_dir = "/mnt/localssd/Data-IAA/NextCam/results_reverse/checkpoint-0020000-ema/NextCam_viewchange_reverse"
    size_json = "/mnt/localssd/Data-IAA/NextCam/metas/size_score.json"
    comp_json = "/mnt/localssd/Data-IAA/NextCam/metas/composition_score.json"
    deqa_json = "/mnt/localssd/Data-IAA/NextCam/metas/deqa_score.json"

    # Load size scores (filename -> KB)
    with open(size_json, "r", encoding="utf-8") as f:
        size_scores = json.load(f)

    # Load composition scores (list of {image, extracted_answer}) -> mapping
    with open(comp_json, "r", encoding="utf-8") as f:
        comp_data = json.load(f)

    comp_scores = {}
    for item in comp_data:
        name = item.get("image")
        val = item.get("extracted_answer")
        if name is not None and val is not None:
            comp_scores[name] = float(val)

    # Load deqa scores (filename -> score)
    with open(deqa_json, "r", encoding="utf-8") as f:
        deqa_scores = json.load(f)

    with open(json_path, "r") as f:
        data = json.load(f)

    kept_pairs = 0
    total_pairs = 0
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            new_list = []
            for pair_dict in pair_list:
                pair = pair_dict["pair"]
                orig_img = pair[0]
                total_pairs += 1
                size_ok = True
                comp_ok = True
                deqa_ok = True
                size_val = size_scores.get(orig_img)
                if size_val is not None and size_val < 200.0:
                    size_ok = False
                comp_val = comp_scores.get(orig_img)
                if comp_val is not None and comp_val < 2.5:
                    comp_ok = False
                deqa_val = deqa_scores.get(orig_img)
                if deqa_val is not None and deqa_val < 3.5:
                    deqa_ok = False
                if not (size_ok and comp_ok and deqa_ok):
                    continue
                edit_img = f"{img_name}_edit.jpg"
                edit_path = os.path.join(edit_dir, edit_img)
                assert os.path.exists(edit_path)
                new_list.append([edit_img, orig_img])
                kept_pairs += 1
            data[img_name][ratio] = new_list

    num = str(round(kept_pairs / 1000)) + "k" if kept_pairs >= 1000 else str(kept_pairs)
    save_json = f"/mnt/localssd/Data-IAA/NextCam/metas/pairs_filter_{num}.json"
    with open(save_json, "w") as f:
        json.dump(data, f, indent=2)
    print(f"kept {kept_pairs} / {total_pairs} pairs after size>=200 and composition>=2.5 filtering")
