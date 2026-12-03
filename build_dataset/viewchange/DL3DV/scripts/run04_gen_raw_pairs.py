import json
import os
import numpy as np


def del_too_close(metas, delta_close=3):
    idx_exist = []
    metas_select = []
    for meta in metas:
        idx_now = int(meta["image"].split("_")[-1].split(".")[0])
        is_too_close = False
        for idx_ in idx_exist:
            if abs(idx_now - idx_) <= delta_close:
                is_too_close = True
                break
        if is_too_close:
            continue
        idx_exist.append(idx_now)
        metas_select.append(meta)
    return metas_select


if __name__ == "__main__":
    num_max_best = 3
    num_max_poor = 10
    thre_best = 3.2
    delta_best = 0.1
    poor_percent = 2
    delta_close_best = 5
    delta_close_poor = 5
    min_diff_best_poor = 0.6

    num_pairs = []
    data_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
    scene_ids = sorted(os.listdir(data_dir))
    for scene_id in scene_ids:
        print("Processing scene: ", scene_id)

        save_json = os.path.join(data_dir, scene_id, "raw_pairs_com_iaa_best3_poor10.json")
        if os.path.exists(save_json):
            print("Skipping scene: ", scene_id)
            continue

        eval_json = os.path.join(data_dir, scene_id, "eval_score.json")
        if not os.path.exists(eval_json):
            print("Skipping scene: ", scene_id)
            continue
        with open(eval_json, "r") as f:
            metas_com = json.load(f)
        metas_com = sorted(metas_com, key=lambda x: int(x["image"].split("_")[-1].split(".")[0]))

        eval_json = os.path.join(data_dir, scene_id, "eval_score_iaa.json")
        if not os.path.exists(eval_json):
            print("Skipping scene: ", scene_id)
            continue
        with open(eval_json, "r") as f:
            metas_iaa = json.load(f)
        metas_iaa = sorted(metas_iaa, key=lambda x: int(x["image"].split("_")[-1].split(".")[0]))

        for meta_com, meta_iaa in zip(metas_com, metas_iaa):
            assert meta_com["image"] == meta_iaa["image"]
            if meta_com["extracted_answer"] is not None and meta_iaa["extracted_answer"] is not None:
                meta_com["com_score"] = meta_com["extracted_answer"]
                meta_com["iaa_score"] = meta_iaa["extracted_answer"]
                meta_com["score"] = (meta_com["com_score"] + meta_com["iaa_score"]) / 2
                del meta_com["extracted_answer"]
            else:
                meta_com["score"] = None

        metas = metas_com
        scores = [meta["score"] for meta in metas if meta["score"] is not None]

        #########################################################
        # Select the best images
        max_score = max(scores)
        if max_score <= thre_best:
            num_pairs.append(0)
            continue

        metas_max = []
        for meta in metas:
            if meta["score"] is not None:
                if meta["score"] >= max_score - delta_best:
                    metas_max.append(meta)
        metas_max = sorted(metas_max, key=lambda x: x["score"], reverse=True)
        metas_max_select = del_too_close(metas_max, delta_close=delta_close_best)
        metas_max_select = metas_max_select[:num_max_best]

        #########################################################
        # Select poor images
        thre_poor = np.percentile(scores, poor_percent)
        thre_poor = min(thre_poor, max_score - min_diff_best_poor)

        metas_min = []
        for meta in metas:
            if meta["score"] is not None:
                if meta["score"] <= thre_poor:
                    metas_min.append(meta)
        metas_min = sorted(metas_min, key=lambda x: x["score"], reverse=False)
        metas_min_select = del_too_close(metas_min, delta_close=delta_close_poor)
        metas_min_select = metas_min_select[:num_max_poor]

        num_pairs.append(len(metas_max_select) * len(metas_min_select))
        if len(metas_max_select) == 0 or len(metas_min_select) == 0:
            print("No valid images found, skip")
            continue
        else:
            print("Found best images: ", len(metas_max_select), "poor images: ", len(metas_min_select))

        # Convert to the format of raw pairs
        for meta in metas_max_select + metas_min_select:
            del meta["model_output"]
            del meta["com_score"]
            del meta["iaa_score"]

        # Save to json
        data = {
            "best": metas_max_select,
            "poor": metas_min_select,
        }
        with open(save_json, "w") as fw:
            fw.write(json.dumps(data, indent=2))
        print("Saved to: ", save_json)

    print(f"Average number of pairs: {sum(num_pairs) / len(num_pairs)}")
