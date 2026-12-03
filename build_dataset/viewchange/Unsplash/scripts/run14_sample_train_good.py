import json
import random
random.seed(131)


if __name__ == "__main__":
    json_path = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/metas/train_viewchange_filter_ir_10k.json"
    with open(json_path, "r") as f:
        data = json.load(f)

    data_good = {}
    num_orig_pair = 0
    num_good_pair = 0
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            num_orig_pair += len(pair_list)

            good_list = [pair[1] for pair in pair_list]
            good_set = set(good_list)

            pair_list_good = []
            for good in good_set:
                pair_list_good.append([good, good])
            if img_name not in data_good:
                data_good[img_name] = {ratio: pair_list_good}
            else:
                data_good[img_name][ratio] = pair_list_good
            num_good_pair += len(pair_list_good)

    prop_good = 0.1
    num_sample = int(num_orig_pair * prop_good)

    # Sample pairs globally across the two-level structure (img_name -> ratio -> pairs)
    target_n = min(num_sample, num_good_pair)
    if target_n < num_good_pair:
        all_pairs = []  # (img_name, ratio, pair)
        for img_name in data_good:
            for ratio in data_good[img_name]:
                for pair in data_good[img_name][ratio]:
                    all_pairs.append((img_name, ratio, pair))

        selected = random.sample(all_pairs, target_n)

        # Rebuild data_good with only the selected pairs
        sampled_data_good = {}
        for img_name, ratio, pair in selected:
            if img_name not in sampled_data_good:
                sampled_data_good[img_name] = {ratio: [pair]}
            else:
                if ratio not in sampled_data_good[img_name]:
                    sampled_data_good[img_name][ratio] = [pair]
                else:
                    sampled_data_good[img_name][ratio].append(pair)

        data_good = sampled_data_good
        num_good_pair = target_n

    num = str(round(num_good_pair / 1000)) + "k" if num_good_pair > 1000 else str(num_good_pair)
    save_json = f"your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/metas/train_viewchange_filter_ir_good_{num}.json"
    with open(save_json, "w") as f:
        json.dump(data_good, f, indent=4)
    print(f"Saved {save_json} with {num_good_pair} good pairs")
