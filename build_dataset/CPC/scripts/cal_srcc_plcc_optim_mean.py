import os
import json
from glob import glob
from scipy.stats import pearsonr, spearmanr


def calculate_srcc_plcc(mos_pred, mos_mean):
    srcc, _ = spearmanr(mos_pred, mos_mean)
    plcc, _ = pearsonr(mos_pred, mos_mean)
    return srcc, plcc


input_dir = "../CollectedAnnotationsRaw"
mos_pred_dir = "../mos_pred_polynomial"
mos_jsons = glob(os.path.join(mos_pred_dir, "*.json"))

srccs = []
plccs = []
for mos_json in mos_jsons:
    with open(mos_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if data["loss_adam"] is None:
        loss = data['loss_lbfgs']
        mos_pred = data['score_lbfgs']
    else:
        if data["loss_adam"] < data["loss_lbfgs"]:
            loss = data['loss_adam']
            mos_pred = data['score_adam']
        else:
            loss = data['loss_lbfgs']
            mos_pred = data['score_lbfgs']

    if loss > 1.0: # 1.0 is the threshold for the loss
        print(f"Loss is too high: {loss} for {os.path.basename(mos_json)}")
        continue

    anno_txt = os.path.join(input_dir, os.path.basename(mos_json).replace(".json", ""))
    with open(anno_txt, 'r', encoding='utf-8') as f:
        raw = f.read()
    data = json.loads(json.loads(raw))
    scores = data['scores']  # 6 x 24
    bboxes = data['bboxes']  # 24 boxes

    mos_mean = []
    for i, box in enumerate(bboxes):
        box_scores = [person[i] for person in scores]
        mos = round(sum(box_scores) / len(box_scores), 3)
        mos_mean.append(mos)

    srcc, plcc = calculate_srcc_plcc(mos_pred, mos_mean)
    srccs.append(srcc)
    plccs.append(plcc)

print("=" * 100)
print(f"SRCC: {sum(srccs) / len(srccs):.3f}, PLCC: {sum(plccs) / len(plccs):.3f}")
