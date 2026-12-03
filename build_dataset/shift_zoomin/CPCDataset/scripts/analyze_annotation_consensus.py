import os
import json
from collections import Counter


"""
234: 94.28%
34: 76.05%
4: 32.80%
"""

best_scores = {2, 3, 4}


def has_consensus(scores, min_votes=3):
    """
    判断是否存在一个 box 被至少 min_votes 个人打了分数 2/3/4（即为“最优”）
    同时确保每个人正好打出一个2、一个3、一个4
    """
    top_box_counter = Counter()

    for idx, person_scores in enumerate(scores):
        # 每个人必须恰好有一个2、一个3、一个4
        assert person_scores.count(2) == 1, f"Person {idx} should have exactly one 2"
        assert person_scores.count(3) == 1, f"Person {idx} should have exactly one 3"
        assert person_scores.count(4) == 1, f"Person {idx} should have exactly one 4"

        for i, score in enumerate(person_scores):
            if score in best_scores:
                top_box_counter[i] += 1

    return any(count >= min_votes for count in top_box_counter.values())


def analyze_directory(txt_folder):
    total = 0
    with_consensus = 0

    for fname in os.listdir(txt_folder):
        if fname.endswith('.txt') and not fname.startswith('._'):
            fpath = os.path.join(txt_folder, fname)
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    raw_text = f.read()
                data = json.loads(json.loads(raw_text))
                scores = data['scores']

                if has_consensus(scores):
                    with_consensus += 1
                total += 1
                print(f"{with_consensus}/{total} = {with_consensus / total:.2%}")
            except Exception as e:
                print(f"[Error] {fname}: {e}")

    ratio = with_consensus / total if total > 0 else 0
    print(f"\nTotal files: {total}")
    print(f"Files with consensus (≥3 people picked same best box): {with_consensus}")
    print(f"Consensus ratio: {ratio:.2%}")


# 路径替换为你的实际路径
analyze_directory("CollectedAnnotationsRaw")
