import json

# 路径设置
train_path = 'your_absolute_dataset_path/GAIC/metas/mos_train.json'
test_path = 'your_absolute_dataset_path/GAIC/metas/mos_test.json'

# 读取数据
with open(train_path) as f:
    train_data = json.load(f)
with open(test_path) as f:
    test_data = json.load(f)

all_data = train_data + test_data

# 统计计数
bins = {
    "[1,2)": 0,
    "[2,3)": 0,
    "[3,4)": 0,
    "[4,5]": 0
}

for item in all_data:
    score = item.get("mos_norm_global", None)
    if score is None:
        continue
    if 1 <= score < 2:
        bins["[1,2)"] += 1
    elif 2 <= score < 3:
        bins["[2,3)"] += 1
    elif 3 <= score < 4:
        bins["[3,4)"] += 1
    elif 4 <= score <= 5:
        bins["[4,5]"] += 1

total = sum(bins.values())

# 打印比例
print("Distribution of mos_norm_global:")
for k, v in bins.items():
    print(f"{k}: {v} ({v / total:.2%})")
