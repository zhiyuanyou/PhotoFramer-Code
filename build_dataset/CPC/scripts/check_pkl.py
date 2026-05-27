import pickle


if __name__ == "__main__":
    with open('pdefined_anchor.pkl', 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    print(type(data))  # 查看数据类型
    for meta in data:
        print(len(meta))        # 打印内容或根据类型进一步处理
