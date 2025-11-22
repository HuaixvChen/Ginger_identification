import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def read_and_split_data(folder_path):
    # 获取所有CSV文件
    all_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]

    # 专门处理"csv 1 .csv"格式的文件名
    def extract_number(filename):
        # 移除空格并提取数字部分
        cleaned = filename.replace(" ", "")  # 移除所有空格
        base_name = cleaned.split('.')[0]  # 去除扩展名

        # 检查是否是"csvX"格式（X是数字）
        if base_name.startswith("csv") and base_name[3:].isdigit():
            return int(base_name[3:])

        # 尝试直接提取数字
        numbers = ''.join(filter(str.isdigit, filename))
        if numbers:
            return int(numbers)

        # 如果都不行，返回0（会排在最前面）
        return 0

    # 按提取的数字排序
    all_files.sort(key=extract_number)

    # 初始化三个数组
    group = []
    label = []
    group1 = []  # 1-34
    group2 = []  # 35-67
    group3 = []  # 68-100

    # 读取并处理每个文件
    for idx, filename in enumerate(all_files):
        file_path = os.path.join(folder_path, filename)

        try:
            # 使用pandas读取CSV文件
            df = pd.read_csv(file_path, header=None, dtype={1: np.float64})

            # 提取第二列数据
            col2 = df.iloc[:, 1].values
            group.append(col2)
            # 根据序号分配到不同组
            if idx < 34:  # 0-33 (共34个) → 文件1-34
                group1.append(col2)
                label.append(0)
            elif idx < 67:  # 34-66 (共33个) → 文件35-67
                group2.append(col2)
                label.append(1)
            else:  # 67-99 (共33个) → 文件68-100
                group3.append(col2)
                label.append(2)

        except Exception as e:
            print(f"处理文件 {filename} 时出错: {str(e)}")

    # 转换为二维数组并确保形状一致
    def to_2d_array(data_list, expected_rows=1557):
        # 检查并统一数据长度
        for i, arr in enumerate(data_list):
            if len(arr) < expected_rows:
                # 不足则填充0
                data_list[i] = np.pad(arr, (0, expected_rows - len(arr)), 'constant')
            elif len(arr) > expected_rows:
                # 超过则截断
                data_list[i] = arr[:expected_rows]
        return np.array(data_list)

    # 转换为二维数组
    array = to_2d_array(group)
    array1 = to_2d_array(group1)
    array2 = to_2d_array(group2)
    array3 = to_2d_array(group3)

    return array, np.array(label), array1, array2, array3

def split_data_by_group(X, y, train_ratio=0.8, random_seed=20):
    # 获取所有唯一标签
    unique_labels = np.unique(y)

    train_data = []
    test_data = []
    train_labels = []
    test_labels = []

    # 为每个组独立划分
    for label in unique_labels:
        # 获取当前组的数据和标签
        group_indices = np.where(y == label)[0]
        group_X = X[group_indices]
        group_y = y[group_indices]

        # 计算训练集大小
        n_samples = len(group_X)
        n_train = int(n_samples * train_ratio)

        # 设置随机种子
        np.random.seed(random_seed)

        # 生成随机索引
        indices = np.arange(n_samples)
        np.random.shuffle(indices)

        # 划分训练集和测试集
        train_idx = indices[:n_train]
        test_idx = indices[n_train:]

        train_data.append(group_X[train_idx])
        test_data.append(group_X[test_idx])
        train_labels.append(group_y[train_idx])
        test_labels.append(group_y[test_idx])

    # 合并所有组的数据
    X_train = np.concatenate(train_data)
    X_test = np.concatenate(test_data)
    y_train = np.concatenate(train_labels)
    y_test = np.concatenate(test_labels)

    return np.array(X_train), np.array(X_test), y_train, y_test