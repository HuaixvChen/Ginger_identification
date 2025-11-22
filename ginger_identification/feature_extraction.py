import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"  # 修复Protobuf兼容性问题
import numpy as np
from scipy.stats import ttest_ind
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

"""光谱数据集加载器"""


class SpectraDataset(Dataset):
    """光谱数据集加载器"""
    def __init__(self, spectra, labels):
        """
        参数:
        spectra: 光谱数据 (n_samples, n_features)
        labels: 样本标签 (n_samples,)
        """
        # 转换为PyTorch张量
        self.spectra = torch.tensor(spectra, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.spectra)

    def __getitem__(self, idx):
        return self.spectra[idx].unsqueeze(0), self.labels[idx]  # 添加通道维度

class SpectraCNN(nn.Module):
    """1D-CNN光谱分类模型"""
    def __init__(self, input_length, num_classes=3, epsilon=0):
        """
        参数:
        input_length: 光谱长度
        num_classes: 分类类别数
        epsilon: 防止零值的小常数
        """
        super(SpectraCNN, self).__init__()
        self.epsilon = epsilon

        # 卷积块1
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(16)

        # 卷积块2
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(32)

        # 卷积块3
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(64)

        # 池化层 (使用自适应池化处理不同输入长度)
        self.pool = nn.AdaptiveAvgPool1d(1)

        # 全连接层
        self.fc1 = nn.Linear(64, 32)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(32, num_classes)

        # 防止零值的激活函数
        self.elu = nn.ReLU()
        self.softplus = nn.Softplus()

    def forward(self, x):
        # 卷积块1: ELU激活 + 批归一化
        x = self.elu(self.bn1(self.conv1(x)))
        x = F.max_pool1d(x, kernel_size=2, stride=2, padding=0)

        # 卷积块2: Softplus激活 (始终为正)
        x = self.softplus(self.bn2(self.conv2(x)))
        x = F.max_pool1d(x, kernel_size=2, stride=2, padding=0)

        # 卷积块3: ELU激活
        x = self.elu(self.bn3(self.conv3(x)))
        x = F.max_pool1d(x, kernel_size=2, stride=2, padding=0)

        # 全局特征提取
        features = self.pool(x).squeeze(-1)  # [batch_size, 128]

        # 添加微小正值防止零值
        features = features + self.epsilon

        # 分类部分
        x = self.elu(self.fc1(features))
        x = self.dropout(x)
        x = self.fc2(x)
        return x, features

def train_and_extract_features(train_dataset, test_dataset, num_classes, epochs=50, batch_size=32, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 获取输入长度
    sample_spectra, _ = train_dataset[0]
    input_length = sample_spectra.shape[-1]

    # 初始化模型
    model = SpectraCNN(input_length, num_classes=num_classes).to(device)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 训练模型
    # print("\n开始训练模型...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for spectra, labels in train_loader:
            spectra, labels = spectra.to(device), labels.to(device)

            # 前向传播
            optimizer.zero_grad()
            outputs, _ = model(spectra)
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 统计信息
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total

    # 提取训练集特征
    model.eval()
    train_features = []
    train_labels = []

    with torch.no_grad():
        for spectra, labels in train_loader:
            spectra = spectra.to(device)
            _, features = model(spectra)
            train_features.append(features.cpu().numpy())
            train_labels.append(labels.cpu().numpy())

    train_features = np.vstack(train_features)
    train_labels = np.concatenate(train_labels)

    # 提取测试集特征
    test_features = []
    test_labels = []

    with torch.no_grad():
        for spectra, labels in test_loader:
            spectra = spectra.to(device)
            _, features = model(spectra)
            test_features.append(features.cpu().numpy())
            test_labels.append(labels.cpu().numpy())

    test_features = np.vstack(test_features)
    test_labels = np.concatenate(test_labels)

    # 在测试集上评估模型
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for spectra, labels in test_loader:
            spectra, labels = spectra.to(device), labels.to(device)
            outputs, _ = model(spectra)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    test_acc = accuracy_score(all_labels, all_preds)

    return train_features, test_features, train_labels, test_labels, model

def t_sampling_feature_selection(X, y, top_k=100):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    y = np.asarray(y).flatten()
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("需要至少两个类别进行T采样")

    # 计算每个特征的T统计量
    t_scores = np.zeros(X.shape[1])
    for i in range(X.shape[1]):
        max_t = 0
        # 处理多类别情况
        for j in range(len(classes)):
            for k in range(j + 1, len(classes)):
                class_j = X_scaled[y == classes[j], i]
                class_k = X_scaled[y == classes[k], i]
                t_stat, _ = ttest_ind(class_j, class_k)
                if np.abs(t_stat) > np.abs(max_t):
                    max_t = t_stat
        t_scores[i] = max_t

    # 选择top_k个特征
    sorted_indices = np.argsort(np.abs(t_scores))[::-1]
    selected_features = sorted_indices[:top_k]

    return selected_features, t_scores

def cars(X, y, n_comp=5, N=50, select_ratio=0.1, alpha=0.99):
    n_samples, n_variables = X.shape
    selected_idx = np.arange(n_variables)
    mse_history = []
    selected_history = []

    # 初始化权重
    weights = np.ones(n_variables)

    for i in range(N):
        # 计算保留的变量数
        keep_num = int(np.ceil(n_variables * select_ratio * (alpha ** i)))

        # 根据权重选择变量
        prob = weights / np.sum(weights)
        selected_idx = np.random.choice(
            n_variables, size=keep_num, replace=False, p=prob
        )
        selected_idx.sort()

        # 使用PLS评估当前选择
        X_sub = X[:, selected_idx]
        pls = PLSRegression(n_components=min(n_comp, keep_num))
        pls.fit(X_sub, y)
        y_pred = pls.predict(X_sub)
        mse = np.mean((y_pred.ravel() - y) ** 2)
        mse_history.append(mse)
        selected_history.append(selected_idx.copy())

        # 更新权重：基于回归系数
        coef = np.zeros(n_variables)
        coef[selected_idx] = np.abs(pls.coef_.ravel())
        weights = coef / np.max(coef)  # 归一化

    # 选择MSE最低的迭代结果
    best_iter = np.argmin(mse_history)
    return selected_history[best_iter]

def gwo(X, y, n_packs=10, max_iter=100, n_comp=5, n_features=20):
    n_samples, n_variables = X.shape
    alpha_pos = np.zeros(n_variables)  # α狼位置
    beta_pos = np.zeros(n_variables)  # β狼位置
    delta_pos = np.zeros(n_variables)  # δ狼位置

    # 适应度函数
    def fitness(solution):
        selected = np.where(solution > 0.5)[0]
        if len(selected) < 2:
            return float('inf')
        X_sub = X[:, selected]
        pls = PLSRegression(n_components=min(n_comp, len(selected)))
        pls.fit(X_sub, y)
        y_pred = pls.predict(X_sub)
        return np.mean((y_pred.ravel() - y) ** 2)

    # 初始化狼群
    wolves = np.random.rand(n_packs, n_variables)
    fitnesses = np.array([fitness(w) for w in wolves])

    # 更新领袖
    sorted_idx = np.argsort(fitnesses)
    alpha_pos = wolves[sorted_idx[0]].copy()
    beta_pos = wolves[sorted_idx[1]].copy()
    delta_pos = wolves[sorted_idx[2]].copy()

    # 迭代优化
    for iter in range(max_iter):
        a = 2 - iter * (2 / max_iter)  # 线性衰减

        for i in range(n_packs):
            # 更新位置
            A1 = 2 * a * np.random.rand() - a
            C1 = 2 * np.random.rand()
            D_alpha = np.abs(C1 * alpha_pos - wolves[i])
            X1 = alpha_pos - A1 * D_alpha

            A2 = 2 * a * np.random.rand() - a
            C2 = 2 * np.random.rand()
            D_beta = np.abs(C2 * beta_pos - wolves[i])
            X2 = beta_pos - A2 * D_beta

            A3 = 2 * a * np.random.rand() - a
            C3 = 2 * np.random.rand()
            D_delta = np.abs(C3 * delta_pos - wolves[i])
            X3 = delta_pos - A3 * D_delta

            wolves[i] = (X1 + X2 + X3) / 3

            # 计算适应度
            current_fitness = fitness(wolves[i])

            # 更新领袖
            if current_fitness < fitnesses[i]:
                fitnesses[i] = current_fitness
                if current_fitness < fitness(alpha_pos):
                    delta_pos = beta_pos.copy()
                    beta_pos = alpha_pos.copy()
                    alpha_pos = wolves[i].copy()
                elif current_fitness < fitness(beta_pos):
                    delta_pos = beta_pos.copy()
                    beta_pos = wolves[i].copy()
                elif current_fitness < fitness(delta_pos):
                    delta_pos = wolves[i].copy()

    # 二值化处理
    best_solution = (alpha_pos > 0.5).astype(int)
    return np.where(best_solution)[0]

def spa(X, y, max_vars=20):
    X = np.asarray(X)
    y = np.asarray(y).ravel()

    n_samples, n_vars = X.shape
    selected = []
    xk = X.copy()

    # 标准化
    xk = (xk - xk.mean(axis=0)) / (xk.std(axis=0, ddof=1) + 1e-8)

    # 初始选择：与y相关性最高的波长
    corr = np.array([np.abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(n_vars)])
    selected.append(np.argmax(corr))

    # 修复1：初始化投影范数数组
    projection_norms = np.zeros(n_vars)

    for k in range(1, max_vars):
        # 获取当前已选特征对应的矩阵
        X_selected = xk[:, selected]

        # 修复2：计算残差矩阵
        P = np.zeros((n_vars, n_samples))

        for j in range(n_vars):
            if j not in selected:
                xj = xk[:, j]

                try:
                    # 修复3：避免直接计算逆矩阵
                    # 使用最小二乘法计算投影系数
                    beta = np.linalg.lstsq(X_selected, xj, rcond=None)[0]
                    # 计算投影残差
                    residual = xj - X_selected @ beta
                    # 计算投影向量的范数
                    projection_norms[j] = np.linalg.norm(residual)
                except np.linalg.LinAlgError:
                    projection_norms[j] = 0
            else:
                # 已选特征的范数设为负无穷
                projection_norms[j] = -np.inf

        # 选择投影向量范数最大的波长
        new_feature = np.argmax(projection_norms)
        selected.append(new_feature)

        # 修复4：重置当前特征的范数
        projection_norms[new_feature] = -np.inf

    return np.array(selected)


def pls_fitness(selected, X, y, alpha=0.01, beta=0.001):
    X = np.asarray(X)
    y = np.asarray(y).ravel()

    # 将二进制向量转换为索引
    idx = np.where(selected > 0.5)[0]
    n_selected = len(idx)

    # 如果没有选择特征，返回一个很大的值
    if n_selected < 1:
        return 1e6

    # 使用PLS模型评估
    try:
        # 限制最小成分数
        n_components = min(5, max(1, n_selected // 10))
        pls = PLSRegression(n_components=n_components)

        # 5折交叉验证
        y_pred = cross_val_predict(pls, X[:, idx], y, cv=5)
        mse = mean_squared_error(y, y_pred)

        # 加入特征数量惩罚项 (线性惩罚)
        feature_penalty = alpha * n_selected

        # 加入稀疏性惩罚项 (非线性惩罚，鼓励更少特征)
        sparsity_penalty = beta * (n_selected ** 1.5)

        # 综合适应度 = MSE + 特征数量惩罚 + 稀疏性惩罚
        fitness = mse + feature_penalty + sparsity_penalty

        return fitness

    except Exception as e:
        # 计算错误时返回大值
        return 1e6
