import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import matplotlib.font_manager as fm

# 设置字体为Times New Roman，字号12
font = fm.FontProperties(family='Times New Roman', size=12)
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
# 设置随机种子
torch.manual_seed(42)
# np.random.seed(42)


# ====================== Transformer分类模型 ======================
class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1):
        """
        Transformer分类器

        参数:
        input_dim: 输入特征维度 (CNN提取的特征维度)
        num_classes: 分类类别数
        d_model: Transformer内部维度
        nhead: 多头注意力头数
        num_layers: Transformer编码器层数
        dim_feedforward: 前馈网络维度
        dropout: Dropout概率
        """
        super(TransformerClassifier, self).__init__()

        # 特征嵌入层 (将输入特征映射到Transformer维度)
        self.feature_embedding = nn.Linear(input_dim, d_model)

        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, dropout=dropout)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True  # 使用(batch, seq, feature)格式
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )

    def forward(self, x):
        """
        前向传播

        参数:
        x: 输入特征 (batch_size, input_dim)

        返回:
        logits: 分类logits (batch_size, num_classes)
        """
        # 添加序列维度 (batch_size, 1, input_dim)
        x = x.unsqueeze(1)

        # 特征嵌入
        x = self.feature_embedding(x)  # (batch_size, 1, d_model)

        # 位置编码
        x = self.positional_encoding(x)

        # Transformer编码
        x = self.transformer_encoder(x)  # (batch_size, 1, d_model)

        # 提取序列表示
        x = x.squeeze(1)  # (batch_size, d_model)

        # 分类
        logits = self.classifier(x)

        return logits


class PositionalEncoding(nn.Module):
    """位置编码层"""

    def __init__(self, d_model, max_len=1, dropout=0.1):
        """
        参数:
        d_model: 特征维度
        max_len: 最大序列长度
        dropout: Dropout概率
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵 (1, max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        前向传播

        参数:
        x: 输入张量 (batch_size, seq_len, d_model)

        返回:
        x + 位置编码
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# ====================== 训练与评估函数 ======================
def train_transformer(model, train_loader, criterion, optimizer, device):
    """训练Transformer模型"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for features, labels in train_loader:
        features, labels = features.to(device), labels.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(features)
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
    return train_loss, train_acc


def evaluate_transformer(model, data_loader, criterion, device):
    """评估Transformer模型"""

    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_features = []
    features = None

    def get_features(module, input, output):
        nonlocal features
        features = output.detach()

    # 假设我们获取最后一层Transformer层之前的特征
    # 根据你的模型结构可能需要调整

    hook = model.transformer_encoder.layers[-1].register_forward_hook(get_features)

    with torch.no_grad():
        for features, labels in data_loader:
            features, labels = features.to(device), labels.to(device)

            # 前向传播
            outputs = model(features)
            loss = criterion(outputs, labels)

            # 统计信息
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            # 新增：收集特征
            features_reshaped = features  # 转换为(batch_size, seq_len, d_model)
            features_pooled = torch.mean(features_reshaped, dim=1)  # 在序列维度上取平均
            all_features.append(features_pooled.cpu().numpy())

    # 新增：移除钩子
    hook.remove()
    # 新增：处理特征并可视化
    all_features = np.vstack(all_features)
    # visualize_features(all_features, np.array(all_labels), "transformer_feature_distribution")
    val_loss = running_loss / len(data_loader)
    val_acc = accuracy_score(all_labels, all_preds)
    return val_loss, val_acc, np.array(all_labels), np.array(all_preds)


# 新增：特征可视化函数
def visualize_features(features, labels, filename):
    """使用t-SNE降维并可视化特征分布，添加置信椭圆"""
    # 使用t-SNE降维到2D
    from matplotlib.patches import Ellipse
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    features_2d = tsne.fit_transform(features)

    # 创建可视化图形
    plt.figure(figsize=(10, 8))

    # 获取唯一类别
    colors = ['#C1E0DB', '#CCD376', '#A28CC2']  # 为三类样本分配不同颜色
    markers = ['o', 's', '^']  # 为三类样本分配不同标记
    unique_labels = np.unique(labels)
    labels_dict = {0: 'NS_ginger', 1: 'LS_ginger', 2: 'HS_ginger'}  # 标签名称

    # 为每个类别绘制散点和置信椭圆
    for i, label in enumerate(unique_labels):
        indices = labels == label
        class_points = features_2d[indices]

        # 绘制散点
        plt.scatter(class_points[:, 0], class_points[:, 1],
                    color=colors[i], marker=markers[i],
                    label=labels_dict.get(label, f'Class {label}'), alpha=0.7, s=15)
        from scipy.stats import chi2
        # 绘制置信椭圆
        if len(class_points) > 1:  # 确保有足够的点来绘制椭圆
            # 计算椭圆的参数
            cov = np.cov(class_points, rowvar=False)
            lambda_, v = np.linalg.eig(cov)
            lambda_ = np.sqrt(lambda_)

            # 设置置信水平（95%）
            confidence_level = 0.95
            chi2_val = np.sqrt(chi2.ppf(confidence_level, 2))

            # 椭圆的宽度和高度
            width = lambda_[0] * chi2_val * 2
            height = lambda_[1] * chi2_val * 2

            # 椭圆的中心点
            center = np.mean(class_points, axis=0)

            # 椭圆的旋转角度
            angle = np.rad2deg(np.arctan2(v[1, 0], v[0, 0]))

            # 创建椭圆
            ellipse = Ellipse(xy=center, width=width, height=height, angle=angle,
                              edgecolor=colors[i], fc='None', lw=2, linestyle='--', alpha=0.7)

            # 添加椭圆到图表
            plt.gca().add_patch(ellipse)

    # plt.title('Feature Distribution in Transformer Space', fontproperties=font)
    plt.xlabel('t-SNE D1', fontproperties=font)
    plt.ylabel('t-SNE D2', fontproperties=font)
    plt.legend(prop=font)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()
    plt.close()

def plot_learning_curves(train_losses, val_losses, train_accs, val_accs):
    """绘制学习曲线"""
    plt.figure(figsize=(12, 5))

    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.title('训练与验证损失')
    plt.xlabel('迭代次数')
    plt.ylabel('损失')
    plt.legend()
    plt.grid(True)

    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='训练准确率')
    plt.plot(val_accs, label='验证准确率')
    plt.title('训练与验证准确率')
    plt.xlabel('迭代次数')
    plt.ylabel('准确率')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('transformer_learning_curves.png')
    plt.close()
