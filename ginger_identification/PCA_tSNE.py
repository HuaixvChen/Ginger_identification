import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
import scipy.stats as stats

# 设置全局字体为Times New Roman，字号12
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12


def confidence_ellipse(x, y, ax, n_std=2.0, facecolor='none', edgecolor='k', alpha=0.3, **kwargs):
    """
    为数据点绘制置信椭圆

    参数:
    x, y: 数据点
    ax: matplotlib轴对象
    n_std: 椭圆大小的标准差倍数
    facecolor: 填充颜色
    edgecolor: 边缘颜色
    alpha: 透明度
    **kwargs: 其他传递给Ellipse的参数
    """
    if x.size != y.size:
        raise ValueError("x和y的尺寸必须相同")

    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])

    # 使用卡方分布获取椭圆的半径
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)

    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      facecolor=facecolor, edgecolor=edgecolor, alpha=alpha, **kwargs)

    # 计算椭圆的位置和方向
    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)

    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)

    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)

    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)


def perform_pca_analysis(X, y, save_path='pca_plot.png'):
    """
    执行PCA分析并绘制带置信椭圆的二维散点图

    参数:
    X: 特征数据 (n_samples, n_features)
    y: 标签数据 (n_samples,)
    save_path: 图片保存路径
    """
    # 执行PCA降维
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    # 创建图形
    fig, ax = plt.subplots(figsize=(8, 6))

    # 获取唯一标签
    unique_labels = np.unique(y)
    colors = ['#C1E0DB', '#CCD376', '#A28CC2']  # 为三类样本分配不同颜色
    markers = ['o', 's', '^']  # 为三类样本分配不同标记
    labels_dict = {0: 'NS_ginger', 1: 'LS_ginger', 2: 'HS_ginger'}  # 标签名称

    # 绘制每类样本和置信椭圆
    for i, label in enumerate(unique_labels):
        idx = y == label
        x_data = X_pca[idx, 0]
        y_data = X_pca[idx, 1]

        # 绘制散点
        ax.scatter(x_data, y_data,
                   c=colors[i], marker=markers[i],
                   label=labels_dict.get(label, f'Class {label}'), alpha=0.7, s=50)

        # 添加置信椭圆 (95%置信区间)
        if len(x_data) > 1:  # 确保有足够的数据点绘制椭圆
            confidence_ellipse(x_data, y_data, ax, n_std=2.0,
                               edgecolor=colors[i], facecolor=colors[i], alpha=0.2)

    # 添加图例和标签
    ax.legend()
    ax.set_xlabel('PC1 (%.2f%%)' % (pca.explained_variance_ratio_[0] * 100))
    ax.set_ylabel('PC2 (%.2f%%)' % (pca.explained_variance_ratio_[1] * 100))
    # ax.set_title('PCA Analysis of Ginger Samples with Confidence Ellipses')

    # 保存图像
    plt.tight_layout()
    plt.close()

    return X_pca


def perform_tsne_analysis(X, y, save_path='tsne_plot.png'):
    """
    执行t-SNE分析并绘制带置信椭圆的二维散点图

    参数:
    X: 特征数据 (n_samples, n_features)
    y: 标签数据 (n_samples,)
    save_path: 图片保存路径
    """
    # 执行t-SNE降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    X_tsne = tsne.fit_transform(X)

    # 创建图形
    fig, ax = plt.subplots(figsize=(8, 6))

    # 获取唯一标签
    unique_labels = np.unique(y)
    colors = ['#C1E0DB', '#CCD376', '#A28CC2']  # 为三类样本分配不同颜色
    markers = ['o', 's', '^']  # 为三类样本分配不同标记
    labels_dict = {0: 'NS_ginger', 1: 'LS_ginger', 2: 'HS_ginger'}  # 标签名称

    # 绘制每类样本和置信椭圆
    for i, label in enumerate(unique_labels):
        idx = y == label
        x_data = X_tsne[idx, 0]
        y_data = X_tsne[idx, 1]

        # 绘制散点
        ax.scatter(x_data, y_data,
                   c=colors[i], marker=markers[i],
                   label=labels_dict.get(label, f'Class {label}'), alpha=0.7, s=50)

        # 添加置信椭圆 (95%置信区间)
        if len(x_data) > 1:  # 确保有足够的数据点绘制椭圆
            confidence_ellipse(x_data, y_data, ax, n_std=2.0,
                               edgecolor=colors[i], facecolor=colors[i], alpha=0.2)

    # 添加图例和标签
    ax.legend()
    ax.set_xlabel('t-SNE D1')
    ax.set_ylabel('t-SNE D2')
    # ax.set_title('t-SNE Analysis of Ginger Samples with Confidence Ellipses')

    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return X_tsne

