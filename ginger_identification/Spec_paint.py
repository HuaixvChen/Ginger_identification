import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from matplotlib import font_manager as fm
# 光谱图绘制函数
def PlotSpectrum(new_data1, data2=None, data3=None, labels=None):

    """
    绘制多组光谱数据对比图

    参数:
    new_data1 -- 第一组光谱数据 (2D数组: 光谱数×波长点数)
    data2 -- 第二组光谱数据 (可选)
    data3 -- 第三组光谱数据 (可选)
    labels -- 各组数据的标签 (列表)
    """
    from matplotlib import font_manager as fm
    # 设置Times New Roman字体
    font_path = fm.findfont(fm.FontProperties(family='Times New Roman'))
    font_prop = fm.FontProperties(fname=font_path, size=12)

    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=300)

    # 生成波长数组
    num_points = new_data1.shape[1]
    x = np.linspace(4000, 4000 + (num_points - 1) * 3.85356, num_points)

    # 设置颜色和标签
    colors = ['#4C72B0', '#DD8452', '#55A868']  # 鲜明对比色
    if labels is None:
        labels = ['NS_ginger', 'LS_ginger', 'HS_ginger']

    # 绘制第一组数据
    for i in range(len(new_data1)):
        ax.plot(x, new_data1[i, :], linewidth=0.6,
                label=labels[0] if i == 0 else "")

    # 绘制第二组数据（如果提供）
    if data2 is not None:
        for i in range(len(data2)):
            ax.plot(x, data2[i, :], linewidth=0.6,
                    label=labels[1] if i == 0 else "")

    # 绘制第三组数据（如果提供）
    if data3 is not None:
        for i in range(len(data3)):
            ax.plot(x, data3[i, :], linewidth=0.6,
                    label=labels[2] if i == 0 else "")

    # 设置图表属性
    ax.set_xlim(4000, 10000)
    ax.set_xlabel('Wavelength(cm\u207B\u00B9)', fontproperties=font_prop)
    ax.set_ylabel('Absorbance', fontproperties=font_prop)

    # 设置刻度字体
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(font_prop)
        label.set_fontsize(10)

    # 添加图例
    handles, labels = ax.get_legend_handles_labels()
    unique_labels = dict(zip(labels, handles))
    # ax.legend(unique_labels.values(), unique_labels.keys(),
    #           prop=font_prop, loc='best', frameon=True)

    # 反转x轴
    ax.invert_xaxis()

    # 添加网格
    # ax.grid(True, alpha=0.3, linestyle='--')

    # 优化布局
    plt.tight_layout()

    return plt

def Mean_PlotSpectrum(new_data1, new_data2,new_data3, flag):
    # new_data = np.delete(new_data, 0, axis=1)
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(5.2,4.2),dpi=300)
    # 生成波长数组

    x = np.linspace(4000, 4000 + (1557 - 1) * 3.85356, 1557)

    # colors = ['red','green','blue']
    plt.rcParams['font.size'] = 12  # 用来正常显示中文标签
    # for i in range(len(new_data2)):
    plt.plot(x, new_data1, linewidth=1.3, label=flag[0])
    plt.plot(x,new_data2,linewidth = 1.3, label=flag[1])
    # for i in range(len(new_data3)):
    # for i in range(len(new_data1)):


    plt.plot(x, new_data3, linewidth=1.3, label=flag[2])

    # 标注样式设置
    text_offset = 0.02  # 文本垂直偏移量
    fontsize = 12
    fontname = 'Times New Roman'
    # 查找每条曲线的所有局部峰值
    def find_local_peaks(data, prominence=0.01, distance=70):
        """找出数据中的局部峰值点"""
        peaks, properties = find_peaks(data, prominence=prominence, distance=distance)
        return x[peaks], data[peaks]

    peaks_x1, peaks_y1 = find_local_peaks(new_data1)
    peaks_x2, peaks_y2 = find_local_peaks(new_data2)

    arrow_style = dict(arrowstyle="->", connectionstyle="arc3", color='black', linewidth=0.8, alpha=0.7)
    # # 标注鲜材的峰值
    for px, py in zip(peaks_x1, peaks_y1):
        plt.annotate(f'{int(px)}nm',
                     xy=(px, py),
                     xytext=(px, py + text_offset),
                     ha='center', va='bottom',
                     fontsize=fontsize, fontname=fontname,
                     arrowprops=dict(arrowstyle='-', color='red', alpha=0.7),
                     color='red')
    #
    # # 标注气干材的峰值
    # for px, py in zip(peaks_x2, peaks_y2):
    #     plt.annotate(f'{int(px)}nm',
    #                  xy=(px, py),
    #                  xytext=(px, py + text_offset),
    #                  ha='center', va='bottom',
    #                  fontsize=fontsize, fontname=fontname,
    #                  arrowprops=dict(arrowstyle='-', color='green', alpha=0.7),
    #                  color='green')

    # 标注落叶松的峰值
    for px, py in zip(peaks_x1, peaks_y1):
        plt.plot(px, py, 'bo', markersize=3)  # 在峰值点添加标记
        plt.annotate(f'{int(px)} cm\u207B\u00B9',
                     xy=(px, py),
                     xytext=(px, py + text_offset),
                     ha='center', va='bottom',
                     fontsize=fontsize, fontname=fontname, color='black',
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", alpha=0.8),
                     arrowprops=arrow_style)

    fonts = 12
    font = {
        'family':'Times New Roman',
        'size':12
    }
    plt.xlim(4000,10000)
    plt.legend(prop=font, loc='left')
    plt.xlabel('Wavelength(cm\u207B\u00B9)',fontproperties='Times New Roman')
    plt.ylabel('Absorbance',fontproperties='Times New Roman')
    plt.yticks(fontsize=fonts,fontproperties='Times New Roman')
    plt.xticks(fontsize=fonts,fontproperties='Times New Roman')
    # 反转x轴


    plt.gca().invert_xaxis()
    plt.tight_layout(pad=0.3)
    # plt.grid(True)

    return plt

# 特征提取后的图像
def Feature_PlotSpectrum(new_data1, data2=None,labels=None):

    """
    绘制多组光谱数据对比图

    参数:
    new_data1 -- 第一组光谱数据 (2D数组: 光谱数×波长点数)
    data2 -- 第二组光谱数据 (可选)
    data3 -- 第三组光谱数据 (可选)
    labels -- 各组数据的标签 (列表)
    """
    from matplotlib import font_manager as fm
    # 设置Times New Roman字体
    font_path = fm.findfont(fm.FontProperties(family='Times New Roman'))
    font_prop = fm.FontProperties(fname=font_path, size=12)

    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=300)

    # 生成波长数组
    num_points = new_data1.shape[1]
    x = np.linspace(0, 0 + (num_points) * 1, num_points)

    # 设置颜色和标签
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 鲜明对比色
    if labels is None:
        labels = ['Class 1', 'Class 2', 'Class 3']

    # 绘制第一组数据
    for i in range(len(new_data1)):
        ax.plot(x, new_data1[i, :], linewidth=1,
                label=labels[0] if i == 0 else "")

    # 绘制第二组数据（如果提供）
    if data2 is not None:
        for i in range(len(data2)):
            ax.plot(x, data2[i, :], linewidth=1,
                    label=labels[1] if i == 0 else "")


    # 设置图表属性
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel('Feature_index', fontproperties=font_prop)
    ax.set_ylabel('Absorbance', fontproperties=font_prop)
    # 设置刻度字体
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(font_prop)
        label.set_fontsize(12)
    return plt