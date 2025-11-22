import numpy as np
import matplotlib.pyplot as plt
from pylab import mpl
import warnings
warnings.filterwarnings('ignore')


plt.rcParams['font.sans-serif'] = ['SimHei']
mpl.rcParams['font.sans-serif'] = ['SimHei'] #SimHei是黑体的意思


# 预处理
def SNV(set):  # snv预处理
    set = np.array(set, dtype='float_')
    size = len(set)
    for i in range(size):
        # 求标准差
        data_std = np.std(set[i][0:set.shape[1] - 1])  # 每条光谱的标准差
        # 求平均值
        data_average = np.mean(set[i][0:set.shape[1] - 1])  # 每条光谱的平均值
        # SNV计算
        for j in range(set.shape[1]):
            set[i][j] = ((set[i][j] - data_average) / data_std)
    return set

def savgol(data, rank):
    m = 10
    odata = data[:]
    # 处理边缘数据，首尾增加m个首尾项
    for i in range(m):
        odata.insert(0,odata[0])
        odata.insert(len(odata),odata[len(odata)-1])
    # 创建X矩阵
    x = create_x(m, rank)
    # 计算加权系数矩阵B
    b = (x * (x.T * x).I) * x.T
    a0 = b[m]
    a0 = a0.T
    # 计算平滑修正后的值
    ndata = []
    y2 = []
    for i in range(len(data)):
        y = [odata[i + j] for j in range(21)]
        y2.append(y)
    ndata = np.mat(y2) * a0
    ndata = np.reshape(np.array(ndata),np.shape(data)[0])
    ndata = ndata.tolist()
    return ndata

def SG(set):
    batch_Xsavgol = []
    for jj in range(len(set)):
        temp = savgol(set[jj].tolist(), 2)
        batch_Xsavgol.append(temp)  # 卷积平滑滤波
    return np.array(batch_Xsavgol)

