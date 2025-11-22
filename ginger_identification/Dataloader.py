import numpy as np

from torch.utils.data import Dataset
#自定义加载数据集
class MyDataset(Dataset):
    def __init__(self,specs,labels):
        self.specs = specs
        self.labels = labels

    def __getitem__(self, index):
        spec,target = self.specs[index],self.labels[index]
        return spec,target

    def __len__(self):
        return len(self.specs)

def Data_reset(tr_batch,y_tr,te_batch,y_te):
    tr_batch = tr_batch[:, np.newaxis, :]
    te_batch = te_batch[:, np.newaxis, :]
    tr_batch = tr_batch[:, :, :, np.newaxis]
    te_batch = te_batch[:, :, :, np.newaxis]
    return MyDataset(tr_batch,y_tr),MyDataset(te_batch,y_te)