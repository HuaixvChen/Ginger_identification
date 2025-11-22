from data_collect import *
from NIR_processing import *
from ML_models import *
from Spec_paint import *
from feature_extraction import *
from NIR_Transformer import *
from PCA_tSNE import *
from cnn_model import *
import warnings
import os
import torch
from sklearn.model_selection import StratifiedKFold

from thop import profile, clever_format
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

warnings.filterwarnings('ignore')


def Fea_1D_CNN(X_train, X_test, y_train, y_test):
    # 配置参数
    BATCH_SIZE = 16
    EPOCHS = 100
    LEARNING_RATE = 0.0001
    NUM_CLASSES = 3  # 根据您的数据设置类别数量
    # 数据标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    tr_dataset = SpectraDataset(X_train_scaled, y_train)
    te_dataset = SpectraDataset(X_test_scaled, y_test)

    # 训练模型并提取特征
    train_features, test_features, train_labels, test_labels, model = train_and_extract_features(
        tr_dataset, te_dataset,
        num_classes=NUM_CLASSES,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE
    )

    return train_features,test_features

def Feature_part_connect(tr_nir, te_nir, y_tr, y_te, tr_label):

    tr_part_1, te_part_1 = Fea_1D_CNN(tr_nir, te_nir, y_tr, y_te) #NIR+1D_CNN

    selected_idx, t_scores = t_sampling_feature_selection(
            tr_nir, tr_label, top_k=200
    )
    tr_nir1 = tr_nir[:, selected_idx]
    te_nir1 = te_nir[:, selected_idx]
    tr_part_2, te_part_2 = Fea_1D_CNN(tr_nir1, te_nir1, y_tr, y_te) #NIR+T采样+1D_CNN
    selected_idx, t_scores = t_sampling_feature_selection(
            tr_nir1, tr_label, top_k=100
    )
    tr_nir2 = tr_nir1[:, selected_idx]
    te_nir2 = te_nir1[:, selected_idx]
    tr_part_3, te_part_3 = Fea_1D_CNN(tr_nir2, te_nir2, y_tr, y_te) #NIR+T采样+T采样+1D_CNN

    return np.hstack((tr_part_1, tr_part_2, tr_part_3)), np.hstack((te_part_1, te_part_2, te_part_3))


def Feature_nir(tr_nir, te_nir, tr_label, te_label):
    label_encoder = LabelEncoder()
    y_tr = label_encoder.fit_transform(tr_label)
    y_te = label_encoder.fit_transform(te_label)
    tr_nir1, te_nir1 = Feature_part_connect(tr_nir, te_nir, y_tr, y_te, tr_label)
    tr_nir2, te_nir2 = Feature_part_connect(SNV(tr_nir), SNV(te_nir), y_tr, y_te, tr_label)
    tr_nir3, te_nir3 = Feature_part_connect(SG(tr_nir), SG(te_nir), y_tr, y_te, tr_label)
    tr_feature = np.hstack((tr_nir1, tr_nir2, tr_nir3))
    te_feature = np.hstack((te_nir1, te_nir2, te_nir3))
    return tr_feature, te_feature

def NIR_Trans(tr_feature, tr_label, te_feature, te_label, input_dim):
    # Transformer参数
    INPUT_DIM = input_dim  # CNN特征维度
    NUM_CLASSES = 3  # 分类类别数
    BATCH_SIZE = 16
    EPOCHS = 100
    LEARNING_RATE = 0.0001
    D_MODEL = 64  # Transformer内部维度
    NHEAD = 4  # 注意力头数
    NUM_LAYERS = 3  # Transformer层数
    DROPOUT = 0.3
    # 检查设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label_encoder = LabelEncoder()
    y_tr = label_encoder.fit_transform(tr_label)
    y_te = label_encoder.fit_transform(te_label)

    # 准备训练数据用于K折交叉验证
    train_features = torch.tensor(tr_feature, dtype=torch.float32)
    train_labels = torch.tensor(y_tr, dtype=torch.long)

    test_dataset = TensorDataset(
        torch.tensor(te_feature, dtype=torch.float32),
        torch.tensor(y_te, dtype=torch.long)
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    K = 5
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)
    # 存储每折的结果
    fold_train_losses = []
    fold_val_losses = []
    fold_train_accs = []
    fold_val_accs = []
    fold_best_accs = []

    print(f"开始{K}折交叉验证...")

    for fold, (train_idx, val_idx) in enumerate(skf.split(tr_feature, y_tr)):
        print(f"\n第 {fold + 1}/{K} 折:")
        # 划分训练集和验证集
        train_fold = TensorDataset(train_features[train_idx], train_labels[train_idx])
        val_fold = TensorDataset(train_features[val_idx], train_labels[val_idx])

        train_loader = DataLoader(train_fold, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_fold, batch_size=BATCH_SIZE, shuffle=False)

        # 初始化模型
        model = TransformerClassifier(
            input_dim=INPUT_DIM,
            num_classes=NUM_CLASSES,
            d_model=D_MODEL,
            nhead=NHEAD,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=100, verbose=False
        )

        # 存储当前折的训练历史
        train_loss_history = []
        val_loss_history = []
        train_acc_history = []
        val_acc_history = []

        for epoch in range(EPOCHS):
            # 训练
            train_loss, train_acc = train_transformer(model, train_loader, criterion, optimizer, device)
            # 验证
            val_loss, val_acc, _, _ = evaluate_transformer(model, val_loader, criterion, device)
            # 记录历史
            train_loss_history.append(train_loss)
            val_loss_history.append(val_loss)
            train_acc_history.append(train_acc)
            val_acc_history.append(val_acc)

            # 学习率调度
            scheduler.step(val_acc)


        fold_train_losses.append(train_loss_history)
        fold_val_losses.append(val_loss_history)
        fold_train_accs.append(train_acc_history)
        fold_val_accs.append(val_acc_history)

    print(f"\n{K}折交叉验证结果:")
    for i in range(K):
        print(f"第 {i + 1} 折最佳准确率: {fold_best_accs[i]:.4f}")
    print(f"平均最佳准确率: {np.mean(fold_best_accs):.4f} ± {np.std(fold_best_accs):.4f}")

    # 使用全部训练数据训练最终模型
    print("\n使用全部训练数据训练最终模型...")
    train_dataset = TensorDataset(train_features, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 初始化最终模型
    model = TransformerClassifier(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10, verbose=True
    )

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # 训练
        train_loss, train_acc = train_transformer(model, train_loader, criterion, optimizer, device)
        # 验证
        val_loss, val_acc, _, _ = evaluate_transformer(model, test_loader, criterion, device)

        # 学习率调度
        scheduler.step(val_acc)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_transformer_classifier.pth")

    # 加载最佳模型进行最终测试
    model.load_state_dict(torch.load("best_transformer_classifier.pth"))

    import time
    start_time = time.perf_counter()
    test_loss, test_acc, test_true, test_pred = evaluate_transformer(model, test_loader, criterion, device)
    end_time = time.perf_counter()

    avg_inference_time = end_time - start_time
    print(f"Average Inference Time per Spectrum: {avg_inference_time:.4f} ms")
    print(f"Throughput: {1000 / avg_inference_time:.2f} spectra/second")

    print(classification_report(test_true, test_pred, digits=4))
    print(test_true)
    print(test_pred)

    return test_acc


g_nir_path = 'E:/ASSIGN/ganjiang/CSV/'

if __name__ == '__main__':
    for xx in range(1):
        g_nirs, labels, n_s, l_s, h_s = read_and_split_data(g_nir_path)
        tr_nir, te_nir, tr_label, te_label = split_data_by_group(g_nirs, labels, 0.8,1)
        tr_feature, te_feature = Feature_nir(tr_nir, te_nir, tr_label, te_label)
        acc_te = NIR_Trans(tr_feature, tr_label, te_feature, te_label,len(tr_feature[0]))



# See PyCharm help at https://www.jetbrains.com/help/pycharm/
