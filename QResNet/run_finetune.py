import os
import random
import time

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

from models.hybrid_layer import Net           # ResNet50 + 量子头
from app.train import train_network
from app.losses import FocalLoss


# -----------------------------
# 工具函数
# -----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


class SubsetWithTransform(Dataset):
    """
    使用同一个 ImageFolder 基础数据，
    通过 indices + transform 构造 train / val 两个子集。
    """
    def __init__(self, base_dataset, indices, transform):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.transform = transform
        # 方便后续使用
        self.classes = getattr(base_dataset, "classes", None)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        path, target = self.base_dataset.samples[real_idx]
        img = self.base_dataset.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def build_datasets_finetune(data_dir: str,
                            img_size: int = 224,
                            val_ratio: float = 0.2,
                            seed: int = 42):
    """
    第二阶段微调使用的数据集构造函数：
    - 划分方式与第一阶段一致（Stratified + 同一个 random_state）
    - 训练增强比第一阶段“弱”，更贴近验证分布
    """
    base_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
    ])
    # 先用一个简单 transform 读取路径 / labels
    base_dataset = datasets.ImageFolder(data_dir, transform=base_transform)

    class_names = base_dataset.classes
    num_samples = len(base_dataset)

    labels = [y for _, y in base_dataset.samples]
    idx_all = np.arange(num_samples)

    # 与第一阶段相同的 stratified 分割（依赖相同 random_state 和数据顺序）
    train_idx, val_idx = train_test_split(
        idx_all,
        test_size=val_ratio,
        stratify=labels,
        random_state=seed
    )

    # --------- 第二阶段“弱一点”的 train / val transform ---------
    # 目的：减少过强的随机性，让模型在更接近 Val 的分布上细致收敛
    train_transform = transforms.Compose([
        transforms.Resize((img_size + 16, img_size + 16)),
        transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = SubsetWithTransform(base_dataset, train_idx, train_transform)
    val_dataset = SubsetWithTransform(base_dataset, val_idx, val_transform)

    # 统计分布，便于确认和第一阶段一致
    train_counts = {cls: 0 for cls in class_names}
    val_counts = {cls: 0 for cls in class_names}

    for i in train_idx:
        _, y = base_dataset.samples[i]
        train_counts[class_names[y]] += 1

    for i in val_idx:
        _, y = base_dataset.samples[i]
        val_counts[class_names[y]] += 1

    return train_dataset, val_dataset, class_names, train_counts, val_counts


def build_focal_loss(train_counts, class_names, device):
    """
    根据 Train 分布构造 FocalLoss 的 alpha，
    并对 crack / void 进行轻微额外加权（保持和第一阶段一致）。
    """
    num_classes = len(class_names)
    counts = np.zeros(num_classes, dtype=np.float32)
    for idx, cls_name in enumerate(class_names):
        counts[idx] = train_counts.get(cls_name, 0)

    freq = counts / counts.sum()
    alpha = 1.0 / (freq + 1e-6)

    # ---- 手工对 crack / void 略微加权 ----
    if "crack" in class_names:
        crack_idx = class_names.index("crack")
        alpha[crack_idx] *= 1.1

    if "void" in class_names:
        void_idx = class_names.index("void")
        alpha[void_idx] *= 1.3

    # 重新归一化到 num_classes 附近
    alpha = alpha / alpha.sum() * num_classes

    alpha_tensor = torch.tensor(alpha, dtype=torch.float32, device=device)

    criterion = FocalLoss(alpha=alpha_tensor,
                          gamma=1.5,
                          reduction="mean")
    return criterion


# -----------------------------
# 主函数：第二阶段微调
# -----------------------------
def main():
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 数据路径（按你当前目录结构）
    data_dir = os.path.join(os.getcwd(), "GPR")
    print(f"[INFO] 使用数据目录: {data_dir}")

    # 第一阶段最佳模型权重路径（如有不同请在此处修改）
    stage1_ckpt = os.path.join(os.getcwd(), "results_hybrid_v3", "model_best.pt")
    if not os.path.exists(stage1_ckpt):
        raise FileNotFoundError(f"未找到第一阶段权重: {stage1_ckpt}")

    # 构造数据集（与第一阶段相同划分，但增强更弱）
    train_dataset, val_dataset, class_names, train_counts, val_counts = build_datasets_finetune(
        data_dir=data_dir,
        img_size=32,
        val_ratio=0.2,
        seed=42
    )

    num_classes = len(class_names)
    num_train = len(train_dataset)
    num_val = len(val_dataset)

    print(f"[INFO] 类别: {class_names}")
    print(f"[INFO] 总样本数={num_train + num_val}")
    print(f"[INFO] Train={num_train}, Val={num_val}")
    print(f"[INFO] Train 分布: {train_counts}")
    print(f"[INFO] Val   分布: {val_counts}")

    # --------- 构建网络：结构与第一阶段完全一致 ---------
    net = Net(
        num_classes=num_classes,
        img_size=32,
        backbone_name="resnet50",
        pretrained=False,   # 已经要加载我们自己的权重，不需要再加载 ImageNet
        n_qubits=8,
        n_layers=2,
        quantum_scale=0.08,
        freeze_stage="none",  # 全网络解冻
    ).to(device)

    # 加载第一阶段最佳权重
    print(f"[INFO] 从 {stage1_ckpt} 加载第一阶段最佳权重 ...")
    state_dict = torch.load(stage1_ckpt, map_location=device)
    net.load_state_dict(state_dict, strict=True)
    print("[INFO] 权重加载完成。")

    if hasattr(net, "quantum_scale"):
        try:
            val_q = float(net.quantum_scale)
            print(f"[INFO] 量子特征缩放系数 quantum_scale={val_q:.4f}")
        except Exception:
            print("[INFO] 检测到 quantum_scale 属性，但打印数值失败。")
    else:
        print("[INFO] 未检测到 quantum_scale 属性。")

    quantum_warmup_epochs = 0
    if quantum_warmup_epochs <= 0:
        print(f"[INFO] 量子头从第 1 个 epoch 起将始终启用 (quantum_warmup_epochs={quantum_warmup_epochs}).")
    else:
        print(f"[INFO] 量子头将在第 {quantum_warmup_epochs} 个 epoch 后完全启用。")

    # 是否使用 EMA
    use_ema = True
    ema_decay = 0.999
    if use_ema:
        print(f"[INFO] 启用 EMA, decay={ema_decay}")
    else:
        print("[INFO] 未启用 EMA")

    # 构造 FocalLoss（同第一阶段）
    criterion = build_focal_loss(train_counts, class_names, device)
    print("[INFO] 使用 FocalLoss (含类别权重 alpha, gamma=1.5，crack/void 额外加权)")

    # 第二阶段微调参数：小学习率 + 无 Mixup
    epochs_ft = 100
    batch_size = 64
    lr_ft = 1e-4
    weight_decay_ft = 1e-5
    outdir = "results_hybrid_v3_ft"   # 微调结果目录

    print(f"[INFO] Start fine-tune for {epochs_ft} epochs, batch_size={batch_size}")
    print(f"[INFO] Fine-tune Results will be saved to: {outdir}")
    print(f"[INFO] Fine-tune lr={lr_ft}, weight_decay={weight_decay_ft}, no Mixup, weaker aug")

    start = time.time()

    best_acc, best_f1 = train_network(
        net=net,
        train_set=train_dataset,
        val_set=val_dataset,
        device=device,
        epochs=epochs_ft,
        bs=batch_size,
        save_dir=outdir,
        use_amp=True,
        use_ema=use_ema,
        ema_decay=ema_decay,
        lr=lr_ft,
        weight_decay=weight_decay_ft,
        quantum_warmup_epochs=quantum_warmup_epochs,
        use_scheduler=True,
        use_tta=False,          # 微调阶段验证先不用 TTA，方便和第一阶段指标对比
        # 微调阶段不再使用 Mixup
        use_mixup=False,
        mixup_alpha=0.0,
        mixup_epochs=None,
        criterion=criterion,
        num_classes=num_classes,
        file_prefix="model_ft"
    )

    elapsed = time.time() - start
    print("[INFO] Fine-tune finished in run_finetune.py")
    print(f"[INFO] Best Val Acc (fine-tune): {best_acc:.4f}, Best Val F1: {best_f1:.4f}")
    print(f"[INFO] Total wall time: {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()

