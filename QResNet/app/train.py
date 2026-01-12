import os
import time
import math
import warnings
from datetime import datetime
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset, ConcatDataset, Dataset
from torchvision import datasets, transforms as T
from tqdm import tqdm
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    classification_report,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt


# ------------------------------
# 辅助：创建输出目录
# ------------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# =========================================================
#               轻量 GAN / VAE（用于训练集增广）
# =========================================================

class SimpleGenerator(nn.Module):
    """轻量 MLP 生成器，用于 32x32 图像; 输出范围 [-1, 1]."""
    def __init__(self, z_dim=100, img_channels=3, img_size=32):
        super().__init__()
        self.z_dim = z_dim
        self.img_size = img_size
        self.img_channels = img_channels
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Linear(512, img_channels * img_size * img_size),
            nn.Tanh(),
        )

    def forward(self, z):
        out = self.net(z)
        out = out.view(z.size(0), self.img_channels, self.img_size, self.img_size)
        return out


class SimpleDiscriminator(nn.Module):
    """轻量 MLP 判别器，用于 32x32 图像; 输入范围 [-1, 1]."""
    def __init__(self, img_channels=3, img_size=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(img_channels * img_size * img_size, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.net(x).view(-1)


class SimpleVAE(nn.Module):
    """
    轻量 MLP-VAE，用于 32x32 图像增广; 输入/输出范围 [0, 1].
    """
    def __init__(self, img_channels=3, img_size=32, latent_dim=32):
        super().__init__()
        self.img_channels = img_channels
        self.img_size = img_size
        self.latent_dim = latent_dim
        flat_dim = img_channels * img_size * img_size

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512),
            nn.ReLU(True),
            nn.Linear(512, 256),
            nn.ReLU(True),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Linear(512, flat_dim),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x_recon = self.decoder(z)
        return x_recon.view(z.size(0), self.img_channels, self.img_size, self.img_size)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


def _vae_loss(recon_x, x, mu, logvar, beta: float = 1.0):
    # per-batch mean
    bs = max(int(x.size(0)), 1)
    recon_loss = F.mse_loss(recon_x, x, reduction="sum") / bs
    kld = (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())) / bs
    return recon_loss + beta * kld


def _train_gan_for_class(
    real_images_minus1_to1: torch.Tensor,
    device: torch.device,
    n_epochs: int = 30,
    z_dim: int = 100,
    lr: float = 2e-4,
) -> SimpleGenerator:
    """
    real_images_minus1_to1: Tensor[N, C, H, W] in [-1, 1]
    """
    img_channels = real_images_minus1_to1.size(1)
    img_size = real_images_minus1_to1.size(2)

    G = SimpleGenerator(z_dim=z_dim, img_channels=img_channels, img_size=img_size).to(device)
    D = SimpleDiscriminator(img_channels=img_channels, img_size=img_size).to(device)

    bce = nn.BCEWithLogitsLoss()
    optim_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optim_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    dataset = TensorDataset(real_images_minus1_to1)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    for epoch in range(1, n_epochs + 1):
        G.train()
        D.train()
        d_losses, g_losses = [], []

        for (x_batch,) in loader:
            x_batch = x_batch.to(device)

            bs = x_batch.size(0)
            z = torch.randn(bs, z_dim, device=device)
            fake = G(z).detach()

            real_logits = D(x_batch)
            fake_logits = D(fake)

            real_labels = torch.ones_like(real_logits, device=device)
            fake_labels = torch.zeros_like(fake_logits, device=device)

            d_loss = bce(real_logits, real_labels) + bce(fake_logits, fake_labels)

            optim_D.zero_grad(set_to_none=True)
            d_loss.backward()
            optim_D.step()

            z = torch.randn(bs, z_dim, device=device)
            fake = G(z)
            fake_logits = D(fake)
            g_loss = bce(fake_logits, real_labels)

            optim_G.zero_grad(set_to_none=True)
            g_loss.backward()
            optim_G.step()

            d_losses.append(float(d_loss.item()))
            g_losses.append(float(g_loss.item()))

        if epoch % 10 == 0 or epoch == n_epochs:
            print(f"[GAN] epoch {epoch}/{n_epochs} d_loss={np.mean(d_losses):.4f} g_loss={np.mean(g_losses):.4f}")

    return G


def _train_vae_for_class(
    real_images_0_to1: torch.Tensor,
    device: torch.device,
    n_epochs: int = 30,
    latent_dim: int = 32,
    lr: float = 1e-3,
    beta: float = 1.0,
) -> SimpleVAE:
    """
    real_images_0_to1: Tensor[N, C, H, W] in [0, 1]
    """
    img_channels = real_images_0_to1.size(1)
    img_size = real_images_0_to1.size(2)

    vae = SimpleVAE(img_channels=img_channels, img_size=img_size, latent_dim=latent_dim).to(device)
    optim_vae = torch.optim.Adam(vae.parameters(), lr=lr)

    dataset = TensorDataset(real_images_0_to1)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    for epoch in range(1, n_epochs + 1):
        vae.train()
        losses = []
        for (x_batch,) in loader:
            x_batch = x_batch.to(device)
            recon, mu, logvar = vae(x_batch)
            loss = _vae_loss(recon, x_batch, mu, logvar, beta=beta)

            optim_vae.zero_grad(set_to_none=True)
            loss.backward()
            optim_vae.step()
            losses.append(float(loss.item()))

        if epoch % 10 == 0 or epoch == n_epochs:
            print(f"[VAE-Aug] epoch {epoch}/{n_epochs} loss={np.mean(losses):.4f}")

    return vae


def _collect_images_from_dataset(
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    max_per_class: Optional[int] = None,
    n_classes: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将一个 (img, label) 数据集收集成 Tensor (N,C,H,W) 与 labels (N,)。
    注意：这会把数据加载到内存；适用于中小规模数据集/实验。
    """
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=2)
    imgs_all: List[torch.Tensor] = []
    labs_all: List[torch.Tensor] = []

    if max_per_class is None:
        for x, y in loader:
            imgs_all.append(x)
            labs_all.append(y)
        return torch.cat(imgs_all, 0), torch.cat(labs_all, 0)

    if n_classes is None:
        raise ValueError("当 max_per_class 不为 None 时，需要提供 n_classes。")

    counts = {c: 0 for c in range(n_classes)}
    for x, y in loader:
        x = x.cpu()
        y = y.cpu()
        for i in range(x.size(0)):
            c = int(y[i].item())
            if counts[c] >= max_per_class:
                continue
            imgs_all.append(x[i:i+1])
            labs_all.append(y[i:i+1])
            counts[c] += 1
        if all(counts[c] >= max_per_class for c in range(n_classes)):
            break

    return torch.cat(imgs_all, 0), torch.cat(labs_all, 0)


class _TensorImageIntLabelDataset(Dataset):
    """
    用于 ConcatDataset 增广：保证 label 类型为 Python int，
    这样与 ImageFolder 的 label 类型一致，default_collate 不会混类型崩溃。
    """
    def __init__(self, imgs: torch.Tensor, labels: torch.Tensor):
        assert imgs.ndim == 4, f"imgs 期望 [N,C,H,W]，实际 {imgs.shape}"
        assert labels.ndim == 1, f"labels 期望 [N]，实际 {labels.shape}"
        assert imgs.size(0) == labels.size(0), "imgs/labels 样本数不一致"
        self.imgs = imgs
        self.labels = labels

    def __len__(self):
        return int(self.imgs.size(0))

    def __getitem__(self, idx: int):
        x = self.imgs[idx]
        y = int(self.labels[idx].item())
        return x, y


def build_gan_vae_augmented_train_dataset(
    train_set: torch.utils.data.Dataset,
    n_classes: int,
    device: torch.device,
    gan_samples_per_class: int = 0,
    vae_samples_per_class: int = 250,
    gan_train_epochs: int = 30,
    vae_train_epochs: int = 30,
    z_dim_gan: int = 100,
    latent_dim_vae: int = 32,
    vae_beta: float = 1.0,
) -> torch.utils.data.Dataset:
    """
    将 “with VAE” 的核心思路（按类别训练生成器/解码器并产生合成样本）移植到现有 PyTorch 训练流程。

    - 不改变你现有的 Train/Val 划分与 QResNet 后半结构
    - 仅在训练集层面做增广：原始 train_set + 合成 (GAN/VAE) TensorDataset
    """
    if (gan_samples_per_class is None or gan_samples_per_class <= 0) and (vae_samples_per_class is None or vae_samples_per_class <= 0):
        return train_set

    print("[INFO] 开始构建 GAN/VAE 增广训练集（按类别训练 + 生成合成样本）...")
    real_imgs, real_labs = _collect_images_from_dataset(train_set, device=device)

    if real_imgs.numel() == 0:
        warnings.warn("[WARN] train_set 为空，跳过 GAN/VAE 增广。")
        return train_set

    # 假设 train_set 输出已是 ToTensor -> [0,1]
    real_imgs = real_imgs.float().clamp(0.0, 1.0)
    real_labs = real_labs.long()

    aug_imgs: List[torch.Tensor] = []
    aug_labs: List[torch.Tensor] = []

    for c in range(n_classes):
        idx = (real_labs == c).nonzero(as_tuple=False).view(-1)
        if idx.numel() < 8:
            warnings.warn(f"[WARN] 类别 {c} 样本过少（{idx.numel()}），跳过该类的 GAN/VAE 增广。")
            continue

        x_c = real_imgs[idx]  # [Nc,C,H,W]

        # ---------- GAN ----------
        if gan_samples_per_class and gan_samples_per_class > 0:
            x_c_gan = x_c * 2.0 - 1.0  # -> [-1,1]
            G = _train_gan_for_class(
                real_images_minus1_to1=x_c_gan,
                device=device,
                n_epochs=gan_train_epochs,
                z_dim=z_dim_gan,
                lr=2e-4,
            )
            G.eval()
            with torch.no_grad():
                z = torch.randn(gan_samples_per_class, z_dim_gan, device=device)
                fake = G(z)  # [-1,1]
                fake_01 = (fake + 1.0) * 0.5
                fake_01 = fake_01.clamp(0.0, 1.0).cpu()
            aug_imgs.append(fake_01)
            aug_labs.append(torch.full((gan_samples_per_class,), c, dtype=torch.long))

        # ---------- VAE ----------
        if vae_samples_per_class and vae_samples_per_class > 0:
            vae = _train_vae_for_class(
                real_images_0_to1=x_c,
                device=device,
                n_epochs=vae_train_epochs,
                latent_dim=latent_dim_vae,
                lr=1e-3,
                beta=vae_beta,
            )
            vae.eval()
            with torch.no_grad():
                z = torch.randn(vae_samples_per_class, latent_dim_vae, device=device)
                fake = vae.decode(z).clamp(0.0, 1.0).cpu()
            aug_imgs.append(fake)
            aug_labs.append(torch.full((vae_samples_per_class,), c, dtype=torch.long))

    if len(aug_imgs) == 0:
        warnings.warn("[WARN] 未生成任何合成样本，返回原 train_set。")
        return train_set

    aug_imgs = torch.cat(aug_imgs, dim=0)
    aug_labs = torch.cat(aug_labs, dim=0)
    print(f"[INFO] 生成合成样本: {aug_imgs.size(0)} 张")

    synth_set = _TensorImageIntLabelDataset(aug_imgs, aug_labs)
    return ConcatDataset([train_set, synth_set])


# =========================================================
#                    可视化辅助函数
# =========================================================

def _plot_and_save_curves(history, results_dir: str):
    epochs = range(1, len(history["train_loss"]) + 1)

    def _plot_two_series(y1, y2, y_label, title, filename, label1, label2, legend_loc):
        plt.figure()
        plt.plot(epochs, y1, label=label1)
        plt.plot(epochs, y2, label=label2)
        plt.xlabel("Epoch")
        plt.ylabel(y_label)
        plt.title(title)
        plt.grid(True)
        plt.legend(loc=legend_loc)
        plt.tight_layout()
        out_path = os.path.join(results_dir, filename)
        plt.savefig(out_path, dpi=100)
        plt.close()

    def _plot_one_series(y, y_label, title, filename, label="Val"):
        plt.figure()
        plt.plot(epochs, y, label=label)
        plt.xlabel("Epoch")
        plt.ylabel(y_label)
        plt.title(title)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        out_path = os.path.join(results_dir, filename)
        plt.savefig(out_path, dpi=100)
        plt.close()

    _plot_two_series(
        history["train_loss"],
        history["val_loss"],
        y_label="Loss",
        title="loss_curve",
        filename="loss_curve.png",
        label1="Train Loss",
        label2="Val Loss",
        legend_loc="upper right",
    )

    _plot_two_series(
        history["train_acc"],
        history["val_acc"],
        y_label="Accuracy",
        title="accuracy_curve",
        filename="accuracy_curve.png",
        label1="Train Acc",
        label2="Val Acc",
        legend_loc="lower right",
    )

    _plot_one_series(
        history["val_macro_f1"],
        y_label="Macro F1",
        title="Val Macro-F1",
        filename="f1_curve.png",
    )


def _plot_and_save_confusion_matrix(cm, class_names, results_dir: str, filename: str = "confusion_matrix.png", title: str = "confusion_matrix"):
    display_names = []
    for n in class_names:
        if isinstance(n, str) and ("weak" in n.lower()):
            display_names.append("weak")
        else:
            display_names.append(n)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(display_names)))
    ax.set_yticks(np.arange(len(display_names)))
    ax.set_xticklabels(display_names, rotation=45, ha="right")
    ax.set_yticklabels(display_names)

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                int(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    out_path = os.path.join(results_dir, filename)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def _plot_multiclass_roc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names,
    out_path: str,
    title: str = "ROC Curves",
) -> None:
    ensure_dir(os.path.dirname(out_path))
    n_classes = len(class_names)
    y_true_one_hot = np.eye(n_classes)[y_true]

    plt.figure(figsize=(7, 7))
    for i in range(n_classes):
        try:
            fpr, tpr, _ = roc_curve(y_true_one_hot[:, i], y_prob[:, i])
            auc = roc_auc_score(y_true_one_hot[:, i], y_prob[:, i])
            plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={auc:.3f})")
        except ValueError:
            continue

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()


@torch.no_grad()
def _eval_one_epoch_with_probs(
    net: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    quantum_enabled: bool,
):
    net.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    all_labels = []
    all_preds = []
    all_probs = []

    for imgs, labels in dataloader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = net(imgs, quantum_enabled=quantum_enabled)
        loss = criterion(outputs, labels)

        probs = torch.softmax(outputs, dim=1)
        _, preds = outputs.max(1)

        bs = labels.size(0)
        running_loss += loss.item() * bs
        running_corrects += preds.eq(labels).sum().item()
        total += bs

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = running_corrects / max(total, 1)

    all_labels = np.concatenate(all_labels, axis=0) if len(all_labels) else np.array([])
    all_preds = np.concatenate(all_preds, axis=0) if len(all_preds) else np.array([])
    all_probs = np.concatenate(all_probs, axis=0) if len(all_probs) else np.array([])

    return float(epoch_loss), float(epoch_acc), all_labels, all_preds, all_probs


# =========================================================
#                  VAE 前处理：更稳的损失与退火策略
# =========================================================

def _linear_warmup(current: int, warmup: int, max_value: float) -> float:
    if warmup is None or warmup <= 0:
        return float(max_value)
    return float(max_value) * min(1.0, float(current) / float(warmup))


def _vae_l1_kld_loss(recon_x, x, mu, logvar, beta: float):
    """
    经验上：L1 比 MSE 更保边缘细节，更适合作为分类前处理的重构目标。
    beta 建议小一些，并采用 warmup，减少“变糊”。
    """
    recon = F.l1_loss(recon_x, x, reduction="mean")
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kld, recon.detach(), kld.detach()


# =========================================================
#                  VAE 前处理：预训练（不动 QResNet 后半）
# =========================================================

def _pretrain_input_vae(
    net: nn.Module,
    vae_train_set: torch.utils.data.Dataset,
    device: torch.device,
    results_dir: str,
    n_epochs: int = 15,
    lr: float = 1e-3,
    beta_max: float = 0.10,
    kl_warmup_epochs: int = 10,
    batch_size: int = 64,
    use_amp: bool = False,
) -> Optional[str]:
    """
    若 net 含 vae_preprocessor（ConvVAE），则先对其做无监督预训练，再冻结。
    该步骤只影响输入端的“前处理”，不改变 QResNet 的 backbone/head 结构。

    改版要点：
      - deterministic=True（用 mu 解码，不采样），降低噪声
      - L1 + KLD（beta 退火），更保判别细节，减少重构变糊
    """
    if not hasattr(net, "vae_preprocessor") or net.vae_preprocessor is None:
        warnings.warn("[WARN] net 未启用 use_vae_preprocess 或不存在 vae_preprocessor，跳过 VAE 前处理预训练。")
        return None

    vae = net.vae_preprocessor.to(device)

    # 冻结除 VAE 外的所有参数，避免无意义梯度/显存开销
    other_params = []
    for name, p in net.named_parameters():
        if "vae_preprocessor" not in name:
            other_params.append(p)
            p.requires_grad = False
    for p in vae.parameters():
        p.requires_grad = True

    optimizer = torch.optim.Adam(vae.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp and device.type == "cuda")

    loader = DataLoader(
        vae_train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    print(f"[INFO] 开始预训练输入端 VAE（epochs={n_epochs}, beta_max={beta_max}, kl_warmup={kl_warmup_epochs}）...")

    for epoch in range(1, n_epochs + 1):
        vae.train()
        losses, recon_losses, klds = [], [], []
        beta = _linear_warmup(epoch, kl_warmup_epochs, beta_max)

        pbar = tqdm(loader, desc=f"VAE-Pretrain {epoch}/{n_epochs}", ncols=100)
        for imgs, _ in pbar:
            imgs = imgs.to(device, non_blocking=True).float().clamp(0.0, 1.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
                # ⭐deterministic=True：前处理重构不引入采样噪声
                recon, mu, logvar = vae(imgs, deterministic=True)
                loss, recon_l, kld = _vae_l1_kld_loss(recon, imgs, mu, logvar, beta=beta)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            losses.append(float(loss.item()))
            recon_losses.append(float(recon_l.item()))
            klds.append(float(kld.item()))
            pbar.set_postfix({"loss": f"{np.mean(losses):.4f}", "beta": f"{beta:.3f}"})

        if epoch % 5 == 0 or epoch == n_epochs:
            print(
                f"[VAE-Pretrain] epoch {epoch}/{n_epochs} "
                f"beta={beta:.4f} loss={np.mean(losses):.4f} "
                f"recon={np.mean(recon_losses):.4f} kld={np.mean(klds):.4f}"
            )

    ckpt_path = os.path.join(results_dir, "vae_preprocessor.pth")
    torch.save(vae.state_dict(), ckpt_path)
    print(f"[INFO] 已保存 VAE 前处理权重: {ckpt_path}")

    # 冻结 VAE，恢复其它参数可训练
    for p in vae.parameters():
        p.requires_grad = False
    vae.eval()
    for p in other_params:
        p.requires_grad = True

    return ckpt_path


# =========================================================
# 统一训练入口
# =========================================================

def train_network(
    data_dir: str,
    results_dir: str,
    device: torch.device,
    n_classes: int = 5,
    n_epochs: int = 100,
    batch_size: int = 64,
    net: nn.Module = None,

    # GAN/VAE 增广（训练集层面）
    use_gan_vae: bool = False,
    gan_samples_per_class: int = 0,
    vae_samples_per_class: int = 250,
    gan_train_epochs: int = 30,
    vae_train_epochs: int = 30,

    # VAE 输入前处理（模型前端）
    use_vae_preprocess: bool = False,
    vae_pretrain_epochs: int = 15,
    vae_pretrain_lr: float = 1e-3,
    # 兼容旧参数名：若你仍传 vae_pretrain_beta，则会当作 beta_max 处理
    vae_pretrain_beta: float = 0.10,
    # ⭐新参数：KL 退火与 VAE 残差融合 alpha 退火
    vae_pretrain_beta_max: Optional[float] = None,
    vae_kl_warmup_epochs: int = 10,
    vae_alpha_max: float = 0.30,
    vae_alpha_warmup_epochs: int = 10,

    # 量子头设置
    quantum_enabled: bool = True,
    quantum_warmup_epochs: int = 0,

    # 训练细节
    use_amp: bool = True,
    ema_decay: float = 0.999,
    base_lr: float = 1e-4,
    head_lr: float = 1e-3,
    weight_decay: float = 1e-4,
    test_dir: str = None,
):
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(results_dir, f"train_log_{timestamp}.txt")
    print(f"[INFO] 日志将保存到: {log_path}")

    # ----------------- 构建数据集 & 分层划分 -----------------
    base_dataset = datasets.ImageFolder(root=data_dir, transform=None)
    n_total = len(base_dataset)
    targets = np.array(base_dataset.targets)
    class_names = base_dataset.classes

    print(f"[INFO] 使用 ImageFolder 从 {data_dir} 加载数据，总样本数={n_total}")
    print(f"[INFO] 类别: {class_names}")

    # 训练集专用增强（输出为 32×32，保持与 run_me 里 img_size 一致）
    train_transform = T.Compose([
        T.Resize((32, 32)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),  # -> [0,1]
    ])

    # 验证/测试集只做确定性预处理
    val_transform = T.Compose([
        T.Resize((32, 32)),
        T.ToTensor(),  # -> [0,1]
    ])

    train_idx = []
    val_idx = []
    for c in range(n_classes):
        c_indices = np.where(targets == c)[0]
        np.random.shuffle(c_indices)
        split_c = int(0.8 * len(c_indices))
        train_idx.extend(c_indices[:split_c])
        val_idx.extend(c_indices[split_c:])

    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)

    full_dataset_train = datasets.ImageFolder(root=data_dir, transform=train_transform)
    full_dataset_val = datasets.ImageFolder(root=data_dir, transform=val_transform)

    train_set_raw = Subset(full_dataset_train, train_idx)
    val_set = Subset(full_dataset_val, val_idx)

    print(f"[INFO] Train={len(train_set_raw)}, Val={len(val_set)}")

    # ----------------- 模型 -----------------
    if net is None:
        raise ValueError("train_network 需要传入已构建好的 net（QResNet）。")
    net = net.to(device)

    # ----------------- VAE 输入前处理预训练（可选） -----------------
    if use_vae_preprocess:
        # 用“确定性 transform”的训练样本来预训练 VAE（避免随机增强引入噪声）
        vae_train_set = Subset(full_dataset_val, train_idx)

        beta_max = float(vae_pretrain_beta_max) if vae_pretrain_beta_max is not None else float(vae_pretrain_beta)

        _pretrain_input_vae(
            net=net,
            vae_train_set=vae_train_set,
            device=device,
            results_dir=results_dir,
            n_epochs=vae_pretrain_epochs,
            lr=vae_pretrain_lr,
            beta_max=beta_max,
            kl_warmup_epochs=vae_kl_warmup_epochs,
            batch_size=batch_size,
            use_amp=False,
        )
        # 确保后续训练阶段 VAE 冻结
        if hasattr(net, "freeze_vae_preprocessor"):
            net.freeze_vae_preprocessor()

        # 初始把 alpha 设为 0（如果 Net 支持）
        if hasattr(net, "set_vae_alpha"):
            net.set_vae_alpha(0.0)

    # ----------------- GAN + VAE 增广（可选） -----------------
    if use_gan_vae:
        train_set = build_gan_vae_augmented_train_dataset(
            train_set=train_set_raw,
            n_classes=n_classes,
            device=device,
            gan_samples_per_class=gan_samples_per_class,
            vae_samples_per_class=vae_samples_per_class,
            gan_train_epochs=gan_train_epochs,
            vae_train_epochs=vae_train_epochs,
            z_dim_gan=100,
            latent_dim_vae=32,
            vae_beta=1.0,
        )
    else:
        train_set = train_set_raw

    # ----------------- DataLoader -----------------
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    # ----------------- Test DataLoader（可选） -----------------
    test_loader = None
    resolved_test_dir = test_dir
    if resolved_test_dir is None:
        candidates = [
            os.path.join(data_dir, "test"),
            os.path.join(os.path.dirname(data_dir), "test"),
        ]
        for cand in candidates:
            if os.path.isdir(cand):
                resolved_test_dir = cand
                break

    if resolved_test_dir is not None and os.path.isdir(resolved_test_dir):
        try:
            test_dataset = datasets.ImageFolder(root=resolved_test_dir, transform=val_transform)
            if test_dataset.classes != class_names:
                warnings.warn(
                    f"[WARN] Test classes 与训练集 classes 不一致，可能影响报告类别对应。"
                    f"\nTrain classes={class_names}\nTest classes={test_dataset.classes}"
                )
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=(device.type == "cuda"),
            )
            print(f"[INFO] Test set from {resolved_test_dir}, Test={len(test_dataset)}")
        except Exception as e:
            warnings.warn(f"[WARN] 加载 test_dir={resolved_test_dir} 失败，将跳过 Test 输出: {e}")

    # ----------------- 损失 & 优化器 -----------------
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    params_backbone = []
    params_head = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in name:
            params_backbone.append(p)
        else:
            params_head.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": params_backbone, "lr": base_lr},
            {"params": params_head, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )

    # EMA
    use_ema = ema_decay is not None and ema_decay > 0.0
    ema_shadow = None
    if use_ema:
        ema_shadow = {name: p.detach().clone() for name, p in net.named_parameters() if p.requires_grad}
        print(f"[INFO] 使用 EMA, decay={ema_decay}")

    # ✅ 避免 deprecated 警告
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp and device.type == "cuda")

    best_val_acc = 0.0
    best_macro_f1 = 0.0
    best_epoch = 0
    best_cm = None
    best_val_targets = None
    best_val_preds = None
    best_val_probs = None

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    best_model_path = os.path.join(results_dir, "best_model.pth")
    last_model_path = os.path.join(results_dir, "last_model.pth")

    # ----------------- 训练循环 -----------------
    for epoch in range(1, n_epochs + 1):
        start_time = time.time()
        net.train()

        # ⭐VAE 残差融合 alpha 退火（若 Net 支持 set_vae_alpha）
        if use_vae_preprocess and hasattr(net, "set_vae_alpha"):
            alpha = _linear_warmup(epoch, vae_alpha_warmup_epochs, vae_alpha_max)
            net.set_vae_alpha(alpha)
            if epoch == 1 or (epoch % 5 == 0):
                print(f"[VAE] epoch={epoch}: alpha={alpha:.3f}")

        quantum_flag = quantum_enabled and (epoch > quantum_warmup_epochs)
        if quantum_enabled:
            print(f"[INFO] Epoch {epoch}/{n_epochs}, quantum_enabled={quantum_flag}")

        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{n_epochs} [Train]", ncols=100)
        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
                outputs = net(imgs, quantum_enabled=quantum_flag)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix({
                "Batch Loss": f"{loss.item():.4f}",
                "Batch Acc": f"{(preds.eq(labels).float().mean().item()):.4f}",
            })

            if use_ema:
                for name, p in net.named_parameters():
                    if not p.requires_grad:
                        continue
                    ema_shadow[name].mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        # ----------------- 验证 -----------------
        net.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        all_targets = []
        all_preds = []
        all_probs = []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                # 验证默认按 quantum_enabled（你若想一致，也可改成 quantum_flag）
                outputs = net(imgs, quantum_enabled=quantum_enabled)
                loss = criterion(outputs, labels)

                probs = torch.softmax(outputs, dim=1)

                val_loss += loss.item() * labels.size(0)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)

                all_targets.append(labels.cpu())
                all_preds.append(preds.cpu())
                all_probs.append(probs.cpu())

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        all_targets = torch.cat(all_targets, dim=0).numpy() if len(all_targets) else np.array([])
        all_preds = torch.cat(all_preds, dim=0).numpy() if len(all_preds) else np.array([])
        all_probs = torch.cat(all_probs, dim=0).numpy() if len(all_probs) else np.array([])

        cm = confusion_matrix(all_targets, all_preds)
        macro_f1 = f1_score(all_targets, all_preds, average="macro") if all_targets.size else 0.0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(macro_f1)

        print("Validation Confusion Matrix:")
        print(cm)
        print(
            f"Epoch {epoch}/{n_epochs} "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
            f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} F1={macro_f1:.4f}"
        )
        print(f"Time for Epoch {epoch}: {time.time() - start_time:.2f}s")
        print("-" * 80)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_macro_f1 = macro_f1
            best_epoch = epoch
            best_cm = cm.copy()
            best_val_targets = all_targets.copy()
            best_val_preds = all_preds.copy()
            best_val_probs = all_probs.copy() if isinstance(all_probs, np.ndarray) else None
            torch.save(net.state_dict(), best_model_path)

        torch.save(net.state_dict(), last_model_path)

    print("[INFO] Training finished.")
    print(f"[INFO] Best Val Acc: {best_val_acc:.4f} at epoch {best_epoch}, Best Val F1: {best_macro_f1:.4f}")
    print(f"[INFO] Best model path: {best_model_path}")
    print(f"[INFO] Last model path: {last_model_path}")

    # ----------------- 画图 & 保存混淆矩阵 -----------------
    try:
        _plot_and_save_curves(history, results_dir)
        if best_cm is not None:
            _plot_and_save_confusion_matrix(best_cm, class_names, results_dir)
    except Exception as e:
        warnings.warn(f"绘制曲线或混淆矩阵时出错: {e}")

    # ----------------- Best Val 额外指标输出 -----------------
    if best_val_targets is not None and best_val_preds is not None and best_val_targets.size:
        best_val_report = classification_report(
            best_val_targets,
            best_val_preds,
            target_names=class_names,
            digits=4,
        )
        best_val_macro_f1 = f1_score(best_val_targets, best_val_preds, average="macro")
        best_val_micro_f1 = f1_score(best_val_targets, best_val_preds, average="micro")
        best_val_weighted_f1 = f1_score(best_val_targets, best_val_preds, average="weighted")
        best_val_macro_precision = precision_score(best_val_targets, best_val_preds, average="macro")
        best_val_macro_recall = recall_score(best_val_targets, best_val_preds, average="macro")
        best_val_overall_acc = accuracy_score(best_val_targets, best_val_preds)

        print("---- Best Val Metrics ----")
        print(f"Best Val Accuracy : {best_val_overall_acc:.4f}")
        print(f"Macro F1          : {best_val_macro_f1:.4f}")
        print(f"Micro F1          : {best_val_micro_f1:.4f}")
        print(f"Weighted F1       : {best_val_weighted_f1:.4f}")
        print(f"Macro Precision   : {best_val_macro_precision:.4f}")
        print(f"Macro Recall      : {best_val_macro_recall:.4f}")
        print("Classification Report (Best Val):")
        print(best_val_report)

        best_val_metrics_txt = os.path.join(results_dir, "metrics_best_val.txt")
        try:
            with open(best_val_metrics_txt, "w", encoding="utf-8") as f:
                f.write("---- Best Val Metrics ----\n")
                f.write(f"Best Val Accuracy : {best_val_overall_acc:.4f}\n")
                f.write(f"Macro F1          : {best_val_macro_f1:.4f}\n")
                f.write(f"Micro F1          : {best_val_micro_f1:.4f}\n")
                f.write(f"Weighted F1       : {best_val_weighted_f1:.4f}\n")
                f.write(f"Macro Precision   : {best_val_macro_precision:.4f}\n")
                f.write(f"Macro Recall      : {best_val_macro_recall:.4f}\n")
                f.write("\nClassification Report (Best Val):\n")
                f.write(best_val_report)
        except Exception as e:
            warnings.warn(f"[WARN] 保存 metrics_best_val.txt 失败: {e}")

        if isinstance(best_val_probs, np.ndarray) and best_val_probs.size > 0:
            try:
                _plot_multiclass_roc(
                    y_true=best_val_targets,
                    y_prob=best_val_probs,
                    class_names=class_names,
                    out_path=os.path.join(results_dir, "roc_multiclass_best_val.png"),
                    title="ROC Curves (Best Val)",
                )
            except Exception as e:
                warnings.warn(f"[WARN] 保存 roc_multiclass_best_val.png 失败: {e}")

    # ----------------- Test 指标输出（若存在 test_dir/test 目录） -----------------
    if test_loader is not None:
        test_loss, test_acc, y_test, y_test_pred, y_test_prob = _eval_one_epoch_with_probs(
            net=net,
            dataloader=test_loader,
            criterion=criterion,
            device=device,
            quantum_enabled=quantum_enabled,
        )

        cm_test = confusion_matrix(y_test, y_test_pred)
        report_test = classification_report(y_test, y_test_pred, target_names=class_names, digits=4)
        macro_f1_test = f1_score(y_test, y_test_pred, average="macro")
        micro_f1_test = f1_score(y_test, y_test_pred, average="micro")
        weighted_f1_test = f1_score(y_test, y_test_pred, average="weighted")
        macro_precision_test = precision_score(y_test, y_test_pred, average="macro")
        macro_recall_test = recall_score(y_test, y_test_pred, average="macro")
        overall_acc_test = accuracy_score(y_test, y_test_pred)

        print("---- Test Metrics ----")
        print(f"Test Loss         : {test_loss:.4f}")
        print(f"Test Accuracy     : {test_acc:.4f}")
        print(f"Macro F1          : {macro_f1_test:.4f}")
        print(f"Micro F1          : {micro_f1_test:.4f}")
        print(f"Weighted F1       : {weighted_f1_test:.4f}")
        print(f"Macro Precision   : {macro_precision_test:.4f}")
        print(f"Macro Recall      : {macro_recall_test:.4f}")
        print(f"Overall Acc       : {overall_acc_test:.4f}")
        print("Test Confusion Matrix:")
        print(cm_test)
        print("Classification Report (Test):")
        print(report_test)

        try:
            _plot_and_save_confusion_matrix(
                cm_test,
                class_names,
                results_dir,
                filename="confusion_matrix_test.png",
                title="confusion_matrix_test",
            )
        except Exception as e:
            warnings.warn(f"[WARN] 保存 confusion_matrix_test.png 失败: {e}")

        if isinstance(y_test_prob, np.ndarray) and y_test_prob.size > 0:
            try:
                _plot_multiclass_roc(
                    y_true=y_test,
                    y_prob=y_test_prob,
                    class_names=class_names,
                    out_path=os.path.join(results_dir, "roc_multiclass_test.png"),
                    title="ROC Curves (Test)",
                )
            except Exception as e:
                warnings.warn(f"[WARN] 保存 roc_multiclass_test.png 失败: {e}")

        metrics_test_txt = os.path.join(results_dir, "metrics_test.txt")
        try:
            with open(metrics_test_txt, "w", encoding="utf-8") as f:
                f.write("---- Test Metrics ----\n")
                f.write(f"Test Loss         : {test_loss:.4f}\n")
                f.write(f"Test Accuracy     : {test_acc:.4f}\n")
                f.write(f"Macro F1          : {macro_f1_test:.4f}\n")
                f.write(f"Micro F1          : {micro_f1_test:.4f}\n")
                f.write(f"Weighted F1       : {weighted_f1_test:.4f}\n")
                f.write(f"Macro Precision   : {macro_precision_test:.4f}\n")
                f.write(f"Macro Recall      : {macro_recall_test:.4f}\n")
                f.write(f"Overall Acc       : {overall_acc_test:.4f}\n\n")
                f.write("Confusion Matrix:\n")
                f.write(np.array2string(cm_test))
                f.write("\n\nClassification Report (Test):\n")
                f.write(report_test)
        except Exception as e:
            warnings.warn(f"[WARN] 保存 metrics_test.txt 失败: {e}")

    return float(best_val_acc), float(best_macro_f1), history

