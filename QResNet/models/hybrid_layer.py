import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as models
import pennylane as qml


# ============================================================
# 0) ConvVAE：只用于“输入前处理重构”
#    - 输出范围 [0, 1]
# ============================================================
class ConvVAE(nn.Module):
    def __init__(self, img_channels: int = 3, img_size: int = 32, latent_dim: int = 64, hidden_channels: int = 64):
        super().__init__()
        if img_size % 4 != 0:
            raise ValueError(f"ConvVAE 要求 img_size 可被 4 整除，得到 img_size={img_size}")

        self.img_channels = img_channels
        self.img_size = img_size
        self.latent_dim = latent_dim

        # 32 -> 16 -> 8
        self.enc = nn.Sequential(
            nn.Conv2d(img_channels, hidden_channels // 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 2, hidden_channels, 4, 2, 1),
            nn.ReLU(inplace=True),
        )

        feat_h = img_size // 4
        feat_w = img_size // 4
        self._enc_feat_shape = (hidden_channels, feat_h, feat_w)
        flat_dim = hidden_channels * feat_h * feat_w

        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, flat_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(hidden_channels, hidden_channels // 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_channels // 2, hidden_channels // 4, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 4, img_channels, 3, 1, 1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(z.size(0), *self._enc_feat_shape)
        return self.dec(h)

    def forward(self, x: torch.Tensor, deterministic: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        recon, _, _ = self.forward(x, deterministic=deterministic)
        return recon


# ============================================================
# 1) QNode / Quantum Head（保持你原有逻辑）
# ============================================================
def make_qnode(n_qubits: int, n_layers: int, dev=None):
    if dev is None:
        try:
            dev = qml.device("lightning.gpu", wires=n_qubits)
        except Exception:
            warnings.warn("lightning.gpu 不可用，回退 default.qubit", RuntimeWarning)
            dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        for l in range(n_layers):
            for q in range(n_qubits):
                qml.Rot(weights[l, q, 0], weights[l, q, 1], weights[l, q, 2], wires=q)
            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


class QuantumHead(nn.Module):
    def __init__(self, n_qubits: int = 4, n_layers: int = 2, dev=None):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        if dev is None:
            try:
                dev = qml.device("lightning.gpu", wires=n_qubits)
            except Exception:
                warnings.warn("lightning.gpu 不可用，回退 default.qubit", RuntimeWarning)
                dev = qml.device("default.qubit", wires=n_qubits)

        self.dev = dev
        self.qnode = make_qnode(n_qubits=n_qubits, n_layers=n_layers, dev=self.dev)
        self.weights = nn.Parameter(0.01 * torch.randn(n_layers, n_qubits, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.size(1) != self.n_qubits:
            raise ValueError(f"QuantumHead 期望 (B,{self.n_qubits})，得到 {tuple(x.shape)}")

        outs = []
        x_cpu = x.detach().to("cpu")
        dtype = x_cpu.dtype
        for b in range(x_cpu.size(0)):
            out = self.qnode(x_cpu[b], self.weights)
            outs.append(torch.as_tensor(out, dtype=dtype))
        return torch.stack(outs, dim=0)


# ============================================================
# 2) Net：只在输入端融合 VAE（残差式 + 可调 alpha）
#    - backbone + heads 保持原结构
# ============================================================
class Net(nn.Module):
    def __init__(
        self,
        img_channels: int = 3,
        img_size: int = 32,
        n_classes: int = 5,
        backbone: str = "resnet50",
        use_quantum: bool = True,
        n_qubits: int = 4,
        n_layers: int = 2,
        quantum_scale: float = 0.05,
        backbone_feature_dim: Optional[int] = None,
        # VAE 前处理
        use_vae_preprocess: bool = False,
        vae_latent_dim: int = 64,
        vae_hidden_channels: int = 64,
        imagenet_normalize: bool = True,
        # ⭐经验项：残差融合权重（训练中可由 train.py 退火控制）
        vae_alpha_init: float = 0.0,
        # ⭐经验项：训练/推理都建议 deterministic（用 mu 解码）
        vae_deterministic: bool = True,
    ):
        super().__init__()
        self.img_channels = img_channels
        self.img_size = img_size
        self.n_classes = n_classes
        self.use_quantum = use_quantum
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.quantum_scale = quantum_scale

        self.use_vae_preprocess = use_vae_preprocess
        self.imagenet_normalize = imagenet_normalize

        self.vae_alpha = float(vae_alpha_init)
        self.vae_deterministic = bool(vae_deterministic)

        if self.use_vae_preprocess:
            self.vae_preprocessor = ConvVAE(
                img_channels=img_channels,
                img_size=img_size,
                latent_dim=vae_latent_dim,
                hidden_channels=vae_hidden_channels,
            )
        else:
            self.vae_preprocessor = None

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("_imagenet_mean", mean, persistent=False)
        self.register_buffer("_imagenet_std", std, persistent=False)

        # Backbone
        if backbone.lower() == "resnet18":
            res = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        elif backbone.lower() == "resnet50":
            res = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"不支持 backbone: {backbone}")

        self.backbone = nn.Sequential(*list(res.children())[:-1])

        actual_feat_dim = res.fc.in_features
        if backbone_feature_dim is not None and backbone_feature_dim != actual_feat_dim:
            warnings.warn(
                f"backbone_feature_dim={backbone_feature_dim} 与实际 {actual_feat_dim} 不一致，将使用实际值。",
                RuntimeWarning,
            )
        self.backbone_feature_dim = actual_feat_dim

        # MLP head（保持结构）
        hidden_dim = 512
        self.fc_feature = nn.Sequential(
            nn.Linear(self.backbone_feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.fc_classical = nn.Linear(hidden_dim, n_classes)

        # Quantum branch（保持结构）
        if use_quantum:
            self.fc_to_quantum = nn.Linear(hidden_dim, n_qubits)
            try:
                dev = qml.device("lightning.gpu", wires=n_qubits)
            except Exception:
                warnings.warn("lightning.gpu 不可用，回退 default.qubit", RuntimeWarning)
                dev = qml.device("default.qubit", wires=n_qubits)

            self.quantum_head = QuantumHead(n_qubits=n_qubits, n_layers=n_layers, dev=dev)
            self.fc_quantum_out = nn.Linear(n_qubits, n_classes)
        else:
            self.fc_to_quantum = None
            self.quantum_head = None
            self.fc_quantum_out = None

    # ---- 给 train.py 用的控制接口 ----
    def set_vae_alpha(self, alpha: float) -> None:
        self.vae_alpha = float(max(0.0, min(1.0, alpha)))

    def freeze_vae_preprocessor(self) -> None:
        if self.vae_preprocessor is None:
            return
        for p in self.vae_preprocessor.parameters():
            p.requires_grad = False
        self.vae_preprocessor.eval()

    def unfreeze_vae_preprocessor(self) -> None:
        if self.vae_preprocessor is None:
            return
        for p in self.vae_preprocessor.parameters():
            p.requires_grad = True
        self.vae_preprocessor.train()

    def forward(self, x: torch.Tensor, quantum_enabled: bool = True) -> torch.Tensor:
        # 0) VAE 前端（残差融合 + alpha 可退火）
        if self.vae_preprocessor is not None and self.vae_alpha > 0.0:
            if self.vae_deterministic:
                recon = self.vae_preprocessor.reconstruct(x, deterministic=True)
            else:
                recon, _, _ = self.vae_preprocessor(x, deterministic=False)

            recon = recon.clamp(0.0, 1.0)
            a = self.vae_alpha
            x = (1.0 - a) * x + a * recon
            x = x.clamp(0.0, 1.0)

        # 0.5) ImageNet normalize
        if self.imagenet_normalize:
            x = (x - self._imagenet_mean) / self._imagenet_std

        # 1) Backbone
        feats = self.backbone(x).view(x.size(0), -1)
        feats = self.fc_feature(feats)

        # 2) classical logits
        logits_c = self.fc_classical(feats)
        if not (self.use_quantum and quantum_enabled):
            return logits_c

        # 3) quantum logits（保持原逻辑）
        q_in = torch.tanh(self.fc_to_quantum(feats)) * 3.1415926
        q_out = self.quantum_head(q_in.to("cpu")).to(q_in.device).to(feats.dtype)
        logits_q = self.fc_quantum_out(q_out)
        return logits_c + self.quantum_scale * logits_q

