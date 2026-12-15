"""Fine-tuning the pretrained ECGFounder for one binary label (ECG only).

The pretrained network (src/multimodal_hfpef/ecg_embed.py) keeps its weights as a starting
point; its 150-diagnosis output layer is replaced by a new output for one label. All weights
are then trained further on our labels with a small learning rate (the new output layer with a
larger one), and the epoch with the best AUROC on a held-out part of the training data is kept.
Mild augmentation (amplitude scaling, noise, short time shifts) reduces overfitting.
"""

import copy
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from multimodal_hfpef import ecg_embed


class ECGFounderClassifier(nn.Module):
    """Pretrained ECGFounder (1024-d features) + a new output layer for one binary label."""

    def __init__(self, backbone: nn.Module, n_features: int, dropout: float):
        super().__init__()
        backbone.dense = nn.Identity()  # pretrained 150-diagnosis layer is not needed
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, feats = self.backbone(x)
        return self.head(feats).squeeze(-1)  # logit


class _ECGFiles(Dataset):
    def __init__(self, paths: list, prep: dict):
        self.paths, self.prep = paths, prep

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        try:
            x, fs, _ = ecg_embed.read_wfdb_ecg(self.paths[i])
            return ecg_embed.preprocess_ecgfounder(x, fs, self.prep), True
        except Exception as e:  # unreadable record: excluded from training / prediction
            print(f"could not read ECG #{i}: {type(e).__name__}", file=sys.stderr)
            return np.zeros((12, self.prep["n_samples"]), np.float32), False


def load_ecgs(paths: list, prep: dict, workers: int, batch_size: int):
    """All ECGs preprocessed into one CPU tensor (N, 12, n_samples) + readable mask.
    Kept in memory only (about 1 GB for 4k ECGs); nothing is written to disk."""
    loader = DataLoader(_ECGFiles(paths, prep), batch_size=batch_size, num_workers=workers)
    xs, oks = zip(*[(x, ok) for x, ok in loader], strict=True)
    return torch.cat(xs), torch.cat(oks).numpy().astype(bool)


def augment(x: torch.Tensor, cfg: dict, fs: int) -> torch.Tensor:
    """Random amplitude scaling per lead, Gaussian noise and a time shift (zero-filled)."""
    b, c, t = x.shape
    s = cfg["amplitude_scale"]
    x = x * (1 + (torch.rand(b, c, 1, device=x.device) * 2 - 1) * s)
    x = x + torch.randn_like(x) * cfg["noise_std"]
    max_shift = int(cfg["max_shift_s"] * fs)
    if max_shift:
        out = torch.zeros_like(x)
        for i, k in enumerate(torch.randint(-max_shift, max_shift + 1, (b,)).tolist()):
            if k >= 0:
                out[i, :, k:] = x[i, :, : t - k]
            else:
                out[i, :, :k] = x[i, :, -k:]
        x = out
    return x


@torch.inference_mode()
def predict_logits(model: nn.Module, x: torch.Tensor, batch_size: int, device: str) -> np.ndarray:
    model.eval()
    out = [
        model(x[i : i + batch_size].to(device)).float().cpu() for i in range(0, len(x), batch_size)
    ]
    return torch.cat(out).numpy()


def train_model(model, x_fit, y_fit, x_stop, y_stop, cfg, aug, fs, device, log):
    """Train with early stopping on AUROC of the stop set; the best epoch's weights are kept.
    `log(epoch, train_loss, stop_auroc)` is called after every epoch."""
    opt = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": cfg["lr_backbone"]},
            {"params": model.head.parameters(), "lr": cfg["lr_head"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    loss_fn = nn.BCEWithLogitsLoss()
    y_fit_t = torch.as_tensor(y_fit, dtype=torch.float32)
    best_auc, best_epoch, best_state, waited = -np.inf, -1, None, 0
    for epoch in range(cfg["max_epochs"]):
        head_only = epoch < cfg["head_only_epochs"]  # first: only the new layer learns
        for p in model.backbone.parameters():
            p.requires_grad_(not head_only)
        model.train()
        losses = []
        for idx in torch.randperm(len(x_fit)).split(cfg["batch_size"]):
            xb = augment(x_fit[idx].to(device), aug, fs)
            loss = loss_fn(model(xb), y_fit_t[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        auc = roc_auc_score(y_stop, predict_logits(model, x_stop, cfg["batch_size"], device))
        log(epoch, float(np.mean(losses)), auc)
        if auc > best_auc:
            best_auc, best_epoch, waited = auc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif not head_only:
            waited += 1
            if waited >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return best_epoch, best_auc


def new_classifier(pretrained: nn.Module, n_features: int, dropout: float) -> nn.Module:
    """A fresh copy of the pretrained network with a new output layer."""
    return ECGFounderClassifier(copy.deepcopy(pretrained), n_features, dropout)
