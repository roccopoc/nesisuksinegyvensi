"""PyTorch residual neural network for expected excess return & quantile uncertainty."""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class ResidualBlock(nn.Module):
    """LayerNorm + SiLU + Dropout residual MLP block for tabular financial features."""

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class QuantileResNet(nn.Module):
    """Multi-head neural network predicting (q10, q50, q90) excess returns."""

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 3),  # [q10, q50, q90]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        raw = self.head(h)
        # Enforce monotonic quantiles: q10 <= q50 <= q90
        q50 = raw[:, 1:2]
        spread_low = nn.functional.softplus(raw[:, 0:1])
        spread_high = nn.functional.softplus(raw[:, 2:3])
        q10 = q50 - spread_low
        q90 = q50 + spread_high
        return torch.cat([q10, q50, q90], dim=1)


def _pinball_loss(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    quantiles = (0.10, 0.50, 0.90)
    losses = []
    for idx, q in enumerate(quantiles):
        err = target - preds[:, idx]
        losses.append(torch.maximum(q * err, (q - 1.0) * err).mean())
    return sum(losses) / len(quantiles)


class TorchAlphaRegressor:
    """Scikit-learn-style wrapper around QuantileResNet with gradient attribution."""

    def __init__(
        self,
        epochs: int = 18,
        batch_size: int = 1024,
        lr: float = 1.5e-3,
        hidden_dim: int = 128,
        random_state: int = 42,
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.random_state = random_state
        self.net: Optional[QuantileResNet] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchAlphaRegressor":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=min(self.batch_size, max(len(dataset), 1)), shuffle=True)

        self.net = QuantileResNet(in_features=X.shape[1], hidden_dim=self.hidden_dim).to(self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(self.epochs, 1))

        self.net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                preds = self.net(xb)
                loss = _pinball_loss(preds, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

        self.net.eval()
        return self

    def predict_quantiles_and_attributions(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (q10, q50, q90, input_x_gradient_attributions)."""
        if self.net is None:
            raise RuntimeError("TorchAlphaRegressor must be fitted before prediction.")

        self.net.eval()
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device, requires_grad=True)
        out = self.net(X_t)
        q50_sum = out[:, 1].sum()
        q50_sum.backward()

        grads = X_t.grad.detach().cpu().numpy()
        attributions = X * grads
        out_np = out.detach().cpu().numpy()
        return out_np[:, 0], out_np[:, 1], out_np[:, 2], attributions
