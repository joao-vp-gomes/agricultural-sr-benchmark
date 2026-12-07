
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..base import SRModel
from .network_swinir import SwinIR as SwinIRNetwork


class SwinIR(SRModel):

    def __init__(self, scale: int, training: bool = False):
        super().__init__(scale)

        self.training = training

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.root = Path(__file__).resolve().parents[2]

        self.network = SwinIRNetwork(
            upscale=scale,
            in_chans=3,
            img_size=64,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="pixelshuffle",
            resi_connection="1conv"
        ).to(self.device)

        path = self.root / "weights" / "swinir" / (
            f"SwinIR_x{scale}.pth"
        )

        self.load(str(path))

        if self.training:
            self.optimizer = torch.optim.Adam(
                self.network.parameters(),
                lr=1e-4,
                betas=(0.9, 0.999)
            )

    def _to_tensor(self, image: np.ndarray):

        tensor = torch.from_numpy(image.astype(np.float32))

        tensor = tensor.permute(2, 0, 1).unsqueeze(0)

        return tensor.to(self.device) / 255.0

    def sr(self, lr: np.ndarray) -> np.ndarray:

        self.network.eval()

        h, w = lr.shape[:2]

        image = self._to_tensor(lr)

        with torch.no_grad():
            result = self.network(image)

        result = result[
            :, :, :h * self.scale, :w * self.scale
        ]

        result = result.squeeze(0).permute(1, 2, 0)
        result = result.cpu().numpy()

        return np.round(
            np.clip(result, 0, 1) * 255
        ).astype(np.uint8)

    
    def learn(self, lr: np.ndarray, hr: np.ndarray) -> float:

        if not self.training:
            raise RuntimeError("Training is not enabled")

        h, w = hr.shape[:2]

        if (h, w) != (
            lr.shape[0] * self.scale,
            lr.shape[1] * self.scale
        ):
            raise ValueError("Incompatible LR and HR dimensions")

        self.network.train()

        lr = self._to_tensor(lr)
        hr = self._to_tensor(hr)

        self.optimizer.zero_grad()

        sr = self.network(lr)

        sr = sr[:, :, :h, :w]

        loss = F.l1_loss(sr, hr)

        loss.backward()

        self.optimizer.step()

        return loss.item()


    def save(self, path: str):

        path = Path(path)

        original_dir = (self.root / "weights").resolve()

        if original_dir in path.resolve().parents:
            raise ValueError("Cannot overwrite original weights")

        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {"params": self.network.state_dict()},
            path
        )

    def load(self, path: str):

        checkpoint = torch.load(
            path,
            map_location="cpu"
        )

        self.network.load_state_dict(
            checkpoint["params"],
            strict=True
        )

        self.network.eval()
