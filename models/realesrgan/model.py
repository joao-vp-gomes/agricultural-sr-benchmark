
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from ..base import SRModel
from .rrdbnet_arch import RRDBNet
from .discriminator_arch import UNetDiscriminatorSN
from .losses import (
    PerceptualLoss,
    pixel_loss,
    adversarial_loss
)


class RealESRGAN(SRModel):

    def __init__(self, scale: int, training: bool = False):
        super().__init__(scale)

        self.training = training

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.root = Path(__file__).resolve().parents[2]

        self.network = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            scale=scale,
            num_feat=64,
            num_block=23,
            num_grow_ch=32
        ).to(self.device)

        path = self.root / "weights" / "realesrgan" / (
            f"RealESRGAN_x{scale}plus.pth"
        )

        self.load(str(path))

        if self.training:
            self._init_training()

    def _init_training(self):

        # Discriminador
        self.discriminator = UNetDiscriminatorSN(
            num_in_ch=3,
            num_feat=64,
            skip_connection=True
        ).to(self.device)

        path = self.root / "weights" / "realesrgan" / (
            f"RealESRGAN_x{self.scale}plus_netD.pth"
        )

        checkpoint = torch.load(path, map_location="cpu")

        self.discriminator.load_state_dict(
            checkpoint["params"],
            strict=True
        )

        # Perda perceptual
        self.perceptual_loss = PerceptualLoss().to(self.device)

        # Otimizadores
        self.optimizer_g = torch.optim.Adam(
            self.network.parameters(),
            lr=1e-4,
            betas=(0.9, 0.99)
        )

        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=1e-4,
            betas=(0.9, 0.99)
        )

        # Exponential Moving Average
        self.ema = deepcopy(self.network)
        self.ema.requires_grad_(False)
        self.ema.eval()

        self.ema_decay = 0.999

        self.last_losses = {}

    def _to_tensor(self, image: np.ndarray):

        tensor = torch.from_numpy(image.astype(np.float32))

        tensor = tensor.permute(2, 0, 1).unsqueeze(0)

        return tensor.to(self.device) / 255.0

    @torch.no_grad()
    def _update_ema(self):

        for ema_param, param in zip(
            self.ema.parameters(),
            self.network.parameters()
        ):
            ema_param.mul_(self.ema_decay)
            ema_param.add_(
                param,
                alpha=1.0 - self.ema_decay
            )

    def sr(self, lr: np.ndarray) -> np.ndarray:

        network = self.ema if self.training else self.network

        network.eval()

        h, w = lr.shape[:2]

        image = self._to_tensor(lr)

        if self.scale == 2:
            image = F.pad(
                image,
                (0, w % 2, 0, h % 2),
                mode="replicate"
            )

        with torch.no_grad():
            result = network(image)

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

        if h % 8 != 0 or w % 8 != 0:
            raise ValueError("HR dimensions must be divisible by 8")

        self.network.train()
        self.discriminator.train()

        lr = self._to_tensor(lr)
        hr = self._to_tensor(hr)

        # ------------------------------
        # Treinamento do gerador
        # ------------------------------

        self.discriminator.requires_grad_(False)

        self.optimizer_g.zero_grad()

        sr = self.network(lr)

        loss_pixel = pixel_loss(sr, hr)

        loss_perceptual = self.perceptual_loss(sr, hr)

        loss_gan = adversarial_loss(
            self.discriminator(sr),
            True
        )

        loss_g = (
            loss_pixel
            + loss_perceptual
            + 0.1 * loss_gan
        )

        loss_g.backward()

        self.optimizer_g.step()

        # ------------------------------
        # Treinamento do discriminador
        # ------------------------------

        self.discriminator.requires_grad_(True)

        self.optimizer_d.zero_grad()

        loss_d_real = adversarial_loss(
            self.discriminator(hr),
            True
        )

        loss_d_real.backward()

        loss_d_fake = adversarial_loss(
            self.discriminator(sr.detach()),
            False
        )

        loss_d_fake.backward()

        self.optimizer_d.step()

        loss_d = loss_d_real + loss_d_fake

        # ------------------------------
        # Atualização da EMA
        # ------------------------------

        self._update_ema()

        self.last_losses = {
            "pixel": loss_pixel.item(),
            "perceptual": loss_perceptual.item(),
            "gan": loss_gan.item(),
            "generator": loss_g.item(),
            "discriminator": loss_d.item()
        }

        return loss_g.item()

    def save(self, path: str):

        path = Path(path)

        original_dir = (self.root / "weights").resolve()

        if original_dir in path.resolve().parents:
            raise ValueError("Cannot overwrite original weights")

        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "params": self.network.state_dict()
        }

        if self.training:
            checkpoint["params_ema"] = self.ema.state_dict()
            checkpoint["params_d"] = self.discriminator.state_dict()

        torch.save(checkpoint, path)

    def load(self, path: str):

        checkpoint = torch.load(
            path,
            map_location="cpu"
        )

        if self.training and "params" in checkpoint:
            weights = checkpoint["params"]
        elif "params_ema" in checkpoint:
            weights = checkpoint["params_ema"]
        else:
            weights = checkpoint["params"]

        self.network.load_state_dict(weights, strict=True)
        self.network.eval()

        if hasattr(self, "ema"):
            self.ema.load_state_dict(
                checkpoint.get("params_ema", weights)
            )

        if hasattr(self, "discriminator"):
            if "params_d" in checkpoint:
                self.discriminator.load_state_dict(
                    checkpoint["params_d"]
                )
