from pathlib import Path

import numpy as np
import torch

from ..base import SRModel
from .diffsr_modules import Unet, RRDBNet
from .diffusion import GaussianDiffusion
from .hparams import hparams
from .matlab_resize import imresize


class SRDiff(SRModel):

    def __init__(self, scale: int, training: bool = False):

        super().__init__(scale)

        if scale != 4:
            raise ValueError("SRDiff only supports scale 4")

        self.training = training

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        self.root = Path(__file__).resolve().parents[2]

        denoise_fn = Unet(
            hparams["hidden_size"],
            out_dim=3,
            cond_dim=hparams["rrdb_num_feat"],
            dim_mults=[1, 2, 3, 4]
        )

        rrdb = RRDBNet(
            3,
            3,
            hparams["rrdb_num_feat"],
            hparams["rrdb_num_block"],
            hparams["rrdb_num_feat"] // 2
        )

        self.network = GaussianDiffusion(
            denoise_fn=denoise_fn,
            rrdb_net=rrdb,
            timesteps=hparams["timesteps"],
            loss_type=hparams["loss_type"]
        ).to(self.device)

        self.network.sample_tqdm = False

        path = self.root / "weights" / "srdiff" / "SRDiff_x4.ckpt"

        self.load(str(path))

        self.network.rrdb.requires_grad_(False)
        self.network.rrdb.eval()

        if training:

            self.optimizer = torch.optim.Adam(
                self.network.denoise_fn.parameters(),
                lr=hparams["lr"]
            )

    def _to_tensor(self, image: np.ndarray):

        tensor = torch.from_numpy(
            image.astype(np.float32)
        )

        tensor = tensor.permute(2, 0, 1).unsqueeze(0)

        return tensor.to(self.device) / 127.5 - 1.0

    def _upsample(self, image: np.ndarray):

        image = imresize(
            image.astype(np.float64) / 256.0,
            scale=self.scale
        )

        tensor = torch.from_numpy(
            image.astype(np.float32)
        )

        tensor = tensor.permute(2, 0, 1).unsqueeze(0)

        return tensor.to(self.device) * 2.0 - 1.0

    def sr(self, lr: np.ndarray) -> np.ndarray:

        self.network.eval()

        h, w = lr.shape[:2]

        pad_h = (-h) % 2
        pad_w = (-w) % 2

        if pad_h or pad_w:

            lr = np.pad(
                lr,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode="edge"
            )

        lr_up = self._upsample(lr)
        lr = self._to_tensor(lr)

        with torch.no_grad():

            result, _ = self.network.sample(
                lr,
                lr_up,
                lr_up.shape
            )

        result = result[
            :, :, :h * self.scale, :w * self.scale
        ]

        result = result.squeeze(0).permute(1, 2, 0)
        result = result.cpu().numpy()

        result = (result + 1.0) / 2.0

        return np.round(
            np.clip(result, 0, 1) * 255
        ).astype(np.uint8)

    def learn(
        self,
        lr: np.ndarray,
        hr: np.ndarray
    ) -> float:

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
        self.network.rrdb.eval()

        lr_up = self._upsample(lr)
        lr = self._to_tensor(lr)
        hr = self._to_tensor(hr)

        self.optimizer.zero_grad()

        losses, _, _ = self.network(
            hr,
            lr,
            lr_up
        )

        loss = sum(losses.values())

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.network.denoise_fn.parameters(),
            hparams["clip_grad_norm"]
        )

        self.optimizer.step()

        return loss.item()

    def save(self, path: str):

        path = Path(path)

        original_dir = (self.root / "weights").resolve()

        if original_dir in path.resolve().parents:
            raise ValueError("Cannot overwrite original weights")

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        torch.save(
            {"params": self.network.state_dict()},
            path
        )

    def load(self, path: str):

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if "state_dict" in checkpoint:

            weights = checkpoint["state_dict"]["model"]

        else:

            weights = checkpoint["params"]

        self.network.load_state_dict(
            weights,
            strict=True
        )

        self.network.eval()