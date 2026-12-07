import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import vgg19, VGG19_Weights


class PerceptualLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.vgg = vgg19(
            weights=VGG19_Weights.IMAGENET1K_V1
        ).features[:35]

        self.vgg.eval()
        self.vgg.requires_grad_(False)

        self.layer_weights = {
            2: 0.1,   # conv1_2
            7: 0.1,   # conv2_2
            16: 1.0,  # conv3_4
            25: 1.0,  # conv4_4
            34: 1.0   # conv5_4
        }

        # Evita modificar as saídas das convoluções
        # durante a aplicação das funções ReLU.
        for layer in self.vgg:
            if isinstance(layer, nn.ReLU):
                layer.inplace = False

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1)
        )

    def extract_features(self, image):

        image = (image - self.mean) / self.std

        features = {}

        for i, layer in enumerate(self.vgg):

            image = layer(image)

            if i in self.layer_weights:
                features[i] = image

        return features

    def forward(self, sr, hr):

        sr_features = self.extract_features(sr)

        with torch.no_grad():
            hr_features = self.extract_features(hr)

        loss = 0.0

        for i, weight in self.layer_weights.items():

            loss += weight * F.l1_loss(
                sr_features[i],
                hr_features[i]
            )

        return loss


def pixel_loss(sr, hr):
    return F.l1_loss(sr, hr)


def adversarial_loss(prediction, real: bool):

    target = (
        torch.ones_like(prediction)
        if real
        else torch.zeros_like(prediction)
    )

    return F.binary_cross_entropy_with_logits(
        prediction,
        target
    )