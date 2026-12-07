import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def default_init_weights(module_list, scale=1, bias_fill=0, **kwargs):
    if not isinstance(module_list, list):
        module_list = [module_list]

    for module in module_list:
        for m in module.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, **kwargs)
                m.weight.mul_(scale)

                if m.bias is not None:
                    m.bias.fill_(bias_fill)


def make_layer(basic_block, num_basic_block, **kwargs):
    return nn.Sequential(
        *[basic_block(**kwargs) for _ in range(num_basic_block)]
    )


def pixel_unshuffle(x, scale):
    return F.pixel_unshuffle(x, scale)