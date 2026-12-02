"""Network and losses.

Network: any segmentation_models_pytorch decoder (UNet++, UNet, FPN, DeepLabV3+, SegFormer,
UPerNet) on any timm encoder (ConvNeXt, EfficientNet, ResNet, MiT, ...), ImageNet-pretrained.
Two output channels:
  0  boundary logit         (thin wall mask)
  1  distance-map logit     (sigmoid -> 1 on the wall, 0 at >= 1 m)  - auxiliary, sharpens and
                            regularises thin-structure predictions and gives a confidence that
                            degrades smoothly with distance, which helps self-training.

Losses (all ignore label 255):
  masked BCE (pos_weight for the rare class) + soft Dice + soft clDice (Shit et al., CVPR 2021:
  Dice computed between soft skeletons and masks - penalises broken lines, i.e. topology) +
  smooth-L1 on the distance map.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = 255


def build_model(arch: str, encoder: str, encoder_weights: str | None = "imagenet", dist_head=True):
    import segmentation_models_pytorch as smp
    return smp.create_model(arch, encoder_name=encoder, encoder_weights=encoder_weights,
                            in_channels=3, classes=2 if dist_head else 1)


# ------------------------------------------------------------------ soft skeleton (clDice)
def _soft_erode(x):
    return -torch.max(F.max_pool2d(-x, (3, 1), 1, (1, 0)), F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def _soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def _soft_open(x):
    return _soft_dilate(_soft_erode(x))


def soft_skeleton(x, iters: int = 10):
    skel = F.relu(x - _soft_open(x))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(prob, target, mask, iters=10, eps=1.0):
    prob, target = prob * mask, target * mask
    sp, st = soft_skeleton(prob, iters), soft_skeleton(target, iters)
    tprec = ((sp * target).sum() + eps) / (sp.sum() + eps)
    tsens = ((st * prob).sum() + eps) / (st.sum() + eps)
    return 1 - 2 * tprec * tsens / (tprec + tsens)


class BoundaryLoss(nn.Module):
    def __init__(self, bce=1.0, dice=1.0, cldice=0.5, dist=0.5, pos_weight=2.0, cldice_iters=10):
        super().__init__()
        self.w = dict(bce=bce, dice=dice, cldice=cldice, dist=dist)
        self.pos_weight = pos_weight
        self.iters = cldice_iters

    def forward(self, out, lab, dist_t):
        logit = out[:, 0:1]
        mask = (lab != IGNORE).unsqueeze(1).float()
        tgt = (lab == 1).unsqueeze(1).float()
        n = mask.sum().clamp(min=1)
        terms = {}
        pw = torch.tensor(self.pos_weight, device=logit.device, dtype=logit.dtype)
        terms["bce"] = (F.binary_cross_entropy_with_logits(logit, tgt, pos_weight=pw, reduction="none")
                        * mask).sum() / n
        prob = torch.sigmoid(logit)
        inter = (prob * tgt * mask).sum()
        terms["dice"] = 1 - (2 * inter + 1) / ((prob * mask).sum() + (tgt * mask).sum() + 1)
        if self.w["cldice"] > 0:
            terms["cldice"] = soft_cldice(prob.float(), tgt, mask, self.iters)
        if self.w["dist"] > 0 and out.shape[1] > 1:
            dp = torch.sigmoid(out[:, 1:2])
            terms["dist"] = (F.smooth_l1_loss(dp, dist_t.unsqueeze(1), beta=0.1, reduction="none")
                             * mask).sum() / n
        total = sum(self.w[k] * v for k, v in terms.items())
        return total, {k: float(v.detach()) for k, v in terms.items()}
