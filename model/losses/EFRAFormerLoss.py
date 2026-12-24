"""Segmentation, evidential, reliability distillation and edge supervision."""

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .dice import DiceLoss
from .joint_loss import JointLoss
from .soft_ce import SoftCrossEntropyLoss


_EPS = 1e-6


def _masked_mean(values, valid):
    return (values * valid).sum() / (valid.float().sum() + _EPS)


class EvidentialDirichletLoss(nn.Module):
    """Expected cross-entropy with a KL penalty on non-target evidence."""

    def __init__(self, kl_weight=0.05):
        super().__init__()
        self.kl_weight = kl_weight

    def forward(self, alpha, labels, valid):
        alpha = alpha.float()
        classes = alpha.shape[1]
        target = F.one_hot(labels.masked_fill(~valid, 0), num_classes=classes)
        target = target.permute(0, 3, 1, 2).float() * valid.unsqueeze(1)
        strength = alpha.sum(dim=1, keepdim=True)
        risk = (target * (torch.digamma(strength) - torch.digamma(alpha))).sum(dim=1)

        # Replacing target concentration by one removes its contribution to the KL.
        wrong = target + (1.0 - target) * alpha
        total = wrong.sum(dim=1, keepdim=True)
        log_normalizer = (
            torch.lgamma(total[:, 0]) - torch.lgamma(alpha.new_tensor(float(classes)))
            - torch.lgamma(wrong).sum(dim=1)
        )
        correction = ((wrong - 1.0) * (torch.digamma(wrong) - torch.digamma(total))).sum(dim=1)
        return _masked_mean(risk + self.kl_weight * (log_normalizer + correction), valid)


class BidirectionalReliabilityKD(nn.Module):
    """At each pixel, only the less certain modality receives a KL gradient."""

    def __init__(self, temperature=2.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, opt_logits, aux_logits, opt_alpha, aux_alpha, valid):
        classes = opt_logits.shape[1]
        # Reducing the class axis leaves all gates, divergences and masks B,H,W.
        u_opt = classes / opt_alpha.detach().float().sum(dim=1).clamp_min(_EPS)
        u_aux = classes / aux_alpha.detach().float().sum(dim=1).clamp_min(_EPS)
        opt_teacher = F.relu(u_aux - u_opt).detach()
        aux_teacher = F.relu(u_opt - u_aux).detach()
        log_o = F.log_softmax(opt_logits.float() / self.temperature, dim=1)
        log_a = F.log_softmax(aux_logits.float() / self.temperature, dim=1)
        kl_to_aux = F.kl_div(log_a, log_o.detach().exp(), reduction="none").sum(dim=1)
        kl_to_opt = F.kl_div(log_o, log_a.detach().exp(), reduction="none").sum(dim=1)
        gated = opt_teacher * kl_to_aux + aux_teacher * kl_to_opt
        return self.temperature ** 2 * _masked_mean(gated, valid)


class MorphologicalEdgeLoss(nn.Module):
    """Supervise boundaries only where every in-image neighbor is labeled."""

    def forward(self, edge_logits, labels, valid):
        y = labels.masked_fill(~valid, 0).unsqueeze(1).float()
        maximum = F.max_pool2d(y, 3, stride=1, padding=1)
        minimum = -F.max_pool2d(-y, 3, stride=1, padding=1)
        inner = -F.max_pool2d(-valid.unsqueeze(1).float(), 3, stride=1, padding=1) > 0.5
        target = ((maximum != minimum) & inner).float()

        logits = edge_logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        prediction = logits.sigmoid() * inner
        dims = (1, 2, 3)
        overlap = (prediction * target).sum(dim=dims)
        edge_count = target.sum(dim=dims)
        has_edge = edge_count > 0.5
        mass = prediction.sum(dim=dims) + edge_count
        dice = 1.0 - (2.0 * overlap + 1.0) / (mass + 1.0)
        # Only BCE supervises edge-free patches. An empty Dice mean stays on the graph.
        dice_mean = (dice * has_edge).sum() / has_edge.sum().clamp_min(1)
        return 0.5 * (_masked_mean(bce, inner) + dice_mean)


class EFRAFormerLoss(nn.Module):
    """Use the main segmentation loss alone when given eval-mode logits."""

    def __init__(self, ignore_index=255, stage_weights=(0.40, 0.25, 0.15),
                 edl_weight=0.15, kl_weight=0.05, brca_weight=0.20,
                 temperature=2.0, edge_weight=0.20, aux_seg_weight=0.40,
                 aux_seg_full_res: bool = False,
                 aux_seg_scales: Optional[Tuple[int, ...]] = None):
        super().__init__()
        if len(stage_weights) != 3:
            raise ValueError("Expected three stage weights in fine-to-coarse order")
        # None keeps every in-range class but still masks out-of-range labels.
        self.ignore_index = -100 if ignore_index is None else ignore_index
        self.stage_weights = tuple(stage_weights)
        self.aux_seg_weight = aux_seg_weight
        self.aux_seg_full_res = aux_seg_full_res
        scales = (0, 1, 2) if aux_seg_scales is None else tuple(aux_seg_scales)
        if any(type(i) is not int or i not in (0, 1, 2) for i in scales):
            raise ValueError("aux_seg_scales must contain only integer indices 0, 1 or 2")
        self.aux_seg_scales = tuple(dict.fromkeys(scales))
        self.edl_weight = edl_weight
        self.brca_weight = brca_weight
        self.edge_weight = edge_weight
        self.main_loss = JointLoss(
            SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=self.ignore_index),
            DiceLoss(smooth=0.05, ignore_index=self.ignore_index),
            1.0, 1.0,
        )
        self.edl = EvidentialDirichletLoss(kl_weight)
        self.brca = BidirectionalReliabilityKD(temperature)
        self.edge = MorphologicalEdgeLoss()

    def forward(self, logits, labels, dsm=None):
        if isinstance(logits, (tuple, list)):
            out, aux = logits
        else:
            out, aux = logits, None

        valid = (labels >= 0) & (labels < out.shape[1]) & (labels != self.ignore_index)
        labels = labels.long().masked_fill(~valid, self.ignore_index)
        if not valid.any():
            # Keep every prediction connected even if only this DDP rank has no labels.
            zero = out.float().sum() * 0.0
            if aux is not None:
                for value in aux.values():
                    tensors = value if isinstance(value, (tuple, list)) else (value,)
                    for tensor in tensors:
                        zero = zero + tensor.float().sum() * 0.0
            return zero

        loss = self.main_loss(out.float(), labels)
        if aux is None:
            return loss

        for i, weight in enumerate(self.stage_weights):
            optical = aux["opt_alpha"][i]
            auxiliary = aux["aux_alpha"][i]
            fused = aux["fused_alpha"][i]
            target = F.interpolate(labels.unsqueeze(1).float(), size=fused.shape[-2:],
                                   mode="nearest")[:, 0].long()
            mask = target != self.ignore_index
            edl = sum(self.edl(alpha, target, mask) for alpha in (optical, auxiliary, fused))
            brca = self.brca(
                aux["opt_logits"][i], aux["aux_logits"][i], optical, auxiliary, mask,
            )
            loss = loss + weight * (self.edl_weight * edl + self.brca_weight * brca)
            if "opt_seg_logits" in aux and "aux_seg_logits" in aux:
                opt_seg_logits = aux["opt_seg_logits"][i].float()
                aux_seg_logits = aux["aux_seg_logits"][i].float()
                if self.aux_seg_weight <= 0.0 or i not in self.aux_seg_scales:
                    # Keep both unused projections in DDP's graph without resizing them.
                    loss = loss + (opt_seg_logits.sum() + aux_seg_logits.sum()) * 0.0
                    continue
                if self.aux_seg_full_res:
                    # The full target can be valid even when nearest downsampling misses it.
                    opt_seg_logits = F.interpolate(opt_seg_logits, size=labels.shape[-2:],
                                                   mode="bilinear", align_corners=False)
                    aux_seg_logits = F.interpolate(aux_seg_logits, size=labels.shape[-2:],
                                                   mode="bilinear", align_corners=False)
                    aux_seg = 0.5 * (self.main_loss(opt_seg_logits, labels)
                                     + self.main_loss(aux_seg_logits, labels))
                elif mask.any():
                    # Preserve the original sum over modalities at native resolution.
                    aux_seg = (self.main_loss(opt_seg_logits, target)
                               + self.main_loss(aux_seg_logits, target))
                else:
                    # Nearest-neighbor downsampling can miss all valid pixels.
                    aux_seg = (opt_seg_logits.sum() + aux_seg_logits.sum()) * 0.0
                loss = loss + weight * self.aux_seg_weight * aux_seg

        return loss + self.edge_weight * self.edge(aux["edge_logits"], labels, valid)
