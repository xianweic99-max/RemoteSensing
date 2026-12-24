"""EFRA-Former for optical and DSM/SAR semantic segmentation."""

import math

import timm
import torch
from torch import nn
from torch.nn import functional as F


_EPS = 1e-6


def _resize(x, size):
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _without_autocast(x):
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=x.device.type, enabled=False)
    return torch.cuda.amp.autocast(enabled=False)


class _SafeBatchNorm2d(nn.BatchNorm2d):
    """Use running statistics when a training map has one value per channel."""

    def forward(self, x):
        if self.training and x.numel() == x.shape[1]:
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, eps=self.eps,
            )
        return super().forward(x)


def _conv_bn(in_channels, out_channels, kernel=1, groups=1, activate=True):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2,
                  groups=groups, bias=False),
        _SafeBatchNorm2d(out_channels),
    ]
    if activate:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def _separable(channels):
    return nn.Sequential(
        _conv_bn(channels, channels, kernel=3, groups=channels),
        _conv_bn(channels, channels),
    )


def _initialize(module):
    for layer in module.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, (nn.BatchNorm2d, nn.LayerNorm)):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)


class AuxiliaryBandTransform:
    """Keep the dataset's auxiliary bands single-channel before batching and TTA."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img, mask, dsm, ir):
        # Potsdam and WHU augmentations replicate a 2D IR band for normalization.
        if len(ir.getbands()) > 1:
            ir = ir.convert("L")
        img, mask, dsm, ir = self.transform(img, mask, dsm, ir)
        dsm = dsm.astype("float32", copy=False)
        if dsm.ndim == 3:
            dsm = dsm.mean(axis=-1)
        return img, mask, dsm, ir


class AuxAdaptiveStem(nn.Module):
    """Preserve absolute and log intensities while refining signed surface gradients."""

    def __init__(self, use_input_norm: bool = False):
        super().__init__()
        gaussian = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16
        sobel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8
        self.register_buffer("gaussian", gaussian.reshape(1, 1, 3, 3))
        self.register_buffer("sobel", torch.stack((sobel, sobel.t())).unsqueeze(1))
        self.in_norm = _SafeBatchNorm2d(5) if use_input_norm else None
        self.refine = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 3, 3, padding=1),
        )

    def forward(self, dsm):
        dtype = self.refine[0].weight.dtype
        with _without_autocast(dsm):
            dsm_f = dsm.float()
            if dsm_f.ndim == 5 and dsm_f.shape[1] == 1:
                # The dataset can add a singleton axis to an HWC TIFF.
                dsm_f = dsm_f.mean(dim=-1)
            elif dsm_f.ndim == 3:
                dsm_f = dsm_f.unsqueeze(1)
            if dsm_f.ndim != 4 or dsm_f.shape[1] not in (1, 3):
                raise ValueError("Expected a single-band or RGB auxiliary image")
            if dsm_f.shape[1] == 3:
                dsm_f = dsm_f.mean(dim=1, keepdim=True)

            c1 = dsm_f / 255.0
            c2 = torch.log1p(dsm_f.clamp_min(0.0)) / math.log(256.0)
            smooth = F.conv2d(F.pad(c1, (1, 1, 1, 1), mode="replicate"), self.gaussian.float())
            grad = F.conv2d(F.pad(smooth, (1, 1, 1, 1), mode="replicate"), self.sobel.float())
            grad_mag = torch.sqrt(grad.square().sum(dim=1, keepdim=True) + _EPS)
            if self.in_norm is not None:
                # Normalize each physical band once, preserving both branches' channel order.
                feats5 = torch.cat((c1, c2, grad_mag, grad), dim=1)
                norm5 = self.in_norm(feats5.to(dtype=self.in_norm.weight.dtype))
                norm5 = norm5.to(dtype=dtype)
                shortcut = norm5[:, :3]
                refine_in = norm5[:, [0, 1, 3, 4]]
            else:
                refine_in = torch.cat((c1, c2, grad), dim=1).to(dtype=dtype)
                shortcut = torch.cat((c1, c2, grad_mag), dim=1).to(dtype=dtype)

        return shortcut + self.refine(refine_in)


class HaarWavelet2D(nn.Module):
    """Orthonormal Haar transform with subband-major high-frequency channels."""

    def __init__(self):
        super().__init__()
        filters = torch.tensor([
            [[1., 1.], [1., 1.]],
            [[1., 1.], [-1., -1.]],
            [[1., -1.], [1., -1.]],
            [[1., -1.], [-1., 1.]],
        ]) * 0.5
        self.register_buffer("filters", filters.unsqueeze(1))

    def forward(self, x):
        return self.dwt(x)

    def dwt(self, x):
        b, c, h, w = x.shape
        if h % 2 or w % 2:
            mode = "reflect" if min(h, w) > 1 else "replicate"
            x = F.pad(x, (0, w % 2, 0, h % 2), mode=mode)
        flat = x.reshape(b * c, 1, *x.shape[-2:])
        bands = F.conv2d(flat, self.filters.to(dtype=x.dtype), stride=2)
        hh, ww = bands.shape[-2:]
        bands = bands.reshape(b, c, 4, hh, ww).transpose(1, 2)
        return bands[:, 0], bands[:, 1:].reshape(b, 3 * c, hh, ww), (h, w)

    def idwt(self, low, high, size):
        b, c, hh, ww = low.shape
        bands = torch.cat((low.unsqueeze(1), high.reshape(b, 3, c, hh, ww)), dim=1)
        flat = bands.transpose(1, 2).reshape(b * c, 4, hh, ww)
        x = F.conv_transpose2d(flat, self.filters.to(dtype=flat.dtype), stride=2)
        h, w = size
        return x.reshape(b, c, 2 * hh, 2 * ww)[:, :, :h, :w]


class FDCB(nn.Module):
    """Bidirectional semantic calibration and orientation-wise detail transfer."""

    def __init__(self, channels, prior_channels=0, beta=5.0):
        super().__init__()
        self.haar = HaarWavelet2D()
        self.low_gate = nn.Sequential(
            _conv_bn(2 * channels, 2 * channels, kernel=3, groups=2 * channels),
            nn.Conv2d(2 * channels, 2 * channels, 1),
            nn.Sigmoid(),
        )
        self.low_to_opt = _conv_bn(channels, channels, activate=False)
        self.low_to_aux = _conv_bn(channels, channels, activate=False)
        self.beta = beta
        self.threshold_opt = nn.Parameter(torch.full((1, 3 * channels, 1, 1), -2.0))
        self.threshold_aux = nn.Parameter(torch.full((1, 3 * channels, 1, 1), -2.0))
        self.edge_opt = nn.Conv2d(1, 1, 3, padding=1)
        self.edge_aux = nn.Conv2d(1, 1, 3, padding=1)
        # Each group operates on one of LH, HL and HH.
        self.high_to_opt = _conv_bn(3 * channels, 3 * channels, groups=3, activate=False)
        self.high_to_aux = _conv_bn(3 * channels, 3 * channels, groups=3, activate=False)
        self.scale_opt = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.scale_aux = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.prior = nn.Conv2d(6 * channels, prior_channels, 1) if prior_channels else None

    def _shrink(self, high, threshold):
        tau = F.softplus(threshold.float()).to(dtype=high.dtype)
        return high * torch.sigmoid(self.beta * (high.abs() - tau))

    def forward(self, opt, aux):
        low_o, high_o, size = self.haar(opt)
        low_a, high_a, _ = self.haar(aux)
        gate_o, gate_a = self.low_gate(torch.cat((low_o, low_a), dim=1)).chunk(2, dim=1)
        calibrated_o = low_o + gate_o * self.low_to_opt(low_a)
        calibrated_a = low_a + gate_a * self.low_to_aux(low_o)

        high_o = self._shrink(high_o, self.threshold_opt)
        high_a = self._shrink(high_a, self.threshold_aux)
        edge_o = torch.sigmoid(self.edge_opt(high_o.abs().mean(dim=1, keepdim=True)))
        edge_a = torch.sigmoid(self.edge_aux(high_a.abs().mean(dim=1, keepdim=True)))
        detail_o = high_o + edge_a * self.high_to_opt(high_a)
        detail_a = high_a + edge_o * self.high_to_aux(high_o)
        prior = None
        if self.prior is not None:
            prior = self.prior(torch.cat((high_o, high_a), dim=1))

        opt = opt + self.scale_opt.to(dtype=opt.dtype) * self.haar.idwt(calibrated_o, detail_o, size)
        aux = aux + self.scale_aux.to(dtype=aux.dtype) * self.haar.idwt(calibrated_a, detail_a, size)
        return opt, aux, prior


class _StripContext(nn.Module):
    def __init__(self, channels, width=5, dilation=1):
        super().__init__()
        pad = width // 2
        self.square = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation,
                                groups=channels, bias=False)
        self.horizontal = nn.Conv2d(channels, channels, (1, width), padding=(0, pad),
                                    groups=channels, bias=False)
        self.vertical = nn.Conv2d(channels, channels, (width, 1), padding=(pad, 0),
                                  groups=channels, bias=False)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        return self.project(self.square(x) + self.horizontal(x) + self.vertical(x))


class DualContextBottleneck(nn.Module):
    """Enhance both coarsest feature maps with dilated and strip convolutions."""

    def __init__(self, channels):
        super().__init__()
        self.opt = self._branch(channels)
        self.aux = self._branch(channels)

    @staticmethod
    def _branch(channels):
        return nn.Sequential(
            _SafeBatchNorm2d(channels),
            nn.SiLU(),
            _StripContext(channels, width=7, dilation=2),
            _SafeBatchNorm2d(channels),
        )

    def forward(self, opt, aux):
        return opt + self.opt(opt), aux + self.aux(aux)


class SafeUpFusion(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.project = _conv_bn(in_channels, channels, activate=False)
        self.weights = nn.Parameter(torch.zeros(2))
        self.refine = _separable(channels)

    def forward(self, coarse, skip):
        up = _resize(self.project(coarse), skip.shape[-2:])
        weights = self.weights.float().softmax(dim=0).to(dtype=skip.dtype)
        return self.refine(weights[0] * up + weights[1] * skip)


def _opinion(alpha):
    strength = alpha.sum(dim=1, keepdim=True).clamp_min(_EPS)
    return (alpha - 1.0) / strength, alpha.shape[1] / strength


class EvidentialDSFusion(nn.Module):
    """ERMF with two sensor opinions and an optional coarser-scale prior."""

    def __init__(self, channels, num_classes, use_prior=False, max_evidence=50.0):
        super().__init__()
        self.max_evidence = max_evidence
        self.opt_stem = self._stem(channels)
        self.aux_stem = self._stem(channels)
        self.opt_evid_head = nn.Conv2d(channels, num_classes, 1)
        self.aux_evid_head = nn.Conv2d(channels, num_classes, 1)
        self.opt_seg_head = nn.Conv2d(channels, num_classes, 1)
        self.aux_seg_head = nn.Conv2d(channels, num_classes, 1)
        self.prior_logit = nn.Parameter(torch.zeros(())) if use_prior else None
        self.refine = nn.Sequential(
            _conv_bn(2 * channels + 1, channels, kernel=3),
            nn.Conv2d(channels, channels, 1),
        )

    @staticmethod
    def _stem(channels):
        return nn.Sequential(
            _conv_bn(channels, channels, kernel=3),
            nn.Dropout(0.1),
        )

    @staticmethod
    def _combine(first, second):
        b1, u1 = first
        b2, u2 = second
        product = b1 * b2
        conflict = (1.0 - u1) * (1.0 - u2) - product.sum(dim=1, keepdim=True)
        conflict = conflict.clamp(0.0, 1.0 - _EPS)
        normalizer = (1.0 - conflict).clamp_min(_EPS)
        belief = (product + b1 * u2 + b2 * u1) / normalizer
        uncertainty = u1 * u2 / normalizer
        return (belief, uncertainty), conflict

    def _soft_prior(self, prev, size):
        b, u = _opinion(prev.float())
        masses = _resize(torch.cat((b, u), dim=1), size).clamp_min(0.0)
        masses = masses / masses.sum(dim=1, keepdim=True).clamp_min(_EPS)
        eta = self.prior_logit.float().sigmoid()
        return eta * masses[:, :-1], 1.0 - eta * (1.0 - masses[:, -1:])

    def forward(self, opt, aux, prev=None):
        if (prev is None) != (self.prior_logit is None):
            raise ValueError("A previous opinion is required exactly at the two finer scales")
        opt_feat = self.opt_stem(opt)
        aux_feat = self.aux_stem(aux)
        opt_logits = self.opt_evid_head(opt_feat)
        aux_logits = self.aux_evid_head(aux_feat)
        with _without_autocast(opt):
            opt_alpha = 1.0 + F.softplus(opt_logits.float()).clamp_max(self.max_evidence)
            aux_alpha = 1.0 + F.softplus(aux_logits.float()).clamp_max(self.max_evidence)
            opt_opinion = _opinion(opt_alpha)
            aux_opinion = _opinion(aux_alpha)
            pair, conflict = self._combine(opt_opinion, aux_opinion)
            if prev is not None:
                prior = self._soft_prior(prev, opt.shape[-2:])
                pair, _ = self._combine(pair, prior)

            # One scale per pixel preserves belief ratios even when several classes saturate.
            belief, uncertainty = pair
            strength = belief.shape[1] / uncertainty.clamp_min(_EPS)
            fused_evidence = (belief * strength).clamp_min(0.0)
            peak = fused_evidence.max(dim=1, keepdim=True)[0]
            scale = (self.max_evidence / peak.clamp_min(_EPS)).clamp_max(1.0)
            # If fp32 rounding overshoots the cap, lower the shared scale for all classes.
            scale = torch.where(peak * scale > self.max_evidence, scale * (1.0 - _EPS), scale)
            fused_alpha = 1.0 + fused_evidence * scale

            reliability_o = 1.0 - opt_opinion[1] + _EPS
            reliability_a = 1.0 - aux_opinion[1] + _EPS
            total = reliability_o + reliability_a
            w_o = (reliability_o / total).to(dtype=opt.dtype)
            w_a = (reliability_a / total).to(dtype=aux.dtype)

        opt_part, aux_part = w_o * opt, w_a * aux
        context = torch.cat((opt_part, aux_part, conflict.to(dtype=opt.dtype)), dim=1)
        fused = opt_part + aux_part + self.refine(context)
        evidence = {
            "opt_logits": opt_logits,
            "aux_logits": aux_logits,
            "opt_alpha": opt_alpha,
            "aux_alpha": aux_alpha,
            "fused_alpha": fused_alpha,
        }
        if self.training:
            evidence["opt_seg_logits"] = self.opt_seg_head(opt_feat)
            evidence["aux_seg_logits"] = self.aux_seg_head(aux_feat)
        return fused, opt + opt_part, aux + aux_part, evidence


class _DropPath(nn.Module):
    def __init__(self, probability):
        super().__init__()
        if not 0.0 <= probability < 1.0:
            raise ValueError("Drop path probability must be in [0, 1)")
        self.keep = 1.0 - probability

    def forward(self, x):
        if not self.training or self.keep == 1.0:
            return x
        mask = x.new_empty((x.shape[0], 1, 1, 1)).bernoulli_(self.keep)
        return x * mask / self.keep


class _ConvFFN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = 2 * channels
        self.expand = nn.Conv2d(channels, 2 * hidden, 1)
        self.spatial = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.project = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        value, gate = self.expand(x).chunk(2, dim=1)
        return self.project(self.spatial(value) * F.silu(gate))


class MemoryPrototypeCrossAttention(nn.Module):
    """MPA-CGA with a pixel query and just two prototype tokens per class."""

    def __init__(self, channels, num_classes, num_heads=8, drop_path=0.1,
                 momentum=0.99, support_threshold=1.0, gamma=2.0):
        super().__init__()
        if num_heads <= 0 or channels % num_heads:
            raise ValueError("The feature width must be divisible by num_heads")
        if gamma <= 0 or support_threshold < 0 or not 0 <= momentum < 1:
            raise ValueError("Invalid prototype support or momentum")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.momentum = momentum
        self.support_threshold = support_threshold
        self.gamma = gamma
        self.register_buffer("proto_bank_opt", torch.zeros(num_classes, channels))
        self.register_buffer("proto_bank_aux", torch.zeros(num_classes, channels))
        self.register_buffer("proto_init", torch.zeros(num_classes, dtype=torch.bool))

        self.query_norm = nn.LayerNorm(channels)
        self.memory_norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, channels, bias=False)
        self.key_value = nn.Linear(channels, 2 * channels, bias=False)
        self.output = nn.Linear(channels, channels, bias=False)
        self.local = _StripContext(channels)
        self.mix = nn.Conv2d(channels, channels, 1, bias=False)
        self.drop_path = _DropPath(drop_path)
        self.ffn = nn.Sequential(_SafeBatchNorm2d(channels), _ConvFFN(channels))

    @torch.no_grad()
    def _update_memory(self, current, support):
        # First observation initializes a class directly. Rare classes retain history.
        total = support.sum(dim=0)
        observed = total > self.support_threshold
        means = (current * support.unsqueeze(-1)).sum(dim=0) / total.clamp_min(_EPS).unsqueeze(-1)
        for bank, mean in zip((self.proto_bank_opt, self.proto_bank_aux), means.chunk(2, dim=-1)):
            ema = self.momentum * bank.float() + (1.0 - self.momentum) * mean
            updated = torch.where(self.proto_init[:, None], ema, mean)
            bank.copy_(torch.where(observed[:, None], updated.to(dtype=bank.dtype), bank))
        self.proto_init.logical_or_(observed)

    def _prototypes(self, opt, aux, alpha):
        # Keep large spatial reductions in fp32, including under autocast.
        with _without_autocast(opt):
            belief, uncertainty = _opinion(alpha.float())
            probability = belief + uncertainty / alpha.shape[1]
            assignment = ((1.0 - uncertainty) * probability).flatten(2)
            support = assignment.sum(dim=2)  # B,K
            weights = assignment / (support.unsqueeze(-1) + _EPS)
            opt_proto = torch.bmm(weights, opt.flatten(2).transpose(1, 2).float())
            aux_proto = torch.bmm(weights, aux.flatten(2).transpose(1, 2).float())
            current = torch.cat((opt_proto, aux_proto), dim=-1)  # B,K,2D

            # Snapshot both buffers needed by backward before updating them in place.
            history = torch.cat((self.proto_bank_opt, self.proto_bank_aux), dim=-1).float()
            fraction = support / (support + self.gamma)
            fraction = torch.where(self.proto_init.clone(), fraction, torch.ones_like(fraction))
            fraction = fraction.unsqueeze(-1)
            effective = fraction * current + (1.0 - fraction) * history.unsqueeze(0)
            if self.training:
                self._update_memory(current, support)
            memory = torch.cat(effective.chunk(2, dim=-1), dim=1)  # B,2K,D
        return memory.to(dtype=opt.dtype)

    def _heads(self, tokens):
        b, count, _ = tokens.shape
        return tokens.reshape(b, count, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, fused, opt, aux, alpha):
        b, c, h, w = fused.shape
        memory = self._prototypes(opt, aux, alpha)
        tokens = self.query_norm(fused.flatten(2).transpose(1, 2))
        q = self._heads(self.query(tokens))
        keys, values = self.key_value(self.memory_norm(memory)).chunk(2, dim=-1)
        k, v = self._heads(keys), self._heads(values)
        with _without_autocast(q):
            scores = (q.float() @ k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
            attended = scores.softmax(dim=-1) @ v.float()
        attended = attended.transpose(1, 2).reshape(b, h * w, c).to(dtype=q.dtype)
        global_map = self.output(attended).transpose(1, 2).reshape(b, c, h, w)
        local_map = self.local(tokens.transpose(1, 2).reshape(b, c, h, w))
        mid = fused + self.drop_path(self.mix(global_map + local_map))
        return mid + self.drop_path(self.ffn(mid))


class _DecoderStage(nn.Module):
    def __init__(self, in_channels, channels, num_classes, num_heads, drop_path, use_prior):
        super().__init__()
        self.up_opt = SafeUpFusion(in_channels, channels)
        self.up_aux = SafeUpFusion(in_channels, channels)
        self.fusion = EvidentialDSFusion(channels, num_classes, use_prior=use_prior)
        self.attention = MemoryPrototypeCrossAttention(
            channels, num_classes, num_heads=num_heads, drop_path=drop_path,
        )

    def forward(self, opt, aux, skip_opt, skip_aux, prev):
        opt = self.up_opt(opt, skip_opt)
        aux = self.up_aux(aux, skip_aux)
        fused, opt, aux, evidence = self.fusion(opt, aux, prev=prev)
        fused = self.attention(fused, opt, aux, evidence["fused_alpha"])
        return fused, opt, aux, evidence


class BARH(nn.Module):
    """Use shallow optical features and denoised Haar details to refine boundaries."""

    def __init__(self, channels, skip_channels, num_classes, prior_channels=32, width=64):
        super().__init__()
        self.fuse = _conv_bn(channels + skip_channels + prior_channels, width)
        self.edge_features = nn.Sequential(
            nn.Identity(),  # Keep checkpoint indices while using only the activation in fuse.
            _SafeBatchNorm2d(width),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
        )
        self.edge_head = nn.Conv2d(width, 1, 1)
        self.edge_detail = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.classifier = nn.Sequential(
            _separable(width),
            nn.Dropout2d(0.1),
            nn.Conv2d(width, num_classes, 1),
        )

    def forward(self, fused, skip, prior, size):
        target = skip.shape[-2:]
        x = self.fuse(torch.cat((_resize(fused, target), skip, _resize(prior, target)), dim=1))
        edges = self.edge_features(x)
        edge_logits = self.edge_head(edges)
        refined = x * (1.0 + edge_logits.sigmoid()) + self.edge_detail(edges)
        out = _resize(self.classifier(refined), size)
        return out, _resize(edge_logits, size) if self.training else None


def _make_backbone(name, in_chans, out_indices, pretrained):
    """Build a five-stage ResNet encoder, leaving ResNetV2's NormAct interface intact."""
    kwargs = {}
    if "resnet" in name and "resnetv2" not in name:
        kwargs["norm_layer"] = _SafeBatchNorm2d
    return timm.create_model(
        name, in_chans=in_chans, features_only=True, output_stride=32,
        out_indices=out_indices, pretrained=pretrained, **kwargs,
    )


class EFRAFormer(nn.Module):
    """Dual-encoder segmenter for five-stage ResNet backbones (default swsl_resnet50).

    Set use_ir for a four-channel RGB+IR backbone.
    """

    def __init__(self, num_classes=6, use_ir=False, decode_channels=128, num_heads=8,
                 pretrained=True, backbone_name="swsl_resnet50",
                 aux_backbone_name="swsl_resnet50", drop_path=0.1,
                 aux_stem_norm: bool = False, aux_refine_init_scale: float = 1.0):
        super().__init__()
        if not math.isfinite(aux_refine_init_scale) or aux_refine_init_scale < 0:
            raise ValueError("aux_refine_init_scale must be finite and non-negative")
        self.aux_stem_norm = aux_stem_norm
        self.aux_refine_init_scale = float(aux_refine_init_scale)
        self.use_ir = use_ir
        self.backbone = _make_backbone(
            backbone_name, 4 if use_ir else 3, (0, 1, 2, 3, 4), pretrained,
        )
        self.dsmbackbone = _make_backbone(aux_backbone_name, 3, (1, 2, 3, 4), pretrained)
        opt_widths = self.backbone.feature_info.channels()
        aux_widths = self.dsmbackbone.feature_info.channels()

        self.aux_stem = AuxAdaptiveStem(use_input_norm=aux_stem_norm)
        widths = (decode_channels,) * 3 + (2 * decode_channels,)
        self.opt_proj = nn.ModuleList(
            _conv_bn(cin, cout) for cin, cout in zip(opt_widths[1:], widths)
        )
        self.aux_proj = nn.ModuleList(
            _conv_bn(cin, cout) for cin, cout in zip(aux_widths, widths)
        )
        self.calibration = nn.ModuleList(
            FDCB(width, prior_channels=32 if index == 0 else 0)
            for index, width in enumerate(widths)
        )
        self.bottleneck = DualContextBottleneck(widths[3])
        self.decoder = nn.ModuleList(
            _DecoderStage(widths[i + 1], widths[i], num_classes, num_heads,
                          drop_path, use_prior=(i < 2))
            for i in (2, 1, 0)
        )
        self.head = BARH(decode_channels, opt_widths[0], num_classes)

        for module in (self.aux_stem, self.opt_proj, self.aux_proj, self.calibration,
                       self.bottleneck, self.decoder, self.head):
            _initialize(module)
        if self.aux_refine_init_scale != 1.0:
            with torch.no_grad():
                self.aux_stem.refine[-1].weight.mul_(self.aux_refine_init_scale)

    def _optical_input(self, vis, ir):
        if vis.shape[1] == 2:
            # Vaihingen's third optical band is stored separately.
            optical = torch.cat((vis, ir), dim=1)
            if self.use_ir:
                optical = torch.cat((optical, torch.zeros_like(ir)), dim=1)
            return optical
        if vis.shape[1] != 3:
            raise ValueError("Expected two optical bands plus IR or a three-channel image")
        return torch.cat((vis, ir), dim=1) if self.use_ir else vis

    def _encode(self, vis, ir, dsm):
        optical = self.backbone(self._optical_input(vis, ir))
        auxiliary = self.dsmbackbone(self.aux_stem(dsm))

        stages = []
        for i, block in enumerate(self.calibration):
            opt = self.opt_proj[i](optical[i + 1])
            aux = self.aux_proj[i](auxiliary[i])
            stages.append(block(opt, _resize(aux, opt.shape[-2:])))
        return optical[0], stages

    def forward(self, vis, ir, dsm):
        detail, stages = self._encode(vis, ir, dsm)
        opt, aux = self.bottleneck(*stages[3][:2])
        prev = None
        supervision = []
        for index, stage in enumerate(self.decoder):
            skip_opt, skip_aux, _ = stages[2 - index]
            fused, opt, aux, evidence = stage(opt, aux, skip_opt, skip_aux, prev=prev)
            prev = evidence["fused_alpha"]
            if self.training:
                supervision.append(evidence)
            if index < 2:
                opt, aux = opt + 0.5 * fused, aux + 0.5 * fused

        out, edge = self.head(fused, detail, stages[0][2], vis.shape[-2:])
        if not self.training:
            return out
        # The loss consumes native-resolution evidence in fine-to-coarse order.
        aux_dict = {key: [stage[key] for stage in reversed(supervision)]
                    for key in supervision[0]}
        aux_dict["edge_logits"] = edge
        return out, aux_dict
