"""
LightPestFormer - model definition (EfficientNet-B2 + Multi-Scale Semantic Attention).

This is the exact architecture that produced best_lightpestformer.pth (INSECT204,
Top-1 77.15% on the test split). It is copied from the training notebook, so the
checkpoint loads with strict=True.

Usage:
    from lightpestformer_fixed import LightPestFormer
    model = LightPestFormer(num_classes=204, embed_dim=512, dropout=0.4, pretrained=False)
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def _detect_eff_b2_channels():
    """Channels of the three EfficientNet-B2 stages used (out_indices 2,3,4) -> [48, 120, 352]."""
    bb = timm.create_model("efficientnet_b2", pretrained=False,
                           features_only=True, out_indices=(2, 3, 4))
    bb.eval()
    with torch.no_grad():
        chans = [f.shape[1] for f in bb(torch.randn(1, 3, 224, 224))]
    del bb
    return chans


_EFF_B2_CHANNELS = _detect_eff_b2_channels()


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        mid = max(16, in_channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, mid, bias=False), nn.GELU(),
            nn.Linear(mid, in_channels, bias=False),
        )

    def forward(self, x):
        b, c = x.shape[:2]
        w = torch.sigmoid(self.fc(self.avg(x).view(b, c)) + self.fc(self.max(x).view(b, c)))
        return x * w.view(b, c, 1, 1)


class MSSA(nn.Module):
    """Multi-Scale Semantic Attention."""

    def __init__(self, in_channels_list, embed_dim=512):
        super().__init__()
        self.n = len(in_channels_list)
        self.ca = nn.ModuleList([ChannelAttention(c) for c in in_channels_list])
        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(c, embed_dim, bias=False), nn.GELU(),
                nn.LayerNorm(embed_dim),
            ) for c in in_channels_list
        ])
        self.cross = nn.Sequential(
            nn.Linear(embed_dim * self.n, embed_dim // 2), nn.GELU(),
            nn.Linear(embed_dim // 2, self.n), nn.Softmax(dim=-1),
        )
        self.out = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim))

    def forward(self, feats):
        descs = [proj(ca(f)) for ca, proj, f in zip(self.ca, self.proj, feats)]
        w = self.cross(torch.cat(descs, dim=-1)).unsqueeze(-1)
        fused = (torch.stack(descs, dim=1) * w).sum(dim=1)
        return self.out(fused)


class LightPestFormer(nn.Module):
    def __init__(self, num_classes=204, embed_dim=512, dropout=0.4, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b2", pretrained=pretrained,
            features_only=True, out_indices=(2, 3, 4),
        )
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                m.weight.requires_grad_(False)
                m.bias.requires_grad_(False)
        self.mssa = MSSA(_EFF_B2_CHANNELS, embed_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, num_classes))
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, return_emb=False):
        emb = self.mssa(self.backbone(x))
        logits = self.head(emb)
        return (logits, F.normalize(emb, dim=-1)) if return_emb else logits

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(True)
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                m.weight.requires_grad_(False)
                m.bias.requires_grad_(False)
