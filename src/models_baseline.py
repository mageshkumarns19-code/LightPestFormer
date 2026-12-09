"""Baseline used in the paper: EfficientNet-B2 with global pooling, no MSSA (model A)."""
import timm
import torch.nn as nn
import torch.nn.functional as F


class EffB2Baseline(nn.Module):
    """Same backbone family as LightPestFormer, but no MSSA: pooled last-stage features -> Dropout -> Linear."""
    def __init__(self, num_classes=204, embed_dim=512, dropout=0.4, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model('efficientnet_b2', pretrained=pretrained,
                                          num_classes=0, global_pool='avg')
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval(); m.weight.requires_grad_(False); m.bias.requires_grad_(False)
        self.mssa = nn.Identity()          # kept so the training cells work unchanged
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.num_features, num_classes))
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x, return_emb=False):
        f = self.backbone(x)
        logits = self.head(f)
        return (logits, F.normalize(f, dim=-1)) if return_emb else logits

    def freeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad_(False)

    def unfreeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad_(True)
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval(); m.weight.requires_grad_(False); m.bias.requires_grad_(False)
