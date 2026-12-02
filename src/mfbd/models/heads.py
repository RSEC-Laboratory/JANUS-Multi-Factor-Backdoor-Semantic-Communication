"""Task head for the receiver: maps the decoded semantic feature to an access-control
decision. We use closed-set identity classification; the access decision ('door opens')
is derived downstream from whether the predicted identity is in the authorized set."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..utils.registry import HEADS


@HEADS.register("identity")
class IdentityHead(nn.Module):
    """Global-pool -> embedding -> linear classifier over identities.

    ``forward`` returns logits; ``features`` returns the penultimate embedding, which the
    activation-clustering / fine-pruning defenses inspect."""

    def __init__(self, cin: int, num_classes: int, emb_dim: int = 256,
                 pool_size: int = 4, **_):
        super().__init__()
        # Pool to a small spatial grid (not 1x1): global average pooling collapses the
        # spatially-encoded identity signal, so we keep a pool_size x pool_size grid.
        self.pool = nn.AdaptiveAvgPool2d(pool_size)
        self.embed = nn.Sequential(
            nn.Flatten(), nn.Linear(cin * pool_size * pool_size, emb_dim),
            nn.LayerNorm(emb_dim), nn.ReLU(True),
        )
        self.classifier = nn.Linear(emb_dim, num_classes)

    def features(self, feat_map: torch.Tensor) -> torch.Tensor:
        return self.embed(self.pool(feat_map))

    @property
    def proj_weight(self):
        """[num_classes, emb_dim] embedding->logit map (pruned by fine-pruning)."""
        return self.classifier.weight

    def forward(self, feat_map, labels=None, return_feat: bool = False):
        emb = self.features(feat_map)
        logits = self.classifier(emb)                  # labels ignored (no margin)
        return (logits, emb) if return_feat else logits


@HEADS.register("cosine")
class CosineHead(nn.Module):
    """Open-set embedding head (NormFace-style).

    Produces an **L2-normalized embedding** used for gallery matching, and scaled cosine
    logits (``s * cos θ`` against normalized class weights) so training is ordinary
    cross-entropy and the input-space defenses still see a logit interface. The embedding
    is what the open-set access decision (authorized / prohibited / unknown galleries)
    compares by cosine similarity.
    """

    def __init__(self, cin: int, num_classes: int, emb_dim: int = 256,
                 pool_size: int = 4, scale: float = 32.0, margin: float = 0.2, **_):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(pool_size)
        self.embed = nn.Sequential(
            nn.Flatten(), nn.Linear(cin * pool_size * pool_size, emb_dim),
            nn.LayerNorm(emb_dim), nn.ReLU(True), nn.Linear(emb_dim, emb_dim),
        )
        self.weight = nn.Parameter(torch.randn(num_classes, emb_dim))
        nn.init.xavier_normal_(self.weight)
        self.scale, self.margin = scale, margin
        # expose a `.classifier` alias so fine-pruning / defenses that look for it still work
        self.classifier = nn.Linear(emb_dim, num_classes)

    def features(self, feat_map: torch.Tensor) -> torch.Tensor:
        """L2-normalized embedding."""
        e = self.embed(self.pool(feat_map))
        return nn.functional.normalize(e, dim=1)

    @property
    def proj_weight(self):
        return self.weight

    def logits_from_emb(self, emb: torch.Tensor, labels=None) -> torch.Tensor:
        """Scaled-cosine (ArcFace) logits from an ALREADY-normalized embedding.

        Exposed so the image_teacher pipeline can fuse a fade-invariant channel-statistics
        readout into the embedding (see models/base.py) and recompute logits consistently."""
        w = nn.functional.normalize(self.weight, dim=1)
        cos = emb @ w.t()
        if labels is not None and self.margin > 0:
            cos_c = cos.clamp(-1 + 1e-6, 1 - 1e-6)
            theta = torch.acos(cos_c)
            marg = torch.zeros_like(cos)
            marg.scatter_(1, labels.view(-1, 1), self.margin)
            cos = torch.cos(theta + marg)
        return self.scale * cos

    def forward(self, feat_map, labels=None, return_feat: bool = False):
        emb = self.features(feat_map)
        logits = self.logits_from_emb(emb, labels)
        return (logits, emb) if return_feat else logits


def build_head(name: str, cin: int, num_classes: int, **kw) -> nn.Module:
    return HEADS.build(name, cin=cin, num_classes=num_classes, **kw)
