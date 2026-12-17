"""
PyTorch Implementation of the Similarity-Guided Double-Branch Classifier (DB-Classifier).

Implements the architecture described in Section 3.3 and Section 3.4 (Figures 6, 7, 8):
  - Feature Learning Branch (FLB):
      * 32x32-adapted ResNet-50 backbone (3x3 stride-1 stem preserving fine stroke pixels)
      * Squeeze-and-Excitation (SE) channel attention inside Conv2..Conv5 bottlenecks (Figure 7)
      * Multi-Scale Feature Fusion aggregating Conv2..Conv5 -> compact embedding f(x) in R^{d_f}
  - Similarity Guidance Branch (SGB):
      * Offline-precomputed class-to-class similarity matrix S_mat in R^{C x C} (from Algorithm 1)
      * Linear projection W_s * p_s(y|x) concatenated with f(x): h = Concat(f(x), W_s * p_s) (Eq. 17)
      * Top-K (K=5) similarity-guided candidate re-ranking at inference
  - Dynamic Weight Adjustment (DWA):
      * Tiered Structural Similarity Constraint Loss L_total = L_CE + lambda * L_ssc (Eqs. 15-16)
      * Training-only mechanism (zero inference overhead)

Supported ablation variants:
  1) 'resnet50':    Only ResNet-50 baseline (2048-D FC head)
  2) 'resnet50_se': FLB only (ResNet-50 + SE + Multi-Scale Fusion)
  3) 'db_full':     Full DB-Classifier (FLB + SGB latent fusion + Top-K re-ranking)
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE) channel attention block (Figure 7)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.squeeze(x).view(b, c)
        w = self.excitation(w).view(b, c, 1, 1)
        return x * w


class Bottleneck(nn.Module):
    """ResNet-50 Bottleneck residual block with optional SE channel attention."""

    expansion = 4

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        use_se: bool = False,
        se_reduction: int = 16,
    ):
        super().__init__()
        out_planes = planes * self.expansion
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_planes, reduction=se_reduction) if use_se else nn.Identity()
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ResNet50Backbone(nn.Module):
    """32x32-adapted ResNet-50 backbone with optional SE blocks and multi-scale fusion (Figure 6)."""

    def __init__(
        self,
        in_channels: int = 1,
        use_se: bool = True,
        use_multiscale: bool = True,
        embed_dim: int = 256,
    ):
        super().__init__()
        self.in_planes = 64
        self.use_se = use_se
        self.use_multiscale = use_multiscale

        # 3x3 stride-1 stem suited for compact 32x32 glyph images
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(64, 3, stride=1)   # Conv2: 256 ch
        self.layer2 = self._make_layer(128, 4, stride=2)  # Conv3: 512 ch
        self.layer3 = self._make_layer(256, 6, stride=2)  # Conv4: 1024 ch
        self.layer4 = self._make_layer(512, 3, stride=2)  # Conv5: 2048 ch
        self.gap = nn.AdaptiveAvgPool2d(1)

        if use_multiscale:
            # Multi-scale feature fusion aggregating Conv2..Conv5 -> embed_dim (d_f)
            self.ms_proj = nn.Sequential(
                nn.Linear(256 + 512 + 1024 + 2048, embed_dim, bias=False),
                nn.BatchNorm1d(embed_dim),
                nn.ReLU(inplace=True),
            )
            self.out_dim = embed_dim
        else:
            self.ms_proj = None
            self.out_dim = 2048

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        out_planes = planes * Bottleneck.expansion
        if stride != 1 or self.in_planes != out_planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, out_planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_planes),
            )
        layers = [Bottleneck(self.in_planes, planes, stride, downsample, use_se=self.use_se)]
        self.in_planes = out_planes
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_planes, planes, 1, None, use_se=self.use_se))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        if self.use_multiscale and self.ms_proj is not None:
            f2 = self.gap(c2).flatten(1)
            f3 = self.gap(c3).flatten(1)
            f4 = self.gap(c4).flatten(1)
            f5 = self.gap(c5).flatten(1)
            return self.ms_proj(torch.cat([f2, f3, f4, f5], dim=1))
        return self.gap(c5).flatten(1)


class DBClassifier(nn.Module):
    """
    Full Similarity-Guided Double-Branch Classifier (DB-Classifier) & Ablation Variants.

    Modes:
      - 'resnet50':    Only ResNet-50 baseline (standard 2048 -> num_classes FC head)
      - 'resnet50_se': FLB only (ResNet-50 + SE + Multi-Scale Fusion -> num_classes)
      - 'db_full':     FLB + SGB joint latent fusion h = Concat(f(x), W_s * p_s) + Top-K rerank
    """

    def __init__(
        self,
        num_classes: int = 3755,
        in_channels: int = 1,
        mode: str = "db_full",
        embed_dim: int = 256,
        sgb_proj_dim: int = 64,
        topk: int = 5,
        tau_t: float = 0.5,
        rerank_alpha: float = 0.25,
        sim_matrix: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.mode = mode
        self.topk = min(topk, num_classes)
        self.tau_t = tau_t
        self.rerank_alpha = rerank_alpha

        if mode == "resnet50":
            self.flb = ResNet50Backbone(in_channels=in_channels, use_se=False, use_multiscale=False)
            self.classifier = nn.Linear(self.flb.out_dim, num_classes)
            self.ws_proj = None
            self.pre_classifier = None
        elif mode == "resnet50_se":
            self.flb = ResNet50Backbone(in_channels=in_channels, use_se=True, use_multiscale=True, embed_dim=embed_dim)
            self.classifier = nn.Linear(embed_dim, num_classes)
            self.ws_proj = None
            self.pre_classifier = None
        elif mode == "db_full":
            self.flb = ResNet50Backbone(in_channels=in_channels, use_se=True, use_multiscale=True, embed_dim=embed_dim)
            self.pre_classifier = nn.Linear(embed_dim, num_classes)
            # SGB linear projection W_s over Top-K similarity profile
            self.ws_proj = nn.Linear(self.topk, sgb_proj_dim, bias=False)
            # Joint latent fusion head: h = Concat(f(x), W_s * p_s) -> num_classes (Eq. 17)
            self.classifier = nn.Linear(embed_dim + sgb_proj_dim, num_classes)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Register offline precomputed class-to-class similarity matrix S_mat (C x C)
        if sim_matrix is None:
            eye = torch.eye(num_classes, dtype=torch.float32)
            self.register_buffer("sim_matrix", eye)
        else:
            self.register_buffer("sim_matrix", sim_matrix.float())

    def forward(
        self,
        x: torch.Tensor,
        p_s_topk: Optional[torch.Tensor] = None,
        return_topk_rerank: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass returning (logits, refined_topk_indices_or_None)."""
        feat = self.flb(x)
        if self.mode in ("resnet50", "resnet50_se"):
            return self.classifier(feat), None

        # Preliminary logits from FLB -> extract Top-K candidates
        pre_logits = self.pre_classifier(feat)
        _, top_idx = torch.topk(pre_logits, k=self.topk, dim=-1)  # (B, K)

        if p_s_topk is None:
            # SGB offline precomputed similarity lookup among Top-K candidates
            anchor = top_idx[:, 0:1].expand(-1, self.topk)
            sim_scores = self.sim_matrix[anchor, top_idx]
            p_s_topk = F.softmax(sim_scores / self.tau_t, dim=-1)

        # Joint latent space fusion: h = Concat(f(x), W_s * p_s) (Eq. 17)
        sgb_emb = self.ws_proj(p_s_topk)
        h = torch.cat([feat, sgb_emb], dim=-1)
        joint_logits = self.classifier(h)

        if return_topk_rerank:
            joint_top_probs = F.softmax(torch.gather(joint_logits, 1, top_idx), dim=-1)
            combined = (1.0 - self.rerank_alpha) * joint_top_probs + self.rerank_alpha * p_s_topk
            order = torch.argsort(combined, dim=-1, descending=True)
            reranked_idx = torch.gather(top_idx, 1, order)
            return joint_logits, reranked_idx

        return joint_logits, top_idx


class HierarchicalSSCLoss(nn.Module):
    """
    Joint Objective Loss with Hierarchical Dynamic Weight Adjustment (Eqs. 15-16):
      L_total = L_CE + lambda(level) * KL(p_s || p_m)
    Applied strictly during training (0.00 ms inference overhead).
    """

    def __init__(self, level_weights=(1.2, 0.8, 0.5), eps: float = 1e-8):
        super().__init__()
        self.level_weights = level_weights
        self.eps = eps

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        p_s: torch.Tensor,
        sim_levels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        l_ce = F.cross_entropy(logits, targets)
        log_pm = F.log_softmax(logits, dim=-1)
        kl_per_sample = torch.sum(p_s * (torch.log(p_s.clamp_min(self.eps)) - log_pm), dim=-1)
        if sim_levels is not None:
            w = torch.ones_like(kl_per_sample)
            w = torch.where(sim_levels == 1, torch.full_like(w, self.level_weights[0]), w)
            w = torch.where(sim_levels == 2, torch.full_like(w, self.level_weights[1]), w)
            w = torch.where(sim_levels == 3, torch.full_like(w, self.level_weights[2]), w)
            l_ssc = torch.mean(w * kl_per_sample)
        else:
            l_ssc = torch.mean(kl_per_sample)
        return l_ce + l_ssc


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
