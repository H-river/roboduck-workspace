"""VLA model (structure fixed by the overnight prompt, 2026-11-28):

 1 preprocessing   uint8 [B, 224, 224, 3] -> ImageNet-normalised [B, 3, 224, 224]
 2 vision          DINOv2-S/14 (frozen)         -> patch tokens [B, 256, 384]
 3 text            CLIP text tower (frozen)     -> sentence vector [B, 512] (precomputed lookup table, vla/text.py)
 4 attitude        MLP 2 -> 64 -> 256           -> [B, 256]
 5 patch proj      Linear 384 -> 256 + learnable position embedding -> [B, 256, 256]
 6 FiLM            MLP 512 -> 512 -> (gamma, beta); x <- gamma * x + beta (gamma = 1 + delta)
 7 tokens          256 patches + [SKILL] + text token (Linear 512 -> 256) + attitude token -> [B, 259, 256]
 8 fusion          Transformer encoder, 2 layers, 4 heads, d 256, MLP 1024
 9a position head  Linear 256 -> 1 on the 256 patch tokens -> logits [B, 256]
 9b offset head    Linear 256 -> 2, sigmoid -> [B, 256, 2]
10 skill head      MLP 256 -> 256 -> 8 on the [SKILL] token -> logits [B, 8]
Loss: point_valid * (CE(position logits, Gaussian soft label) + L1(offset at the target patch)) + CE(masked skill logits).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vla import DCS  # noqa: F401  (puts data_collect_sim on sys.path)
from duckrt import vla_io

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
N_PATCH, D_VIS, D, N_SKILL, D_TXT = 256, 384, 256, 8, 512


def preprocess(img_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [B, 224, 224, 3] -> float [B, 3, 224, 224], ImageNet-normalised."""
    x = img_u8.permute(0, 3, 1, 2).float() / 255.0
    m = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


class VisionEncoder(nn.Module):
    """Frozen DINOv2-S/14 (HF facebook/dinov2-small); random=True: same architecture, random weights (pipeline tests)."""

    def __init__(self, name: str = "facebook/dinov2-small", random: bool = False):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        self.net = Dinov2Model(Dinov2Config.from_pretrained(name)) if random else Dinov2Model.from_pretrained(name)
        self.source = f"{name} ({'RANDOM INIT' if random else 'pretrained'})"
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    def train(self, mode: bool = True):          # stays in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(pixel_values=x).last_hidden_state            # [B, 1 + 256, 384]
        return h[:, -N_PATCH:]


class VLAHead(nn.Module):
    """Everything after the frozen encoders (the trainable part, ~2M parameters)."""

    def __init__(self, n_layers: int = 2, n_heads: int = 4, d_mlp: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, D))
        self.proj = nn.Linear(D_VIS, D)
        self.pos = nn.Parameter(torch.zeros(1, N_PATCH, D))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.film = nn.Sequential(nn.Linear(D_TXT, 512), nn.GELU(), nn.Linear(512, 2 * D))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.skill_tok = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.skill_tok, std=0.02)
        self.txt = nn.Linear(D_TXT, D)
        layer = nn.TransformerEncoderLayer(D, n_heads, d_mlp, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(D)
        self.pos_head = nn.Linear(D, 1)
        self.off_head = nn.Linear(D, 2)
        self.skill_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, N_SKILL))

    def forward(self, patches: torch.Tensor, text: torch.Tensor, att: torch.Tensor):
        B = patches.shape[0]
        x = self.proj(patches) + self.pos
        g, b = self.film(text).chunk(2, dim=-1)
        x = (1.0 + g).unsqueeze(1) * x + b.unsqueeze(1)
        tokens = torch.cat([x, self.skill_tok.expand(B, -1, -1), self.txt(text).unsqueeze(1), self.att(att).unsqueeze(1)], dim=1)
        h = self.norm(self.fusion(tokens))
        hp = h[:, :N_PATCH]
        return {"pos_logits": self.pos_head(hp).squeeze(-1), "offsets": torch.sigmoid(self.off_head(hp)),
                "skill_logits": self.skill_head(h[:, N_PATCH])}


class VLA(nn.Module):
    def __init__(self, vision: VisionEncoder | None = None, **kw):
        super().__init__()
        self.vision = vision
        self.head = VLAHead(**kw)

    def forward(self, img_u8: torch.Tensor, text: torch.Tensor, att: torch.Tensor, amp: bool = True):
        with torch.autocast(device_type=img_u8.device.type, dtype=torch.float16, enabled=amp and img_u8.is_cuda):
            patches = self.vision(preprocess(img_u8))
        return self.head(patches.float(), text, att)


def n_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# -- targets / loss (reference: duckrt.vla_io) -----------------------------------------------------------------
def soft_targets(patch_index: torch.Tensor, sigma: float | None = None) -> torch.Tensor:
    """Torch version of vla_io.soft_position_target: (B,) long -> (B, 256); rows of invalid (-1) indices are zero."""
    s = float(vla_io.contract()["position"]["soft_label_sigma_patches"] if sigma is None else sigma)
    G = int(vla_io.contract()["image"]["grid"])
    idx = patch_index.clamp(min=0)
    r, c = idx // G, idx % G
    rr = torch.arange(G, device=idx.device).view(1, G, 1)
    cc = torch.arange(G, device=idx.device).view(1, 1, G)
    d2 = (rr - r.view(-1, 1, 1)) ** 2 + (cc - c.view(-1, 1, 1)) ** 2
    w = torch.exp(-0.5 * d2.double() / (s * s)).view(-1, G * G)
    w = w / w.sum(1, keepdim=True)
    return (w * (patch_index >= 0).view(-1, 1)).float()


def skill_mask_tensor(kick: bool, device=None) -> torch.Tensor:
    return torch.as_tensor(vla_io.skill_mask(kick=kick), device=device)


def loss_fn(out: dict, batch: dict, mask: torch.Tensor) -> tuple[torch.Tensor, dict]:
    pv = batch["point_valid"].float()
    tgt = soft_targets(batch["patch_index"])
    ce_pos = -(tgt * F.log_softmax(out["pos_logits"], -1)).sum(-1)
    idx = batch["patch_index"].clamp(min=0)
    off_pred = out["offsets"][torch.arange(idx.shape[0], device=idx.device), idx]
    l1 = (off_pred - torch.nan_to_num(batch["patch_offset"], 0.0)).abs().sum(-1)
    npv = pv.sum().clamp(min=1.0)
    l_pos = (pv * ce_pos).sum() / npv
    l_off = (pv * l1).sum() / npv
    sl = out["skill_logits"].masked_fill(~mask.view(1, -1), float("-inf"))
    l_skill = F.cross_entropy(sl, batch["skill_id"])
    return l_pos + l_off + l_skill, {"pos": float(l_pos), "off": float(l_off), "skill": float(l_skill)}
