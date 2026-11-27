"""Frozen CLIP text tower -> lookup table for the fixed sub-instruction vocabulary (duckrt.vla_io.instruction_vocab).

    uv run python -m vla.text [--name openai/clip-vit-base-patch32] [--out artifacts/text_table.pt]
The table {"vocab", "emb" [V, 512] (L2-normalised projected text embeddings), "source", "contract"} is what training,
evaluation and the ONNX export use; the text tower itself never runs at training / inference time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from vla import DCS  # noqa: F401
from duckrt import vla_io

DEFAULT = "openai/clip-vit-base-patch32"
ART = Path(__file__).resolve().parents[1] / "artifacts"


def build(name: str = DEFAULT, random: bool = False) -> dict:
    from transformers import CLIPTextConfig, CLIPTextModelWithProjection, CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained(name)
    model = (CLIPTextModelWithProjection(CLIPTextConfig.from_pretrained(name)) if random
             else CLIPTextModelWithProjection.from_pretrained(name)).eval()
    vocab = list(vla_io.instruction_vocab())
    with torch.no_grad():
        t = tok(vocab, padding=True, return_tensors="pt")
        e = model(**t).text_embeds
    e = torch.nn.functional.normalize(e, dim=-1)
    return {"vocab": vocab, "emb": e.float(), "source": f"{name} ({'RANDOM INIT' if random else 'pretrained'})",
            "contract": vla_io.contract_info()}


def load(path: Path = ART / "text_table.pt") -> dict:
    t = torch.load(path, weights_only=False)
    if t["vocab"] != list(vla_io.instruction_vocab()):
        raise ValueError("text table vocabulary differs from duckrt.vla_io.instruction_vocab(): rebuild it")
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=DEFAULT)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--out", default=str(ART / "text_table.pt"))
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tab = build(a.name, a.random)
    torch.save(tab, a.out)
    print(f"{len(tab['vocab'])} sub-instructions -> {a.out} ({tab['source']})")
