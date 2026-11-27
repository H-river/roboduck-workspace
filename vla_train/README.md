# vla_train: RoboDuck VLA (2026-11-28 overnight)

Model, training and evaluation for the HD1910 duck's VLA. Data, preprocessing, augmentation and the **format contract** come
from `../data_collect_sim/duckrt` (`vla_io.py`, `preprocess.py`, `augment.py`); nothing here re-defines them.

## Environment

Own uv environment (`pyproject.toml`, `uv.lock`): torch 2.15.0+cu132, transformers 5.24.1, onnxruntime 1.32.0, opencv-python-
headless 5.1.0.95. Run every command with `env -u PYTHONPATH` (the ROS install on this machine puts its packages on PYTHONPATH).

## Frozen encoders (downloaded from the Hugging Face hub)

| part | source | revision |
|---|---|---|
| vision | `facebook/dinov2-small` (DINOv2-S/14, 22 M params, frozen, fp16 autocast) | ed25f3a31f01632728cabb09d1542f84ab7b0056 |
| text | `openai/clip-vit-base-patch32` text tower + projection (512-d, frozen) | 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 |

The text tower runs once: `python -m vla.text` writes `artifacts/text_table.pt` (66 sub-instructions of the fixed vocabulary
`duckrt.vla_io.instruction_vocab()`, L2-normalised projected embeddings). Training, evaluation and ONNX use that table.

## Model (`vla/model.py`, structure fixed by the overnight prompt)

uint8 [B, 224, 224, 3] -> ImageNet norm -> DINOv2-S/14 patch tokens [B, 256, 384] -> Linear 384->256 + learnable position
embedding -> FiLM (MLP 512->512 -> gamma, beta from the sentence vector; gamma = 1 + delta) -> tokens: 256 patches + [SKILL] +
text (Linear 512->256) + attitude (MLP 2->64->256) = [B, 259, 256] -> 2-layer Transformer (4 heads, d 256, MLP 1024) ->
position head (Linear 256->1 per patch, 256 logits), offset head (Linear 256->2 + sigmoid per patch), skill head
(MLP 256->256->8 on [SKILL]). 2.49 M trainable parameters.

Loss: `point_valid * (CE(position logits, Gaussian soft label sigma 1 patch) + L1(offset at the target patch)) + CE(skill)`;
logits of classes without data are masked (contract: data for go_to, turn_right, stand, approach_kick_left; the last only if
the kick gate passed). Only `train_mask and stage_ok` frames; class-balanced sampling; `duckrt.augment` applied to the model
image with K_model (motion blur / rolling shutter from the recorded camera angular velocity, photometric, JPEG); the label
point follows `map_points`; a point leaving the valid region makes `point_valid` false.

## Commands

```bash
env -u PYTHONPATH uv run pytest -q tests                      # shapes, parameter count, targets == duckrt.vla_io reference
env -u PYTHONPATH uv run python train.py --data ../data_collect_sim/outputs/datasets/vla_v1 --minutes 35 --out runs/final
env -u PYTHONPATH uv run python evaluate.py --ckpt runs/final/model.pt --data ../data_collect_sim/outputs/datasets/vla_v1
env -u PYTHONPATH uv run python export_onnx.py --ckpt runs/final/model.pt --bench     # vla.onnx + text_table.npz
env -u PYTHONPATH uv run python visualize.py --ckpt runs/final/model.pt --episodes <ep dirs> --out runs/final/viz
env -u PYTHONPATH uv run python ablate.py --data ../data_collect_sim/outputs/datasets/vla_v1 --minutes 10 --out runs/ablations
# closed loop (data_collect_sim env, ONNX on CPU):
cd ../data_collect_sim && env -u PYTHONPATH uv run python scripts/run_vla.py --onnx ../vla_train/runs/final/vla.onnx \
    --split layout_holdout --templates single_flag two_flags flag_then_kick --n 20 --root outputs/vla_eval/final --ideal
```

Checkpoints (`runs/*/model.pt`: head weights + metadata: contract version / sha256, encoder sources, arguments, skill mask)
and ONNX files are not in git.
