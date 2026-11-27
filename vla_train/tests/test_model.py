"""Model shapes, trainable parameter count, training targets == duckrt.vla_io reference (contract test 3)."""

import numpy as np
import torch

from vla import model as M
from duckrt import vla_io


def test_shapes_and_params():
    head = M.VLAHead()
    n = M.n_trainable(head)
    assert 1.5e6 < n < 3.0e6, n
    out = head(torch.randn(3, 256, 384), torch.randn(3, 512), torch.randn(3, 2))
    assert out["pos_logits"].shape == (3, 256) and out["offsets"].shape == (3, 256, 2) and out["skill_logits"].shape == (3, 8)
    assert (out["offsets"] >= 0).all() and (out["offsets"] <= 1).all()


def test_targets_match_reference():
    idx = np.array([0, 15, 16, 100, 255, 37])
    ref = vla_io.soft_position_target(idx)
    t = M.soft_targets(torch.as_tensor(idx)).numpy()
    assert np.abs(t - ref).max() < 1e-6
    z = M.soft_targets(torch.tensor([-1]))
    assert float(z.sum()) == 0.0
    m = M.skill_mask_tensor(kick=True).numpy()
    assert (m == vla_io.skill_mask(kick=True)).all()


def test_loss_runs():
    head = M.VLAHead()
    out = head(torch.randn(4, 256, 384), torch.randn(4, 512), torch.randn(4, 2))
    batch = {"point_valid": torch.tensor([True, False, True, True]), "patch_index": torch.tensor([3, -1, 200, 17]),
             "patch_offset": torch.tensor([[0.1, 0.2], [float("nan")] * 2, [0.5, 0.5], [0.9, 0.0]]),
             "skill_id": torch.tensor([0, 2, 0, 4])}
    loss, parts = M.loss_fn(out, batch, M.skill_mask_tensor(True))
    assert torch.isfinite(loss)
    loss.backward()
