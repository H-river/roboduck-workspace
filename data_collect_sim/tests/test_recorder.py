"""Recorder -> dataset round trip on a 2 s episode (hd1910 real-camera model)."""

from __future__ import annotations

import numpy as np
import pytest

from duckrt.config import ROOT, load_camera_cfg, load_sim_cfg

pytestmark = pytest.mark.skipif(not (ROOT.parent / "third_party" / "Microduck-kissqy").exists(),
                                reason="third_party/ not fetched")


def test_round_trip(tmp_path):
    from duckrt.dataset import Dataset
    from duckrt.messages import Mode
    from duckrt.recorder import ROW_SCHEMA, Recorder
    from duckrt.runtime import SimRuntime
    from duckrt.scene.builder import load_layout

    rt = SimRuntime(load_sim_cfg(robot="hd1910"), layout=load_layout("flat_single_flag"),
                    camera_cfg=load_camera_cfg(robot="hd1910"), seed=0)
    rec = Recorder(rt, root=tmp_path)
    rec.start("script", episode_id="t0", scene={"layout": "flat_single_flag", "scene_seed": 0})
    rec.annotate(skill_id=0, subinstr_text="walk to the red flag", subinstr_id=0)
    rt.run(2.0, command_fn=lambda _t: (Mode.WALK_FLAT, (0.2, 0.0, 0.0)))
    rec.stop(True)
    ds = Dataset(tmp_path)
    assert ds.episode_ids() == ["t0"]
    ep = ds.episode("t0")
    assert ep.columns == [f.name for f in ROW_SCHEMA]
    assert len(ep) == 20 and len(ep.image_rows()) == 10            # 10 Hz rows, 5 Hz frames
    t = ep.column("t")
    assert np.allclose(np.diff(t), 0.1, atol=1e-6)
    assert np.all(np.diff(ep.column("cmd_seq")) == 1)
    assert ep.model_image(0).shape == (224, 224, 3)
    assert ep.column("skill_id")[5] == 0 and ep.row(5)["subinstr_text"] == "walk to the red flag"
    assert ep.meta["camera"]["image_frame"] == "upright" and ep.meta["robot"] == "hd1910"
    rt.backend.close()
