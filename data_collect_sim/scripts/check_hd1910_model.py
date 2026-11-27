"""Check the compiled hd1910 robot against the vendor deployment contracts (step 1.1).

    uv run python scripts/check_hd1910_model.py      # -> outputs/hd1910/model_check.json, exit 1 on mismatch

Compared item by item with the walk contract's `model` section (training readback):
  bodies   mass, CoM (ipos), principal inertia, iquat, parent, pos   (15 bodies; total 0.82 kg)
  joints   names / order, range, compiled damping / armature / frictionloss (model.entity_compiled.joints)
  geoms    per robot geom, in spec order: name, contype, conaffinity, condim, friction, solref, solimp
           (model.entity_compiled.geoms: the entity after collision overrides, before DR)
and with the kick_left contract's bodies / joints (its collision set is the groundcontact model's;
the sim uses the walk's model, NOTES third stage §0.10-1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duckrt.backend_sim import SimBackend  # noqa: E402
from duckrt.config import load_sim_cfg, output_dir, resolve  # noqa: E402

TOL = 1e-6


def robot_geoms(m, trunk_id):
    def in_robot(b):
        while b != 0:
            if b == trunk_id:
                return True
            b = m.body_parentid[b]
        return False
    return [g for g in range(m.ngeom) if in_robot(m.geom_bodyid[g])]


def main() -> int:
    cfg = load_sim_cfg(robot="hd1910")
    b = SimBackend(cfg)
    m = b.model
    walk = json.loads(resolve(cfg["robot"]["body_inertials_from_contract"]).read_text())
    kick = json.loads(resolve(str(cfg["robot"]["body_inertials_from_contract"]).replace("/walk/", "/kick_left/")).read_text())
    problems: list[str] = []
    rep: dict = {}

    # bodies
    for name, c in (("walk", walk), ("kick_left", kick)):
        worst = 0.0
        for cb in c["model"]["bodies"]:
            i = m.body(cb["name"]).id
            parent = m.body(m.body_parentid[i]).name
            if parent != cb["parent"]:
                problems.append(f"{name}: {cb['name']} parent {parent} != {cb['parent']}")
            for got, want in ((m.body_mass[i], cb["mass_kg"]), (m.body_ipos[i], cb["ipos"]), (m.body_pos[i], cb["pos"]),
                              (m.body_inertia[i], cb["inertia"])):
                worst = max(worst, float(np.max(np.abs(np.asarray(got) - np.asarray(want)))))
            q, qc = m.body_iquat[i], np.asarray(cb["iquat"])
            worst = max(worst, float(min(np.max(np.abs(q - qc)), np.max(np.abs(q + qc)))))
        rep[f"{name}_bodies_max_abs_diff"] = worst
        if worst > 1e-5:
            problems.append(f"{name}: body parameters differ by {worst:.2e}")
    total = float(m.body_subtreemass[b.trunk_id])
    rep["total_mass_kg"] = total
    if abs(total - walk["model"]["total_mass_kg"]) > 1e-6:
        problems.append(f"total mass {total} != {walk['model']['total_mass_kg']}")

    # joints (compiled values before the first actuator step rewrites damping / frictionloss)
    from duckrt.actuation_hd1910 import Hd1910Actuator  # noqa: F401
    from duckrt.scene.builder import build_world
    from duckrt.actuation_hd1910 import make_actuator
    pristine = build_world(cfg, make_actuator(cfg["actuator"], b.joint_names)).model
    cj = walk["model"]["joints"]
    names = [pristine.joint(j).name for j in range(pristine.njnt)]
    if names != [j["name"] for j in cj]:
        problems.append("joint names / order differ")
    jworst = 0.0
    for j in cj[1:]:
        jid = pristine.joint(j["name"]).id
        jworst = max(jworst, float(np.max(np.abs(pristine.jnt_range[jid] - np.asarray(j["range"])))))
    rep["joint_range_max_abs_diff"] = jworst
    if jworst > TOL:
        problems.append(f"joint ranges differ by {jworst:.2e}")
    ec = {e["joint"]: e for e in walk["model"]["entity_compiled"]["joints"]}
    dworst = 0.0
    for n, e in ec.items():
        if n.endswith("freejoint"):
            continue
        d = pristine.jnt_dofadr[pristine.joint(n).id]
        dworst = max(dworst, abs(pristine.dof_damping[d] - e["damping"]), abs(pristine.dof_armature[d] - e["armature"]),
                     abs(pristine.dof_frictionloss[d] - e["frictionloss"]))
    rep["joint_dof_params_max_abs_diff"] = float(dworst)
    if dworst > TOL:
        problems.append(f"dof damping / armature / frictionloss differ by {dworst:.2e}")
    if names != [j["name"] for j in kick["model"]["joints"]]:
        problems.append("kick_left joints differ")

    # geoms
    gids = robot_geoms(pristine, pristine.body("trunk_base").id)
    cg = walk["model"]["entity_compiled"]["geoms"]
    rep["robot_geoms"] = len(gids)
    rep["contract_geoms"] = len(cg)
    mism = []
    if len(gids) != len(cg):
        problems.append(f"{len(gids)} robot geoms != contract {len(cg)}")
    for k, (g, e) in enumerate(zip(gids, cg)):
        name = pristine.geom(g).name or None
        diffs = []
        if name != e["name"]:
            diffs.append(f"name {name} != {e['name']}")
        for fld, got in (("contype", pristine.geom_contype[g]), ("conaffinity", pristine.geom_conaffinity[g]),
                         ("condim", pristine.geom_condim[g])):
            if int(got) != int(e[fld]):
                diffs.append(f"{fld} {int(got)} != {e[fld]}")
        for fld, got in (("friction", pristine.geom_friction[g]), ("solref", pristine.geom_solref[g]),
                         ("solimp", pristine.geom_solimp[g])):
            if np.max(np.abs(np.asarray(got) - np.asarray(e[fld]))) > TOL:
                diffs.append(f"{fld} {np.round(got, 5).tolist()} != {e[fld]}")
        if diffs:
            mism.append({"index": k, "geom": g, "body": pristine.body(pristine.geom_bodyid[g]).name, "diffs": diffs})
    rep["geom_mismatches"] = mism
    if mism:
        problems.append(f"{len(mism)} geoms differ from model.entity_compiled.geoms")
    rep["colliding_geoms"] = int(sum(1 for g in gids if pristine.geom_contype[g] or pristine.geom_conaffinity[g]))
    rep["named_collision_geoms"] = sorted(pristine.geom(g).name for g in gids if pristine.geom(g).name)
    rep["problems"] = problems
    out = output_dir("hd1910") / "model_check.json"
    out.write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("named_collision_geoms",)}, indent=1, default=float)[:4000])
    print(("OK" if not problems else "MISMATCH") + f" -> {out}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
