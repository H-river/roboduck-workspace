"""HD1910 (Feetech) BAM actuator for bare MuJoCo (CPU, numpy).

What the vendor's walk / kick_left were trained with (NOTES §0.6):
  Hd1910BacklashActuator (third_party/Microduck-kissqy/microduck-hd1910/training-console/training/
  hd1910_actuator.py) = HD1910 goal reset + BacklashEncoderBamActuator + FrictionDRBamActuator
  (third_party/microduck_rl/src/mjlab_microduck/actuator/friction_dr_bam.py) on
  bam.mjlab.BamActuator at Rhoban/bam@62bd8ce (third_party/bam/bam/mjlab.py), with the
  STS3215 control law (third_party/bam/bam/feetech/actuator.py) and hd1910_m6.json.

Per physics step (bam/mjlab.py:500-595), vectorised over the 14 servos:
  target   = delay line (mjlab DelayBuffer, same as duckrt.actuation.CommandDelay)
  vin      = vin_nominal - drop_gain * sum|tau_motor(previous step)|, floored at vin_min
  q_enc    = qpos[motor] + qpos[passive_<joint>_backlash]   (encoder reads through the play)
  qd       = qvel[motor]                                    (rotor side: back-EMF, friction)
  q_s      = clamp(target, q_s - v_max dt, q_s + v_max dt)  (STS3215 goal smoothing; after a
             reset q_s starts at q_enc, hd1910_actuator.py:28-32)
  duty     = clip((q_s - q_enc) * kp * 0.166 * error_gain_ratio, +-0.97)
  tau_m    = kt * vin * duty / R - kt^2 * qd / R            -> ctrl (MuJoCo forcerange clips)
  friction is NOT subtracted from tau_m: the BAM m6 budget (Coulomb + Stribeck + directional
  load + quadratic), with motor load = previous solve's qfrc_actuator and external load =
  -qfrc_bias + qfrc_constraint - (own dof-friction constraint force), times friction_scale,
  is written to model.dof_frictionloss; friction_viscous to model.dof_damping. MuJoCo's
  constraint solver applies the static-friction clipping. The friction constraint of the
  servo joints is stiffened (stiff_frictionloss, bam/mjlab.py:145-152).

The model edits (edit_spec) mirror bam/mjlab.py:154-213: position actuators -> motors with
forcerange +-max(vin_range) kt / R, servo-joint armature from the JSON, damping /
frictionloss 0 (rewritten every step).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import mujoco
import numpy as np

from duckrt.actuation import CommandDelay
from duckrt.config import resolve

# bam/feetech/actuator.py:31-41 (STS3215Actuator.__init__)
STS3215_ERROR_GAIN = 0.166
STS3215_MAX_PWM = 0.97
# bam/mjlab.py:145-146
STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)
STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)
_FRICTION_DOF = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)


@dataclass
class Hd1910ActuatorCfg:
    params_json: str                 # hd1910_m6.json
    kp_fw: float                     # firmware P (training 5.0)
    vin: float                       # nominal supply [V] (training U(7.4, 8.0))
    vin_drop_gain: float | None      # [V / N m] (training U(0, 0.2))
    vin_min: float | None
    vin_max_for_forcerange: float    # max(vin_range): forcerange = +-vin_max kt / R
    friction_scale: float = 1.0      # FrictionDR multiplier (training U(0.9, 1.1))
    stiff_frictionloss: bool = True
    backlash_encoder: bool = True    # PD closes on motor + passive backlash
    backlash_prefix: str = "passive_"
    backlash_suffix: str = "_backlash"
    delay: dict = field(default_factory=lambda: {"mode": "fixed", "steps": 0})
    reset_target: str = "hold"       # hold | zeros (see duckrt.actuation.ActuatorCfg)
    type: str = "bam_sts3215_hd1910"

    @classmethod
    def from_dict(cls, d: dict) -> "Hd1910ActuatorCfg":
        return cls(**d)


class Hd1910Actuator:
    def __init__(self, cfg: Hd1910ActuatorCfg, joint_names: list[str], rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.joint_names = list(joint_names)
        with open(resolve(cfg.params_json)) as f:
            p = json.load(f)
        if p.get("actuator") != "sts3215" or p.get("model") != "m6":
            raise ValueError(f"{cfg.params_json}: expected an sts3215 / m6 BAM file, got {p.get('actuator')} / {p.get('model')}")
        self.p = p
        self.kt, self.R = float(p["kt"]), float(p["R"])
        self.armature = float(p["armature"])            # STS3215.get_extra_inertia() = armature
        self.error_gain_ratio = float(p["error_gain_ratio"])
        self.max_velocity = float(p["max_velocity"])
        self.kp_fw = float(cfg.kp_fw)
        self.force_limit = cfg.vin_max_for_forcerange * self.kt / self.R
        self.delay = CommandDelay(rng=rng, **cfg.delay)
        n = len(self.joint_names)
        self._prev_motor_torque = np.zeros(n)
        self.q_target_smooth = np.zeros(n)
        self._goal_reset_pending = True
        self.last_motor_torque = np.zeros(n)
        self.last_output_torque = np.zeros(n)   # = applied motor torque (friction acts via the solver)
        self.last_target = np.zeros(n)
        self.last_frictionloss = np.zeros(n)
        self.last_vin = cfg.vin
        self._bound = False
        self.reset_stats()

    # -- model edits (bam/mjlab.py:154-213) -----------------------------------------------
    def edit_spec(self, spec: mujoco.MjSpec) -> None:
        targets = set(self.joint_names)
        found = set()
        for act in spec.actuators:
            if act.target in targets:
                act.set_to_motor()
                act.forcelimited = True
                act.forcerange = (-self.force_limit, self.force_limit)
                act.gear = [1.0, 0, 0, 0, 0, 0]
                found.add(act.target)
        missing = targets - found
        if missing:
            raise ValueError(f"no XML actuator for joints {sorted(missing)}")
        for joint in spec.joints:
            if joint.name in targets:
                joint.armature = self.armature
                joint.damping = np.zeros((3, 1))
                joint.frictionloss = 0.0
                if self.cfg.stiff_frictionloss:
                    joint.solref_friction = STIFF_SOLREF_FRICTION
                    joint.solimp_friction = STIFF_SOLIMP_FRICTION

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model, self.data = model, data
        jids = [model.joint(n).id for n in self.joint_names]
        self.qpos_adr = model.jnt_qposadr[jids].copy()
        self.dof_adr = model.jnt_dofadr[jids].copy()
        bl_q, bl_mask = [], []
        for n in self.joint_names:
            bn = f"{self.cfg.backlash_prefix}{n}{self.cfg.backlash_suffix}"
            try:
                bid = model.joint(bn).id
                bl_q.append(int(model.jnt_qposadr[bid]))
                bl_mask.append(1.0)
            except KeyError:
                bl_q.append(0)
                bl_mask.append(0.0)
        self.bl_qadr = np.array(bl_q)
        self.bl_mask = np.array(bl_mask) if self.cfg.backlash_encoder else np.zeros(len(bl_mask))
        self.ctrl_ids = np.array([model.actuator(n).id for n in self.joint_names])
        for i, j in zip(self.ctrl_ids, jids):
            if model.actuator_trnid[i, 0] != j:
                raise ValueError("actuator / joint mismatch")
        self.dt = float(model.opt.timestep)
        self._bound = True

    def encoder_pos(self) -> np.ndarray:
        d = self.data
        return d.qpos[self.qpos_adr] + d.qpos[self.bl_qadr] * self.bl_mask

    def reset(self) -> None:
        """BamActuator.reset (prev torque 0) + HD1910 goal reset (q_s := encoder at the next
        compute), then one compute with the reset target as mjlab's reset does (seeds the
        delay line). Call after the reset state has been written and mj_forward'ed."""
        self.delay.reset()
        self._prev_motor_torque[:] = 0.0
        self._goal_reset_pending = True
        if self._bound:
            if self.cfg.reset_target == "hold":
                self.apply(self.encoder_pos().copy())
            elif self.cfg.reset_target == "zeros":
                self.apply(np.zeros(len(self.joint_names)))
            else:
                raise ValueError(f"reset_target {self.cfg.reset_target!r}")

    def set_kp(self, kp_fw: float) -> None:
        self.kp_fw = float(kp_fw)

    def reset_stats(self) -> None:
        n = len(self.joint_names)
        self.stat_peak_torque = np.zeros(n)
        self.stat_current_limited = np.zeros(n, dtype=np.int64)   # no current limit on STS3215: stays 0
        self.stat_steps = 0

    # -- friction (bam/mjlab.py:345-416, m6 branch) ----------------------------------------
    def _friction_budget(self, motor_torque, external_torque, stribeck_coeff):
        p = self.p
        fl = np.full_like(motor_torque, p["friction_base"])
        fl = fl + stribeck_coeff * p["friction_stribeck"]
        fl = fl + np.abs(external_torque * p["load_friction_external"] - motor_torque * p["load_friction_motor"])
        fl = fl + stribeck_coeff * np.abs(external_torque * p["load_friction_external_stribeck"]
                                          - motor_torque * p["load_friction_motor_stribeck"])
        abs_ext, abs_mot = np.abs(external_torque), np.abs(motor_torque)
        drive = (abs_mot > abs_ext).astype(np.float64)
        quad = drive * p["load_friction_external_quad"] * abs_ext**2 + (1.0 - drive) * p["load_friction_motor_quad"] * abs_mot**2
        fl = fl + stribeck_coeff * quad
        return fl * self.cfg.friction_scale

    def _dof_friction_force(self) -> np.ndarray:
        """Force of the dof-friction constraints of the previous solve, per dof (mjlab.py:461-494)."""
        d, m = self.data, self.model
        out = np.zeros(m.nv)
        n = d.nefc
        if n:
            typ = d.efc_type[:n]
            sel = typ == _FRICTION_DOF
            if sel.any():
                np.add.at(out, d.efc_id[:n][sel], d.efc_force[:n][sel])
        return out

    # -- one physics step ------------------------------------------------------------------
    def apply(self, q_target: np.ndarray) -> np.ndarray:
        assert self._bound
        d, m = self.data, self.model
        target = self.delay.push(q_target)
        vin = self.cfg.vin
        if self.cfg.vin_drop_gain is not None:
            vin = vin - self.cfg.vin_drop_gain * np.abs(self._prev_motor_torque).sum()
            if self.cfg.vin_min is not None:
                vin = max(vin, self.cfg.vin_min)
        q = self.encoder_pos()
        qd = d.qvel[self.dof_adr].copy()

        # STS3215.compute_control with the HD1910 goal reset (feetech/actuator.py:71-94)
        if self._goal_reset_pending:
            self.q_target_smooth = q.copy()
            self._goal_reset_pending = False
        step = self.max_velocity * self.dt
        self.q_target_smooth = np.clip(target, self.q_target_smooth - step, self.q_target_smooth + step)
        duty = (self.q_target_smooth - q) * self.kp_fw * STS3215_ERROR_GAIN * self.error_gain_ratio
        duty = np.clip(duty, -STS3215_MAX_PWM, STS3215_MAX_PWM)
        control = vin * duty
        # VoltageControlledActuator.compute_torque (actuator.py:271-292)
        motor_torque = self.kt * control / self.R - (self.kt**2) * qd / self.R

        # external load on the gearbox, without our own friction constraint (mjlab.py:556-569)
        ext = -d.qfrc_bias[self.dof_adr] + d.qfrc_constraint[self.dof_adr] - self._dof_friction_force()[self.dof_adr]
        prev_act = d.qfrc_actuator[self.dof_adr].copy()
        abs_vel = np.abs(qd)
        stribeck = np.exp(-np.power(abs_vel / self.p["dtheta_stribeck"], self.p["alpha"]))
        fl = self._friction_budget(prev_act, ext, stribeck)
        m.dof_frictionloss[self.dof_adr] = fl
        m.dof_damping[self.dof_adr] = self.p["friction_viscous"]

        self._prev_motor_torque = motor_torque
        self.last_motor_torque = motor_torque
        applied = np.clip(motor_torque, -self.force_limit, self.force_limit)
        self.last_output_torque = applied
        self.last_target = target
        self.last_frictionloss = fl
        self.last_vin = vin
        self.stat_peak_torque = np.maximum(self.stat_peak_torque, np.abs(applied))
        self.stat_steps += 1
        d.ctrl[self.ctrl_ids] = motor_torque
        return motor_torque


def make_actuator(cfg: dict, joint_names: list[str], rng=None):
    """XL330 BamActuator (default, cfg without `type`) or the HD1910 one."""
    kind = cfg.get("type", "bam_xl330")
    if kind == "bam_xl330":
        from duckrt.actuation import ActuatorCfg, BamActuator

        return BamActuator(ActuatorCfg.from_dict(cfg), joint_names, rng=rng)
    if kind == "bam_sts3215_hd1910":
        return Hd1910Actuator(Hd1910ActuatorCfg.from_dict(cfg), joint_names, rng=rng)
    raise ValueError(f"actuator type {kind!r}")
