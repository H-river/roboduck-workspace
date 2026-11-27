"""Dynamic camera shake (phase 3 supplement, step 2.3) and the shake statistics shared by
scripts/shake_stats.py / shake_compare.py.

Two kinds of camera perturbation, kept apart:
  * mount offset   (HeadCamera.set_perturbation): camera mounted / calibrated wrong. Sampled once per
                   episode, constant; the robot cannot measure it.
  * dynamic shake  (this module): the gait shakes the camera more or less than the simulated walk
                   does. Changes every tick; the robot's IMU would see it, so it goes into the
                   measurable camera attitude (recorder cam_att_meas) and the measurable gyro.

Amplitude: one multiplier m per episode = total gait-band shake / the simulation's native gait-band
shake (configs/shake.yaml multiplier_range, placeholder until real walking logs). The injected signal
is narrow-band at the gait frequency: the native camera pitch / roll / height passed through a resonant
band-pass at f0 (zero phase there), turned by a random phase phi (per episode, plus a slow mean-reverting
wander = a small frequency jitter) using its quadrature (derivative / omega0), and scaled by
    a = -cos(phi) + sqrt(cos(phi)^2 + m^2 - 1)                       (m >= 1)
so that native + a x shifted(native) has exactly m x the native gait-band RMS whatever phi is (an
independent oscillator would drift in and out of phase with the gait and miss m by +-40 % over a
15 s window: measured, NOTES). Yaw follows the roll signal at yaw_ratio_of_roll.
  m < 1: phi = 0, a = m - 1 (the gait-band component of pitch / roll is scaled down; the
         low-frequency attitude, yaw and height are left alone).
Offsets are in the convention of evaluation.cam_angles (pitch down +, roll as measured); HeadCamera
maps them to its mount angles (roll sign flips there).
Everything is seeded: the same (seed, m) gives the same offsets for the same native motion.
"""

from __future__ import annotations

import math

import numpy as np

SQRT2 = math.sqrt(2.0)


class Biquad:
    """RBJ band-pass, 0 dB peak gain at f0 (zero phase at f0)."""

    def __init__(self, f0: float, q: float, dt: float):
        w0 = 2 * math.pi * f0 * dt
        alpha = math.sin(w0) / (2 * q)
        a0 = 1 + alpha
        self.b = np.array([alpha, 0.0, -alpha]) / a0
        self.a = np.array([1.0, -2 * math.cos(w0) / a0, (1 - alpha) / a0])
        self.x = [0.0, 0.0]
        self.y = [0.0, 0.0]

    def reset(self, x0: float = 0.0) -> None:
        self.x = [x0, x0]
        self.y = [0.0, 0.0]

    def __call__(self, x: float) -> float:
        b, a = self.b, self.a
        y = b[0] * x + b[1] * self.x[0] + b[2] * self.x[1] - a[1] * self.y[0] - a[2] * self.y[1]
        self.x = [x, self.x[0]]
        self.y = [y, self.y[0]]
        return y


class ShakeInjector:
    AXES = ("pitch_deg", "roll_deg", "yaw_deg", "height_m")

    def __init__(self, cfg: dict, seed: int, multiplier: float, dt: float, lead_s: float = 0.0):
        """lead_s: the offsets returned at t are applied at t + lead_s (HeadCamera interpolates them over the
        next policy tick): the gait-band copy is advanced by that much (phase 2 pi f0 lead_s) to compensate."""
        self.cfg, self.seed, self.m, self.dt = cfg, int(seed), float(multiplier), float(dt)
        self.lead_s = float(lead_s)
        self.f0 = float(cfg["gait_freq_hz"])
        self.reset()

    @staticmethod
    def sample_multiplier(cfg: dict, seed: int) -> float:
        lo, hi = cfg["multiplier_range"]
        return float(np.random.default_rng([int(seed), 11]).uniform(lo, hi))

    def reset(self) -> None:
        c = self.cfg
        self.rng = np.random.default_rng([self.seed, 12])
        pm = math.radians(float(c["phase_max_deg"]))
        self.phi0 = float(self.rng.uniform(-pm, pm)) if self.m >= 1.0 else 0.0
        self.phi = self.phi0
        self.dfreq = 0.0
        self.bp = {k: Biquad(self.f0, c["bandpass_q"], self.dt) for k in ("pitch_deg", "roll_deg", "height_m")}
        self.g_prev = {k: 0.0 for k in self.bp}
        self.n = 0
        self.offsets = {k: 0.0 for k in self.AXES}
        self.a = 0.0

    def update(self, native: dict) -> dict:
        """native: the camera's {pitch_deg, roll_deg, height_m} relative to gravity / the floor
        WITHOUT dynamic shake. Returns the dynamic offsets {pitch_deg, roll_deg, yaw_deg, height_m}."""
        c = self.cfg
        g, q = {}, {}
        w0 = 2 * math.pi * self.f0
        for k, f in self.bp.items():
            if self.n == 0:
                f.reset(native[k])
            g[k] = f(native[k])
            q[k] = (g[k] - self.g_prev[k]) / (self.dt * w0) if self.n else 0.0   # +90 deg at f0
            self.g_prev[k] = g[k]
        self.n += 1
        out = {k: 0.0 for k in self.AXES}
        psi = w0 * self.lead_s
        if self.m >= 1.0:
            cp, sp = math.cos(self.phi), math.sin(self.phi)
            a = -cp + math.sqrt(cp * cp + self.m ** 2 - 1.0)
            cl, sl = math.cos(self.phi + psi), math.sin(self.phi + psi)
            sh = {k: cl * g[k] + sl * q[k] for k in g}
            out["pitch_deg"] = a * sh["pitch_deg"]
            out["roll_deg"] = a * sh["roll_deg"]
            out["yaw_deg"] = a * c["yaw_ratio_of_roll"] * sh["roll_deg"]
            out["height_m"] = a * sh["height_m"] if c.get("height", True) else 0.0
            self.a = a
            # slow phase wander (frequency jitter): mean-reverting relative frequency deviation
            fj = c["freq_jitter"]
            th = self.dt / float(fj["tau_s"])
            self.dfreq += -th * self.dfreq + float(fj["sigma"]) * math.sqrt(2 * th) * float(self.rng.standard_normal())
            self.dfreq = float(np.clip(self.dfreq, -fj["max_rel"], fj["max_rel"]))
            pm = math.radians(float(c["phase_max_deg"]))
            self.phi = float(np.clip(self.phi + w0 * self.dfreq * self.dt, -pm, pm))
        else:
            self.a = self.m - 1.0
            cl, sl = math.cos(psi), math.sin(psi)
            out["pitch_deg"] = self.a * (cl * g["pitch_deg"] + sl * q["pitch_deg"])
            out["roll_deg"] = self.a * (cl * g["roll_deg"] + sl * q["roll_deg"])
        self.offsets = out
        return out


# -- statistics ---------------------------------------------------------------------------------------
def main_freq(x: np.ndarray, fs: float, fmin: float = 0.3) -> float:
    x = np.asarray(x, float) - np.mean(x)
    if len(x) < 8:
        return float("nan")
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    sel = f > fmin
    return float(f[sel][np.argmax(spec[sel])])


def band_rms(x: np.ndarray, fs: float, lo: float, hi: float) -> float:
    """RMS of the [lo, hi] Hz part of x (FFT, zero-phase, offline)."""
    x = np.asarray(x, float) - np.mean(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < lo) | (f > hi)] = 0
    y = np.fft.irfft(X, n=len(x))
    return float(np.sqrt(np.mean(y ** 2)))


def band_scale(x: np.ndarray, fs: float, lo: float, hi: float, k: float) -> np.ndarray:
    """x with its [lo, hi] Hz part multiplied by k (for synthetic test logs)."""
    x = np.asarray(x, float)
    mu = np.mean(x)
    X = np.fft.rfft(x - mu)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    sel = (f >= lo) & (f <= hi)
    X[sel] *= k
    return np.fft.irfft(X, n=len(x)) + mu


def series_stats(x: np.ndarray, fs: float, band: tuple[float, float]) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(np.mean(x)), "std": float(np.std(x)), "p2p": float(np.ptp(x)),
            "main_hz": main_freq(x, fs), "gait_rms": band_rms(x, fs, *band)}


def rate_stats(w: np.ndarray) -> dict:
    n = np.linalg.norm(np.asarray(w, float), axis=-1)
    return {"rms": float(np.sqrt(np.mean(n ** 2))), "p95": float(np.percentile(n, 95)), "max": float(n.max())}
