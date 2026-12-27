"""Non-agent reference: fit first harmonics of saved Isaac teacher targets.

Only episodes marked 'train' are used. Optimize in the same bounded 50 Hz
simulation as the Agent gait search. Speeds above .2 require extrapolation.
"""

import hashlib

import numpy as np

from sesame_deploy.joints import ISAAC_ORDER

from .physics import JOINTS, ROOT, STAND, N, deg, project

# Coefficients are independent across the four joints per side.
LOWER = np.r_[4.25, 4.0, 0.0, [12, -62, 0, 0], [-48] * 8, [-14] * 4, [-3] * 4]
UPPER = np.r_[18.0, 26.0, 1.0, [62, -12, 58, 58], [48] * 8, [14] * 4, [3] * 4]
SCALE = np.r_[1.0, 5.0, 0.15, [8] * 4, [8] * 8, [5] * 4, [0.7] * 4]


def sources(speed):
    profile = "010" if speed == 0.1 else "020"
    root = ROOT / "datasets/supermimic_sesame_20261110/episodes/train"
    return sorted(root.glob(f"train_*_seed42_nominal/straight_{profile}_env*.npz"))


def fit(speed):
    rows = []
    paths = []
    for file in sources(speed):
        with np.load(file, allow_pickle=False) as d:
            q = d["state_applied_target"][:, [ISAAC_ORDER.index(j) for j in JOINTS]]
            if not np.isfinite(q).all() or len(q) < 200:
                continue
            board = deg(q)
            # Two legs per side, fit one half of a mirror-symmetric cycle.
            for start in (52, 142, 232, 322):
                sample = board[start : start + 80]
                if len(sample) < 80:
                    continue
                center = sample.reshape(-1, 4).mean(0)
                dif = (sample[:, :4] - sample[:, 4:]) * 0.5
                spectrum = np.fft.rfft(dif - dif.mean(0), axis=0)
                i = np.argmax(np.linalg.norm(spectrum[5:20], axis=1)) + 5
                t = 2 * np.pi * np.arange(80)[:, None] * i / 80
                h = np.array([np.sin(t[:, 0]), np.cos(t[:, 0])]).T
                first, second = np.linalg.lstsq(h, dif, rcond=None)[0]
                if np.linalg.norm(np.stack([first, second])) < 8:
                    continue
                rows.append(np.r_[80 / i, 14.0, 0.0, center, first, second, np.zeros(8)])
        paths.append(
            dict(path=str(file.relative_to(ROOT)), sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        )
    if not rows:
        raise ValueError("No teacher motion periods found")
    return np.clip(np.array(rows), LOWER, UPPER), paths


def program(params, frames=N):
    a = np.atleast_2d(params)
    period, ramp, phase = (q[:, None, None] for q in a[:, :3].T)
    mid, sin, cos, h2, bias = (q[:, None, :] for q in np.split(a[:, 3:], 5, axis=1))
    j = np.arange(frames)[None, :, None]
    t = (j / period + phase) * 2 * np.pi
    motion = sin * np.sin(t) + cos * np.cos(t) + bias
    center = mid + h2 * np.sin(2 * t)
    request = np.concatenate((center + motion, center - motion), -1)
    x = np.minimum(1, (j + 1) / ramp)
    return project(STAND + (request - STAND) * x * x * (3.0 - 2.0 * x))
