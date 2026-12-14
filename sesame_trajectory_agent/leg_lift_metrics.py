"""Physical task measures for the four-second Sesame left-front leg lift."""

from __future__ import annotations

import numpy as np


FOOT = "l3_foot"
FEET = ("r3_foot", "r4_foot", "l3_foot", "l4_foot")
RADIUS_M = 0.007
HOLD_START_S, HOLD_END_S = 1.50, 2.45
PERIOD_S = 0.02
PROTOCOL = {
    "task": "lift left front foot, hold above floor, lower it and settle",
    "model_foot": FOOT,
    "hip_and_knee": ["L1", "L3"],
    "sole": "world Z of sphere center minus the URDF's 7 mm radius; plane at Z=0",
    "sample_hz": 50,
    "nominal_duration_s": 4.0,
    "sampling": "Left-inclusive, right-exclusive windows. Continuous duration is elapsed time from first to last qualifying consecutive sample.",
    "loaded": "normal foot-floor contact force strictly greater than 0.01 N",
    "hold_window_s": [HOLD_START_S, HOLD_END_S],
    "gates": {
        "full_record": ">=3.98 s final timestamp, 50 Hz",
        "initial_lf_loaded": "LF loaded in >=80% of first 0.20 s",
        "lift_and_hold": "during hold window, LF sole >=5 mm and LF unloaded continuously for >=0.40 s",
        "support": "all three other feet simultaneously loaded in >=80% of hold-window frames",
        "landing": "LF loaded in >=80% of last 0.40 s preceding 4.0 s",
        "end_stable": "planar diameter of base in final 0.40 s <=4 mm",
        "returned_upright": "mean final 0.40 s roll and pitch each within 5 deg of first 0.20 s",
        "fall": "maximum absolute roll/pitch <35 deg and non-foot ground contact <=5% of trial frames",
    },
    "diagnostics": [
        "peak sole clearance",
        "median sole clearance during hold",
        "simultaneous sustained lift-and-tripod time",
        "all four feet loaded at end",
        "per-support-foot load fractions",
        "body displacement",
    ],
}


def _longest(t, mask):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return 0.0
    segments = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return float(max(t[seg[-1]] - t[seg[0]] for seg in segments))


def assess_lift(trace):
    """Score a native or mjlab trace. Source of the foot positions is sphere centers."""
    t = np.asarray(trace["time_s"], dtype=float)
    if (
        t.ndim != 1
        or not len(t)
        or abs(t[0]) > 1e-6
        or not np.allclose(np.diff(t), PERIOD_S, atol=2e-6, rtol=0)
    ):
        raise ValueError("Expected consecutive 50 Hz timestamps starting at zero")
    names = [str(n) for n in trace["foot_names"]]
    if len(names) != 4 or set(names) != set(FEET):
        raise ValueError("Expected all four named Sesame foot centers")
    foot_xyz = np.asarray(trace["foot_pos_w"], dtype=float)
    contacts = np.asarray(trace["foot_contact"])
    nonfoot = np.asarray(trace["nonfoot_contact"])
    pos = np.asarray(trace["root_pos_w"], dtype=float)
    quat = np.asarray(trace["root_quat_w"], dtype=float)
    n = len(t)
    if any(
        x.shape != shape
        for x, shape in [
            (foot_xyz, (n, 4, 3)),
            (contacts, (n, 4)),
            (nonfoot, (n,)),
            (pos, (n, 3)),
            (quat, (n, 4)),
        ]
    ):
        raise ValueError("Physical arrays must share timestamps and foot ordering")
    if not all(np.isfinite(x).all() for x in [foot_xyz, contacts, nonfoot, pos, quat]):
        raise ValueError("Nonfinite physical trace")
    if not np.isin(contacts, [0, 1]).all() or not np.isin(nonfoot, [0, 1]).all():
        raise ValueError("Use thresholded ground-contact booleans")
    if not np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-4):
        raise ValueError("Expected unit root quaternions (wxyz)")
    # Physical completedness is assessed even if an early termination truncates the trace.
    full = t[-1] >= 3.98 - 1e-6
    initial = t < 0.20 - 1e-6
    hold = (t >= HOLD_START_S - 1e-6) & (t < HOLD_END_S - 1e-6)
    final = (t >= 3.60 - 1e-6) & (t < 4.0 - 1e-6)
    trial = t < 4.0 - 1e-6
    lf = names.index(FOOT)
    supports = [i for i in range(4) if i != lf]
    loaded = contacts.astype(bool)
    tripod = loaded[:, supports].all(1)
    sole = 1000 * (foot_xyz[:, lf, 2] - RADIUS_M)
    lifted = hold & ~loaded[:, lf] & (sole >= 5.0)
    duration = _longest(t, lifted)
    w, x, y, z = quat.T
    r = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    p = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    tilt = float(np.max(np.abs(np.stack([r[trial], p[trial]]))))
    body_touch = float(nonfoot[trial].mean())

    def fraction(signal, mask):
        return float(signal[mask].mean()) if mask.any() else 0.0

    support_fraction = fraction(tripod, hold)
    landing_fraction = fraction(loaded[:, lf], final)
    origin = bool(initial.any())
    initial_fraction = fraction(loaded[:, lf], initial)
    span = end_tilt = disp = None
    if final.any():
        last = pos[final, :2]
        span = float(
            1000 * np.linalg.norm(last[:, None] - last[None, :], axis=-1).max()
        )
        end_tilt = float(max(abs(v[final].mean() - v[initial].mean()) for v in (r, p)))
        disp = float(1000 * np.linalg.norm(last.mean(0) - pos[initial, :2].mean(0)))
    checks = dict(
        full_record=bool(full),
        initial_lf_loaded=origin and initial_fraction >= 0.8,
        lift_and_hold=duration >= 0.40 - 1e-7,
        support=support_fraction >= 0.8,
        landing=landing_fraction >= 0.8,
        end_stable=span is not None and span <= 4.0,
        returned_upright=end_tilt is not None and end_tilt <= 5.0,
        fall=tilt < 35.0 and body_touch <= 0.05,
    )
    return dict(
        passed=all(checks.values()),
        violations=",".join(k for k, v in checks.items() if not v),
        peak_clearance_mm=float(sole[trial].max()),
        hold_median_clearance_mm=float(np.median(sole[hold])) if hold.any() else None,
        continuous_hold_s=duration,
        continuous_tripod_hold_s=_longest(t, lifted & tripod),
        tripod_support_fraction=support_fraction,
        initial_lf_contact_fraction=initial_fraction,
        final_lf_contact_fraction=landing_fraction,
        final_four_contact_fraction=fraction(loaded.all(1), final),
        final_xy_span_mm=span,
        end_xy_displacement_mm=disp,
        final_tilt_change_deg=end_tilt,
        max_tilt_deg=tilt,
        nonfoot_contact_fraction=body_touch,
        **{
            f"hold_contact_fraction_{names[i]}": fraction(loaded[:, i], hold)
            for i in supports
        },
    )
