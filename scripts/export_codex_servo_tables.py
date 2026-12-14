"""Export and verify the integer-degree serial tables used in the Sesame tests."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sesame_trajectory_agent.open_loop_physics import JOINTS, SERIAL_ORDER, scheduled_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run.resolve()
    target = run / "servo_tables"
    target.mkdir(exist_ok=True)
    variants = json.loads((run / "support_followup/selection.json").read_text())
    sources = {
        task: run / "support_followup/candidates" / task / variant / "reference.npz"
        for task, variant in variants.items()
    }
    sources["step"] = run / "selected/step/reference.npz"
    order = [JOINTS.index(joint) for joint in SERIAL_ORDER]
    entries = {}
    for task, source in sources.items():
        with np.load(source) as data:
            assert tuple(data["joint_names"].astype(str)) == JOINTS
            deg = np.rint(np.rad2deg(data["joint_pos"])).astype(int)
            times = data["time_s"].copy()
        path = target / f"{task}.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["block_start_s", *SERIAL_ORDER])
            for t, angles in zip(times[::8], deg[::8, order]):
                writer.writerow([f"{t:.3f}", *angles])
        with path.open() as f:
            rows = list(csv.DictReader(f))
        commands = np.array([[int(row[joint]) for joint in JOINTS] for row in rows])
        np.testing.assert_allclose([float(row["block_start_s"]) for row in rows], times[::8], atol=1e-6)
        expanded = np.repeat(commands, 8, axis=0)[:len(deg)]
        np.testing.assert_array_equal(
            scheduled_targets(expanded, "serial"), scheduled_targets(deg, "serial")
        )
        entries[task] = dict(duration_s=round(float(times[-1]), 2), blocks=len(rows),
                             reference=str(source.relative_to(run)),
                             csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest = dict(units="model joint degrees", column_order=SERIAL_ORDER,
                    column_write_offset_ms=list(range(0, 160, 20)), block_period_ms=160,
                    final_target="hold standing pose", tables=entries)
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(entries, indent=2))


if __name__ == "__main__":
    main()
