"""Render a preregistered matched Isaac rollout using the original Sesame meshes."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from plot_periodic_ppo import trajectory_files
from render_openloop_skills import font, read_record
from sesame_trajectory_agent.open_loop_physics import make_model

TITLES = {
    "A": "A   普通 PPO",
    "B": "B   PPO 加步态相位",
    "C": "C   固定参考",
    "D": "D   参考加 PPO 修正",
}
WIDTH, VIEW, HEADER, FOOT = 470, 208, 45, 39


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    paths = trajectory_files(args.run, "randomized")
    data = {k: read_record(p) for k, p in paths.items()}
    out = args.run / "media"
    out.mkdir(exist_ok=True)
    model = make_model()
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, VIEW)
    model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_rgba[g] = [0.6, 0.64, 0.68, 1.0]
        elif (
            model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
            and "visual" not in model.geom(g).name
        ):
            model.geom_rgba[g, 3] = 0.0
    state = mujoco.MjData(model)
    root = int(model.joint("root").qposadr[0])
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.azimuth = -103
    camera.elevation = -21
    camera.distance = 0.32
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1
    pos_ids = {
        k: np.array([model.joint(str(j)).qposadr[0] for j in r["joint_names"]])
        for k, r in data.items()
    }
    max_t = max(r["time_s"][-1] for r in data.values())
    fps = 25
    t_values = np.arange(int(np.ceil(max_t * fps)) + 1) / fps
    h_panel = HEADER + VIEW + FOOT
    total_w, total_h = 2 * WIDTH, 2 * h_panel + 44
    movie = out / "four_controller_rollouts.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{total_w}x{total_h}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    fonts = {n: font(n, bold=n >= 21) for n in [12, 15, 18, 21]}
    tracks = {
        k: r["root_pos_w"][:, :2] - r["root_pos_w"][:1, :2] for k, r in data.items()
    }
    all_xy = np.concatenate(list(tracks.values()))
    left_extent = min(float(all_xy[:, 0].min()), 0)
    right_extent = max(float(all_xy[:, 0].max()), 1.0)
    map_scale = min(
        116 / (right_extent - left_extent),
        16 / max(0.01, float(abs(all_xy[:, 1]).max())),
    )
    with (
        mujoco.Renderer(model, height=VIEW, width=WIDTH) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer,
    ):
        for t in t_values:
            pic = Image.new("RGB", (total_w, total_h), "#f7f8f6")
            draw = ImageDraw.Draw(pic)
            draw.text((12, 6), "Sesame  连续直行", font=fonts[21], fill="#173449")
            draw.text(
                (262, 10),
                f"配对随机参数测试   ·   同一初态   ·   目标 0.10 m/s   ·   {t:4.2f} s",
                font=fonts[15],
                fill="#355465",
            )
            for i, (k, r) in enumerate(data.items()):
                left, top = (i % 2) * WIDTH, 44 + (i // 2) * h_panel
                times = r["time_s"]
                j = min(
                    len(times) - 1,
                    max(0, np.searchsorted(times, t + 1e-7, side="right") - 1),
                )
                xyz = r["root_pos_w"][j].copy()
                xyz[:2] -= r["root_pos_w"][0, :2]
                state.qpos[root : root + 3] = xyz
                state.qpos[root + 3 : root + 7] = r["root_quat_w"][j]
                state.qpos[pos_ids[k]] = r["joint_pos"][j]
                mujoco.mj_forward(model, state)
                camera.lookat[:] = [xyz[0], xyz[1], 0.037]
                renderer.update_scene(state, camera=camera, scene_option=opt)
                scene = renderer.scene
                # World-fixed lines at 5 cm intervals keep forward motion visible as the camera tracks.
                mid = int(np.floor(xyz[0] / 0.05))
                for tick in range(mid - 4, mid + 5):
                    g = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(
                        g,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).ravel(),
                        np.array([0.18, 0.30, 0.42, 1.0], dtype=np.float32),
                    )
                    yy = -0.16 if tick % 2 == 0 else -0.10
                    mujoco.mjv_connector(
                        g,
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        0.0005,
                        [tick * 0.05, yy, 0.0005],
                        [tick * 0.05, 0.16, 0.0005],
                    )
                    scene.ngeom += 1
                pic.paste(Image.fromarray(renderer.render()), (left, top + HEADER))
                draw.text(
                    (left + 12, top + 8),
                    TITLES[k],
                    font=fonts[21],
                    fill="#154d77" if k == "D" else "#223a48",
                )
                # A common, fixed top-down map shows both distance and lateral drift.
                x0, y0 = left + 305 - left_extent * map_scale, top + 23
                draw.text(
                    (left + 263, top + 13), "俯视", font=fonts[12], fill="#54666e"
                )
                draw.text(
                    (left + 426, top + 13), "+X →", font=fonts[12], fill="#54666e"
                )
                draw.line((x0, y0, x0 + map_scale, y0), fill="#bcc9ce", width=1)
                draw.line(
                    (x0 + map_scale, y0 - 3, x0 + map_scale, y0 + 3),
                    fill="#87999e",
                    width=1,
                )
                pts = [
                    (round(x0 + x * map_scale), round(y0 - y * map_scale))
                    for x, y in tracks[k][: j + 1 : 2]
                ]
                end = (round(x0 + xyz[0] * map_scale), round(y0 - xyz[1] * map_scale))
                draw.line(pts + [end], fill="#18779a", width=2)
                draw.ellipse(
                    (end[0] - 2, end[1] - 2, end[0] + 2, end[1] + 2), fill="#164b68"
                )
                if t > times[-1] + 0.04:
                    draw.text(
                        (left + 190, top + 12),
                        "回合结束",
                        font=fonts[15],
                        fill="#796143",
                    )
                w, x, y, z = r["root_quat_w"][j]
                yaw = float(
                    np.rad2deg(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
                )
                draw.text(
                    (left + 12, top + HEADER + VIEW + 5),
                    f"前进 {xyz[0]:+.3f} m     侧移 {xyz[1]:+.3f} m     偏航 {yaw:+.1f}°",
                    font=fonts[18],
                    fill="#264656",
                )
                if i % 2:
                    draw.line((left, top + 1, left, top + h_panel - 1), fill="#bcc8cc")
            writer.stdin.write(pic.tobytes())
            if abs(t - 2.0) < 1e-6:
                pic.save(out / "four_controller_rollouts.jpg", quality=91)
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoding failed")
    (out / "video.json").write_text(
        json.dumps(
            dict(
                physics="Isaac evaluation traces, original meshes rendered from recorded states",
                selected="training seed42, randomized evaluation seed35042, env0, all four methods",
                fps=fps,
                nframes=len(t_values),
                top_view="Measured horizontal path on a common XY scale. Right is world +X. The tick marks the 1 m target.",
                source_sha256={
                    str(p.relative_to(args.run)): hashlib.sha256(
                        p.read_bytes()
                    ).hexdigest()
                    for p in paths.values()
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
