"""Load the original Sesame URDF for all native MuJoCo and mjlab entry points.

The stock MuJoCo URDF importer discards visuals by default. With visuals
retained, it still draws the opaque box and capsule-shaped collision parts.
Keep the imported mesh poses and colors, and hide only contact geometry.
The module has no training or hardware dependencies.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
UPSTREAM = ASSETS / "upstream/sesame-ml/src/sesame_ml/assets/urdf/sesame.urdf"
ISAAC_COPY = ASSETS / "isaac/sesame/import_source/sesame.urdf"
# The standalone package ships the upstream URDF and its ../meshes tree.
URDF = next((p for p in (HERE / "urdf/sesame.urdf", UPSTREAM, ISAAC_COPY) if p.is_file()), UPSTREAM)


def get_spec(urdf=URDF, *, show_collision=False):
    """Retain original inertia, visual origins and separate ground contacts."""
    source = Path(urdf).resolve()
    root = ET.parse(source).getroot()
    for mesh in root.findall(".//mesh"):
        path = (source.parent / mesh.attrib["filename"]).resolve(strict=True)
        # A Git LFS pointer in a partial checkout is not an STL.
        with path.open("rb") as stream:
            if stream.read(40).startswith(b"version https://git-lfs.github.com/spec"):
                raise ValueError(f"Mesh is a Git LFS pointer. Run git lfs pull for {path.name}.")
        mesh.set("filename", str(path))

    extension = root.find("mujoco")
    if extension is None:
        extension = ET.SubElement(root, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    compiler.attrib.update(discardvisual="false", fusestatic="false", strippath="false")

    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.body("base").add_freejoint(name="root")
    visuals = {element.attrib["name"] for element in root.findall("link/visual")}
    contacts = {element.attrib["name"] for element in root.findall("link/collision")}
    found = set()
    for geom in spec.geoms:
        if geom.name in visuals:
            found.add(geom.name)
            geom.group = 1
        elif geom.name in contacts:
            found.add(geom.name)
            # Keep the original task's ground-only collision filter and contact
            # parameters. Render groups/alpha never take part in contact tests.
            geom.contype = 0
            geom.conaffinity = 1
            geom.friction = [0.8, 0.005, 0.0001]
            geom.solref = [0.004, 1.0]
            geom.condim = 3
            if show_collision:
                geom.group = 0
                geom.rgba = [0.12, 0.42, 0.69, 0.35]
            else:
                geom.group = 3
                geom.rgba[3] = 0.0
    if found != visuals | contacts or "top_cover_visual" not in found:
        raise ValueError("Sesame URDF import incomplete, check visual and collision geometry.")
    return spec


def ground_spec(urdf=URDF, *, show_collision=False):
    """Native replay scene without changing the archived URDF or adding motors."""
    spec = get_spec(urdf, show_collision=show_collision)
    spec.worldbody.add_geom(
        name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], rgba=[0.72, 0.75, 0.78, 1.0]
    )
    spec.worldbody.add_light(pos=[0.2, -0.2, 0.55], dir=[-0.25, 0.25, -1.0])
    return spec


def simulation_model(urdf=URDF, *, show_collision=False):
    model = ground_spec(urdf, show_collision=show_collision).compile()
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.timestep = 0.0005
    model.opt.iterations = 10
    model.vis.map.znear = 0.005
    return model
