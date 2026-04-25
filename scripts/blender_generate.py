"""Generate synthetic downward-camera VIO data inside Blender.

Run with:
blender --background --python scripts/blender_generate.py -- --output data/synth --textures data/textures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synth")
    parser.add_argument("--textures", default="data/textures")
    parser.add_argument("--splits", default="train:120,val:20,test:20")
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--rate", type=int, default=100)
    parser.add_argument("--camera-stride", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trajectory-profile", choices=["easy", "medium", "hard"], default="medium")
    parser.add_argument(
        "--translation-scale",
        type=float,
        default=1.0,
        help="Additional multiplier on top of --trajectory-profile for translational motion.",
    )
    parser.add_argument(
        "--rotation-scale",
        type=float,
        default=1.0,
        help="Additional multiplier on top of --trajectory-profile for roll/pitch motion.",
    )
    parser.add_argument(
        "--yaw-scale",
        type=float,
        default=1.0,
        help="Additional multiplier on top of --trajectory-profile for yaw motion.",
    )
    parser.add_argument(
        "--trajectory-family",
        choices=["mixed", "straight", "circle", "figure8", "vertical", "aggressive", "rotation_only", "noisy"],
        default="mixed",
    )
    parser.add_argument(
        "--family-weights",
        default="circle:0.4,figure8:0.35,vertical:0.15,straight:0.1",
        help="Used only when --trajectory-family mixed. Format family:weight,...",
    )
    return parser.parse_args(argv)


def parse_weight_map(spec: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, value = item.split(":")
        weights[name.strip()] = float(value)
    if not weights:
        raise ValueError("family weights cannot be empty")
    return weights


def clean_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def make_material(texture_path: Path | None, scale: float):
    mat = bpy.data.materials.new("floor_texture")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    coord = nodes.new(type="ShaderNodeTexCoord")
    mapping = nodes.new(type="ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (scale, scale, 1.0)
    mat.node_tree.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    if texture_path is None:
        tex = nodes.new(type="ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 18.0
        tex.inputs["Detail"].default_value = 12.0
        color = nodes.new(type="ShaderNodeValToRGB")
        color.color_ramp.elements[0].position = 0.28
        color.color_ramp.elements[0].color = (0.08, 0.08, 0.08, 1.0)
        color.color_ramp.elements[1].color = (0.86, 0.82, 0.72, 1.0)
        mat.node_tree.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        mat.node_tree.links.new(tex.outputs["Fac"], color.inputs["Fac"])
        mat.node_tree.links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        tex = nodes.new(type="ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(texture_path))
        mat.node_tree.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def setup_scene(texture_path: Path | None, resolution: int, samples: int, rng: random.Random):
    clean_scene()
    try:
        bpy.context.scene.render.engine = "BLENDER_EEVEE_NEXT"
    except TypeError:
        bpy.context.scene.render.engine = "BLENDER_EEVEE"
    bpy.context.scene.render.resolution_x = resolution
    bpy.context.scene.render.resolution_y = resolution
    bpy.context.scene.render.film_transparent = False
    if hasattr(bpy.context.scene, "eevee"):
        bpy.context.scene.eevee.taa_render_samples = samples

    bpy.ops.mesh.primitive_plane_add(size=80.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.object
    plane.data.materials.append(make_material(texture_path, rng.uniform(1.5, 6.0)))

    bpy.ops.object.light_add(type="AREA", location=(0.0, 0.0, 12.0))
    light = bpy.context.object
    light.data.energy = 350
    light.data.size = 15

    bpy.ops.object.camera_add(location=(0.0, 0.0, 3.0), rotation=(0.0, 0.0, 0.0))
    cam = bpy.context.object
    cam.data.lens = 20
    cam.data.sensor_width = 32
    bpy.context.scene.camera = cam
    return cam


def _profile_scales(profile: str) -> tuple[float, float, float]:
    if profile == "easy":
        return 0.55, 0.45, 0.35
    if profile == "hard":
        return 1.35, 1.35, 1.4
    return 1.0, 1.0, 1.0


def trajectory(
    t: float,
    duration: float,
    rng_phase: tuple[float, ...],
    profile: str,
    family: str,
    translation_scale: float,
    rotation_scale: float,
    yaw_scale_override: float,
):
    p0, p1, p2, p3, p4, p5 = rng_phase
    trans_scale, rot_scale, yaw_scale = _profile_scales(profile)
    trans_scale *= translation_scale
    rot_scale *= rotation_scale
    yaw_scale *= yaw_scale_override
    tau = t / max(duration, 1e-6)

    if family == "straight":
        x = trans_scale * (-0.9 + 1.8 * tau)
        y = 0.12 * trans_scale * math.sin(2 * math.pi * 0.18 * t + p0)
        z = 2.35 + 0.08 * trans_scale * math.sin(2 * math.pi * 0.10 * t + p4)
        roll = rot_scale * math.radians(2.5) * math.sin(2 * math.pi * 0.12 * t + p1)
        pitch = rot_scale * math.radians(2.0) * math.cos(2 * math.pi * 0.10 * t + p2)
        yaw = yaw_scale * 0.10 * math.sin(2 * math.pi * 0.08 * t + p5)
    elif family == "circle":
        radius = 0.95 * trans_scale
        ang = 2 * math.pi * (0.18 + 0.03 * math.sin(p0)) * t + p0
        x = radius * math.cos(ang)
        y = radius * math.sin(ang)
        z = 2.35 + 0.12 * trans_scale * math.sin(2 * math.pi * 0.11 * t + p4)
        roll = rot_scale * math.radians(4.0) * math.sin(2 * math.pi * 0.18 * t + p1)
        pitch = rot_scale * math.radians(4.0) * math.cos(2 * math.pi * 0.18 * t + p2)
        yaw = yaw_scale * (0.45 * math.sin(2 * math.pi * 0.16 * t + p5) + 0.20 * tau)
    elif family == "figure8":
        x = 0.95 * trans_scale * math.sin(2 * math.pi * 0.20 * t + p0)
        y = 0.55 * trans_scale * math.sin(2 * math.pi * 0.40 * t + p2)
        z = 2.38 + 0.14 * trans_scale * math.sin(2 * math.pi * 0.12 * t + p4)
        roll = rot_scale * math.radians(5.0) * math.sin(2 * math.pi * 0.25 * t + p1)
        pitch = rot_scale * math.radians(5.5) * math.cos(2 * math.pi * 0.23 * t + p2)
        yaw = yaw_scale * (0.35 * math.sin(2 * math.pi * 0.18 * t + p5) + 0.15 * math.sin(2 * math.pi * 0.07 * t + p3))
    elif family == "vertical":
        x = 0.25 * trans_scale * math.sin(2 * math.pi * 0.12 * t + p0)
        y = 0.20 * trans_scale * math.cos(2 * math.pi * 0.10 * t + p2)
        z = 2.35 + 0.45 * trans_scale * math.sin(2 * math.pi * 0.18 * t + p4)
        roll = rot_scale * math.radians(3.5) * math.sin(2 * math.pi * 0.14 * t + p1)
        pitch = rot_scale * math.radians(3.5) * math.cos(2 * math.pi * 0.14 * t + p2)
        yaw = yaw_scale * 0.18 * math.sin(2 * math.pi * 0.12 * t + p5)
    elif family == "aggressive":
        x = trans_scale * (
            1.1 * math.sin(2 * math.pi * 0.45 * t + p0) + 0.45 * math.sin(2 * math.pi * 1.2 * t + p1)
        )
        y = trans_scale * (
            1.0 * math.cos(2 * math.pi * 0.38 * t + p2) + 0.40 * math.sin(2 * math.pi * 0.95 * t + p3)
        )
        z = 2.45 + 0.28 * trans_scale * math.sin(2 * math.pi * 0.28 * t + p4)
        roll = rot_scale * math.radians(11.0) * math.sin(2 * math.pi * 0.55 * t + p1)
        pitch = rot_scale * math.radians(11.0) * math.cos(2 * math.pi * 0.50 * t + p2)
        yaw = yaw_scale * (0.95 * math.sin(2 * math.pi * 0.30 * t + p5) + 0.45 * tau)
    elif family == "rotation_only":
        x = 0.03 * trans_scale * math.sin(2 * math.pi * 0.10 * t + p0)
        y = 0.03 * trans_scale * math.cos(2 * math.pi * 0.10 * t + p2)
        z = 2.35 + 0.03 * trans_scale * math.sin(2 * math.pi * 0.08 * t + p4)
        roll = rot_scale * math.radians(9.0) * math.sin(2 * math.pi * 0.28 * t + p1)
        pitch = rot_scale * math.radians(9.0) * math.cos(2 * math.pi * 0.25 * t + p2)
        yaw = yaw_scale * (1.10 * math.sin(2 * math.pi * 0.22 * t + p5) + 0.25 * tau)
    elif family == "noisy":
        base_x = 0.80 * trans_scale * math.sin(2 * math.pi * 0.22 * t + p0)
        base_y = 0.72 * trans_scale * math.cos(2 * math.pi * 0.20 * t + p2)
        jitter_x = 0.12 * trans_scale * math.sin(2 * math.pi * 1.05 * t + p1)
        jitter_y = 0.10 * trans_scale * math.sin(2 * math.pi * 0.92 * t + p3)
        drift = 0.20 * trans_scale * (tau - 0.5)
        x = base_x + jitter_x + drift
        y = base_y + jitter_y - 0.12 * drift
        z = 2.38 + 0.18 * trans_scale * math.sin(2 * math.pi * 0.16 * t + p4) + 0.03 * math.sin(2 * math.pi * 1.4 * t + p0)
        roll = rot_scale * (
            math.radians(5.0) * math.sin(2 * math.pi * 0.20 * t + p1) + math.radians(1.5) * math.sin(2 * math.pi * 1.3 * t + p3)
        )
        pitch = rot_scale * (
            math.radians(5.0) * math.cos(2 * math.pi * 0.18 * t + p2) + math.radians(1.2) * math.sin(2 * math.pi * 1.1 * t + p4)
        )
        yaw = yaw_scale * (0.42 * math.sin(2 * math.pi * 0.16 * t + p5) + 0.18 * tau + 0.06 * math.sin(2 * math.pi * 1.0 * t + p0))
    else:
        raise ValueError(f"Unknown trajectory family: {family}")
    return Vector((x, y, z)), Euler((roll, pitch, yaw), "XYZ")


def camera_pose_matrix(pos: Vector, euler: Euler) -> Matrix:
    m = euler.to_matrix().to_4x4()
    m.translation = pos
    return m


def rel_pose(a: Matrix, b: Matrix):
    rel = a.inverted() @ b
    trans = rel.translation
    rot = rel.to_quaternion().to_exponential_map()
    return [trans.x, trans.y, trans.z, rot.x, rot.y, rot.z]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_sequence(seq_dir: Path, texture: Path, args: argparse.Namespace, seed: int, family: str) -> None:
    rng = random.Random(seed)
    cam = setup_scene(texture, args.resolution, args.samples, rng)
    image_dir = seq_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    n = max(2, int(args.duration * args.rate))
    dt = 1.0 / args.rate
    phases = tuple(rng.uniform(0, 2 * math.pi) for _ in range(6))
    positions = []
    eulers = []
    poses = []
    for k in range(n):
        pos, eul = trajectory(
            k * dt,
            args.duration,
            phases,
            args.trajectory_profile,
            family,
            args.translation_scale,
            args.rotation_scale,
            args.yaw_scale,
        )
        positions.append(pos)
        eulers.append(eul)
        poses.append(camera_pose_matrix(pos, eul))

    states = []
    imu = []
    gravity = Vector((0.0, 0.0, -9.81))
    accel_noise = 0.035
    gyro_noise = 0.002
    for k in range(n):
        if k == 0:
            vel = (positions[1] - positions[0]) / dt
            acc = (positions[2] - 2 * positions[1] + positions[0]) / (dt * dt) if n > 2 else Vector()
            omega = eulers[0].to_quaternion().rotation_difference(eulers[1].to_quaternion()).to_exponential_map() / dt
        elif k == n - 1:
            vel = (positions[-1] - positions[-2]) / dt
            acc = (positions[-1] - 2 * positions[-2] + positions[-3]) / (dt * dt) if n > 2 else Vector()
            omega = eulers[-2].to_quaternion().rotation_difference(eulers[-1].to_quaternion()).to_exponential_map() / dt
        else:
            vel = (positions[k + 1] - positions[k - 1]) / (2 * dt)
            acc = (positions[k + 1] - 2 * positions[k] + positions[k - 1]) / (dt * dt)
            omega = eulers[k - 1].to_quaternion().rotation_difference(eulers[k + 1].to_quaternion()).to_exponential_map() / (2 * dt)

        rot = eulers[k].to_matrix()
        specific_force = rot.transposed() @ (acc - gravity)
        noisy_acc = [specific_force[i] + rng.gauss(0.0, accel_noise) for i in range(3)]
        noisy_gyro = [omega[i] + rng.gauss(0.0, gyro_noise) for i in range(3)]
        states.append(
            {
                "t": k * dt,
                "px": positions[k].x,
                "py": positions[k].y,
                "pz": positions[k].z,
                "vx": vel.x,
                "vy": vel.y,
                "vz": vel.z,
                "roll": eulers[k].x,
                "pitch": eulers[k].y,
                "yaw": eulers[k].z,
            }
        )
        imu.append(
            {
                "t": k * dt,
                "ax": noisy_acc[0],
                "ay": noisy_acc[1],
                "az": noisy_acc[2],
                "gx": noisy_gyro[0],
                "gy": noisy_gyro[1],
                "gz": noisy_gyro[2],
            }
        )

    rendered = list(range(0, n, args.camera_stride))
    if rendered[-1] != n - 1:
        rendered.append(n - 1)
    for k in rendered:
        cam.location = positions[k]
        cam.rotation_euler = eulers[k]
        bpy.context.scene.render.filepath = str(image_dir / f"{k:06d}.png")
        bpy.ops.render.render(write_still=True)

    pairs = []
    for a, b in zip(rendered[:-1], rendered[1:]):
        target = rel_pose(poses[a], poses[b])
        pairs.append(
            {
                "frame_i": a,
                "frame_j": b,
                "imu_i": a,
                "imu_j": b,
                "tx": target[0],
                "ty": target[1],
                "tz": target[2],
                "rx": target[3],
                "ry": target[4],
                "rz": target[5],
            }
        )

    write_csv(seq_dir / "states.csv", states, list(states[0].keys()))
    write_csv(seq_dir / "imu.csv", imu, list(imu[0].keys()))
    write_csv(seq_dir / "pairs.csv", pairs, list(pairs[0].keys()))
    intrinsics = {
        "resolution": args.resolution,
        "lens_mm": cam.data.lens,
        "sensor_width_mm": cam.data.sensor_width,
        "camera_stride": args.camera_stride,
        "rate_hz": args.rate,
        "trajectory_profile": args.trajectory_profile,
        "trajectory_family": family,
        "translation_scale": args.translation_scale,
        "rotation_scale": args.rotation_scale,
        "yaw_scale": args.yaw_scale,
    }
    with (seq_dir / "intrinsics.json").open("w", encoding="utf-8") as f:
        json.dump(intrinsics, f, indent=2)


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    texture_dir = Path(args.textures)
    textures = (
        sorted(p for p in texture_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if texture_dir.exists()
        else []
    )
    if not textures:
        print(f"No JPG/PNG textures found in {args.textures}; using procedural noise textures.")

    rng = random.Random(args.seed)
    family_weights = parse_weight_map(args.family_weights)
    split_items = []
    for item in args.splits.split(","):
        name, count = item.split(":")
        split_items.append((name, int(count)))

    seq_id = 0
    for split, count in split_items:
        for local_id in range(count):
            seq_dir = output / split / f"seq_{local_id:04d}"
            texture = rng.choice(textures) if textures else None
            if args.trajectory_family == "mixed":
                family_names = list(family_weights)
                family_probs = list(family_weights.values())
                family = rng.choices(family_names, weights=family_probs, k=1)[0]
            else:
                family = args.trajectory_family
            name = texture.name if texture else "procedural_noise"
            print(f"Generating {seq_dir} with {name} [{family}]")
            generate_sequence(seq_dir, texture, args, seed=args.seed + seq_id * 997, family=family)
            seq_id += 1


if __name__ == "__main__":
    main()
