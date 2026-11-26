"""Freeze FRGen21 evaluation opportunities from OxTS without reading any radar points."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "38"
POSE_FIELDS = tuple(f"T{r}{c}" for r in range(3) for c in range(4))
PANELS = ("both", "short_only", "unfolded")


class Reference(NamedTuple):
    time: np.ndarray
    body_velocity: np.ndarray
    sensor_velocity: np.ndarray
    angular: np.ndarray
    acceleration: np.ndarray
    evidence: dict


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return sha256_file(path)


def verify_path(entry):
    path = Path(entry["path"])
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Reference digest mismatch for {path}")
    return path


def bounds(vector):
    return np.quantile(vector, [.5, .9, 1]).tolist()


def read_references():
    manifest_path = OUT / "reference_acquisition.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ext = np.genfromtxt(verify_path(manifest["extrinsics"]), delimiter=",", names=True)
    mount = np.array([ext[key].item() for key in POSE_FIELDS]).reshape(3, 4)
    if not np.allclose(mount[:, :3], np.eye(3), atol=1e-9, rtol=0):
        raise ValueError("The frozen longitudinal ray model expects the release's aligned axes")
    refs = {}
    for sequence, entry in manifest["sequences"].items():
        original = np.genfromtxt(verify_path(entry["ground_truth"]), delimiter=",", names=True)
        time = original["t"]
        if time[0] != 0 or not np.isfinite(time).all() or (np.diff(time) <= 0).any():
            raise ValueError(f"Unexpected timestamps in {sequence}")
        pose = np.stack([original[key] for key in POSE_FIELDS], axis=1).reshape(-1, 3, 4)
        rwv = pose[:, :, :3]
        p = pose[:, :, 3]
        velocity = np.column_stack([original[key] for key in ("vx", "vy", "vz")])
        angular = np.column_stack([original[key] for key in ("wx", "wy", "wz")])
        if not np.isfinite(pose).all() or not np.isfinite(velocity).all() or not np.isfinite(angular).all():
            raise ValueError(f"Incomplete reference track {sequence}")
        error_orthogonal = float(abs(rwv@np.swapaxes(rwv, 1, 2)-np.eye(3)).max())
        error_determinant = float(abs(np.linalg.det(rwv)-1).max())
        if max(error_orthogonal, error_determinant) > 1e-5:
            raise ValueError(f"Reference pose rotations are not proper in {sequence}")
        speed_world = np.einsum("nij,nj->ni", rwv, velocity)
        span = (time[2:]-time[:-2])[:, None]
        v_center = (p[2:]-p[:-2])/span
        rot = Rotation.from_matrix(rwv)
        omega_world = (rot[2:]*rot[:-2].inv()).as_rotvec()/span
        omega_body = rot[1:-1].inv().apply(omega_world)
        line_difference = np.linalg.norm(speed_world[1:-1]-v_center, axis=1)
        angular_difference = np.linalg.norm(angular[1:-1]-omega_body, axis=1)
        radio_velocity = (velocity+np.cross(angular, mount[:, 3]))@mount[:, :3]
        refs[sequence] = Reference(time, velocity, radio_velocity, angular, np.gradient(velocity[:, 0], time), {
            "frames": len(time), "duration_s": float(time[-1]), "frame_step_s": bounds(np.diff(time)),
            "world_linear_derivative_error_mps": bounds(line_difference),
            "body_angular_derivative_error_radps": bounds(angular_difference),
            "rotation_orthogonality_max_abs": error_orthogonal, "rotation_det_difference_max_abs": error_determinant,
            "forward_body_speed_mps": bounds(velocity[:, 0]),
            "passed": bool(np.quantile(line_difference, .9) <= .25 and np.quantile(angular_difference, .9) <= .030),
        })
    return refs, sha256_file(manifest_path)


def reference_masks(ref):
    az, el = np.deg2rad([15, 8])
    forward = ref.body_velocity[:, 0]
    lower = forward*np.cos(az)*np.cos(el)-abs(ref.sensor_velocity[:, 1])*np.sin(az)-abs(ref.sensor_velocity[:, 2])*np.sin(el)
    speed = np.linalg.norm(ref.sensor_velocity, axis=1)
    steady = abs(ref.acceleration) <= 1.5
    return {"both": steady & (lower >= 22.55),
            "short_only": steady & (lower >= 17) & (speed <= 21.05),
            "unfolded": steady & (forward >= 4) & (speed <= 15.50)}


def spaced(values, limit):
    if len(values) <= limit:
        return values
    return values[np.rint(np.linspace(0, len(values)-1, limit)).astype(int)]


def choose_anchors(ref, modes):
    blocks = np.floor(ref.time/5).astype(int)
    selected = {"both": np.flatnonzero(modes["both"]).tolist()}
    for name in ("short_only", "unfolded"):
        eligible_blocks, count = np.unique(blocks[modes[name]], return_counts=True)
        ids = spaced(eligible_blocks[count >= 12], 16)
        selected[name] = [i for k in ids for i in spaced(np.flatnonzero(modes[name] & (blocks == k)), 20).tolist()]
    return selected


def protocol_hash():
    digest = sha256_file(OUT / "protocol.md")
    if digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol hash mismatch")
    return digest


def main():
    protocol = protocol_hash()
    refs, manifest = read_references()
    screen, plan = {}, {}
    for name, ref in refs.items():
        masks = reference_masks(ref)
        blocks = np.floor(ref.time/5).astype(int)
        counts = {}
        for panel, mask in masks.items():
            keys, sizes = np.unique(blocks[mask], return_counts=True)
            counts[panel] = {"count": int(mask.sum()), "five_second_blocks": {str(k): int(n) for k, n in zip(keys, sizes)}}
        screen[name] = ref.evidence | {"reference_only_opportunities": counts}
        if masks["both"].sum() >= 30:
            anchors = choose_anchors(ref, masks)
            wanted = {0}
            for index in sum(anchors.values(), []):
                left, right = np.searchsorted(ref.time, [ref.time[index]-.34, ref.time[index]+.34], side="left")
                wanted.update(range(left, min(len(ref.time), right+1)))
            plan[name] = {"anchors": anchors, "frames": sorted(wanted)}
    if set(plan) != {"zf_03", "zf_06"}:
        raise ValueError(f"Unexpected reference-only selections: {sorted(plan)}")
    screen_sha = write_json(OUT / "reference_screen.json", {"protocol_sha256": protocol,
                                                            "reference_acquisition_sha256": manifest, "sequences": screen})
    write_json(OUT / "rf_plan.json", {"protocol_sha256": protocol, "reference_screen_sha256": screen_sha, "sequences": plan})
    for name, selected in plan.items():
        print(name, {key: len(value) for key, value in selected["anchors"].items()}, "source frames", len(selected["frames"]))


if __name__ == "__main__":
    main()
