"""Post hoc optical quality checks on the official paired-event subset."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from rfread.operanet_motion import speeds  # noqa: E402

THRESHOLDS = (3.0, 5.0)


def sha256(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        while chunk := handle.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def event_rows(raw, events):
    selections = []
    by_experiment = {}
    for number in np.unique(events["experiment"]):
        rows = np.flatnonzero(raw["experiment"] == number)
        sort = np.argsort(raw["time_s"][rows], kind="stable")
        by_experiment[number] = rows[sort]
    for i, number in enumerate(events["experiment"]):
        rows = by_experiment[number]
        start = np.searchsorted(raw["time_s"][rows], events["time_s"][i])
        cell = rows[start:start + 40]
        if len(cell) != 40 or raw["time_s"][cell[0]] != events["time_s"][i]:
            raise ValueError(f"Could not resolve official event rows: {number} at {events['time_s'][i]}")
        for name in ("room", "activity", "person", "experiment"):
            if not np.all(raw[name][cell] == events[name][i]):
                raise ValueError(f"Official event metadata does not match observation rows: {name}")
        times = raw["time_s"][cell]
        if np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 0.2 + 1e-10):
            raise ValueError("Official event has unexpected time discontinuity")
        if not 3.7 - 1e-10 <= times[-1] - times[0] <= 4.1 + 1e-10:
            raise ValueError("Official event has unexpected duration")
        selections.append(cell)
    selected = np.stack(selections)
    if len(np.unique(selected)) != selected.size:
        raise ValueError("Official events unexpectedly overlap")
    return selected


def correlation(a, b):
    a, b = a.ravel(), b.ravel()
    if len(a) < 2 or min(a.std(), b.std()) <= 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def person_agreement(centered, step_centroid, people, select):
    results = {}
    for person in np.unique(people):
        keep = select & (people == person)
        num = int(keep.sum())
        if not num:
            results[str(person)] = {"events": 0, "joint_speed_correlation": None,
                                    "joint_speed_disagreement_rmse_mps": None,
                                    "step_centroid_speed_correlation": None}
            continue
        speed1, speed2 = centered[keep].transpose(1, 0, 2)
        centroid1, centroid2 = step_centroid[keep].transpose(1, 0, 2)
        results[str(person)] = {
            "events": num,
            "joint_speed_correlation": correlation(speed1, speed2),
            "joint_speed_disagreement_rmse_mps": float(np.sqrt(np.mean((speed1 - speed2) ** 2))),
            "step_centroid_speed_correlation": correlation(centroid1, centroid2),
        }
    person_rmse = [entry["joint_speed_disagreement_rmse_mps"] for entry in results.values()
                   if entry["events"] > 0]
    return results, float(np.sqrt(np.mean(np.square(person_rmse)))) if person_rmse else None


def study(people, centered, step_centroid):
    disagreement = np.diff(centered, axis=1)[:, 0] ** 2
    sse_by_event = disagreement.sum(axis=1)
    total_sse = float(sse_by_event.sum())
    by_person, rmse = person_agreement(centered, step_centroid, people, np.ones(len(people), bool))
    result = {
        "events": len(people),
        "step_centroid_speed_quantiles_mps": {
            f"kinect{i + 1}": np.quantile(step_centroid[:, i], [0.5, 0.9, 0.99, 1]).tolist()
            for i in range(2)
        },
        "joint_speed_disagreement_sse": total_sse,
        "joint_speed_disagreement_equal_person_rmse_mps": rmse,
        "by_person": by_person,
        "thresholds": {},
    }
    for threshold in THRESHOLDS:
        bad = (step_centroid > threshold).any(axis=(1, 2))
        bad_sse = float(sse_by_event[bad].sum())
        by_person, clean_rmse = person_agreement(centered, step_centroid, people, ~bad)
        result["thresholds"][str(int(threshold))] = {
            "flagged_events": int(bad.sum()), "unflagged_events": int((~bad).sum()),
            "flagged_share_events": float(bad.mean()), "flagged_joint_speed_disagreement_sse": bad_sse,
            "flagged_fraction_joint_speed_disagreement_sse": bad_sse / total_sse if total_sse else None,
            "unflagged_equal_person_disagreement_rmse_mps": clean_rmse,
            "unflagged_by_person": by_person,
        }
    return result


def analyze(observations, results):
    official = json.loads(results.read_text(encoding="utf-8"))
    actual_hash = sha256(observations)
    if actual_hash != official["observations_sha256"]:
        raise ValueError("Observation file does not match the official model's event set")
    events = {name: np.asarray(value) for name, value in official["events"].items()}
    if len(events["room"]) != official["event_selection"]["paired"]:
        raise ValueError("Saved paired event count does not match the official event set")
    if not np.array_equal(events["swap"][events["swap"]], np.arange(len(events["swap"]))):
        raise ValueError("Saved events have unexpected exchange pairs")
    with np.load(observations, allow_pickle=False) as raw:
        m = {key: raw[key] for key in ("time_s", "experiment", "room", "person", "activity")}
        rows = event_rows(m, events)
        times = m["time_s"][rows]
        markers = np.stack([raw[key][rows] for key in ("markers1", "markers2")], axis=1)
    complete = (np.isfinite(markers).all(axis=(1, 2, 3, 4))
                & ~(markers == 0).all(axis=(3, 4)).any(axis=(1, 2)))
    both = complete & complete[events["swap"]]
    people = events["person"][both]
    room = events["room"][both]
    time = times[both]
    xyz = markers[both]
    step_centroid = np.linalg.norm(np.diff(xyz.mean(axis=3), axis=2), axis=-1) / np.diff(time)[:, None]
    joint = np.asarray([[speeds(m, t)[:, 0] for m in pair] for pair, t in zip(xyz, time)])
    centered = joint - joint.mean(axis=2, keepdims=True)
    rooms = {}
    for place in (1, 2):
        mask = room == place
        rooms[str(place)] = study(people[mask], centered[mask], step_centroid[mask])
        official_camera = official["bands"]["60"]["rooms"][str(place)]
        if rooms[str(place)]["events"] != official_camera["camera2"]["events"]:
            raise ValueError(f"Audit does not reproduce the official dual-camera eligibility in room {place}.")
        agreement = official_camera["camera_agreement"]["joint_speed"]
        np.testing.assert_allclose(rooms[str(place)]["joint_speed_disagreement_equal_person_rmse_mps"],
                                   agreement["paired_rmse_mps"], rtol=0, atol=1e-12)
        for p, entry in rooms[str(place)]["by_person"].items():
            np.testing.assert_allclose(entry["joint_speed_correlation"],
                                       agreement["correlation_by_person"][p], rtol=0, atol=1e-12)
    return {
        "audit_type": "post hoc optical-only, no RF features or model refit",
        "observations_sha256": actual_hash,
        "official_results_sha256": sha256(results),
        "official_matched_events": len(events["room"]),
        "dual_camera_matched_events": int(both.sum()),
        "centroid_step_speed_quantiles": ["p50", "p90", "p99", "max"],
        "flag_rule": "strictly over threshold in either camera at any of 39 consecutive centroid steps",
        "joint_speed_disagreement": "K1 minus K2 of 4-block event-centered all-joint speeds, squared per block",
        "filtered_event_note": "post hoc optical removal by event, without RF inference or swap re-pairing",
        "rooms": rooms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=HERE / "observations.npz")
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--out", type=Path, default=HERE / "optical_quality.json")
    args = parser.parse_args()
    output = analyze(args.observations, args.results)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Optical quality audit: {output['dual_camera_matched_events']} official dual-camera paired events")


if __name__ == "__main__":
    main()
