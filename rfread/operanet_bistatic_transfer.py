"""Transfer a fixed bistatic path-direction readout between OPERAnet rooms."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .operanet_bistatic_tags import (CHANNELS, METHODS, OUT as ROUND26, WAVELENGTH, clock_us,
                                   fit_gain, join, load_tags, pwr_windows, read_json)
from .operanet_direction_transfer import interval
from .operanet_observations import read_mat, sha256_file

OUT = ROUND26.parent / "27"
EXPERIMENTS = (56, 57, 58, 59, 60, 61)
TX = np.array([6.51, 3.7])
RX = np.array([[6.5, 3.0], [6.5, 1.0], [6.5, 6.5]])
ANCHORS = np.array([[1.29, 7.24], [3.43, 7.24], [5.53, 7.04], [7.2, 6.48], [7.2, 2.75],
                    [7.2, .36], [4.13, 0], [3, 0], [.54, 0], [0, 1.45], [0, 5.35]])


@dataclass(frozen=True)
class Records:
    experiment: np.ndarray
    person: np.ndarray
    clock: np.ndarray
    duration: np.ndarray
    first: np.ndarray
    last: np.ndarray
    delta: np.ndarray
    signed: np.ndarray
    folded: np.ndarray

    @property
    def valid(self):
        return ((abs(self.delta[:, 0]) >= .25)
                & np.isfinite(self.signed).all(axis=1, keepdims=True)
                & np.isfinite(self.folded).all(axis=1, keepdims=True))

    @property
    def rate(self):
        return self.delta[:, 0] / self.duration[:, None]


def source_records():
    with (ROUND26 / "windows.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) % 3:
        raise ValueError("Room 1 archive must have three links per window")
    windows = []
    for i in range(0, len(rows), 3):
        links = rows[i:i + 3]
        row = links[0]
        key = ("experiment", "person", "start_s_of_day", "duration_s")
        if (tuple(link["receiver"] for link in links) != CHANNELS or
                any(any(link[k] != row[k] for k in key) for link in links)):
            raise ValueError(f"Room 1 archive channel ordering changed at row {i}")
        first, last = (np.array([[float(row[f"{side}_{person}_{axis}"]) for axis in ("x", "y")]
                                 for person in ("middle", "4422", "89b3")])
                       for side in ("start", "end"))
        delta = [[float(link[field]) for link in links]
                 for field in ("reference_delta_m", "tag4422_delta_m", "tag89b3_delta_m")]
        signed, folded = ([float(link[name] or "nan") for link in links] for name in ("signed_hz", "folded_hz"))
        windows.append((int(row[key[0]]), int(row[key[1]]), float(row[key[2]]), float(row[key[3]]),
                        first, last, delta, signed, folded))
    return Records(*map(np.asarray, zip(*windows)))


def target_record(exp, audit, entry):
    path = Path(audit["paths"]["pwr"])
    if sha256_file(path) != audit["source_sha256"]["pwr"]:
        raise ValueError(f"Changed PWR for experiment {exp}")
    cells, names, meta = read_mat(path, "PWR", exp)
    if meta["room"] != 2 or meta["person"] != audit["person"]:
        raise ValueError(f"Unexpected PWR identity in experiment {exp}")
    windows = pwr_windows(cells, names, meta)
    tags = load_tags(entry, meta["person_string"], exp, int(meta["time_ms"][0]) * 1000,
                     room=2, expected_anchors=ANCHORS)
    rows = join(windows, tags, exp, meta["person"], tx=TX, rx=RX)
    qa = {"pwr_sha256": audit["source_sha256"]["pwr"], "person": meta["person"],
          "pwr_seconds": (meta["time_ms"][[0, -1]] / 1000).tolist(),
          "pwr_candidate_windows": len(windows), "tag_qa": tags[2],
          "aligned_reference_windows": len(rows), "adequate_reference_coverage": len(rows) >= 30}
    return (rows if qa["adequate_reference_coverage"] else []), qa


def time_swap(values, experiments):
    swapped = values.copy()
    for exp in np.unique(experiments):
        same = experiments == exp
        swapped[same] = np.roll(values[same], same.sum() // 2, axis=0)
    return swapped


def predict(source, target):
    predictions = {method: np.full_like(target.signed, np.nan) for method in METHODS}
    swapped = time_swap(target.signed, target.experiment)
    wrong = np.roll(target.signed, 1, axis=1)
    models = {}
    source_valid = source.valid
    source_rate = source.rate
    for person in np.unique(target.person):
        train = source_valid & (source.person[:, None] != person)
        test = target.person == person
        gain = fit_gain(source.signed, source_rate, train, source.person)
        folded_gain = fit_gain(source.folded, source_rate, train, source.person)
        models[int(person)] = {
            "signed_m_per_hz_s": gain, "folded_m_per_hz_s": folded_gain,
            "train_people": np.unique(source.person[train.any(axis=1)]).tolist()
        }
        predictions["signed"][test] = gain * target.signed[test]
        predictions["physical_scale"][test] = np.sign(gain) * WAVELENGTH * target.signed[test]
        predictions["folded"][test] = folded_gain * target.folded[test]
        predictions["masked"][test] = 0
        predictions["swap"][test] = gain * swapped[test]
        predictions["wrong_receiver"][test] = gain * wrong[test]
    return predictions, models


def person_draws(count):
    return np.random.default_rng(27001).integers(count, size=(10000, count))


def summarize_panel(data, predictions, eligible, agreement):
    valid = data.valid
    rate = data.rate
    labels = rate > 0
    discordant = valid & np.roll(valid, 1, axis=1) & (labels != np.roll(labels, 1, axis=1))
    hits = {name: (values >= 0) == labels for name, values in predictions.items()}
    people, per_receiver, discordant_people = [], [], []
    for person in eligible:
        mask = valid & (data.person[:, None] == person)
        row = {"person": int(person), "metrics": {}}
        link_row = {}
        for name, values in predictions.items():
            hit = hits[name]
            recalls = [[np.mean(hit[:, j][mask[:, j] & (labels[:, j] == sign)])
                        for sign in (False, True)] for j in range(3)]
            mse = [np.mean((values[:, j][mask[:, j]] - rate[:, j][mask[:, j]])**2) for j in range(3)]
            row["metrics"][name] = {"balanced": float(np.mean(recalls)), "mse": float(np.mean(mse))}
            link_row[name] = np.mean(recalls, axis=1)
        people.append(row)
        per_receiver.append(link_row)
        subset = discordant & (data.person[:, None] == person)
        if subset.any():
            discordant_people.append({"person": int(person), "n": int(subset.sum()),
                                      **{m: float(hits[m][subset].mean())
                                         for m in ("signed", "wrong_receiver")}})
    discordance = {"link_windows": int(discordant.sum()), "by_person": discordant_people}
    enough = [row for row in discordant_people if row["n"] >= 5]
    if len(enough) >= 4:
        draws = person_draws(len(enough))
        discordance["signed"] = interval(np.array([r["signed"] for r in enough]), draws)
        discordance["wrong_receiver"] = interval(np.array([r["wrong_receiver"] for r in enough]), draws)
        discordance["gain"] = interval(np.array([r["signed"] - r["wrong_receiver"] for r in enough]), draws)

    metrics, contrasts = {}, {}
    if people:
        draws = person_draws(len(people))
        vectors = {m: np.array([row["metrics"][m]["balanced"] for row in people]) for m in METHODS}
        for method in METHODS:
            metrics[method] = {"balanced": interval(vectors[method], draws),
                               "rmse_mps": float(np.sqrt(np.mean([r["metrics"][method]["mse"] for r in people]))),
                               "receiver_balanced": np.mean([r[method] for r in per_receiver], axis=0).tolist()}
        contrasts = {m: interval(vectors["signed"] - vectors[m], draws) for m in ("folded", "swap", "wrong_receiver")}
    passed = (len(eligible) >= 4 and min(agreement) >= .8 and metrics["signed"]["balanced"][1] > .5
              and min(contrasts[m][1] for m in ("folded", "swap")) > 0)
    return {"metrics": metrics, "contrasts": contrasts, "people": people,
            "discordant_receiver": discordance, "passed": passed}


def reference_diagnosis(data, optical_path, audits):
    """Exact PWR starts link the active-tag windows with Kinect windows."""
    optical = np.genfromtxt(optical_path, names=True, delimiter=",")
    lookup = {(int(r["experiment"]), int(round(r["start_s"] * 1000)) * 1000
               + clock_us(audits[int(r["experiment"])]["pwr_timing"]["source_first_timestamp"])):
              (int(r["person"]), float(r["axis_displacement_m"])) for r in optical}
    kinect = np.full(len(data.clock), np.nan)
    for i, (exp, person, stamp) in enumerate(zip(data.experiment, data.person, data.clock)):
        same = lookup.get((exp, int(round(stamp * 1e6))))
        if same is not None:
            known_person, kinect[i] = same
            if known_person != person:
                raise ValueError("Reference identity mismatch")
    midpoint_x = data.last[:, 0, 0] - data.first[:, 0, 0]
    path = data.delta[:, 0]
    common = np.isfinite(kinect[:, None]) & (abs(kinect[:, None]) >= .25) & (abs(path) >= .25)
    strict = common & (abs(midpoint_x[:, None]) >= .25)
    positive_kinect = kinect[:, None] > 0
    positive_uwb = midpoint_x[:, None] > 0
    people = []
    for person in np.unique(data.person):
        mask = (data.person == person)[:, None]
        p, q = common & mask, strict & mask
        row = {"person": int(person), "common_links": int(p.sum()), "strict_links": int(q.sum())}
        if p.any():
            row["kinect_vs_path"] = float((positive_kinect == (path > 0))[p].mean())
        if q.any():
            row["strict_kinect_vs_path"] = float((positive_kinect == (path > 0))[q].mean())
            row["strict_uwb_x_vs_path"] = float((positive_uwb == (path > 0))[q].mean())
            # Both x measurements refer to the same window in every qualifying receiver.
            used = q.any(axis=1)
            row["strict_kinect_vs_uwb_x"] = float(((kinect > 0) == (midpoint_x > 0))[used].mean())
        people.append(row)
    metrics = {}
    for name in ("kinect_vs_path", "strict_kinect_vs_path", "strict_uwb_x_vs_path", "strict_kinect_vs_uwb_x"):
        values = np.array([row[name] for row in people if name in row])
        if len(values):
            metrics[name] = interval(values, person_draws(len(values)))
    return {"matched_optical_windows": int(np.isfinite(kinect).sum()), "common_links": int(common.sum()),
            "strict_links": int(strict.sum()), "metrics": metrics, "people": people}, kinect


def write_windows(data, kinect, folds):
    with (OUT / "windows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        pred = {f"{panel}_{method}_mps": values for panel, methods in folds.items() for method, values in methods.items()}
        writer.writerow(["experiment", "person", "start_s_of_day", "duration_s", "receiver", "eligible",
                         "reference_delta_m", "tag4422_delta_m", "tag89b3_delta_m", "signed_hz", "folded_hz",
                         "kinect_delta_x_m",
                         *(f"{side}_{point}_{axis}" for side in ("start", "end")
                           for point in ("middle", "4422", "89b3") for axis in ("x", "y")), *pred])
        valid = data.valid
        for i, j in np.ndindex(data.signed.shape):
            row = [data.experiment[i], data.person[i], data.clock[i], data.duration[i], CHANNELS[j], int(valid[i, j]),
                   *data.delta[i, :, j], data.signed[i, j], data.folded[i, j], kinect[i],
                   *data.first[i].ravel(), *data.last[i].ravel(), *(value[i, j] for value in pred.values())]
            writer.writerow([v if not isinstance(v, float) or np.isfinite(v) else "" for v in row])


def main():
    protocol = sha256_file(OUT / "protocol.md")
    if protocol != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    archive = OUT / "uwb2_acquisition.json"
    entries = {r["experiment"]: r for r in read_json(archive)["archives"]["uwb2"]["members"]}
    audits = {room: {r["experiment"]: r for r in read_json(ROUND26.parent / f"{round_id:02d}"
                            / "observations_qa.json")["experiments"]}
              for room, round_id in ((1, 21), (2, 20))}
    source = source_records()
    windows, qa = [], {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = {exp: pool.submit(target_record, exp, audits[2][exp], entries[exp]) for exp in EXPERIMENTS}
        for exp, job in futures.items():
            rows, qa[exp] = job.result()
            windows.extend(rows)
            print("experiment", exp, "verified_reference_windows", qa[exp]["aligned_reference_windows"], flush=True)
    if not windows:
        raise ValueError("No Room 2 experimental session reached qualifying optical reference coverage")
    target = Records(*map(np.asarray, zip(*windows)))
    valid = target.valid
    labels = target.rate > 0
    ref_match = [((target.delta[:, tag] != 0) & ((target.delta[:, tag] > 0) == labels)) for tag in (1, 2)]
    agreement = [float(match[valid].mean()) for match in ref_match]
    coverage = {int(p): {channel: [int((valid[:, j] & (target.person == p) & (labels[:, j] == side)).sum())
                                   for side in (False, True)] for j, channel in enumerate(CHANNELS)}
                for p in np.unique(target.person)}
    eligible = [p for p, channels in coverage.items() if min(min(counts) for counts in channels.values()) >= 5]
    panels, folds = {}, {}
    for name, training in (("transfer", source), ("within_room2", target)):
        folds[name], models = predict(training, target)
        panels[name] = summarize_panel(target, folds[name], eligible, agreement) | {"models": models}
    optical_paths = {1: ROUND26.parent / "24" / "windows.csv",
                     2: ROUND26.parent / "23" / "horizontal_windows.csv"}
    mechanism, optical = {}, {}
    for room, data in ((1, source), (2, target)):
        mechanism[room], optical[room] = reference_diagnosis(data, optical_paths[room], audits[room])
    shift = [mechanism[r]["metrics"].get("kinect_vs_path") for r in (1, 2)]
    reference_reversal = bool(all(x is not None for x in shift)
                              and ((shift[0][1] > .5 > shift[1][2]) or (shift[1][1] > .5 > shift[0][2])))
    write_windows(target, optical[2], folds)
    result = {"protocol_sha256": protocol, "source_windows_sha256": sha256_file(ROUND26 / "windows.csv"),
              "optical_windows_sha256": {room: sha256_file(path) for room, path in optical_paths.items()},
              "acquisition_sha256": sha256_file(archive), "geometry_m": {"tx": TX.tolist(), "rx": RX.tolist(),
                                   "anchors": ANCHORS.tolist()}, "files": qa,
              "aligned_windows": len(windows), "eligible_link_windows": int(valid.sum()),
              "coverage": coverage, "tag_agreement": agreement,
              "tag_agreement_by_receiver": [[float(match[:, j][valid[:, j]].mean()) for j in range(3)]
                                           for match in ref_match],
              "panels": panels, "reference_relationships": mechanism,
              "reference_reversal": reference_reversal}
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, panel in panels.items():
        print(name, panel["passed"], panel["metrics"].get("signed"), panel["discordant_receiver"].get("gain"))
    print("Reference relationships:", {room: r["metrics"] for room, r in mechanism.items()})


if __name__ == "__main__":
    main()
