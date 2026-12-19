"""Offline per-frame elongation force replay; never writes production outputs."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import fmean

import yaml

from utils.cable_force import CONFIG_PATH, CableStatics


def _rows(path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _summary(rows):
    values = [r["mean_axial_tension_kN"] for r in rows if r["valid"]]
    return dict(records=len(rows), valid=len(values),
                rejected=dict(Counter(r["reason"] for r in rows if not r["valid"])),
                mean_kN=fmean(values) if values else None,
                min_kN=min(values) if values else None, max_kN=max(values) if values else None,
                peak_to_peak_kN=max(values)-min(values) if values else None)


def replay(displacements, config, *, assumed, baseline, length_input, temperature_assumed=False,
           spectrum=None):
    models, span_pids = {}, {}
    for span in config["paired_spans"]:
        model = CableStatics(config["static_model"], span["L_m"])
        span_pids[span["id"]] = (span["low"], span["high"])
        for pid in span_pids[span["id"]]:
            if pid in models:
                raise ValueError(f"duplicate configured marker: {pid}")
            models[pid] = model
    rows_by_pid = defaultdict(list)
    for row in displacements:
        if row["pid"] in models:
            rows_by_pid[row["pid"]].append(row)
    if not rows_by_pid:
        raise ValueError("no configured marker in displacement data")

    result, groups, baselines = [], {}, {}
    for pid, records in rows_by_pid.items():
        model = models[pid]
        # Match a unique, fresh zero anchor; do not guess offsets in a truncated session.
        zeros = [r for r in records if r.get("source") == "baseline_initial"
                 and r.get("measurement_valid") is True and r.get("continuous") is True
                 and r.get("cum_dy_mm") == 0 and _finite(r.get("frame_id"))]
        anchor = zeros[0]["frame_id"] if len(zeros) == 1 else None
        if assumed:
            sag = model.initial["installed"]["sag_mm"]
            basis = "assumed_design_installation_at_video_zero"
        else:
            entry = baseline.get(pid, {})
            sag = entry.get("signed_sag_mm") if entry.get("frame_id") == anchor else None
            basis = "provided_absolute_sag_at_video_zero"
        ref = model.estimate_elongation_force(sag, **length_input) if _finite(sag) else None
        baselines[pid] = dict(frame_id=anchor, sag_mm=sag, source=basis,
                              mean_axial_tension_kN=ref["mean_axial_tension_kN"] if ref else None)
        group = groups[pid] = []
        for row in records:
            dy, fid = row.get("cum_dy_mm"), row.get("frame_id")
            out = dict(pid=pid, frame_id=fid, ts=row.get("ts"), cum_dy_mm=dy if _finite(dy) else None,
                       reference_frame_id=anchor, reference_sag_mm=sag, baseline_source=basis,
                       scenario_only=assumed or temperature_assumed, shape_verified=False,
                       temperature_assumed=temperature_assumed, valid=False,
                       mean_axial_tension_kN=None, delta_from_zero_kN=None)
            if anchor is None or ref is None:
                out["reason"] = "missing_or_unmatched_absolute_sag_reference"
            elif not _finite(fid) or fid < anchor:
                out["reason"] = "before_or_missing_frame_anchor"
            elif row.get("measurement_valid") is not True or row.get("continuous") is not True or not _finite(dy):
                out.update(reason="invalid_displacement", input_reason=row.get("reason"))
            else:
                try:
                    out.update(model.estimate_elongation_force(sag + dy, **length_input))
                except ValueError as exc:
                    out.update(reason=str(exc), signed_sag_mm=sag + dy)
                if out["valid"] and ref["valid"]:
                    out["delta_from_zero_kN"] = out["mean_axial_tension_kN"] - ref["mean_axial_tension_kN"]
            group.append(out)
            result.append(out)

    windows = []
    for r in spectrum or ():
        pids = span_pids.get(r.get("span_id"))
        if not pids or not _finite(r.get("t0")) or not _finite(r.get("t1")):
            continue
        windows.append(dict(span_id=r["span_id"], start_s=r["t0"], end_s_exclusive=r["t1"],
                            complete=r.get("complete_window"),
                            elongation_per_cable={pid: _summary([x for x in groups.get(pid, ())
                                if _finite(x["ts"]) and r["t0"] <= x["ts"] < r["t1"]])
                                for pid in pids if pid in groups},
                            historical_sag_per_cable=r.get("sag_forces"),
                            historical_span_frequency=dict(force_kN=r.get("cable_force_kN"),
                                held=r.get("force_held"), f1_hz=r.get("f1_hz"),
                                physical_mode_verified=r.get("physical_mode_verified"))))
    result.sort(key=lambda r: (r["frame_id"] if _finite(r["frame_id"]) else math.inf, r["pid"]))
    return result, dict(records=len(result), scenario_only=assumed or temperature_assumed,
                        shape_model="planar_parabola", shape_verified=False,
                        temperature_assumed=temperature_assumed, length_input=length_input,
                        baselines=baselines, cables={pid: _summary(group) for pid, group in groups.items()},
                        window_comparisons=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("displacement", type=Path)
    parser.add_argument("output_dir", type=Path, help="new directory; existing output is never replaced")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--spectrum", type=Path)
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--assume-installation-baseline", action="store_true")
    baseline.add_argument("--baseline-json", type=Path,
                          help='marker mapping, e.g. {"M1":{"frame_id":0,"signed_sag_mm":93}}')
    length = parser.add_mutually_exclusive_group(required=True)
    length.add_argument("--assume-design-temperature", action="store_true")
    length.add_argument("--cable-temperature-c", type=float, help="known constant cable temperature for replay")
    length.add_argument("--natural-length-delta-mm", type=float, help="known total change from design length")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output_dir already exists")
    if not args.output_dir.parent.is_dir():
        parser.error("output_dir parent does not exist")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    entries = json.loads(args.baseline_json.read_text(encoding="utf-8")) if args.baseline_json else {}
    length_input = ({"cable_temperature_c": config["static_model"]["design_temperature_c"]}
                    if args.assume_design_temperature else
                    {"cable_temperature_c": args.cable_temperature_c} if args.cable_temperature_c is not None else
                    {"natural_length_delta_mm": args.natural_length_delta_mm})
    records, summary = replay(_rows(args.displacement), config, assumed=args.assume_installation_baseline,
                              baseline=entries, length_input=length_input,
                              temperature_assumed=args.assume_design_temperature,
                              spectrum=_rows(args.spectrum) if args.spectrum else None)
    summary["inputs"] = dict(displacement=str(args.displacement.resolve()), config=str(args.config.resolve()),
                             spectrum=str(args.spectrum.resolve()) if args.spectrum else None,
                             baseline=str(args.baseline_json.resolve()) if args.baseline_json else None)
    # Serialize before creating any files so invalid data cannot leave a partial replay.
    payload = "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
    report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    args.output_dir.mkdir(exist_ok=False)
    with (args.output_dir / "elongation_force.jsonl").open("x", encoding="utf-8") as fh:
        fh.write(payload)
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as fh:
        fh.write(report)
    print(json.dumps(dict(output=str(args.output_dir.resolve()), records=len(records), cables=summary["cables"])))


if __name__ == "__main__":
    main()
