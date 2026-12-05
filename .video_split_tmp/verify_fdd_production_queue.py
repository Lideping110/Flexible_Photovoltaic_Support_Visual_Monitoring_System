"""Real-displacement production-queue check for the FDD joint chain (read-only inputs)."""
import json
import pathlib
import queue
import threading

import yaml

from marker_subpixel_tracker.spectrum import run_spectrum_analyzer
from marker_subpixel_tracker.gate_core import load_gate_config
from utils.common import SENTINEL

ROOT = pathlib.Path("output/main_video_frequency_1203_20261205_111347")
summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
picks = ([v for v in summary["videos"] if v["group"] == "front"][:2]
         + [v for v in summary["videos"] if v["group"] == "back2"][:1])

for v in picks:
    cfg = yaml.safe_load((pathlib.Path(v["folder"]) / "config.yaml").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in
            (pathlib.Path(v["camera"]) / "displacement.jsonl").read_text(encoding="utf-8").splitlines()]
    gate = load_gate_config(cfg["marker"]["fft"]["calib"])
    for w in (15, 30):
        iq, oq = queue.Queue(), queue.Queue()
        for r in rows:
            if r.get("cum_dy_mm") is None:
                continue
            iq.put({**r, "cam_id": "marker_cam_01", "t": r["frame_id"] / v["fps"],
                    "source_fps": v["fps"], "dy_mm": r["cum_dy_mm"],
                    "dx_mm": r.get("cum_dx_mm"), "dy_px": r.get("cum_dy_px"),
                    "dx_px": r.get("cum_dx_px")})
        iq.put({"kind": "camera_done", "cam_id": "marker_cam_01"})
        iq.put(SENTINEL)
        run_spectrum_analyzer(w, 5, 32, iq, oq, threading.Event(), min_span_s=10, gate_config=gate)
        sp = [m["data"] for m in list(oq.queue) if m["kind"] == "spectrum"]
        json.dumps(sp, allow_nan=False)
        j = [r for r in sp if r["axis"] == "joint"]
        print(v["video"], w, "joint", len(j),
              "credible", sum(r["valid"] for r in j),
              "updates", sum(not r["force_held"] for r in j),
              "method", sorted({r["method"] for r in j}),
              "mode", sorted({r["mode_status"] for r in j}),
              "force_status", sorted({r["force_status"] for r in j}),
              "sv_len", sorted({len(r["singular_values"]) for r in j}), flush=True)
print("COMPLETE", flush=True)
