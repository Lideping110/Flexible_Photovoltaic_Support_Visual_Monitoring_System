# -*- coding: utf-8 -*-
"""回放验证：用旧运行的落盘检测框 + 原始视频帧，重放修复后的定位链。

对照三件事：
1. 每个 pid 的 continuous=False 帧数（旧 vs 新）——锁偏应大幅缩短；
2. 22.40~24.20s（帧448~484）M3 的逐帧轨迹（旧 vs 新 cx/cy/continuous）；
3. 双方都 continuous 的帧上新旧中心是否一致（健康帧应零漂移）。
只读数据，不写任何产物。
"""
import json
import sys
from collections import defaultdict

import cv2
import numpy as np
import yaml

sys.path.insert(0, ".")
from marker_subpixel_tracker.pipeline import localize_one  # noqa: E402

VIDEO = "babiao/1202/04：50-06：50.mp4"
DISP = "output/marker/marker_cam_01/displacement.jsonl"

with open("config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
loc_cfg = cfg.get("marker", {}).get("localization", {})

rows = [json.loads(line) for line in open(DISP, encoding="utf-8")]
by_frame_pid = {}
for r in rows:
    by_frame_pid.setdefault(int(r["frame_id"]), {})[r["pid"]] = r

cap = cv2.VideoCapture(VIDEO)
assert cap.isOpened(), VIDEO
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

# pid -> {"center","box","frame"}，只从连续测量更新（新 worker 口径）
state = {}
new_out = {}   # (pid, fid) -> dict(cx, cy, cont)
fid = 0
while True:
    ok, frame = cap.read()
    if not ok or fid >= n_frames:
        break
    pid_rows = by_frame_pid.get(fid, {})
    for pid, r in pid_rows.items():
        st = state.get(pid)
        prev_center = st["center"] if st else None
        prev_box = st["box"] if st else None
        recapture = st is not None and st["frame"] != fid - 1
        center, _lm, cont = localize_one(
            frame, r["box"], loc_cfg, prev_center, prev_box, recapture)
        if center is not None and cont:
            state[pid] = {
                "center": np.asarray(center, dtype=np.float32).copy(),
                "box": np.asarray(r["box"], dtype=np.float32),
                "frame": fid,
            }
        new_out[(pid, fid)] = {
            "cx": None if center is None else float(center[0]),
            "cy": None if center is None else float(center[1]),
            "cont": bool(cont),
        }
    fid += 1
cap.release()
print(f"replayed {fid} frames (video claims {n_frames})")

# ---------- 汇总对比 ----------
print("\n=== 每目标 continuous=False 帧数（旧 -> 新） ===")
pids = sorted({r["pid"] for r in rows})
bad_groups_new = {}
for pid in pids:
    old_bad = [r for r in rows if r["pid"] == pid and not r["continuous"]]
    new_bad_fids = sorted(f for (p, f), v in new_out.items()
                          if p == pid and not v["cont"])
    # 旧运行的记录数 vs 新回放的记录数应相同
    old_fids = sorted(int(r["frame_id"]) for r in rows if r["pid"] == pid)
    assert old_fids == sorted(f for (p, f) in new_out if p == pid), \
        f"{pid} 帧集合不一致"
    # 分组连续区间
    groups = []
    for f in new_bad_fids:
        if groups and f == groups[-1][1] + 1:
            groups[-1][1] = f
        else:
            groups.append([f, f])
    bad_groups_new[pid] = groups
    print(f"{pid}: {len(old_bad)} -> {len(new_bad_fids)}"
          f"   新异常区间(帧): {[(g[0], g[1], g[1]-g[0]+1) for g in groups]}")

# ---------- 22.40~24.20s M3 逐帧对照 ----------
print("\n=== M3 帧448~484（22.40~24.20s）逐帧：旧 -> 新 ===")
for f in range(448, 485):
    old = next(r for r in rows if r["pid"] == "M3" and int(r["frame_id"]) == f)
    new = new_out[("M3", f)]
    print(f"f{f:4d} t={f/20.0:6.2f}s  old=({old['cx']:8.3f},{old['cy']:8.3f})"
          f" cont={str(old['continuous']):5s}  new=({new['cx']:8.3f},{new['cy']:8.3f})"
          f" cont={str(new['cont']):5s}  d={np.hypot(new['cx']-old['cx'], new['cy']-old['cy']):.3f}px")

# ---------- 健康帧漂移统计 ----------
print("\n=== 双方 continuous 帧上新旧中心偏差（应≈0） ===")
for pid in pids:
    ds = []
    for r in rows:
        if r["pid"] != pid or not r["continuous"]:
            continue
        v = new_out[(pid, int(r["frame_id"]))]
        if v["cont"] and v["cx"] is not None:
            ds.append(np.hypot(v["cx"] - r["cx"], v["cy"] - r["cy"]))
    ds = np.asarray(ds) if ds else np.array([0.0])
    print(f"{pid}: n={len(ds)} max={ds.max():.4f}px p99={np.percentile(ds,99):.4f}px")
