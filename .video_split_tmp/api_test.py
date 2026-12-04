# -*- coding: utf-8 -*-
"""验证 /api/analyze 后 /api/analyze_range 的缓存与区间返回。"""
import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8768"
PATH = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer\14-30-20-273\data_0.csv"


def post(path, body, timeout=180):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


content = open(PATH, encoding="utf-8-sig", errors="replace").read()
t0 = time.time()
full = post("/api/analyze", {"content": content, "filename": "data_0.csv",
                             "axis": "加速度Z(g)", "side": "front", "params": {}})
print(f"analyze {time.time() - t0:.2f}s | {full['meta']['n_samples']} 点 "
      f"| {full['meta']['duration_s']}s | {full['state']['total_windows']} 窗")

dur = full["meta"]["duration_s"]
a, b = round(dur * 0.3, 1), round(dur * 0.3 + 90, 1)
t0 = time.time()
rr = post("/api/analyze_range", {"side": "front", "t0": a, "t1": b})
print(f"analyze_range {time.time() - t0:.3f}s | 区间 {rr['range']} | 窗 {len(rr['windows'])} "
      f"| status={rr['state']['status']} | axis={rr['meta']['axis']}")
assert len(rr["windows"]) == 3, len(rr["windows"])
assert rr["meta"]["axis"] == "加速度Z(g)"

try:
    post("/api/analyze_range", {"side": "back", "t0": 0, "t1": 60})
    print("back 未缓存未被拒绝：异常")
except urllib.error.HTTPError as exc:
    print("back 未缓存返回", exc.code, exc.read().decode("utf-8")[:120])

try:
    post("/api/analyze_range", {"side": "front", "t0": 0, "t1": 1})
    print("短区间未被拒绝：异常")
except urllib.error.HTTPError as exc:
    print("短区间返回", exc.code, exc.read().decode("utf-8")[:160])

print("接口验证通过")
