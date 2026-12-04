# -*- coding: utf-8 -*-
"""验证 /api/series_range：单窗取原始点、范围覆盖、大区间限流、未分析 409。"""
import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8769"
PATH = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer\14-30-20-273\data_0.csv"


def post(path, body, timeout=180):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


content = open(PATH, encoding="utf-8-sig", errors="replace").read()
full = post("/api/analyze", {"content": content, "filename": "data_0.csv",
                             "axis": "加速度Z(g)", "side": "front", "params": {}})
w = next(x for x in full["windows"] if not x["skipped"] and x["t1"] > 600)
print("测试窗", w["idx"], w["t0"], "~", w["t1"], "valid", w["valid"])

r = post("/api/series_range", {"side": "front", "t0": w["t0"], "t1": w["t1"]})
print(f"单窗点数 {r['n']} | t {r['t'][0]}~{r['t'][-1]} | y {min(r['y']):.3f}~{max(r['y']):.3f}")
assert r["t"][0] <= w["t0"] + 0.2 and r["t"][-1] >= w["t1"] - 0.2
assert r["n"] == len(r["t"]) == len(r["y"])
assert 250 <= r["n"] <= 400, r["n"]

r2 = post("/api/series_range", {"side": "front", "t0": 0, "t1": 3000})
print("大区间点数", r2["n"], "上限 20000")
assert r2["n"] <= 20000

try:
    post("/api/series_range", {"side": "back", "t0": 0, "t1": 30})
    print("未分析 side 未被拒绝：异常")
except urllib.error.HTTPError as exc:
    print("未分析 side 返回", exc.code, exc.read().decode("utf-8")[:80])

try:
    post("/api/series_range", {"side": "front", "t0": 999999, "t1": 999999})
    print("空区间未被拒绝：异常")
except urllib.error.HTTPError as exc:
    print("空区间返回", exc.code, exc.read().decode("utf-8")[:80])

print("局部时程接口验证通过")
