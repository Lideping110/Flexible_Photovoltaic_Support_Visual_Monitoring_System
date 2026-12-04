# -*- coding: utf-8 -*-
"""验证 analyze_text 缓存回填与 analyze_range_series 区间分窗。"""
import sys
import time

sys.path.insert(0, r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer")
import frequency_gate as fg

PATH = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer\14-30-20-273\data_0.csv"
text = open(PATH, encoding="utf-8-sig", errors="replace").read()

cache = {}
t0 = time.time()
full = fg.analyze_text(text, "data_0.csv", {}, cache=cache)
print(f"全段分析 {time.time() - t0:.2f}s | 样本 {len(cache['t'])} | fs={cache['fs']:.3f}Hz "
      f"| 本底 {cache['noise_floor']} | 窗 {full['state']['total_windows']}")
print("缓存键:", sorted(cache.keys()))

span = float(cache["t"][-1] - cache["t"][0])
a, b = round(span * 0.3, 1), round(span * 0.3 + 120, 1)
rr = fg.analyze_range_series(cache["t"], cache["y"], cache["fs"], cache["params"],
                             cache["noise_floor"], cache["other_axes"], a, b)
print(f"区间 {rr['range']} | 窗数 {len(rr['windows'])} | 状态 {rr['state']}")
print("首窗", rr["windows"][0]["t0"], "~", rr["windows"][0]["t1"],
      "末窗", rr["windows"][-1]["t0"], "~", rr["windows"][-1]["t1"])
assert len(rr["windows"]) == 4, len(rr["windows"])
assert abs(rr["windows"][0]["t0"]) < 1e-6

try:
    fg.analyze_range_series(cache["t"], cache["y"], cache["fs"], cache["params"],
                            cache["noise_floor"], cache["other_axes"], a, a + 1)
    print("短区间未被拒绝：异常")
except ValueError as exc:
    print("短区间拒绝正常:", exc)

# 边界：整个文件区间应与全段窗数一致
rr2 = fg.analyze_range_series(cache["t"], cache["y"], cache["fs"], cache["params"],
                              cache["noise_floor"], cache["other_axes"], 0.0, span + 1.0)
print("全区间窗数", len(rr2["windows"]), "vs 全段窗数", full["state"]["total_windows"])
assert len(rr2["windows"]) == full["state"]["total_windows"]
print("验证通过")
