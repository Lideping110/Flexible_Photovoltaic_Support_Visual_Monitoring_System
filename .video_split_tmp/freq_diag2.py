# -*- coding: utf-8 -*-
"""在合并版 WTback 中定位 4.5~4.7Hz 的 VALID 窗，并核对该段时域过零率。"""
import csv
import io
import sys

import numpy as np
import openpyxl

sys.path.insert(0, r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer")
import frequency_gate as fg

XLSX = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\加速度计数据分设备汇总.xlsx"

wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
ws = wb["WTback"]
buf = io.StringIO()
writer = csv.writer(buf)
rows = 0
for row in ws.iter_rows(values_only=True):
    cells = ["" if v is None else v for v in row]
    while cells and str(cells[-1]).strip() == "":
        cells.pop()
    if not cells:
        continue
    writer.writerow(cells)
    rows += 1
wb.close()
text = buf.getvalue()
print(f"WTback 合并表 {rows - 1} 行")

cache = {}
res = fg.analyze_text(text, "WTback", {}, cache=cache)
m = res["meta"]
print(f"fs={m['fs']}Hz | {m['n_samples']} 点 / {m['duration_s']}s | "
      f"{res['state']['total_windows']} 窗 | VALID {res['state']['valid_count']}")

hits = [w for w in res["windows"] if w.get("f1_hz") and 4.5 <= w["f1_hz"] <= 4.7]
print(f"\n4.5~4.7Hz 的窗共 {len(hits)} 个，其中 VALID {sum(1 for w in hits if w['valid'])} 个")
for w in hits:
    pk = [(round(p["f_hz"], 3), p["ratio"]) for p in w["peaks"][:5]]
    print(f" w{w['idx']:>3} {w['t0']:>7.1f}~{w['t1']:<7.1f} f1={w['f1_hz']:.3f} "
          f"raw={w['f1_raw_hz']:.3f} ratio={w['peak_ratio']:>6} cv={w['cv']} "
          f"rms={w['rms_mg']} valid={w['valid']} peaks={pk}")

t_rel = np.asarray(cache["t"], dtype=float) - float(cache["t"][0])
y = np.asarray(cache["y"], dtype=float)
print("\n时域核对（VALID 窗）：")
for w in [x for x in hits if x["valid"]]:
    mask = (t_rel >= w["t0"]) & (t_rel <= w["t1"])
    yy = y[mask]
    tt = t_rel[mask]
    zc = int(np.sum(np.diff(np.sign(yy)) != 0))
    est = zc / 2.0 / (tt[-1] - tt[0]) if len(tt) > 1 else 0
    print(f" w{w['idx']} n={len(yy)} 过零={zc} 过零估算={est:.3f}Hz "
          f"峰峰值={yy.max() - yy.min():.3f} 均值={yy.mean():.2f} mg")
