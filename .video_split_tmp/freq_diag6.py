# -*- coding: utf-8 -*-
"""打印两个 >3Hz VALID 窗的 Welch 谱顶（0.125Hz 栅格）与 local_peaks，确认 argmax 落在哪个峰。"""
import os
import sys
import io
import csv

ROOT = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System"
ACC = os.path.join(ROOT, "sensor_data", "accelerometer")
sys.path.insert(0, ACC)

import numpy as np
import frequency_gate as fg
from openpyxl import load_workbook

XLSX = os.path.join(ROOT, "加速度计数据分设备汇总.xlsx")


def sheet_to_text(ws):
    buf = io.StringIO()
    w = csv.writer(buf)
    for row in ws.iter_rows(values_only=True):
        w.writerow(["" if v is None else v for v in row])
    return buf.getvalue()


wb = load_workbook(XLSX, read_only=True, data_only=True)
txt = sheet_to_text(wb["WTback"])
wb.close()
res = fg.analyze_text(txt, "WTback", {})

print("nperseg = %.1fs x %.1fHz = %d 点  频率栅格 = %.4f Hz"
      % (fg.DEFAULTS["nperseg_s"], 10.0, int(fg.DEFAULTS["nperseg_s"] * 10),
         10.0 / int(fg.DEFAULTS["nperseg_s"] * 10)))

for w in res.get("windows") or []:
    if not (w.get("valid") and w.get("f1_hz") and w["f1_hz"] > 3.0):
        continue
    f = np.array(w["welch"]["freq"], dtype=float)
    p = np.array(w["welch"]["power"], dtype=float)
    band = (f >= 0.3) & (f <= 4.7)
    fb, pb = f[band], p[band]
    med = float(np.median(pb))
    top = np.argsort(pb)[::-1][:8]
    print("\n===== %.1f~%.1f  f1=%.4f ratio=%.2f cv=%.4f ====="
          % (w["t0"], w["t1"], w["f1_hz"], w["peak_ratio"], w["cv"]))
    print("带内谱中位 med=%.6g" % med)
    print("Welch 带内功率 top8：")
    for i in sorted(top):
        print("    %7.3f Hz  power=%.6g  ratio=%6.2f  (排序第%d)"
              % (fb[i], pb[i], pb[i] / med if med else 0,
                 int(np.where(top == i)[0][0]) + 1))
    print("local_peaks: %s" % (w.get("peaks"),))


# 4.4~4.8 全表逐窗能量，看 4.6Hz 是否长驻
print("\n--- 逐窗 4.4~4.7Hz 带内峰值/带内中位（仅列 ratio>5 的窗）---")
for w in res.get("windows") or []:
    f = np.array(w["welch"]["freq"], dtype=float)
    p = np.array(w["welch"]["power"], dtype=float)
    band = (f >= 4.4) & (f <= 4.7)
    if not band.any():
        continue
    pb = p[band]
    med = float(np.median(p[(f >= 0.3) & (f <= 4.7)]))
    mx = float(pb.max())
    if med > 0 and mx / med > 5:
        print("  %8.1f~%8.1f  peak=%.3fHz  ratio=%.2f  valid=%s  f1=%s"
              % (w["t0"], w["t1"], float(f[band][int(np.argmax(pb))]), mx / med,
                 w.get("valid"), w.get("f1_hz")))
