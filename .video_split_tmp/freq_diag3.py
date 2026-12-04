# -*- coding: utf-8 -*-
"""定位 4.573 / 4.591 Hz 出现在哪个子表、哪个窗，并核验时域是否真存在该振荡。"""
import os
import sys
import io
import csv

ROOT = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System"
ACC = os.path.join(ROOT, "sensor_data", "accelerometer")
sys.path.insert(0, ACC)

import frequency_gate as fg
from openpyxl import load_workbook

XLSX = os.path.join(ROOT, "加速度计数据分设备汇总.xlsx")

TARGETS = (4.573, 4.591)
TOL = 0.006


def sheet_to_text(ws):
    buf = io.StringIO()
    w = csv.writer(buf)
    for row in ws.iter_rows(values_only=True):
        w.writerow(["" if v is None else v for v in row])
    return buf.getvalue()


def zeros_cross(y):
    n = 0
    for i in range(1, len(y)):
        if (y[i - 1] - 0) * (y[i] - 0) < 0:
            n += 1
    return n


def scan(name, text):
    res = fg.analyze_text(text, name, {})
    wins = res.get("windows") or []
    valid = [w for w in wins if w.get("valid")]
    hits = []
    for w in wins:
        f1 = w.get("f1_hz")
        if f1 is None:
            continue
        for tg in TARGETS:
            if abs(float(f1) - tg) <= TOL:
                hits.append((tg, w))
                break
    print("\n===== %s =====" % name)
    print("窗数=%d  VALID=%d" % (len(wins), len(valid)))
    print("命中 %.3f/%.3f ±%.3f 的窗：%d" % (TARGETS[0], TARGETS[1], TOL, len(hits)))
    for tg, w in hits:
        print("  w%-4s %8.1f~%8.1f  f1=%.4f raw=%s ratio=%.2f cv=%.4f rms=%.3f valid=%s"
              % (w.get("index"), w.get("t0"), w.get("t1"), w.get("f1_hz"),
                 w.get("f1_raw_hz"), w.get("peak_ratio") or 0, w.get("cv") or 0,
                 w.get("rms") or 0, w.get("valid")))
        print("        peaks=%s" % (w.get("peaks"),))
        print("        gates g0=%s g1=%s g2=%s g3=%s g3_thr=%s"
              % (w.get("g0"), w.get("g1"), w.get("g2"), w.get("g3"), w.get("g3_threshold_hz")))
    return res


wb = load_workbook(XLSX, read_only=True, data_only=True)
print("子表：", wb.sheetnames)
for sn in wb.sheetnames:
    ws = wb[sn]
    txt = sheet_to_text(ws)
    scan(sn, txt)
wb.close()
