# -*- coding: utf-8 -*-
"""列出所有 f1 > 3Hz 的窗（含 VALID / INVALID），覆盖汇总表两子表 + 各原始目录。"""
import os
import sys
import io
import csv
import glob

ROOT = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System"
ACC = os.path.join(ROOT, "sensor_data", "accelerometer")
sys.path.insert(0, ACC)

import frequency_gate as fg
from openpyxl import load_workbook

XLSX = os.path.join(ROOT, "加速度计数据分设备汇总.xlsx")


def sheet_to_text(ws):
    buf = io.StringIO()
    w = csv.writer(buf)
    for row in ws.iter_rows(values_only=True):
        w.writerow(["" if v is None else v for v in row])
    return buf.getvalue()


def report(name, text):
    res = fg.analyze_text(text, name, {})
    wins = res.get("windows") or []
    over = [w for w in wins if w.get("f1_hz") and float(w["f1_hz"]) > 3.0]
    over_valid = [w for w in over if w.get("valid")]
    print("\n===== %s =====" % name)
    print("窗数=%d VALID=%d  f1>3Hz=%d  其中VALID=%d"
          % (len(wins), sum(1 for w in wins if w.get("valid")), len(over), len(over_valid)))
    for w in over:
        print("  %8.1f~%8.1f f1=%.4f raw=%s valid=%s ratio=%.2f"
              % (w.get("t0"), w.get("t1"), w["f1_hz"], w.get("f1_raw_hz"),
                 w.get("valid"), w.get("peak_ratio") or 0))


wb = load_workbook(XLSX, read_only=True, data_only=True)
for sn in wb.sheetnames:
    report("xlsx:" + sn, sheet_to_text(wb[sn]))
wb.close()

for d in sorted(glob.glob(os.path.join(ACC, "*"))):
    if not os.path.isdir(d) or os.path.basename(d).startswith(".") or "__pycache__" in d:
        continue
    for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
        report("%s/%s" % (os.path.basename(d), os.path.basename(f)), txt)
