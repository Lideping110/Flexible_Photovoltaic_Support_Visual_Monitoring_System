# -*- coding: utf-8 -*-
import os, sys, io, csv
ROOT = r"D:/Flexible_Photovoltaic_Support_Visual_Monitoring_System"
ACC = os.path.join(ROOT, "sensor_data", "accelerometer")
sys.path.insert(0, ACC)
import frequency_gate as fg
from openpyxl import load_workbook

def to_text(ws):
    buf = io.StringIO(); w = csv.writer(buf)
    for row in ws.iter_rows(values_only=True):
        w.writerow(["" if v is None else v for v in row])
    return buf.getvalue()

wb = load_workbook(os.path.join(ROOT, "加速度计数据分设备汇总.xlsx"), read_only=True, data_only=True)
for sn in ("WTback", "WTfront"):
    res = fg.analyze_text(to_text(wb[sn]), sn, {})
    print("\n### %s  noise_floor=%.4f mg" % (sn, res["noise_floor"]))
    rows = []
    for w in res.get("windows") or []:
        if not w.get("valid"):
            continue
        c = w.get("confirm") or {}
        rows.append((w["t0"], w["t1"], w["f1_hz"], w["peak_ratio"], w["cv"],
                     w["rms_mg"], c.get("amp_eq_mg") or 0))
    rows.sort(key=lambda r: r[6])
    print("VALID 窗按 amp_eq 升序（前 8）：")
    for r in rows[:8]:
        print("   %8.1f~%8.1f f1=%7.4f ratio=%5.2f cv=%.4f rms=%.3f amp_eq=%7.3f mg" % r)
    print("VALID amp_eq 中位=%.3f mg  最大=%.3f mg" % (sorted(x[6] for x in rows)[len(rows)//2], max(x[6] for x in rows)))
wb.close()
