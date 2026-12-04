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
    wins = res.get("windows") or []
    v = [w for w in wins if w.get("valid")]
    hi = [w for w in v if w.get("f1_hz") and w["f1_hz"] > 3.0]
    print("\n### %s  窗=%d  VALID=%d  >3Hz且VALID=%d  修上限后VALID=%d"
          % (sn, len(wins), len(v), len(hi), len(v) - len(hi)))
    print("    顶层键：" + str(sorted(res.keys())))
    for w in hi:
        c = w.get("confirm") or {}
        print("    %.1f~%.1f  f1=%.4f raw=%s" % (w["t0"], w["t1"], w["f1_hz"], w["f1_raw_hz"]))
        print("        rms=%.4f g0_thr=%.4f(%.2fx) ratio=%.2f(需>=%.1f) cv=%.4f(需<=%.2f) g3_thr=%.4f"
              % (w["rms_mg"], w["g0_threshold"], w["rms_mg"] / w["g0_threshold"],
                 w["peak_ratio"], fg.DEFAULTS["g1_peak_ratio"], w["cv"],
                 fg.DEFAULTS["g2_cv_max"], w["g3_threshold_hz"]))
        print("        amp_eq=%.3f mg  peaks=%s" % (c.get("amp_eq_mg") or 0,
              [(p["f_hz"], p["ratio"]) for p in (w.get("peaks") or [])]))
wb.close()
