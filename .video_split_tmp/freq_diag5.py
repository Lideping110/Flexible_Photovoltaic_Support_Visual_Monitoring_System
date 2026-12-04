# -*- coding: utf-8 -*-
"""对 WTback 两个 >3Hz 的 VALID 窗做时域复核：去均值后过零率 + 朴素 FFT 峰值 + 谱形。"""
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

cache = {}
res = fg.analyze_text(txt, "WTback", {}, cache=cache)
t_raw = np.asarray(cache["t"], dtype=float)
t = t_raw - t_raw[0]
y = np.asarray(cache["y"], dtype=float)
fs = float(cache["fs"])
print("序列：n=%d  fs=%.4f Hz  时长=%.1fs  Nyquist=%.3f" % (len(t), fs, t[-1] - t[0], fs / 2))
print("分析带 f_lo=%.3f  f_hi=%.3f" % (fg.DEFAULTS["f_lo"], fg.DEFAULTS["f_hi"]))
print("原始统计：mean=%.3f  std=%.3f  min=%.3f  max=%.3f (mg)"
      % (y.mean(), y.std(), y.min(), y.max()))

wins = {round(w.get("t0"), 1): w for w in (res.get("windows") or [])}

CASES = [(3480.1, 3510.0), (3510.1, 3540.0), (3300.1, 3330.0)]
for t0, t1 in CASES:
    m = (t >= t0) & (t <= t1)
    seg = y[m] - y[m].mean()
    n = len(seg)
    if n < 16:
        print("\n[%s~%s] 样本不足 n=%d" % (t0, t1, n))
        continue
    # 线性去趋势
    x = np.arange(n, dtype=float)
    k, b = np.polyfit(x, seg, 1)
    seg2 = seg - (k * x + b)
    zc = int(np.sum(np.diff(np.signbit(seg2)) != 0))
    f_zc = zc / 2.0 / (n / fs)
    # 朴素 FFT（Hanning 窗）+ 单边幅值
    win = np.hanning(n)
    sp = np.fft.rfft(seg2 * win)
    amp = np.abs(sp) / (n / 2.0) / win.mean()
    fr = np.fft.rfftfreq(n, d=1.0 / fs)
    # 只看分析带内
    band = (fr >= fg.DEFAULTS["f_lo"]) & (fr <= min(fg.DEFAULTS["f_hi"], fs / 2))
    fb, ab = fr[band], amp[band]
    order = np.argsort(ab)[::-1][:6]
    w = wins.get(round(t0, 1), {})

    print("\n===== %.1f~%.1f =====" % (t0, t1))
    print("样本 n=%d  峰峰值=%.2f mg  std=%.2f mg" % (n, seg2.max() - seg2.min(), seg2.std()))
    print("去趋势后过零=%d  → 过零频率=%.3f Hz" % (zc, f_zc))
    print("FFT 谱峰 band 内 top6：")
    for i in order:
        print("    %.3f Hz  幅值=%.2f mg" % (fb[i], ab[i]))
    print("门控结果：f1=%.4f raw=%s ratio=%s cv=%s valid=%s g0..g3=%s/%s/%s/%s g3_thr=%s"
          % (w.get("f1_hz") or 0, w.get("f1_raw_hz"), w.get("peak_ratio"), w.get("cv"),
             w.get("valid"), w.get("g0"), w.get("g1"), w.get("g2"), w.get("g3"),
             w.get("g3_threshold_hz")))
    if "confirmed" in w:
        print("多轴确认：confirmed=%s  multi_axis=%s" % (w.get("confirmed"), w.get("multi_axis")))

print("\n--- 全局 f1 分布（VALID 窗）---")
vals = sorted(round(float(w["f1_hz"]), 3) for w in (res.get("windows") or [])
              if w.get("valid") and w.get("f1_hz"))
print(vals)
