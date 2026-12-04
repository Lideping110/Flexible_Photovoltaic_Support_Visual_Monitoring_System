# -*- coding: utf-8 -*-
"""定位 back 数据中 f1 > 3Hz 的窗，输出四门指标与分析带边缘谱形。"""
import csv
import io
import sys

import numpy as np

sys.path.insert(0, r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer")
import frequency_gate as fg


def run(name, text):
    res = fg.analyze_text(text, name, {}, cache={})
    m = res["meta"]
    nyq = m["nyquist_hz"]
    print(f"\n=== {name} ===")
    print(f"fs={m['fs']}Hz Nyquist={nyq}Hz 分析带上限={min(m['params']['f_hi'], nyq)}Hz "
          f"| {m['n_samples']}点/{m['duration_s']}s | {res['state']['total_windows']}窗 "
          f"| VALID {res['state']['valid_count']}")
    hits = [w for w in res["windows"] if w.get("f1_hz") and w["f1_hz"] > 3]
    print(f"f1>3Hz 的窗共 {len(hits)} 个")
    for w in hits:
        pk = [(p["f_hz"], p["ratio"]) for p in w["peaks"][:6]]
        print(f" w{w['idx']:>3} {w['t0']:>7.1f}~{w['t1']:<7.1f} f1={w['f1_hz']:.3f} "
              f"raw={w['f1_raw_hz']:.3f} ratio={w['peak_ratio']} cv={w['cv']} "
              f"G3thr={w['g3_threshold_hz']} valid={w['valid']}")
        print(f"      peaks={[(round(a, 3), b) for a, b in pk]}")
    for w in hits[:6]:
        f = np.asarray(w["welch"]["freq"])
        p = np.asarray(w["welch"]["power"])
        med = float(np.median(p[(f >= 0.3) & (f <= nyq)]))
        band = np.where((f >= 4.3) & (f <= 4.8))[0]
        pts = [(round(float(f[i]), 3), round(float(p[i] / med), 1)) for i in band]
        print(f"  w{w['idx']} 4.3~4.8Hz 相对谱: {pts}")
    return res


p1 = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer\16-24-56-201-back\data_0.csv"
run("16-24-56-201-back", open(p1, encoding="utf-8-sig", errors="replace").read())

p2 = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer\14-30-20-273\data_0.csv"
rows = list(csv.reader(open(p2, encoding="utf-8-sig", errors="replace")))
header = rows[0]
dev_i = header.index("设备名称")
sub = [header] + [r for r in rows[1:] if len(r) > dev_i and r[dev_i].strip() == "WTback"]
buf = io.StringIO()
csv.writer(buf).writerows(sub)
print(f"\nWTback 子表：{len(sub) - 1} 行")
run("WTback-14-30-20-273", buf.getvalue())
