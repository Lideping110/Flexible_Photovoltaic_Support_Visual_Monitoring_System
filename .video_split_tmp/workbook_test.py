# -*- coding: utf-8 -*-
"""验证 /api/workbook 与 /api/sheet：子表枚举、指定子表转 CSV、字段可解析。"""
import base64
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8769"
XLSX = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\加速度计数据分设备汇总.xlsx"
sys.path.insert(0, r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\sensor_data\accelerometer")
import frequency_gate as fg


def post(path, body, timeout=300):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


raw = open(XLSX, "rb").read()
b64 = base64.b64encode(raw).decode("ascii")
print(f"工作簿 {len(raw) / 1048576:.1f} MB，base64 {len(b64) / 1048576:.1f} MB")

t0 = time.time()
wb = post("/api/workbook", {"content_b64": b64, "filename": "加速度计数据分设备汇总.xlsx"})
print(f"workbook {time.time() - t0:.2f}s | 子表 {wb['sheets']}")
assert wb["sheets"] == ["WTback", "WTfront"], wb["sheets"]

for name in wb["sheets"]:
    t0 = time.time()
    s = post("/api/sheet", {"content_b64": b64, "sheet": name})
    h, d = fg.parse_table(s["content"])
    cols = fg.numeric_columns(h, d)
    ti, kind = fg._time_col(h)
    print(f"{name}: {s['rows']} 行 / CSV {len(s['content']) / 1048576:.1f} MB / "
          f"{time.time() - t0:.2f}s | 表头 {len(h)} 列 | 数值列 {len(cols)} | 时间列 {h[ti]} ({kind})")
    assert s["rows"] == len(d)
    assert "加速度Z(g)" in cols
    assert kind == "chip"

try:
    post("/api/sheet", {"content_b64": b64, "sheet": "不存在"})
    print("非法子表未被拒绝：异常")
except urllib.error.HTTPError as exc:
    print("非法子表返回", exc.code, exc.read().decode("utf-8")[:100])

try:
    post("/api/workbook", {"content_b64": "!!!notbase64!!!", "filename": "bad.xlsx"})
    print("坏内容未被拒绝：异常")
except urllib.error.HTTPError as exc:
    print("坏内容返回", exc.code, exc.read().decode("utf-8")[:100])

print("工作簿接口验证通过")
