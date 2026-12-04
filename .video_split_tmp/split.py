# -*- coding: utf-8 -*-
"""修正乱码文件名并继续拆分剩余视频段，最后逐段校验时长。"""
import glob
import os
import subprocess

D = r"D:\Flexible_Photovoltaic_Support_Visual_Monitoring_System\babiao"
SRC_NAME = "capture_20261202_143113.mp4"
SRC = os.path.join(D, SRC_NAME)

SEGMENTS = [
    ("04：50-06：50", 290, 120),
    ("07：00-09：00", 420, 120),
    ("42：50-43：50", 2570, 60),
    ("44：30-46：30", 2670, 120),
    ("46：30-47：30", 2790, 60),
    ("47：30-49：30", 2850, 120),
    ("49：30-50：30", 2970, 60),
    ("53：50-54：20", 3230, 30),
    ("54：30-56：30", 3270, 120),
    ("57：00-59：00", 3420, 120),
    ("1：21：00-1：21：30", 4860, 30),
    ("1：21：50-1：22：50", 4910, 60),
]

# 修正上一步因终端编码产生的乱码文件名（按修改时间对应前 6 段）
existing = sorted(
    [p for p in glob.glob(os.path.join(D, "*.mp4")) if os.path.basename(p) != SRC_NAME],
    key=os.path.getmtime,
)
assert len(existing) == 6, f"预期 6 个已生成文件，实际 {len(existing)} 个"
for path, (name, _, _) in zip(existing, SEGMENTS[:6]):
    old = os.path.basename(path)
    new = name + ".mp4"
    if old != new:
        os.rename(path, os.path.join(D, new))
        print(f"RENAME {old!r} -> {new}", flush=True)

# 拆分剩余 6 段
for name, start, dur in SEGMENTS[6:]:
    out = os.path.join(D, name + ".mp4")
    if os.path.exists(out):
        print(f"SKIP {name}", flush=True)
        continue
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", str(start), "-i", SRC, "-t", str(dur),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-movflags", "+faststart", "-y", out,
    ]
    print(f"SPLIT {name} ({start}s + {dur}s)", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"ffmpeg 失败: {name}")

# 校验全部 12 段时长与大小
print("--- 校验 ---", flush=True)
for name, _, dur in SEGMENTS:
    out = os.path.join(D, name + ".mp4")
    assert os.path.isfile(out), f"缺少文件: {name}"
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", out],
        capture_output=True, text=True,
    )
    actual = float(r.stdout.strip())
    size_mb = os.path.getsize(out) / 1048576
    print(f"{name}: 实际 {actual:.2f}s / 期望 {dur}s, {size_mb:.1f} MB", flush=True)
    assert abs(actual - dur) < 0.6, f"{name} 时长偏差过大: {actual} vs {dur}"
print("全部 12 段校验通过", flush=True)
