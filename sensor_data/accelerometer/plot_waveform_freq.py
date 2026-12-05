# -*- coding: utf-8 -*-
"""按一级子目录汇总 z 轴加速度波形与 30s 窗主频。

复用 sensor_data/accelerometer/frequency_gate.py 的 analyze_file()，
不重写频率识别与门限，不修改源 CSV。

运行：
    .venv/Scripts/python.exe sensor_data/accelerometer/plot_waveform_freq.py
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import frequency_gate as fg

BASE = os.path.join(HERE, "2026-12-03")
WINDOW_S = 30.0
OUT = os.path.join(BASE, "_waveform_reports")

DIRS = ["front", "back", "back-1.6", "front-2.1", "front2", "back2",
        "front+back", "b-f", "f-b", "f+b"]
DUR_MIN, DUR_MAX = 45.0, 75.0
EXPECT_WINDOWS = 2


def parse_args():
    ap = argparse.ArgumentParser(description="批量绘制加速度波形与固定窗口主频")
    ap.add_argument("--window-s", type=float, default=30.0,
                    help="固定分析窗口长度（秒），默认30")
    return ap.parse_args()

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "VALID": "#2ca02c",
    "INVALID": "#d62728",
    "SKIPPED": "#9e9e9e",
    "ERROR": "#000000",
}


def find_files(dirname):
    return sorted(glob.glob(os.path.join(BASE, dirname, "**", "data_0.csv"),
                            recursive=True))


def split_by_device(path):
    """按表中的“设备名称”拆分；混合双传感器文件不再合并成一条序列。"""
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read()
        header, data = fg.parse_table(text)
    except Exception:
        return [("读取失败", "")]

    idx = next((i for i, h in enumerate(header)
                if "设备名称" in h or "device" in h.lower()), None)
    if idx is None:
        return [("单一设备", text)]

    groups = {}
    for row in data:
        name = (row[idx] if idx < len(row) else "").strip() or "未标注设备"
        groups.setdefault(name, []).append(row)
    if len(groups) <= 1:
        name = next(iter(groups), "未标注设备")
        return [(name, text)]

    parts = []
    for name, rows in groups.items():
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        parts.append((name, buf.getvalue()))
    return parts


def analyze_one(path, device, text):
    rel = os.path.relpath(path, BASE)
    row = {
        "一级目录": "",
        "窗口长度_s": WINDOW_S,
        "设备名称": device,
        "文件相对路径": rel,
        "绝对路径": os.path.abspath(path),
        "时长_s": "",
        "采样率_Hz": "",
        "样本数": "",
        "窗口总数": "",
        "评估窗数": "",
        "VALID数": 0,
        "INVALID数": 0,
        "SKIPPED数": 0,
        "读取失败": 0,
        "有效主频列表": "",
        "窗状态明细": "",
        "异常": "",
    }
    try:
        res = fg.analyze_text(text, os.path.basename(path),
                              {"window_s": WINDOW_S})
    except Exception as exc:
        row["读取失败"] = 1
        row["异常"] = f"读取或分析失败：{type(exc).__name__}: {exc}"
        return None, row

    meta = res["meta"]
    state = res["state"]
    row.update(时长_s=meta["duration_s"], 采样率_Hz=meta["fs"],
               样本数=meta["n_samples"], 窗口总数=state["total_windows"],
               评估窗数=state["evaluated"])

    anomalies = []
    duration = float(meta["duration_s"])
    if not (DUR_MIN <= duration <= DUR_MAX):
        anomalies.append(f"时长{duration}s不在约1分钟范围")
    if state["evaluated"] != EXPECT_WINDOWS:
        anomalies.append(f"完整窗口数{state['evaluated']}不等于{EXPECT_WINDOWS}")
    quality = meta.get("time_quality") or {}
    if int(quality.get("bad_timestamp_count") or 0):
        anomalies.append(f"坏时间戳{quality['bad_timestamp_count']}行")
    if int(quality.get("clock_wraps") or 0):
        anomalies.append(f"跨天回绕{quality['clock_wraps']}次")

    counts = {"VALID": 0, "INVALID": 0, "SKIPPED": 0}
    freqs, details = [], []
    for win in res["windows"]:
        status = win.get("state", "SKIPPED")
        counts[status] = counts.get(status, 0) + 1
        detail = f"w{win['idx']}[{win['t0']}~{win['t1']}s]:{status}"
        if win.get("reason"):
            detail += f"({win['reason']})"
        details.append(detail)
        if status == "VALID" and win.get("f1_hz") is not None:
            freqs.append(f"{win['f1_hz']}Hz")
    row["VALID数"] = counts["VALID"]
    row["INVALID数"] = counts["INVALID"]
    row["SKIPPED数"] = counts["SKIPPED"]
    row["有效主频列表"] = "; ".join(freqs) if freqs else "无"
    row["窗状态明细"] = " | ".join(details)
    row["异常"] = "; ".join(anomalies) if anomalies else "无"
    return res, row


def analyze_devices(path):
    return [analyze_one(path, device, text)
            for device, text in split_by_device(path)]


def draw_panel(ax, path, res, row):
    title = os.path.relpath(path, BASE) + f" | {row['设备名称']}"
    title += f"  [{row['时长_s']}s / {row['采样率_Hz']}Hz / {row['样本数']}点]"
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("Az (mg)", fontsize=8)

    if res is None:
        ax.text(0.5, 0.5, "读取或分析失败：" + row["异常"],
                transform=ax.transAxes, ha="center", va="center",
                color=COLORS["ERROR"], fontsize=10)
        return

    series = res["series"]
    ax.plot(series["t"], series["y"], lw=0.6, color="#1f77b4")
    ymin, ymax = ax.get_ylim()
    yspan = (ymax - ymin) or 1.0
    for j, win in enumerate(res["windows"]):
        status = win.get("state", "SKIPPED")
        color = COLORS.get(status, COLORS["SKIPPED"])
        ax.axvspan(win["t0"], win["t1"], color=color, alpha=0.16, zorder=0)
        ax.axvline(win["t0"], color=color, ls=":", lw=0.8)
        ax.axvline(win["t1"], color=color, ls=":", lw=0.8)
        if status == "VALID" and win.get("f1_hz") is not None:
            label = f"f1={win['f1_hz']}Hz"
        else:
            label = f"{status}：" + (win.get("reason") or "无原因")
        ax.text((win["t0"] + win["t1"]) / 2,
                ymax - (0.06 + 0.16 * (j % 2)) * yspan,
                label, color=color, ha="center", va="top", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=1))
    if row["异常"] != "无":
        ax.text(0.99, 0.04, "数据异常：" + row["异常"], transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color="#8a4b00",
                bbox=dict(facecolor="#fff3cd", alpha=0.9, edgecolor="none", pad=2))


def plot_dir(dirname, files):
    analyses = []
    for path in files:
        analyses.extend(analyze_devices(path))

    n = max(len(analyses), 1)
    fig, axes = plt.subplots(n, 1, figsize=(16, 2.4 * n + 1.6), squeeze=False)
    axes = axes[:, 0]
    agg = {"files": len(files), "series": len(analyses), "total": 0,
           "valid": 0, "invalid": 0, "skipped": 0, "read_fail": 0,
           "anomaly": 0}
    file_rows = []

    for ax, (res, row) in zip(axes, analyses):
        row["一级目录"] = dirname
        draw_panel(ax, row["绝对路径"], res, row)
        file_rows.append(row)
        agg["total"] += int(row["窗口总数"] or 0)
        agg["valid"] += int(row["VALID数"])
        agg["invalid"] += int(row["INVALID数"])
        agg["skipped"] += int(row["SKIPPED数"])
        agg["read_fail"] += int(row["读取失败"])
        agg["anomaly"] += int(row["异常"] != "无")

    axes[-1].set_xlabel("时间（s，相对文件起点）", fontsize=9)
    fig.suptitle(
        f"{dirname} | 窗口 {WINDOW_S:g}s | 源文件 {agg['files']}  "
        f"设备序列 {agg['series']}  窗口 {agg['total']}  "
        f"VALID {agg['valid']}  INVALID {agg['invalid']}  "
        f"SKIPPED {agg['skipped']}  异常序列 {agg['anomaly']}",
        fontsize=13,
    )
    fig.legend(
        handles=[
            Patch(color=COLORS["VALID"], label="VALID，标注f1"),
            Patch(color=COLORS["INVALID"], label="INVALID，未过门限"),
            Patch(color=COLORS["SKIPPED"], label="SKIPPED，跳过"),
        ],
        loc="lower right", ncol=3, fontsize=9, framealpha=0.9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out = os.path.abspath(os.path.join(OUT, dirname + ".png"))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    agg["image"] = out
    return agg, file_rows


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    global WINDOW_S, OUT, EXPECT_WINDOWS
    args = parse_args()
    WINDOW_S = float(args.window_s)
    if WINDOW_S <= 0:
        raise ValueError("--window-s 必须大于0")
    suffix = "" if abs(WINDOW_S - 30.0) < 1e-9 else f"_{WINDOW_S:g}s_fixedsub"
    OUT = os.path.join(BASE, "_waveform_reports" + suffix)
    os.makedirs(OUT, exist_ok=True)
    EXPECT_WINDOWS = max(1, int(60.0 // WINDOW_S))

    dir_rows, all_rows, images = [], [], []
    for dirname in DIRS:
        files = find_files(dirname)
        agg, file_rows = plot_dir(dirname, files)
        dir_rows.append({
            "一级目录": dirname,
            "窗口长度_s": WINDOW_S,
            "源文件数": agg["files"],
            "设备序列数": agg["series"],
            "窗口总数": agg["total"],
            "有效主频数_VALID": agg["valid"],
            "未过门限数_INVALID": agg["invalid"],
            "跳过数_SKIPPED": agg["skipped"],
            "读取失败数": agg["read_fail"],
            "异常文件数": agg["anomaly"],
            "图片绝对路径": agg["image"],
        })
        all_rows.extend(file_rows)
        images.append(agg["image"])
        print(f"[{dirname}] 文件{agg['files']} 设备序列{agg['series']} "
              f"窗口{agg['total']} "
              f"VALID{agg['valid']} INVALID{agg['invalid']} "
              f"SKIPPED{agg['skipped']} 异常{agg['anomaly']} -> {agg['image']}")

    dir_csv = os.path.abspath(os.path.join(OUT, "summary_by_dir.csv"))
    file_csv = os.path.abspath(os.path.join(OUT, "summary_by_file.csv"))
    write_csv(dir_csv, dir_rows)
    write_csv(file_csv, all_rows)
    print("\n===== 生成文件绝对路径 =====")
    for path in images + [dir_csv, file_csv]:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
