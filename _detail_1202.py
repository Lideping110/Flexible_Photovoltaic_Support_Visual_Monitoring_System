"""生成 batch_1202 逐视频/逐目标/逐时间窗的主频明细（只读已有 spectrum.jsonl）。

用法： .venv/Scripts/python.exe _detail_1202.py
产物： output/batch_1202/batch_1202_detail.md / batch_1202_detail.csv
不重跑、不改任何首轮产物。
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "output" / "batch_1202"


def src_start_s(name: str) -> float | None:
    head = name.rsplit(".", 1)[0].split("-")[0]
    parts = [p for p in re.split(r"[：:_]", head) if p.strip()]
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return None


def mmss(sec: float) -> str:
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def gate_fail(gates: dict) -> str:
    bad = []
    for key in ("G0", "G1", "G2", "G3"):
        node = gates.get(key) or {}
        if node.get("enabled") is False:
            continue
        if not node.get("pass", False):
            bad.append(key)
    for key, label in (("drop", "丢帧"), ("id", "ID")):
        node = gates.get(key) or {}
        if node.get("status") not in (None, "PASS", "SKIP"):
            bad.append(label)
    return "/".join(bad)


def amp_txt(ax: dict) -> str:
    parts = []
    for a in ("dx", "dy"):
        r = ax.get(a)
        parts.append(f"{r['amp_mm']:.2f}" if r and r["amp_mm"] is not None else "—")
    return " / ".join(parts)


def reason_txt(ax: dict) -> str:
    parts = []
    for a in ("dx", "dy"):
        r = ax.get(a)
        if not r:
            parts.append("—")
        elif r["valid"]:
            parts.append("通过")
        else:
            parts.append(r["reason"])
    return " ｜ ".join(parts)


def read_anchors(out_dir: Path) -> dict:
    path = out_dir / "init_state.json"
    if not path.is_file():
        return {}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    out = {}
    for t in state.get("targets") or []:
        base = t.get("baseline") or {}
        center = base.get("center")
        if center:
            out[t.get("pid")] = {"x": float(center[0]), "y": float(center[1]),
                                 "mm_per_px": base.get("mm_per_px")}
    return out


def build_rows() -> list[dict]:
    rows: list[dict] = []
    for out_dir in sorted(DEST.glob("v[0-9][0-9]_*")):
        spec = out_dir / "spectrum.jsonl"
        if not spec.is_file():
            continue
        name = out_dir.name.split("_", 1)[1]
        start = src_start_s(name)
        recs = [json.loads(x) for x in spec.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in recs:
            g3 = (r.get("gates") or {}).get("G3") or {}
            rows.append({
                "dir": out_dir.name,
                "video": name,
                "src_start_s": start,
                "t0": float(r["t0"]),
                "t1": float(r["t1"]),
                "pid": r["pid"],
                "axis": r["axis"],
                "f1": r.get("f1_hz"),
                "peak": g3.get("f1"),
                "valid": r.get("f1_hz") is not None,
                "snr": r.get("snr"),
                "amp_mm": r.get("max_amp_mm"),
                "reason": gate_fail(r.get("gates") or {}) or "通过",
                "n": r.get("n_samples"),
            })
    return rows


def fmt_f(x: float) -> str:
    return f"{x:.3f}"


def main() -> int:
    rows = build_rows()
    if not rows:
        raise SystemExit("未找到 spectrum.jsonl")

    # ---- CSV 全量明细（每轴一條）----
    csv_path = DEST / "batch_1202_detail.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["视频目录", "视频", "视频起点", "源录像窗口起点", "窗起s", "窗止s", "目标", "轴",
                    "有效主频Hz", "谱峰Hz", "是否有效", "SNR", "幅度mm", "未过门", "样本数"])
        for r in rows:
            w.writerow([
                r["dir"], r["video"],
                mmss(r["src_start_s"]) if r["src_start_s"] is not None else "",
                mmss(r["src_start_s"] + r["t0"]) if r["src_start_s"] is not None else "",
                f"{r['t0']:.0f}", f"{round(r['t1']):.0f}", r["pid"], r["axis"],
                fmt_f(r["f1"]) if r["valid"] else "",
                fmt_f(r["peak"]) if r["peak"] is not None else "",
                "是" if r["valid"] else "否",
                f"{r['snr']:.1f}" if r["snr"] is not None else "",
                f"{r['amp_mm']:.3f}" if r["amp_mm"] is not None else "",
                r["reason"], r["n"],
            ])

    # ---- 按 (视频,窗,目标) 聚合，同窗双轴合并 ----
    agg: dict[tuple, dict] = {}
    for r in rows:
        key = (r["dir"], r["t0"], r["t1"], r["pid"])
        node = agg.setdefault(key, {"axes": {}, "src_start_s": r["src_start_s"], "video": r["video"]})
        node["axes"][r["axis"]] = r

    md = ["# batch_1202 逐视频 / 逐目标 / 逐时间窗主频明细", "",
          "数据来源：各段首轮 `spectrum.jsonl`（未重跑、未改口径）。固定窗 30s，不重叠。", ""]

    md += ["## 一、先解释两个概念", "",
           "| 名词 | 含义 | 为什么会出现这个数 |", "|---|---|---|",
           "| **轴窗** | 1 个目标 × 1 个轴（dx/dy）× 1 个 30s 窗 = 1 条频谱记录 | 每个目标分别算水平 dx、竖直 dy 两条谱，所以 120s 视频 = 4 目标×2 轴×4 窗 = 32 个轴窗 |",
           "| **有 f1 窗** | 轴窗中六门全过、真正给出有效主频的记录数 | 有谱峰≠有效：G0 幅度、G1 显著性、G2 四子窗稳定、G3 频带、丢帧、ID 连续，任一不过则 `f1_hz=null`，只保留谱峰做诊断 |",
           "",
           "**一个目标一个窗的主频怎么定**：dx、dy 各自独立判定；通过者中取 SNR 更高的轴作为该窗主频（与报警取值同源）。"
           "本表把两轴都列出，方便看方向差异。", "",
           "标注：`✓` = 该轴通过全部门控的有效主频；`✗` = 谱峰频率，但门控未过，不可当结论；`—` = 无谱峰或样本不足。", ""]

    # ---- 总表 ----
    dirs = []
    for out_dir in sorted(DEST.glob("v[0-9][0-9]_*")):
        sub = [r for r in rows if r["dir"] == out_dir.name]
        if not sub:
            continue
        wins = sorted({(r["t0"], r["t1"]) for r in sub})
        pids = sorted({r["pid"] for r in sub})
        valid = [r for r in sub if r["valid"]]
        dirs.append({
            "dir": out_dir.name, "video": sub[0]["video"], "start": sub[0]["src_start_s"],
            "wins": wins, "pids": pids, "axis_windows": len(sub),
            "valid": valid,
        })

    md += ["## 二、总表（口径对齐）", "",
           "| 视频 | 时长 | 窗数 | 目标数 | 轴窗 | 有f1轴窗 | 有效率 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for d in dirs:
        dur = round(d["wins"][-1][1])
        rate = len(d["valid"]) / d["axis_windows"] * 100
        md.append(f"| {d['video']} | {dur:.0f}s | {len(d['wins'])} | {len(d['pids'])} | "
                  f"{d['axis_windows']} | {len(d['valid'])} | {rate:.0f}% |")
    tot_ax = sum(d["axis_windows"] for d in dirs)
    tot_v = sum(len(d["valid"]) for d in dirs)
    md += [f"| **合计** | {sum(round(d['wins'][-1][1]) for d in dirs):.0f}s | "
           f"{sum(len(d['wins']) for d in dirs)} | 4 | {tot_ax} | {tot_v} | "
           f"{tot_v / tot_ax * 100:.0f}% |", ""]

    # ---- 目标编号与画面位置 ----
    anchors: dict[str, dict] = {}
    for d in dirs:
        for pid, info in read_anchors(DEST / d["dir"]).items():
            anchors.setdefault(pid, []).append(info)
    md += ["## 三、目标编号对应画面哪个靶标", "",
           "各段 `init_state.json` 的初始中心基本重合，说明 M1–M4 在本批 12 段里指的是**同一批物理靶标**，可跨段比较。", "",
           "| 目标 | 图像中心 x | 图像中心 y | 画面方位 | 各段 mm/px 范围 |",
           "|---|---:|---:|---|---|"]
    for pid in sorted(anchors):
        xs = [a["x"] for a in anchors[pid]]
        ys = [a["y"] for a in anchors[pid]]
        scales = [a["mm_per_px"] for a in anchors[pid] if a.get("mm_per_px")]
        pos = ("最左" if min(xs) < 500 else "中左" if min(xs) < 900 else "中右" if min(xs) < 1400 else "最右")
        scale_txt = f"{min(scales):.2f}~{max(scales):.2f}" if scales else "—"
        md.append(f"| {pid} | {sum(xs)/len(xs):.0f} | {sum(ys)/len(ys):.0f} | {pos} | {scale_txt} |")
    md += ["",
           "> `mm/px` 是每段独立估计的尺度，同一目标在不同段波动较大，所以**幅度只能同段内比较，不建议跨段比绝对值**。", ""]

    # ---- 按目标汇总 ----
    md += ["## 四、按目标汇总（哪些目标在哪些时间段给出有效主频）", "",
           "| 目标 | 有效条目 | 涉及段数 | 频率范围Hz | 有效频率所在源时间（频率Hz） |",
           "|---|---:|---:|---|---|"]
    for pid in sorted(anchors):
        items = [r for r in rows if r["pid"] == pid and r["valid"]]
        if not items:
            md.append(f"| {pid} | 0 | 0 | — | 无 |")
            continue
        freqs = [r["f1"] for r in items]
        vids = len({r["dir"] for r in items})
        tl = []
        for r in items:
            src = mmss(r["src_start_s"] + r["t0"]) if r["src_start_s"] is not None else f"{r['t0']:.0f}s"
            tl.append(f"{src}({r['f1']:.2f})")
        md.append(f"| {pid} | {len(items)} | {vids} | {min(freqs):.3f}~{max(freqs):.3f} | "
                  f"{'、'.join(tl)} |")
    md.append("")

    # ---- 逐视频明细 ----
    md += ["## 五、逐视频明细（每个时间窗 × 每个目标）", "",
           "`源时间` 由视频文件名起点 + 视频内偏移换算，便于回原录像核对。", ""]
    for d in dirs:
        md += [f"### {d['video']}", ""]
        md.append("| 视频内时间 | 源录像时间 | 目标 | dx 主频 | dx SNR | dy 主频 | dy SNR | 该窗有效主频 | 幅度mm dx/dy | 未过门（dx ｜ dy） |")
        md.append("|---|---|---|---:|---:|---:|---:|---|---:|---|")
        for (t0, t1) in d["wins"]:
            for pid in d["pids"]:
                node = agg.get((d["dir"], t0, t1, pid))
                if not node:
                    continue
                ax = node["axes"]
                cells = {}
                best = None
                for a in ("dx", "dy"):
                    r = ax.get(a)
                    if not r:
                        cells[a] = ("—", "")
                        continue
                    if r["valid"]:
                        cells[a] = (fmt_f(r["f1"]) + " ✓", f"{r['snr']:.0f}" if r["snr"] else "")
                        if best is None or (r["snr"] or 0) > (best["snr"] or 0):
                            best = r
                    else:
                        peak = fmt_f(r["peak"]) + " ✗" if r["peak"] is not None else "—"
                        cells[a] = (peak, f"{r['snr']:.0f}" if r["snr"] else "")
                src = mmss(node["src_start_s"] + t0) if node["src_start_s"] is not None else ""
                md.append(
                    f"| {round(t0)}–{round(t1)}s | {src} | {pid} | {cells['dx'][0]} | {cells['dx'][1]} | "
                    f"{cells['dy'][0]} | {cells['dy'][1]} | "
                    f"{best['axis'] + ' ' + fmt_f(best['f1']) + 'Hz' if best else '无'} | "
                    f"{amp_txt(ax)} | {reason_txt(ax)} |"
                )
        md.append("")

    # ---- 有效主频清单 ----
    md += ["## 六、有效主频清单（只列通过全部门控的，可直接引用）", "",
           "| 视频 | 源录像时间 | 视频内时间 | 目标 | 轴 | 主频Hz | SNR | 幅度mm |",
           "|---|---|---|---|---|---:|---:|---:|"]
    for d in dirs:
        for (t0, t1) in d["wins"]:
            for pid in d["pids"]:
                node = agg.get((d["dir"], t0, t1, pid))
                if not node:
                    continue
                for a in ("dx", "dy"):
                    r = node["axes"].get(a)
                    if not r or not r["valid"]:
                        continue
                    src = mmss(node["src_start_s"] + t0) if node["src_start_s"] is not None else ""
                    md.append(f"| {d['video']} | {src} | {round(t0)}–{round(t1)}s | {pid} | {a} | "
                              f"{fmt_f(r['f1'])} | {r['snr'] or 0:.0f} | {r['amp_mm'] or 0:.2f} |")
    md.append("")

    # ---- 读数提醒 ----
    md += ["## 七、读表注意", "",
           "1. **M1–M4 是持久 ID**，本批 12 段初始中心一致，可当作同一批靶标；跨不同拍摄批次时仍需重新用 `init_state.json` 核对，ID 只是运行内编号。",
           "2. **f1 有效 ≠ 结构真实振动**：静止靶标也可能因定位阶跃/量化产生谱峰并通过门控，需要通过标注视频目视复核该窗是否有肉眼可见运动。",
           "3. 幅度为 0.3Hz 高通+去趋势后峰峰值的一半；`cum_offset_mm` 是静态偏移，两者不同。",
           "4. 30s 窗是非重叠固定窗（`seg=int(t//30)`），同一段视频的窗不会滑动重叠，也不能跨段拼接。", ""]

    md_path = DEST / "batch_1202_detail.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"rows={len(rows)} axis-windows, valid={sum(1 for r in rows if r['valid'])}")
    print(f"-> {md_path}")
    print(f"-> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
