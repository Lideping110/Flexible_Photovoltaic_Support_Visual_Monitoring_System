# -*- coding: utf-8 -*-
"""靶标振动四门 + 两个视觉特有小门的公共实现（主链路 / 看板 / 界面三处同源）。

设计原则
--------
1. 复用 sensor_data/accelerometer/frequency_gate.py 的预处理与 Welch，不在本文件
   另写一套谱算法（与视觉标定件 calibrate_video_single.py 同口径）。
2. 门控是可选增强层：没有标定 JSON 时返回 legacy 口径（单段 FFT + SNR 门），
   现有主链路/看板行为不变；有标定 JSON 时才启用 G0/G1/G2/G3。
3. 判定域用 px（相机级本底），输出幅值仍用 mm（报警/物理量口径不变）。
   mm_per_px 只做换算，不参与门控阈值。
4. 丢帧率门与 ID 连续性门不依赖标定阈值，且必须用视觉链路自己的口径
   （与 calibrate_video_single.py 同源）：
   - 丢帧 = frame_id 缺失帧占比 < 5%；ts 间隔抖动只是处理耗时，仅诊断。
   - ID 切换 = raw_track_id 跳变 + continuous 缺失 < 5%；cum 一阶差分台阶
     是亚像素中心抖动/短时遮挡，不是 ID 切换，仅诊断。
   数据不足时标 SKIP 而非 FAIL。

门的定义（与 sensor/accelerometer 对齐，阈值来自标定 JSON 的 params）
---------------------------------------------------------------------
  G0 幅度门     去趋势后 RMS >= g0_rms_factor × noise_floor（px 域）
  G1 显著性门   带内 Welch 峰/中位数 >= g1_peak_ratio
  G2 稳定性门   四个子窗带内主频 CV <= g2_cv_max
  G3 频带门     max(g3_factor / 窗跨度, f1_min_hz) < f1 <= f1_max_hz
  丢帧率门      frame_id 缺失帧占比 < 5%（ts 抖动仅诊断）
  ID 连续性门   raw_track_id 不跳变 + continuous 缺失率 < 5%（cum 台阶仅诊断）

标定的 JSON 结构由 calibrate_video_single.py 产出（schema_version=1，params 键名
与 fg.DEFAULTS 一致）。加载时只取 params + fingerprint，指纹不一致给 warnings。
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ACCEL = os.path.normpath(os.path.join(_HERE, "..", "sensor_data", "accelerometer"))
if _ACCEL not in sys.path:
    sys.path.insert(0, _ACCEL)
import frequency_gate as fg  # noqa: E402

# 未标定时的固定口径（对应 sensor 生产基线，不作为判定、只作为"未启用"标记）
_LEGACY = {"snr": 5.0, "window_s": 30.0, "min_samples": 32, "min_span_s": 10.0}

DROP_MAX_PCT = 5.0          # 丢帧率门：frame_id 缺失帧占比上限（视觉链路）
ID_STEP_NSIG = 6.0          # ID 连续性门：cum 台阶诊断倍数（不参与判定）
_ID_BAD_RATE_MAX = 0.05     # ID 连续性门：continuous=False 占比上限
F1_MAX_HZ = 3.0             # G3 频率上限：高于此值只可能是谐波/伪峰，不用于索力


def load_gate_config(path: str | None) -> dict[str, Any] | None:
    """加载标定 JSON。空路径/文件不存在/格式错误 → None（保持 legacy 行为）。"""
    if not path:
        return None
    p = path if os.path.isabs(path) else os.path.normpath(os.path.join(_HERE, "..", path))
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if int(doc.get("schema_version", 0)) != 1:
        return None
    params = dict(doc.get("params") or {})
    bad = [k for k in params if k not in fg.DEFAULTS]
    if bad:
        params = {k: v for k, v in params.items() if k not in fg.DEFAULTS}
    return {
        "path": p,
        "params": params,
        "fingerprint": doc.get("fingerprint") or {},
        "verdict": ((doc.get("data_sufficiency") or {}).get("verdict") or ""),
        "cam_id": (doc.get("fingerprint") or {}).get("cam_id") or "",
    }


def check_fingerprint(cfg: dict[str, Any], fs: float, cam_id: str | None = None) -> list[str]:
    """运行期指纹校验：帧率/相机与标定不符时告警，不静默放行。"""
    if not cfg:
        return []
    fp = cfg.get("fingerprint") or {}
    w: list[str] = []
    rate = float(fp.get("rate_hz") or 0)
    if rate > 0 and abs(fs - rate) / rate > 0.05:
        w.append(f"采样率 {fs:.3f}Hz ≠ 标定 {rate:.3f}Hz（G0/G1/G2 阈值失效）")
    if cam_id and fp.get("cam_id") and str(cam_id) != str(fp["cam_id"]):
        w.append(f"相机 {cam_id} ≠ 标定相机 {fp['cam_id']}（mm_per_px/本底不适用）")
    if str(cfg.get("verdict") or "").upper() != "READY":
        w.append(f"标定充分性={cfg.get('verdict') or '未知'}，参数仅供参考，禁止作为正式判定")
    return w


def _band_peak(f, power, lo, hi):
    return fg._band_peak(f, power, lo, hi)


def window_amplitude_mm(y_mm, *, detrend=True, highpass_hz=0.3,
                        fs=None, t=None) -> float:
    """窗内振动幅值（mm）：去趋势/慢漂后的峰峰值一半。

    为什么不能用 max(abs(cum_*))：cum_* 是相对整段 session 首帧的累计位置，
    参考点不重置，跟踪中心的静态偏移会永久留在数值里（实测 M4 稳定在
    30mm，单帧整数像素跳变 150 次）。拿它做振幅报警会让每个窗必然超限。

    这里返回的是「窗内真正来回振动的幅度」，与 FFT 窗内预处理同口径：
      1) 去均值 + 线性去趋势（去掉累计偏移和线性漂移）
      2) 可选零相位高通（默认 0.3Hz，与标定 hp_cutoff 一致）
      3) 峰峰值/2（对正弦等于振幅；对白噪是保守估计）

    只依赖 numpy，不依赖标定 JSON，主链路与看板可共用。
    """
    x = np.asarray(y_mm, dtype=float)
    if x.size < 2:
        return 0.0
    if detrend:
        x = fg.detrend(x)
    if highpass_hz and highpass_hz > 0 and fs and fs > 0 and x.size >= 4:
        try:
            x = fg.highpass_filtfilt(x, float(highpass_hz), float(fs))
        except Exception:
            pass  # 高通失败时保留去趋势结果，不让报警链路整体崩掉
    if x.size < 2:
        return 0.0
    return float((np.max(x) - np.min(x)) / 2.0)


def _spectrum(t, y, p, noise_floor):
    """预处理器 + Welch + 峰提取。返回 (f, power, x, f1_raw, f1, ratio, med, rms)。"""
    fs = float(p.get("_source_fs") or (1.0 / float(np.median(np.diff(np.asarray(t, dtype=float))))))
    lo = max(0.0, float(p["f_lo"]))
    hi = min(float(p["f_hi"]), fs / 2.0 - 1e-6)
    nperseg = int(float(p["nperseg_s"]) * fs)
    # Small gaps use a regular source-time grid; missing-frame quality is still
    # assessed on ORIGINAL frame ids by _drop_gate, never on interpolated samples.
    t = np.asarray(t, dtype=float)
    size = int(round((t[-1] - t[0]) * fs)) + 1
    if size > max(10000, 2 * len(t)):
        return None  # Never interpolate across an outage or allocate an unbounded grid.
    grid = np.arange(size) / fs + t[0]
    y = np.interp(grid, t, np.asarray(y, dtype=float))
    x, n_spike = fg.preprocess_window(y, fs, p)
    rms = float(np.sqrt(np.mean(x * x)))
    wr = fg.welch_psd(x, fs, nperseg)
    if wr is None:
        return None
    f, power = wr
    f1_raw, ratio, med = _band_peak(f, power, lo, hi)
    i1 = int(np.argmin(np.abs(f - (f1_raw if f1_raw is not None else lo))))
    f1 = (fg.refine_logparabola(f, power, i1)
          if p.get("refine_f1", True) and f1_raw is not None else f1_raw)
    return {"f": f, "power": power, "x": x, "fs": fs, "lo": lo, "hi": hi,
            "nperseg": nperseg, "f1_raw": f1_raw, "f1": f1,
            "ratio": ratio, "med": med, "rms": rms, "n_spike": n_spike}


def _downsample(f, power, nb=200):
    if len(f) > nb:
        idx = np.linspace(0, len(f) - 1, nb).astype(int)
        return [round(float(v), 5) for v in f[idx]], [float(v) for v in power[idx]]
    return [round(float(v), 5) for v in f], [float(v) for v in power]


def evaluate_window(t, y_px, y_mm, snr_min, *, cfg=None, meta=None,
                    window_s=None, min_samples=None, min_span_s=None):
    """单窗六门判定。返回兼容 _segment_spectrum 的 dict + gates/reason 扩展。

    t/y_px/y_mm 为等长序列；y_px 用于 G0/G1/G2 判定，y_mm 只算出输出幅值。
    cfg=None → legacy：单段 FFT + snr 门，保持旧行为。
    meta 为 {"frame_id":[], "raw_track_id":[], "continuous":[]} 可选。
    """
    t = np.asarray(t, dtype=float)
    y_px = np.asarray(y_px, dtype=float)
    y_mm = np.asarray(y_mm, dtype=float)
    n = len(t)
    result = {"freq": [], "power": [], "f1_hz": None, "snr": None,
              "n": int(n), "dt": None, "gates": {}, "reason": "", "valid": False}
    if n < 4:
        result["reason"] = "样本不足"
        return result
    timing_basis = "input_timestamps"
    if meta and meta.get("frame_id") and meta.get("source_fps"):
        ids = np.asarray(meta["frame_id"], dtype=float)
        rate = float(meta["source_fps"])
        if len(ids) == len(t) and np.isfinite(rate) and rate > 0 and np.all(np.diff(ids) > 0):
            t = t[0] + (ids - ids[0]) / rate
            timing_basis = "source_frame_clock_cfr_assumed"
    result["time_basis"] = timing_basis
    dt = float(np.median(np.diff(t)))
    if dt <= 0 or not np.all(np.diff(t) > 0):
        result["reason"] = "时间戳异常"
        return result
    result["dt"] = dt
    span = float(t[-1] - t[0]) + dt
    gates: dict[str, Any] = {}

    if cfg is None:
        # ---- legacy：完全沿用旧 _segment_spectrum（保证无标定时零行为变化）----
        size = int(round((t[-1] - t[0]) / dt)) + 1
        if size > max(10000, 2 * len(t)):
            result["reason"] = "采样间断过大"
            return result
        grid = np.arange(size) * dt + t[0]
        regular_y = np.interp(grid, t, y_mm)
        z = regular_y - regular_y.mean()
        if np.max(np.abs(z)) < 1e-12:
            result["reason"] = "无交流振动能量"
            return result
        n = len(z)
        spec = np.abs(np.fft.rfft(z)) ** 2
        freqs = np.fft.rfftfreq(n, d=dt)
        if len(spec) < 3:
            result["reason"] = "谱长度不足"
            return result
        body = spec[1:]
        k = int(np.argmax(body)) + 1
        noise = float(np.median(body))
        snr = (float(spec[k]) / noise) if noise > 0 else float("inf")
        too_high = bool(float(freqs[k]) > F1_MAX_HZ)
        f1 = float(freqs[k]) if not (
            snr < float(snr_min) or freqs[k] <= 0 or too_high) else None
        fd, pd = ((freqs, spec) if len(freqs) <= 200 else
                  (freqs[np.linspace(0, len(freqs) - 1, 200).astype(int)],
                   spec[np.linspace(0, len(spec) - 1, 200).astype(int)]))
        why = "" if f1 is not None else (" 超%.1fHz上限" % F1_MAX_HZ if too_high else " 未达标")
        result.update({"freq": [float(x) for x in fd], "power": [float(x) for x in pd],
                       "f1_hz": f1, "snr": snr, "valid": f1 is not None,
                       "mode": "legacy",
                       "reason": "legacy(SNR>=%.1f)%s" % (snr_min, why)})
        return result

    # ---- 标定模式：px 域六门 ----
    ref_window = float((cfg.get("fingerprint") or {}).get("window_s") or window_s or 30)
    result["calibration_window_match"] = window_s is None or abs(float(window_s)-ref_window) < 1e-6
    p = dict(cfg["params"])
    if timing_basis == "source_frame_clock_cfr_assumed":
        p["_source_fs"] = rate
    min_n = int(min_samples if min_samples is not None else p.get("min_samples", 32))
    need = (float(min_span_s) if min_span_s is not None
            else float(p.get("min_span_s", 10.0)))
    if n < min_n or span < min(need, float(window_s or p.get("window_s", 30.0))) - 1e-9:
        result["reason"] = f"样本不足({n}<{min_n})或跨度不足({span:.1f}<{need:.1f})"
        gates["eligible"] = False
        result["gates"] = gates
        return result

    r = _spectrum(t, y_px, p, None)
    if r is None:
        result["reason"] = "Welch 无法计算"
        return result
    f, power, x, fs = r["f"], r["power"], r["x"], r["fs"]
    lo, hi = r["lo"], r["hi"]
    f1_raw, f1, ratio, med, rms = r["f1_raw"], r["f1"], r["ratio"], r["med"], r["rms"]

    nf = float(p.get("noise_floor_mg", 0.0)) or 0.0  # 键名沿用 fg，装 px 本底
    g0_thr = float(p.get("g0_rms_factor", 0.0)) * nf
    g0 = bool(nf > 0 and g0_thr > 0 and rms >= g0_thr)
    g1 = bool(ratio is not None and ratio >= float(p.get("g1_peak_ratio", 10.0)))

    # G2：四子窗带内验峰 CV（与 fg.analyze_window 的 band 模式同构）
    subs: list[float] = []
    nsub = fg.stability_subwindow_count(window_s or p.get("window_s", 30.0))
    band_frac = float(p.get("g2_band_frac", 0.3))
    sub_ratio = float(p.get("g2_sub_ratio", 5.0))
    for k in range(nsub):
        a, b = int(k * n / nsub), int((k + 1) * n / nsub)
        part = x[a:b]
        if len(part) < 8:
            continue
        sr = fg.welch_psd(part, fs, min(r["nperseg"], len(part)))
        if sr is None:
            continue
        sf, sp = sr
        if f1_raw is None:
            continue
        slo, shi = f1_raw * (1 - band_frac), f1_raw * (1 + band_frac)
        band = (sf >= slo) & (sf <= shi)
        if not band.any():
            continue
        smed = float(np.median(sp[(sf >= lo) & (sf <= hi)])) if np.any((sf >= lo) & (sf <= hi)) else 0.0
        i = int(np.argmax(np.where(band, sp, -np.inf)))
        if smed > 0 and float(sp[i]) >= sub_ratio * smed:
            subs.append(float(fg.refine_logparabola(sf, sp, i)))
    need_subs = max(2, min(int(p.get("g2_min_subs", 3)), nsub))
    cv = (float(np.std(subs) / np.mean(subs)) if len(subs) >= need_subs and np.mean(subs) > 0 else None)
    g2 = bool(cv is not None and cv <= float(p.get("g2_cv_max", 0.08)))

    g3_thr = max(float(p.get("g3_factor", 2.0)) / span, float(p.get("f1_min_hz", 0.0)))
    f1_max = float(p.get("f1_max_hz", F1_MAX_HZ))
    g3 = bool(f1 is not None and g3_thr < f1 <= f1_max)

    # 丢帧率门（数据不足则 SKIP）
    g_drop = _drop_gate(meta, t, dt)
    # ID 连续性门
    g_id = _id_gate(meta, y_px)

    gates.update({
        "eligible": True, "mode": "calibrated",
        "G0": {"pass": g0, "rms": round(rms, 4), "threshold": round(g0_thr, 4),
               "enabled": bool(nf > 0 and g0_thr > 0)},
        "G1": {"pass": g1, "ratio": round(float(ratio), 2) if ratio is not None else None,
               "threshold": float(p.get("g1_peak_ratio", 10.0))},
        "G2": {"pass": g2, "cv": round(cv, 5) if cv is not None else None,
               "threshold": float(p.get("g2_cv_max", 0.08)), "n_sub_valid": len(subs),
               "n_sub": nsub, "subwindow_s": span / nsub, "min_subs": need_subs},
        "G3": {"pass": g3, "f1": f1, "threshold": round(g3_thr, 5),
               "max": round(f1_max, 3)},
        "drop": g_drop, "id": g_id,
    })
    failed = [k for k in ("G0", "G1", "G2", "G3")
              if k in gates and gates[k].get("enabled", True) and not gates[k]["pass"]]
    for k in ("drop", "id"):
        if gates[k].get("status") == "FAIL":
            failed.append(k)
    valid = bool(not failed and f1 is not None)
    result.update({
        "freq": _downsample(f, power)[0], "power": _downsample(f, power)[1],
        # 主频未通过门控时不输出（与 legacy 的 f1=None 语义一致）
        "f1_hz": float(f1) if valid else None,
        "snr": float(ratio) if ratio is not None and np.isfinite(ratio) else None,
        # y_mm 在 spectrum/dashboard 调用链里实际传的是 px 域序列，
        # 直接写 max(abs(y_mm)) 会把像素当毫米上报。改为窗内去趋势后的
        # 真实振幅，并在调用方按 mm_per_px 换算（见 spectrum._finalize）。
        "max_amp_mm": round(window_amplitude_mm(y_mm), 3),
        "max_amp_domain": "same_as_input",
        "n_spike": r["n_spike"],
        "valid": valid, "gates": gates,
        "reason": ("未通过：" + "/".join(failed)) if failed else (
            "四门全过" if valid else "主频未提取"),
    })
    return result


def complex_mac(a, b):
    """Scale/overall-phase invariant similarity; not a physical mode certificate."""
    a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)
    den = float(np.vdot(a, a).real * np.vdot(b, b).real)
    return float(np.clip(abs(np.vdot(a, b))**2 / den, 0, 1)) if den > 0 else 0.0


class CandidateBranchTracker:
    """Diagnostic one-to-one links between adjacent complete windows only."""
    def __init__(self):
        self.previous = []
        self.previous_seg = None
        self.next_id = 1

    def update(self, joint, seg):
        current = joint.get("credible_vibration_candidates", [])
        if not joint.get("complete_window", True):
            self.previous, self.previous_seg = [], None
            return
        previous = self.previous if self.previous_seg == seg - 1 else []
        def vector(c):
            v = np.asarray(c["modal_vector"], dtype=float)
            return v[:, 0] + 1j*v[:, 1]
        from .target_branch import global_links
        links = global_links(previous, current)
        used_current, used_previous = set(), set()
        for i, j, mac, drift in links:
            if i in used_current or j in used_previous:
                continue
            c, old = current[i], previous[j]
            c.update(diagnostic_branch_id=old["diagnostic_branch_id"],
                     tracking_windows=old["tracking_windows"] + 1,
                     previous_window_mac=mac, previous_frequency_drift=drift)
            used_current.add(i)
            used_previous.add(j)
        for i, c in enumerate(current):
            if i not in used_current:
                c.update(diagnostic_branch_id=self.next_id, tracking_windows=1,
                         previous_window_mac=None, previous_frequency_drift=None)
                self.next_id += 1
        self.previous = [dict(c) for c in current]
        self.previous_seg = seg
        joint["branch_tracking"] = {"diagnostic_only": True, "mac_min": 0.9,
                                    "frequency_drift_max": 0.08,
                                    "adjacent_complete_windows_only": True}


def matched_subwindows(x, nsub, fs, f, vectors, singular, band, i, vector, p):
    """MAC-bounded local peaks; frequency eligibility uses protected interpolation."""
    mac_min = float(p.get('subwindow_mac_min', .8))
    ids = [i]
    for direction in (-1, 1):
        j = i + direction
        while 0 <= j < len(f) and band[j] and abs(f[j]/f[i]-1) <= .15:
            if max(complex_mac(vector, vectors[j, :, b]) for b in range(2)) < mac_min:
                break
            ids.append(j)
            j += direction
    df = f[1]-f[0]
    lower, upper = pair_frequency_bounds(p, fs)
    lo = max(lower, min(f[ids])-df/2, f[i]*.85)
    hi = min(upper, max(f[ids])+df/2, f[i]*1.15)
    stable, values = [], []
    for a, b in zip(np.array_split(x[0], nsub), np.array_split(x[1], nsub)):
        z = np.array([np.fft.rfft((v-v.mean())*np.hanning(len(v))) for v in (a, b)])
        sf = np.fft.rfftfreq(len(a), 1/fs)
        matrix = z[:, None, :]*np.conj(z[None, :, :])
        _, vec = np.linalg.eigh(np.moveaxis(matrix, -1, 0))
        power = np.abs(np.conj(vector) @ z)**2
        peaks = np.where((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:]))[0]+1
        choices = []
        for j in peaks:
            value = float(fg.refine_logparabola(sf, power, j))
            if not lo <= value <= hi:
                continue
            if complex_mac(vector, vec[j, :, -1]) < mac_min:
                continue
            if power[j] <= p['peak_ratio_min']*max(float(np.median(power)), 1e-20):
                continue
            choices.append((power[j], value))
        value = max(choices)[1] if choices else None
        values.append(value)
        if value is not None:
            stable.append(value)
    return stable, values, [float(lo), float(hi)]


def pair_frequency_bounds(params, fs):
    """None means no configured cutoff; sampling still bounds the spectrum."""
    lower = params.get('f_min_hz')
    upper = params.get('f_max_hz')
    return (0.0 if lower is None else float(lower),
            fs/2 if upper is None else min(float(upper), fs/2))


def evaluate_pair(low, high, params, window_s, *, complete=True):
    """Joint Welch/CSD candidate verification. Thresholds are provisional, not calibrated."""
    # NumPy-only Welch/CSD: identical segments/windows for auto and cross spectra.
    def csd(x, y, fs, nperseg, noverlap=None, window=None):
        nperseg = min(int(nperseg), len(x))
        step = nperseg - (nperseg//2 if noverlap is None else noverlap)
        taper = np.hanning(nperseg)
        scale = fs * np.sum(taper*taper)
        blocks = []
        for start in range(0, len(x)-nperseg+1, step):
            a, b = x[start:start+nperseg], y[start:start+nperseg]
            ax = np.fft.rfft((a-np.mean(a))*taper)
            bx = np.fft.rfft((b-np.mean(b))*taper)
            blocks.append(np.conj(ax)*bx/scale)
        power = np.mean(blocks, axis=0)
        power[1:-1 if nperseg % 2 == 0 else None] *= 2
        return np.fft.rfftfreq(nperseg, 1/fs), power
    def welch(x, **kw):
        f, power = csd(x, x, **kw)
        return f, power.real
    def find_peaks(x):
        return np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0]+1, {}
    p = params
    out = {"valid": False, "f1_hz": None, "static_valid": False,
           "offsets_mm": None, "reason": "paired_samples_missing", "candidates": [],
           "credible_vibration_candidates": [], "vibration_frequency_status": "unavailable",
           "calibration_status": p["calibration_status"], "freq": [], "power": [],
           "method": "fdd", "camera_motion_correction": "not_required_fixed_camera",
           "singular_values": [], "spectrum_kind": "unavailable",
           "frequency_status": "unavailable", "mode_status": "unconfirmed",
           "mode_verified": False, "selected_frequency_hz": None}
    out.update(static_window_inputs(low, high, p, window_s, complete))
    if any(s.get('identity_blocked') for side in (low, high) for s in side):
        out['reason'] = 'identity_unconfirmed'
        return out
    return _evaluate_dynamic_pair(low, high, p, window_s, complete, out, csd, welch, find_peaks)


def static_window_inputs(low, high, p, window_s, complete):
    out = {}
    # Static channels are independently qualified BEFORE joint-frequency gates.
    # A missing/bad cable must not freeze the other cable's valid static estimate.
    offsets, side_valid, static_inputs = [], [], []
    for samples in (low, high):
        rates_side = [s.get("source_fps") for s in samples]
        ids_side = [s.get("frame_id") for s in samples]
        identities = [s.get("raw_track_id") for s in samples]
        valid_meta = (bool(samples) and all(r is not None and np.isfinite(r) and r > 0
                     for r in rates_side) and np.allclose(rates_side, rates_side[0])
                     and all(i is not None for i in ids_side)
                     and len(set(ids_side)) == len(ids_side)
                     and all(i is not None for i in identities) and len(set(identities)) == 1)
        good_side = [s for s in samples if s.get("measurement_valid") is True
                     and s.get("continuous") is True and s.get("source") != "hold"
                     and s.get("dy_mm") is not None and np.isfinite(s["dy_mm"])]
        ok = False
        if valid_meta:
            expected_side = max(round(window_s*rates_side[0]), max(ids_side)-min(ids_side)+1)
            good_ids = sorted(s["frame_id"] for s in good_side)
            ok = (complete and not any(s.get('identity_blocked') for s in samples)
                  and len(good_side) >= p.get("min_static_samples", 32)
                  and len(good_side)/max(1, expected_side) >= p["min_valid_fraction"]
                  and np.max(np.diff(good_ids), initial=1) <= p["max_gap_frames"]+1)
        side_valid.append(bool(ok))
        offsets.append(float(np.mean([s["dy_mm"] for s in good_side])) if ok else None)
        info = {'load_anomaly': any(s.get('load_anomaly') or s.get('static_applicable') is False for s in samples)}
        if ok:
            ordered = sorted(good_side, key=lambda s: s['frame_id'])
            last = ordered[-1]
            info.update({k: last.get(k) for k in ('thermal_sample', 'zero_sag_mm', 'zero_basis', 'zero_temperature_c')})
            info['mixed_reference'] = any(any(s.get(k) != last.get(k) for k in
                ('capture_epoch', 'reference_frame_id', 'zero_sag_mm')) for s in good_side)
            values = [s['dy_mm'] for s in ordered]
            grid = np.interp(np.arange(good_ids[0], good_ids[-1]+1), good_ids, values)
            info.update(min_offset_mm=float(min(values)), amplitude_mm=float(window_amplitude_mm(grid, fs=rates_side[0])))
        static_inputs.append(info)
    return dict(offsets_mm=offsets, static_valid_sides=side_valid, static_valid=all(side_valid), static_inputs=static_inputs)


def _evaluate_dynamic_pair(low, high, p, window_s, complete, out, csd, welch, find_peaks):
    if not low or not high:
        return out
    rates = [s.get("source_fps") for s in low + high]
    if any(r is None or not np.isfinite(r) or r <= 0 for r in rates):
        out["reason"] = "source_fps_missing"
        return out
    fs = float(rates[0])
    if not np.allclose(rates, fs):
        out["reason"] = "source_fps_mismatch"
        return out
    maps = []
    for rows in (low, high):
        if any(s.get("frame_id") is None for s in rows):
            return out
        mapping = {int(s["frame_id"]): s for s in rows}
        raw = [s.get("raw_track_id") for s in rows]
        if len(mapping) != len(rows) or any(v is None for v in raw) or len(set(raw)) != 1:
            out["reason"] = "duplicate_frame_or_identity_change"
            return out
        maps.append(mapping)
    def good(s):
        return (s.get("measurement_valid") is True and s.get("continuous") is True
                and s.get("source") != "hold" and s.get("dy_mm") is not None
                and np.isfinite(s["dy_mm"]))
    ids = sorted(i for i in maps[0].keys() & maps[1].keys()
                 if good(maps[0][i]) and good(maps[1][i]))
    expected = max(int(round(window_s * fs)),
                   max(max(m) for m in maps)-min(min(m) for m in maps)+1)
    fraction = len(ids)/max(1, expected)
    out["paired_valid_fraction"] = fraction
    if (not complete or len(ids) < 32 or fraction < p["min_valid_fraction"]
            or np.max(np.diff(ids), initial=1) > p["max_gap_frames"]+1):
        out["reason"] = "incomplete_window_or_pair_quality"
        return out
    values = [np.array([m[i]["dy_mm"] for i in ids], dtype=float) for m in maps]
    # Keep independently qualified full-side means for static inversion.
    grid = np.arange(ids[0], ids[-1]+1)
    # One common grid only; no independent interpolation or held-point admission.
    x = [fg.preprocess_window(np.interp(grid, ids, v), fs,
         {"detrend": True, "despike": False, "hp_cutoff": 0.3})[0] for v in values]
    out["rms_mm"] = [float(np.sqrt(np.mean(v*v))) for v in x]
    out["amplitudes_mm"] = [float(np.ptp(v)/2) for v in x]
    amplitude_ok = min(out["rms_mm"]) >= p["min_rms_mm"]
    out["amplitude_quality"] = {"pass": amplitude_ok, "threshold_mm": p["min_rms_mm"]}
    nseg = min(int(p["nperseg_s"]*fs), len(grid))
    nsub = fg.stability_subwindow_count(window_s)
    need_subs = min(2, nsub)
    out.update(stability_subwindows=nsub, stability_subwindow_s=len(grid)/fs/nsub,
               stability_min_subs=need_subs, welch_segment_s=nseg/fs,
               subwindow_checks_enabled=p.get('subwindow_checks_enabled', True),
               same_phase_only=p.get('same_phase_only', False))
    if nseg < 8:
        return out
    kw = dict(fs=fs, nperseg=nseg, noverlap=nseg//2, window="hann")
    f, a = welch(x[0], **kw)
    _, b = welch(x[1], **kw)
    _, cross = csd(x[0], x[1], **kw)
    # Hermitian response spectral matrix. eigh gives ascending eigenvalues;
    # for a PSD matrix these are its singular values. Retain BOTH branches.
    matrix = np.zeros((len(f), 2, 2), dtype=complex)
    matrix[:, 0, 0], matrix[:, 1, 1] = a, b
    matrix[:, 0, 1], matrix[:, 1, 0] = np.conj(cross), cross
    eigenvalues, vectors = np.linalg.eigh(matrix)
    singular = np.maximum(eigenvalues[:, ::-1], 0.0)
    vectors = vectors[:, :, ::-1]
    out.update(freq=f.tolist(), power=singular[:, 0].tolist(),
               singular_values=singular.T.tolist(), spectrum_kind="fdd_singular_value")
    lower, upper = pair_frequency_bounds(p, fs)
    band = (f > 0) & (f >= lower) & (f < fs/2) & (f <= upper)
    out['search_frequency_bounds_hz'] = [lower, upper]
    out['fixed_frequency_limits_enabled'] = any(p.get(k) is not None for k in ('f_min_hz', 'f_max_hz'))
    noise_band = (f >= 0.3) & (f < fs*0.47)
    floors = [max(float(np.median(v[noise_band])), 1e-20) for v in (a,b)]
    accepted = []
    for branch in range(2):
        spectrum = singular[:, branch]
        peaks, _ = find_peaks(spectrum)
        for i in peaks:
            if not band[i] or spectrum[i] <= 1e-20:
                continue
            vector = vectors[i, :, branch]
            vector = vector * np.exp(-1j*np.angle(vector[0]))
            phase = abs(float(np.angle(vector[1], deg=True)))
            kind = ("same_phase" if phase <= p["phase_max_deg"] else
                    "opposite_phase" if phase >= 180-p["phase_max_deg"] else "mixed")
            coherence = float(np.clip(abs(cross[i])**2/max(a[i]*b[i], 1e-30),0,1))
            ratios = [float(a[i]/floors[0]), float(b[i]/floors[1])]
            # Require energy on this FDD branch as well as both measurement channels.
            branch_ratio = float(spectrum[i]/max(float(np.median(spectrum[noise_band])),1e-20))
            significant = min(ratios+[branch_ratio]) >= p["peak_ratio_min"]
            subwindow_checks = p.get('subwindow_checks_enabled', True)
            stable, sub_freqs, mac_band = [], [], None
            if subwindow_checks:
                stable, sub_freqs, mac_band = matched_subwindows(
                    x, nsub, fs, f, vectors, singular, band, i, vector, p)
            cv = float(np.std(stable)/np.mean(stable)) if len(stable)>=need_subs else None
            refined = float(fg.refine_logparabola(f, spectrum, i))
            failures = []
            if not amplitude_ok: failures.append("amplitude_floor")
            if not (0 < refined < fs/2 and lower <= refined <= upper): failures.append("frequency_band")
            if not significant: failures.append("peak_significance")
            if coherence < p["coherence_min"]: failures.append("coherence")
            if p.get('same_phase_only', False) and kind != 'same_phase':
                failures.append('not_same_phase')
            if subwindow_checks:
                if cv is None: failures.append("insufficient_stable_subwindows")
                elif cv > p["stability_cv_max"]: failures.append("frequency_instability")
            candidate = dict(mac_band_hz=mac_band, subwindow_mac_min=float(p.get('subwindow_mac_min', .8)),
                peak_power=float(spectrum[i]),
                f_hz=refined, fdd_branch=branch+1, mode_kind=kind,
                modal_vector=[[float(v.real),float(v.imag)] for v in vector],
                coherence=coherence, phase_deg=phase,
                amplitude_ratio=float(np.sqrt(max(a[i],b[i])/max(min(a[i],b[i]),1e-30))),
                amplitude_ratio_is_gate=False, channel_peak_ratios=ratios,
                branch_peak_ratio=branch_ratio, stability_cv=cv, sub_freqs=sub_freqs,
                failures=failures, accepted=not failures)
            neighbours = [j for j in (i-1, i+1) if 0 <= j < len(f) and band[j]]
            neighbour_macs = [complex_mac(vector, vectors[j, :, branch]) for j in neighbours]
            candidate.update(
                peak_bin_hz=float(f[i]),
                neighbourhood_mac=[{"f_hz": float(f[j]), "mac": mac}
                                   for j, mac in zip(neighbours, neighbour_macs)],
                neighbourhood_mac_min=min(neighbour_macs) if neighbour_macs else None,
                singular_value_ratio=float(singular[i, 0]/max(singular[i, 1], 1e-30)),
                phase_classification_basis="provisional_phase_threshold",
                vibration_credible=not failures,
                physical_mode_verified=False)
            out["candidates"].append(candidate)
            if candidate["vibration_credible"]:
                out["credible_vibration_candidates"].append(dict(candidate))
            if not failures:
                accepted.append(candidate)
    # Degenerate branches may describe the same peak. Merge only within half a bin;
    # separated credible peaks remain ambiguous without a verified modal reference.
    unique = []
    for candidate in sorted(accepted, key=lambda c:c["f_hz"]):
        if not unique or abs(candidate["f_hz"]-unique[-1]["f_hz"]) > fs/nseg/2:
            unique.append(candidate)
    out["vibration_frequency_status"] = (
        "credible_candidates_available" if out["credible_vibration_candidates"] else "unavailable")
    out["frequency_status"] = "candidates_available" if out["candidates"] else "unavailable"
    if len(unique) == 1:
        selected = unique[0]
        out.update(valid=True, f1_hz=selected["f_hz"], selected_frequency_hz=selected["f_hz"],
                   selected_modal_vector=selected["modal_vector"],
                   selected_phase_deg=selected["phase_deg"],
                   selected_phase_kind=selected["mode_kind"],
                   mode_status="response_branch_order_unconfirmed", frequency_status="credible_joint",
                   reason="fdd_joint_candidate")
    else:
        out["reason"] = ("ambiguous_joint_peaks" if unique else
                         "below_provisional_amplitude_floor" if not amplitude_ok else
                         "no_credible_joint_peak")
    return out


def _drop_gate(meta, t, dt):
    """丢帧率门：frame_id 缺失帧占比。视觉链路「检测成功才记录」，ts 间隔
    受推理/解码/落盘耗时抖动（实测 0.013~0.068s，中位 0.050s），不能沿用
    传感器 ADC 的「ts 间隔偏离>25%=丢帧」口径——那会把 25% 正常抖动误判
    成丢帧，也会把 1 帧短时丢失（跳号=1）整窗作废。校准脚本同口径。"""
    out = {"status": "SKIP", "reason": "无 frame_id 元数据"}
    if not meta or not meta.get("frame_id") or len(meta["frame_id"]) < 4:
        return out
    fid = np.asarray(meta["frame_id"], dtype=np.int64)
    gaps = np.diff(fid)
    span = int(fid[-1] - fid[0]) + 1 if len(fid) else 0
    lost = int(np.sum(np.maximum(gaps - 1, 0)))
    pct = round(100.0 * lost / max(span, 1), 3)
    jump = int(np.sum(gaps > 1))
    uneven = np.diff(np.asarray(t, dtype=float))
    jitter = int(np.sum(uneven > 1.25 * dt)) if dt > 0 else 0
    jitter_pct = round(100.0 * jitter / max(len(uneven), 1), 3)
    ok = pct < DROP_MAX_PCT
    out.update({"status": "PASS" if ok else "FAIL", "frame_lost": lost,
                "frame_span": span, "frame_loss_pct": pct,
                "jump_events": jump, "ts_jitter_pct": jitter_pct,
                "dt_s": round(dt, 5),
                "reason": (f"frame_id 缺失{lost}/{span}={pct}%/{DROP_MAX_PCT}% "
                           f"跳号{jump}；ts抖动{jitter_pct}%仅诊断")})
    return out


def _id_gate(meta, y_px):
    """ID 连续性门：raw_track_id 跳变 + continuous 缺失率。cum 一阶差分
    台阶是亚像素中心抖动/短时遮挡（实测全程 raw_track_id 0 次跳变却有
    5% 台阶），沿用传感器「台阶=ID 跳变」口径会误杀绝大多数窗；台阶
    保留为诊断字段，不参与判定。校准脚本同口径。"""
    out = {"status": "SKIP", "reason": "无 ID 元数据"}
    if not meta or not meta.get("raw_track_id") or len(meta["raw_track_id"]) < 4:
        return out
    raw = np.asarray(meta["raw_track_id"])
    switches = int(np.sum(raw[1:] != raw[:-1]))
    dd = np.diff(np.asarray(y_px, dtype=float))
    mad = float(np.median(np.abs(dd - np.median(dd))))
    sigma = 1.4826 * mad
    steps = int(np.sum(np.abs(dd) > ID_STEP_NSIG * sigma)) if sigma > 0 else 0
    cont = meta.get("continuous")
    bad_rate = 0.0
    if cont and len(cont) >= 4:
        bad_rate = float(np.sum(~np.asarray(cont, dtype=bool)) / len(cont))
    ok = switches == 0 and bad_rate < _ID_BAD_RATE_MAX
    out.update({"status": "PASS" if ok else "FAIL", "raw_switches": switches,
                "cum_steps": steps,
                "continuous_bad_rate": round(bad_rate, 4),
                "reason": (f"raw跳变{switches} 断续{bad_rate*100:.1f}%/"
                           f"{_ID_BAD_RATE_MAX*100:.0f}%（cum台阶{steps}仅诊断）")})
    return out
