"""Shared, explicitly model-based cable force estimates (N internally, kN output).

Frequency validity is not mode-shape certification. Static fallback assumes unchanged
loading and supports; the provisional initial sag/force pair is an empirical anchor.
"""
from pathlib import Path
import math

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "cable_force.yaml"


def load_force_config(path=None):
    path = Path(path) if path else CONFIG_PATH
    if not path.is_absolute():
        path = CONFIG_PATH.parent / path
    with path.open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    spans = doc.get("structure", {}).get("spans") or []
    runtime = doc.get("runtime_model") or {}
    p = {
        "enabled": bool(doc.get("enabled", False)),
        "paired_spans": doc.get("paired_spans", []),
        "paired_model": doc.get("paired_model", {}),
        "L_m": float(spans[0]["L"]),
        "mu_kg_m": float(doc["derived"]["mu_eff_kg_per_m"]),
        "initial_force_kN": float(runtime["initial_force_kN"]),
        "initial_sag_mm": float(runtime["initial_sag_mm"]),
        "movement_deadband_mm": float(runtime.get("movement_deadband_mm", 0.5)),
        "min_valid_fraction": float(runtime.get("min_valid_fraction", 0.95)),
        "min_static_samples": int(runtime.get("min_static_samples", 32)),
        "mode_verified": bool(runtime.get("mode_verified", False)),
        "initial_sag_source": runtime.get("initial_sag_source", "provisional"),
        "config_path": str(path),
    }
    for key in ("L_m", "mu_kg_m", "initial_force_kN", "initial_sag_mm"):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"cable_force: {key} must be positive and finite")
    if not 0 < p["min_valid_fraction"] <= 1 or p["min_static_samples"] < 2:
        raise ValueError("cable_force: invalid static quality limits")
    if p["movement_deadband_mm"] < 0:
        raise ValueError("cable_force: negative movement deadband")
    if p["paired_spans"]:
        joint = p["paired_model"]
        for key in ("mu_total_kg_m", "initial_force_kN", "initial_sag_mm",
                    "min_rms_mm", "peak_ratio_min", "f_min_hz", "f_max_hz",
                    "nperseg_s", "stability_cv_max", "asymmetry_warning_mm"):
            if not math.isfinite(float(joint[key])) or float(joint[key]) <= 0:
                raise ValueError(f"paired_model: {key} must be positive and finite")
        if not (0 < joint["coherence_min"] <= 1
                and 0 < joint["min_valid_fraction"] <= 1
                and 0 <= joint["phase_max_deg"] < 90
                and joint["amplitude_ratio_max"] >= 1
                and joint["static_deadband_mm"] >= 0
                and joint["f_min_hz"] < joint["f_max_hz"]
                and isinstance(joint["max_gap_frames"], int)
                and joint["max_gap_frames"] >= 0):
            raise ValueError("paired_model: invalid joint gate limits")
        seen_ids, seen_markers = set(), set()
        for span in p["paired_spans"]:
            if (span["id"] in seen_ids or span["low"] == span["high"]
                    or {span["low"], span["high"]} & seen_markers
                    or not math.isfinite(float(span["L_m"])) or span["L_m"] <= 0):
                raise ValueError("paired_spans: duplicate identity/marker or invalid length")
            seen_ids.add(span["id"])
            seen_markers.update((span["low"], span["high"]))
    return p


def frequency_force_kN(f1_hz, L_m, mu_kg_m):
    f, L, mu = map(float, (f1_hz, L_m, mu_kg_m))
    if not all(math.isfinite(v) and v > 0 for v in (f, L, mu)):
        raise ValueError("frequency, span and effective mass must be positive and finite")
    return 4.0 * mu * L * L * f * f / 1000.0


class PairedForceEstimator:
    """Per-span estimate; empirical sag is NOT a static tension inversion."""

    def __init__(self, params, span):
        self.p = dict(params["paired_model"])
        self.span = span
        self.enabled = params["enabled"]
        self.force = float(self.p["initial_force_kN"])
        self.previous = None
        self.updated_at = None
        self.origin = "initial_assumed"

    def update(self, joint, t1):
        p = self.p
        offsets = joint.get("offsets_mm")
        source, reason = "held", joint.get("reason", "unavailable")
        previous_source = self.origin
        if not self.enabled:
            return {"cable_force_kN": None, "force_source": "disabled"}
        if joint.get("valid"):
            self.force = frequency_force_kN(joint["f1_hz"], self.span["L_m"], p["mu_total_kg_m"])
            source, reason = "frequency_model", "joint_same_phase_model_not_certified"
        elif offsets is not None and joint.get("static_valid"):
            previous = self.previous if self.previous is not None else [0.0, 0.0]
            if any(d - old > p["static_deadband_mm"] and d > 0
                   for d, old in zip(offsets, previous)):
                sag = p["initial_sag_mm"]
                candidate = sum(p["initial_force_kN"] / 2 * sag / (sag + max(0.0, d))
                                for d in offsets)
                # A recovery must not restore force through the empirical fallback.
                # First switch from frequency uses the original empirical anchor;
                # its discontinuity is explicitly identified, not a measured drop.
                self.force = min(self.force, candidate) if self.origin == "sag_model" else candidate
                source, reason = "sag_model", "empirical_fixed_anchor_not_static_inversion"
            else:
                reason = "rising_or_unchanged_hold"
        if offsets is not None and joint.get("static_valid"):
            self.previous = list(offsets)
        if source != "held":
            self.updated_at, self.origin = float(t1), source
        diff = offsets[0] - offsets[1] if offsets is not None else None
        return {
            "cable_force_kN": round(self.force, 6), "force_source": source,
            "force_reason": reason, "force_origin_source": self.origin,
            "force_held": source == "held", "force_updated_at": self.updated_at,
            "force_age_s": None if self.updated_at is None else max(0.0, t1-self.updated_at),
            "force_source_changed": source != "held" and source != previous_source,
            "force_model_estimate": True, "mode_verified": False,
            "parameters_status": p["parameters_status"],
            "initial_force_kN": p["initial_force_kN"], "initial_sag_mm": p["initial_sag_mm"],
            "low_offset_mm": None if offsets is None else offsets[0],
            "high_offset_mm": None if offsets is None else offsets[1],
            "differential_offset_mm": diff,
            "asymmetry_warning": diff is not None and abs(diff) > p["asymmetry_warning_mm"],
            "deflection_mm": None if offsets is None else sum(max(0, d) for d in offsets)/2,
            "placeholder": False,
        }


class ForceEstimator:
    """One instance per physical target; all sag updates use the fixed initial anchor."""

    def __init__(self, params):
        self.p = dict(params)
        self.force = float(params["initial_force_kN"])
        self.previous_offset = 0.0
        self.updated_at = None
        self.last_source = "initial_assumed"

    def update(self, f1_hz, samples, t1, *, allow_static=True):
        p = self.p
        good = [float(s["dy_mm"]) for s in samples
                if s.get("dy_mm") is not None and np.isfinite(s["dy_mm"])
                and s.get("measurement_valid", True)
                and s.get("continuous", True) and s.get("source") != "hold"]
        ids = [s.get("frame_id") for s in samples]
        expected = len(samples)
        if ids and all(v is not None for v in ids):
            expected = max(expected, int(max(ids) - min(ids) + 1))
        fraction = len(good) / max(expected, 1)
        mean = float(np.mean(good)) if good else None
        static_ok = (allow_static and len(good) >= p["min_static_samples"]
                     and fraction >= p["min_valid_fraction"])
        offset = mean if static_ok else None
        source, reason = "held", "no_valid_frequency_or_static_measurement"
        if not p.get("enabled", True):
            return {"cable_force_kN": None, "deflection_mm": None,
                    "force_source": "disabled", "placeholder": False}
        if f1_hz is not None and math.isfinite(float(f1_hz)) and float(f1_hz) > 0:
            self.force = frequency_force_kN(f1_hz, p["L_m"], p["mu_kg_m"])
            source, reason = "frequency_model", "valid_frequency_mode_not_certified"
            self.updated_at = float(t1)
        elif static_ok:
            deadband = p["movement_deadband_mm"]
            movement = mean - self.previous_offset
            # Compare against previous window, but compute against the ORIGINAL anchor.
            if movement > deadband and mean > 0:
                self.force = (p["initial_force_kN"] * p["initial_sag_mm"]
                              / (p["initial_sag_mm"] + mean))
                source, reason = "sag_model", "fixed_initial_anchor_unchanged_load_assumption"
                self.updated_at = float(t1)
            else:
                reason = "rising_hold" if movement < -deadband else "no_significant_descent_hold"
        if static_ok:
            self.previous_offset = mean
        if source != "held":
            self.last_source = source
        return {
            "cable_force_kN": round(self.force, 6),
            "cable_force_n": round(self.force * 1000, 3),
            "cable_force_idx": round(100 * self.force / p["initial_force_kN"], 4),
            "deflection_mm": round(max(0.0, offset), 6) if offset is not None else None,
            "signed_offset_mm": round(offset, 6) if offset is not None else None,
            "static_valid": bool(static_ok), "static_valid_fraction": round(fraction, 6),
            "force_source": source, "force_origin_source": self.last_source,
            "force_reason": reason, "force_held": source == "held",
            "force_updated_at": self.updated_at,
            "force_age_s": (round(max(0.0, float(t1) - self.updated_at), 3)
                            if self.updated_at is not None else None),
            "force_model_estimate": True, "mode_verified": p.get("mode_verified", False),
            "initial_force_kN": p["initial_force_kN"], "initial_sag_mm": p["initial_sag_mm"],
            "initial_sag_source": p.get("initial_sag_source", "provisional"),
            "deflection_basis": "window_mean_relative_to_persisted_initial_frame",
            "placeholder": False, "cable_force_placeholder": False,
            "deflection_placeholder": False,
        }
