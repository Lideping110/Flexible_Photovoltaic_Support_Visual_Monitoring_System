"""Shared, explicitly model-based cable force estimates (N internally, kN output).

Frequency validity is not mode-shape certification. Frequency and per-cable static
inversion maintain independent states; static inversion assumes constant load/supports.
"""
from pathlib import Path
import math

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "cable_force.yaml"


def _bisect(fn, lo, hi):
    """Bracketed root; reject invalid/unbracketed physical states."""
    a, b = fn(lo), fn(hi)
    if not all(math.isfinite(v) for v in (a, b)) or a*b > 0:
        raise ValueError("static model: root not bracketed")
    for _ in range(160):
        mid = (lo+hi)/2
        v = fn(mid)
        if a*v <= 0:
            hi = mid
        else:
            lo, a = mid, v
    return (lo+hi)/2


class CableStatics:
    """Equal-height elastic cable, total weight fixed at mass/m * horizontal span.

    elastic_catenary: vertical load uniform in natural material coordinate.
    shallow_parabola: second-order shallow-cable approximation of the same model.
    Runtime inverse eliminates natural length using measured sag and fixed span;
    the initial natural length is NOT imposed on an independently observed new sag.
    """
    def __init__(self, config, L_m):
        self.model = config["model"]
        if self.model not in ("elastic_catenary", "shallow_parabola"):
            raise ValueError("static_model.model must be elastic_catenary or shallow_parabola")
        self.L = float(L_m)
        keys = ("bare_mass_kg_m", "added_mass_kg_m", "E_MPa", "area_mm2",
                "bare_horizontal_force_kN", "gravity_m_s2")
        values = [float(config[k]) for k in keys]
        if not all(math.isfinite(v) and v > 0 for v in [self.L]+values):
            raise ValueError("static_model: all physical parameters must be positive and finite")
        bare, added, E, A, H0, g = values
        self.EA = E*A
        self.mu = bare+added
        self.W = self.mu*self.L*g
        self.deadband = float(config.get("deadband_mm", 5))
        if not math.isfinite(self.deadband) or self.deadband < 0:
            raise ValueError("static_model: invalid deadband")
        H0 *= 1000
        W0 = bare*self.L*g
        natural = self.L/self._coefficients(H0, W0)[0]
        H1 = _bisect(lambda H: natural*self._coefficients(H, self.W)[0]-self.L,
                     H0, max(H0*100, self.EA))
        self.initial = dict(model=self.model, EA_N=self.EA, natural_length_m=natural,
                            mass_basis="kg_per_horizontal_m_total_weight_fixed",
                            bare=self._state(H0, W0, natural),
                            installed=self._state(H1, self.W, natural))

    def _coefficients(self, H, W):
        V = W/2
        end = math.hypot(H, V)
        if self.model == "elastic_catenary":
            horizontal = 2*H/W*math.asinh(V/H)+H/self.EA
            sag = V*V/(end+H)/W+W/(8*self.EA)
            mean = .5*end+H*H/W*math.asinh(V/H)
        else:
            horizontal = 1-W*W/(24*H*H)+H/self.EA
            sag = W/(8*H)+W/(8*self.EA)
            mean = H+W*W/(24*H)
        return horizontal, sag, mean

    def _state(self, H, W, natural):
        _, sag, mean = self._coefficients(H, W)
        return dict(horizontal_force_kN=H/1000, end_force_kN=math.hypot(H, W/2)/1000,
                    support_vertical_kN=W/2000, sag_mm=natural*sag*1000,
                    arc_length_m=natural*(1+mean/self.EA))

    def invert_sag(self, sag_mm):
        d = float(sag_mm)/1000
        if not math.isfinite(d) or d <= 0:
            raise ValueError("static model: absolute sag must be positive and finite")
        # Limit both models to shallow geometry and <=5% axial strain.
        if d/self.L > .1:
            raise ValueError("static model: sag/span outside validated model domain")
        lo = self.W/2
        hi = .05*self.EA
        def residual(H):
            horizontal, sag, _ = self._coefficients(H, self.W)
            return self.L*sag/horizontal-d
        H = _bisect(residual, lo, hi)
        natural = self.L/self._coefficients(H, self.W)[0]
        result = self._state(H, self.W, natural)
        result["inferred_natural_length_m"] = natural
        return result


class SagForceState:
    """Deadband relative to last accepted update, independently for each cable."""
    def __init__(self, model):
        self.model = model
        self.force = model.initial["installed"]["horizontal_force_kN"]
        self.offset = 0.0
        self.updated_at = None

    def update(self, offset, valid, t1):
        held, reason = True, "invalid_static_measurement"
        absolute = None
        if valid and offset is not None and math.isfinite(float(offset)):
            offset = float(offset)
            absolute = self.model.initial["installed"]["sag_mm"]+offset
            if absolute <= 0:
                reason = "nonpositive_absolute_sag"
            elif abs(offset-self.offset) <= self.model.deadband:
                reason = "within_deadband"
            else:
                try:
                    result = self.model.invert_sag(absolute)
                except ValueError:
                    reason = "outside_static_model_domain"
                else:
                    self.force = result["horizontal_force_kN"]
                    self.offset, self.updated_at = offset, float(t1)
                    held, reason = False, "static_inversion"
        return dict(cable_force_kN=round(self.force, 6), held=held, reason=reason,
                    static_valid=bool(valid), offset_mm=offset, absolute_sag_mm=absolute,
                    accepted_offset_mm=self.offset, updated_at=self.updated_at,
                    age_s=None if self.updated_at is None else max(0., t1-self.updated_at),
                    source="initial_theoretical" if self.updated_at is None else "sag_model",
                    model=self.model.model)


def load_force_config(path=None):
    path = Path(path) if path else CONFIG_PATH
    if not path.is_absolute():
        path = CONFIG_PATH.parent / path
    with path.open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    spans = doc.get("structure", {}).get("spans") or []
    runtime = doc.get("runtime_model") or {}
    static = doc["static_model"]
    model = CableStatics(static, float(spans[0]["L"]))
    p = {
        "enabled": bool(doc.get("enabled", False)),
        "paired_spans": doc.get("paired_spans", []),
        "paired_model": doc.get("paired_model", {}),
        "L_m": float(spans[0]["L"]),
        "mu_kg_m": model.mu,
        "initial_force_kN": model.initial["installed"]["horizontal_force_kN"],
        "initial_sag_mm": model.initial["installed"]["sag_mm"],
        "movement_deadband_mm": float(runtime.get("movement_deadband_mm", 0.5)),
        "min_valid_fraction": float(runtime.get("min_valid_fraction", 0.95)),
        "min_static_samples": int(runtime.get("min_static_samples", 32)),
        "mode_verified": bool(runtime.get("mode_verified", False)),
        "initial_sag_source": runtime.get("initial_sag_source", "provisional"),
        "config_path": str(path),
    }
    p["static_model"] = static
    p.update(mu_kg_m=model.mu,
             initial_force_kN=model.initial["installed"]["horizontal_force_kN"],
             initial_sag_mm=model.initial["installed"]["sag_mm"],
             movement_deadband_mm=model.deadband,
             initial_sag_source="installed_static_model", static_initial=model.initial)
    p["paired_model"].update(mu_total_kg_m=2*model.mu,
        initial_force_kN=2*p["initial_force_kN"], initial_sag_mm=p["initial_sag_mm"],
        static_deadband_mm=model.deadband, min_static_samples=p["min_static_samples"])
    for span in p["paired_spans"]:
        span["static_initial"] = CableStatics(static, span["L_m"]).initial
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
        count = joint.get("confirmation_windows", 2)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("paired_model: confirmation_windows must be a positive integer")
        for key, default in (("subwindow_mac_min", .8), ("tracking_frequency_tolerance", .08),
                             ("reference_frequency_tolerance", .2), ("reference_mac_min", .9)):
            value = float(joint.get(key, default))
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"paired_model: invalid {key}")
        seen_ids, seen_markers = set(), set()
        for span in p["paired_spans"]:
            if (span["id"] in seen_ids or span["low"] == span["high"]
                    or {span["low"], span["high"]} & seen_markers
                    or not math.isfinite(float(span["L_m"])) or span["L_m"] <= 0):
                raise ValueError("paired_spans: duplicate identity/marker or invalid length")
            reference = span.get("modal_reference")
            if reference is not None:
                vector = np.asarray(reference.get("vector", []), dtype=float)
                frequency = float(reference.get("f1_hz", 0))
                if (vector.shape != (2, 2) or not np.all(np.isfinite(vector))
                        or np.sum(vector*vector) <= 0 or not math.isfinite(frequency) or frequency <= 0
                        or not isinstance(reference.get("verified"), bool)):
                    raise ValueError("paired_spans: invalid modal_reference (2x2 real/imag vector required)")
            seen_ids.add(span["id"])
            seen_markers.update((span["low"], span["high"]))
    return p


def frequency_force_kN(f1_hz, L_m, mu_kg_m):
    f, L, mu = map(float, (f1_hz, L_m, mu_kg_m))
    if not all(math.isfinite(v) and v > 0 for v in (f, L, mu)):
        raise ValueError("frequency, span and effective mass must be positive and finite")
    return 4.0 * mu * L * L * f * f / 1000.0


class PairedForceEstimator:
    """Per-span frequency force plus two independent static-inversion states."""

    def __init__(self, params, span):
        self.p = dict(params["paired_model"])
        self.span = span
        self.enabled = params["enabled"]
        self.static = CableStatics(params["static_model"], span["L_m"])
        self.p.update(initial_force_kN=2*self.static.initial["installed"]["horizontal_force_kN"],
                      initial_sag_mm=self.static.initial["installed"]["sag_mm"])
        self.sag_states = {pid: SagForceState(self.static) for pid in (span["low"], span["high"])}
        self.force = float(self.p["initial_force_kN"])
        self.previous = None
        self.updated_at = None
        self.origin = "initial_theoretical"
        self.previous_candidate = None
        self.reference_frequency = None
        self.confirmation_count = 0

    def update(self, joint, t1):
        p = self.p
        offsets = joint.get("offsets_mm")
        source, reason = "held", joint.get("reason", "unavailable")
        previous_source = self.origin
        if not self.enabled:
            return {"cable_force_kN": None, "force_source": "disabled"}
        f = (joint.get('target_frequency_hz', joint.get('f1_hz'))
             if joint.get('valid') else None)
        candidate_force = (frequency_force_kN(f, self.span["L_m"], p["mu_total_kg_m"])
                           if f is not None else None)
        vector = joint.get("selected_modal_vector")
        reference = self.span.get("modal_reference") or {}
        reference_vector = reference.get("vector")
        mac = None
        if vector is not None and reference_vector is not None:
            a = np.asarray(vector, dtype=float)
            a = a[:, 0] + 1j*a[:, 1]
            b = np.asarray(reference_vector, dtype=float)
            b = b[:, 0] + 1j*b[:, 1]
            denominator = float(np.vdot(a,a).real*np.vdot(b,b).real)
            mac = float(abs(np.vdot(a,b))**2/denominator) if denominator > 0 else None
        mode_verified = bool(reference.get("verified") is True and reference.get("f1_hz")
            and f is not None and mac is not None and mac >= p.get("reference_mac_min", 0.9)
            and abs(f/float(reference["f1_hz"])-1) <= p.get("reference_frequency_tolerance", 0.2))
        eligible = f is not None and (mode_verified or not p.get("require_verified_mode", True))
        if eligible:
            close = (self.previous_candidate is not None and
                     abs(f/self.previous_candidate-1) <= p.get("tracking_frequency_tolerance", 0.08))
            self.confirmation_count = self.confirmation_count+1 if close else 1
            self.previous_candidate = f
            if self.confirmation_count >= p.get("confirmation_windows", 2):
                self.force = candidate_force
                source, reason = "frequency_model", ("verified_reference_frequency_model" if mode_verified
                    else "provisional_frequency_model_order_unconfirmed")
                if self.reference_frequency is None:
                    self.reference_frequency = f
            else:
                reason = "awaiting_consecutive_frequency_confirmation"
        else:
            self.previous_candidate, self.confirmation_count = None, 0
            if f is not None:
                reason = "frequency_available_mode_reference_unconfirmed"
        side_valid = joint.get("static_valid_sides", [bool(joint.get("static_valid"))]*2)
        sag_forces = {}
        for i, (pid, state) in enumerate(self.sag_states.items()):
            sag_forces[pid] = state.update(None if offsets is None else offsets[i],
                                         side_valid[i], t1)
        # Static estimates never overwrite self.force (frequency channel).
        if source != "held":
            self.updated_at, self.origin = float(t1), source
        diff = (offsets[0]-offsets[1] if offsets is not None
                and all(v is not None for v in offsets) else None)
        return {
            "sag_forces": sag_forces, "static_initial": self.static.initial,
            "frequency_force_kN": round(self.force, 6),
            "sag_deadband_basis": "last_accepted_offset",
            "cable_force_kN": round(self.force, 6), "force_source": source,
            "force_reason": reason, "force_origin_source": self.origin,
            "force_held": source == "held", "force_updated_at": self.updated_at,
            "force_age_s": None if self.updated_at is None else max(0.0, t1-self.updated_at),
            "force_source_changed": source != "held" and source != previous_source,
            "force_model_estimate": True, "mode_verified": mode_verified,
            "mode_status": ("verified_reference_match" if mode_verified else
                            joint.get("mode_status", "unconfirmed")),
            "force_method_label": ("频率法模型估算（已匹配模态参考）" if mode_verified else
                                   "频率法模型估算（未做激励标定，阶次未确认）"
                                   if source == "frequency_model" else None),
            "candidate_force_kN": candidate_force,
            "reference_mac": mac, "frequency_confirmation_count": self.confirmation_count,
            "force_status": ("initial_theoretical" if self.updated_at is None else
                             "held_previous_estimate" if source == "held" else "updated_model_estimate"),
            "relative_force_index": ((f/self.reference_frequency)**2
                                     if f is not None and self.reference_frequency else None),
            "relative_force_basis": ("first_accepted_frequency_in_session"
                                     if self.reference_frequency else None),
            "parameters_status": p["parameters_status"],
            "initial_force_kN": p["initial_force_kN"], "initial_sag_mm": p["initial_sag_mm"],
            "low_offset_mm": None if offsets is None else offsets[0],
            "high_offset_mm": None if offsets is None else offsets[1],
            "differential_offset_mm": diff,
            "asymmetry_warning": diff is not None and abs(diff) > p["asymmetry_warning_mm"],
            "deflection_mm": (None if diff is None else sum(offsets)/2),
            "placeholder": False,
        }


class ForceEstimator:
    """Legacy single-target frequency interface, with a separate static result."""

    def __init__(self, params):
        self.p = dict(params)
        self.force = float(params["initial_force_kN"])
        self.previous_offset = 0.0
        self.updated_at = None
        self.last_source = "initial_theoretical"
        self.sag_state = SagForceState(CableStatics(params["static_model"], params["L_m"]))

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
        sag_result = self.sag_state.update(offset, static_ok, t1)
        # Legacy single-target interface also keeps the frequency force independent.
        if static_ok:
            self.previous_offset = mean
        if source != "held":
            self.last_source = source
        return {
            "cable_force_kN": round(self.force, 6),
            "sag_force": sag_result,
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
