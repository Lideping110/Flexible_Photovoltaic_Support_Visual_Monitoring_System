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


def parabolic_cable_arc_length_m(span_m, signed_sag_mm):
    """Exact arc integral of the assumed planar parabola; sag is down-positive."""
    span, sag_mm = float(span_m), float(signed_sag_mm)
    if not math.isfinite(span) or span <= 0 or not math.isfinite(sag_mm):
        raise ValueError("invalid_span_or_sag")
    ratio = abs(sag_mm / 1000) / span
    # Same shallow-geometry cap as invert_sag; this is not a dynamic validation.
    if ratio > .1:
        raise ValueError("outside_shallow_geometry_domain")
    u = 4 * ratio
    if u == 0:
        return span
    return span * (.5 * math.hypot(1, u) + .5 * math.asinh(u) / u)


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
        self.design_temperature_c = None
        self.thermal_expansion_alpha = None
        if "design_temperature_c" in config or "thermal_expansion_alpha" in config:
            if not all(k in config for k in ("design_temperature_c", "thermal_expansion_alpha")):
                raise ValueError("static_model: both thermal parameters are required")
            self.design_temperature_c = float(config["design_temperature_c"])
            self.thermal_expansion_alpha = float(config["thermal_expansion_alpha"])
            if (not math.isfinite(self.design_temperature_c) or self.design_temperature_c < -273.15
                    or not math.isfinite(self.thermal_expansion_alpha) or self.thermal_expansion_alpha < 0):
                raise ValueError("static_model: invalid thermal parameters")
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
        return dict(mean_axial_tension_kN=mean/1000,
                    horizontal_force_kN=H/1000, end_force_kN=math.hypot(H, W/2)/1000,
                    support_vertical_kN=W/2000, sag_mm=natural*sag*1000,
                    arc_length_m=natural*(1+mean/self.EA))

    def _thermal_natural_length_m(self, cable_temperature_c):
        """Free thermal length, without imposing a static equilibrium on the current shape."""
        if self.design_temperature_c is None:
            raise ValueError("static_model: thermal parameters are not configured")
        temperature = float(cable_temperature_c)
        if not math.isfinite(temperature) or temperature < -273.15:
            raise ValueError("static_model: invalid cable temperature")
        delta = temperature-self.design_temperature_c
        natural = self.initial["natural_length_m"]*(1+self.thermal_expansion_alpha*delta)
        if not math.isfinite(natural) or natural <= 0:
            raise ValueError("static_model: invalid thermally adjusted natural length")
        return natural

    def estimate_elongation_force(self, signed_sag_mm, *, cable_temperature_c=None,
                                  natural_length_delta_mm=None):
        """Per-cable material-coordinate mean tension, not horizontal or end force.

        No override explicitly means unchanged reference length. A supplied delta
        is total change from the design reference, not an extra thermal correction.
        """
        if cable_temperature_c is not None and natural_length_delta_mm is not None:
            raise ValueError("temperature_and_total_length_delta_are_mutually_exclusive")
        natural_ref = self.initial["natural_length_m"]
        natural, basis = natural_ref, "fixed_reference_length"
        if cable_temperature_c is not None:
            natural = self._thermal_natural_length_m(cable_temperature_c)
            basis = "specified_cable_temperature"
        elif natural_length_delta_mm is not None:
            natural = natural_ref + float(natural_length_delta_mm) / 1000
            basis = "specified_total_length_delta"
        if not math.isfinite(natural) or natural <= 0:
            raise ValueError("invalid_natural_length")
        arc = parabolic_cable_arc_length_m(self.L, signed_sag_mm)
        extension = arc - natural
        strain = extension / natural
        valid = 0 < strain <= .05
        reason = ("parabolic_shape_estimate" if valid else
                  "nonpositive_elastic_extension" if strain <= 0 else "outside_strain_domain")
        return dict(valid=valid, reason=reason, shape_model="planar_parabola",
                    signed_sag_mm=float(signed_sag_mm), arc_length_m=arc,
                    natural_length_m=natural, natural_length_basis=basis,
                    natural_length_delta_mm=(natural-natural_ref)*1000,
                    cable_temperature_c=None if cable_temperature_c is None else float(cable_temperature_c),
                    elastic_extension_mm=extension*1000, strain=strain,
                    mean_axial_tension_kN=self.EA*strain/1000 if valid else None)

    def installed_at_temperature(self, cable_temperature_c):
        """Installed static baseline at a specified cable temperature, with fixed supports and load."""
        natural = self._thermal_natural_length_m(cable_temperature_c)
        temperature = float(cable_temperature_c)
        delta = temperature-self.design_temperature_c
        if natural == self.initial["natural_length_m"]:
            state = dict(self.initial["installed"])
        else:
            H = _bisect(lambda h: natural*self._coefficients(h, self.W)[0]-self.L,
                        self.W/2, .05*self.EA)
            state = self._state(H, self.W, natural)
        return dict(state, natural_length_m=natural, cable_temperature_c=temperature,
                    design_temperature_c=self.design_temperature_c, temperature_delta_c=delta)

    def thermal_geometry(self, equilibrium, dy_mm, *, zero_sag_mm=None, simulated=False):
        """Measured dy includes thermal motion. Simulation treats dy as extra motion."""
        d0 = self.initial['installed']['sag_mm'] if zero_sag_mm is None else float(zero_sag_mm)
        shift = equilibrium['sag_mm'] - d0
        extra = float(dy_mm) if simulated else float(dy_mm) - shift
        signed = equilibrium['sag_mm'] + extra if simulated else d0 + float(dy_mm)
        if not all(math.isfinite(x) for x in (signed, shift, extra)) or d0 <= 0:
            raise ValueError('invalid_thermal_geometry')
        return dict(zero_sag_mm=d0, thermal_shift_mm=shift, extra_offset_mm=extra,
                    signed_sag_mm=signed, absolute_sag_mm=abs(signed), simulated=simulated)

    def incremental_tension(self, equilibrium, geometry):
        # Difference two identical parabolic arc integrals, not parabola minus catenary.
        base = parabolic_cable_arc_length_m(self.L, equilibrium['sag_mm'])
        arc = parabolic_cable_arc_length_m(self.L, geometry['signed_sag_mm'])
        delta = arc - base
        natural = equilibrium['natural_length_m']
        # Anchor the parabolic change to the equilibrium arc, so S - natural
        # and F_T + EA * delta / natural describe the same elastic extension.
        current_arc = equilibrium['arc_length_m'] + delta
        increment = self.EA * delta / natural / 1000
        force = equilibrium['mean_axial_tension_kN'] + increment
        strain = (current_arc - natural) / natural
        valid = 0 < strain <= .05
        return dict(geometry, valid=valid, shape_model='planar_parabola',
                    reason='parabolic_increment' if valid else ('nonpositive_elastic_extension' if strain <= 0 else 'outside_strain_domain'),
                    parabolic_reference_arc_m=base, parabolic_arc_m=arc,
                    arc_length_m=current_arc, arc_increment_mm=delta*1000,
                    natural_length_m=natural, strain=strain, elastic_extension_mm=natural*strain*1000,
                    tension_increment_kN=increment if valid else None,
                    mean_axial_tension_kN=force if valid else None)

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
        self.force_state = dict(model.initial["installed"])
        self.force = self.force_state["mean_axial_tension_kN"]
        self.offset = 0.0
        self.updated_at = None

    def update(self, offset, valid, t1, context=None):
        context = dict(context or {})
        context.setdefault('absolute_sag_mm', None)
        held, reason = True, context.pop('rejection', None) or 'invalid_static_measurement'
        if valid and offset is not None and math.isfinite(float(offset)):
            offset = float(offset)
            if 'signed_sag_mm' not in context:
                eq = self.model.installed_at_temperature(self.model.design_temperature_c)
                context.update(self.model.thermal_geometry(eq, offset))
            absolute = context['signed_sag_mm']
            if absolute <= 0:
                reason = 'nonpositive_absolute_sag'
            elif self.model.deadband > 0 and abs(offset-self.offset) <= self.model.deadband:
                reason = "within_deadband"
            else:
                try:
                    result = self.model.invert_sag(absolute)
                except ValueError:
                    reason = "outside_static_model_domain"
                else:
                    self.force_state = dict(result)
                    self.force = result["mean_axial_tension_kN"]
                    self.offset, self.updated_at = offset, float(t1)
                    held, reason = False, "static_inversion"
        return dict(cable_force_kN=round(self.force, 6),
                    mean_axial_tension_kN=round(self.force, 6),
                    horizontal_force_kN=self.force_state['horizontal_force_kN'],
                    end_force_kN=self.force_state['end_force_kN'],
                    force_quantity='mean_axial_tension', held=held, reason=reason,
                    static_valid=not held or reason == 'within_deadband', offset_mm=offset, **context,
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
                    "min_rms_mm", "peak_ratio_min",
                    "nperseg_s", "stability_cv_max", "asymmetry_warning_mm"):
            if not math.isfinite(float(joint[key])) or float(joint[key]) <= 0:
                raise ValueError(f"paired_model: {key} must be positive and finite")
        if not (0 < joint["coherence_min"] <= 1
                and 0 < joint["min_valid_fraction"] <= 1
                and 0 <= joint["phase_max_deg"] < 90
                and joint["amplitude_ratio_max"] >= 1
                and joint["static_deadband_mm"] >= 0
                and isinstance(joint["max_gap_frames"], int)
                and joint["max_gap_frames"] >= 0):
            raise ValueError("paired_model: invalid joint gate limits")
        for key in ('f_min_hz', 'f_max_hz'):
            value = joint.get(key)
            if value is not None:
                value = float(value)
                if not math.isfinite(value) or value < 0 or (key == 'f_max_hz' and value == 0):
                    raise ValueError(f'paired_model: invalid {key}')
                joint[key] = value
        if (joint.get('f_min_hz') is not None and joint.get('f_max_hz') is not None
                and joint['f_min_hz'] >= joint['f_max_hz']):
            raise ValueError('paired_model: frequency lower bound must be below upper bound')
        count = joint.get("confirmation_windows", 2)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("paired_model: confirmation_windows must be a positive integer")
        for key, default in (("subwindow_mac_min", .8), ("tracking_frequency_tolerance", .08),
                             ("reference_frequency_tolerance", .2), ("reference_mac_min", .9)):
            value = float(joint.get(key, default))
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"paired_model: invalid {key}")
        guidance = joint.get('sag_guidance', {})
        if not isinstance(guidance, dict) or not isinstance(guidance.get('enabled', False), bool):
            raise ValueError('paired_model: invalid sag_guidance.enabled')
        if guidance.get('enabled', False):
            for key in ('max_amplitude_mm', 'frequency_tolerance'):
                value = float(guidance.get(key, float('nan')))
                if not math.isfinite(value) or value <= 0 or (key == 'frequency_tolerance' and value > 1):
                    raise ValueError(f'paired_model.sag_guidance: invalid {key}')
                guidance[key] = value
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

    def prepare_static(self, joint, amp_threshold=20., simulated_temperature=None):
        """Qualify each cable before guidance. Use last valid temperature of the window."""
        limit = float(amp_threshold or 0) if (amp_threshold or 0) > 0 else 20.
        contexts, accepted = [], []
        inputs = joint.get('static_inputs', [{}, {}])
        sides = joint.get('static_valid_sides', [bool(joint.get('static_valid'))]*2)
        for i, info in enumerate(inputs):
            ctx = dict(amplitude_mm=info.get('amplitude_mm'), amplitude_limit_mm=limit,
                       zero_basis=info.get('zero_basis') or 'legacy_design_assumption',
                       zero_temperature_c=info.get('zero_temperature_c'))
            reject = None
            dy = (joint.get('offsets_mm') or [None, None])[i]
            if info.get('mixed_reference'):
                reject = 'mixed_reference'
            elif not sides[i] or dy is None:
                reject = 'invalid_static_measurement'
            else:
                sample = info.get('thermal_sample') or {}
                sim = simulated_temperature is not None
                try:
                    temp = simulated_temperature if sim else sample.get('temperature_c', self.static.design_temperature_c)
                    eq = self.static.installed_at_temperature(temp)
                    ctx.update(calculation_temperature_c=temp, corrected_sag_mm=eq['sag_mm'],
                               corrected_tension_kN=eq['mean_axial_tension_kN'],
                               temperature_basis='simulation' if sim else sample.get('basis', 'legacy_design_assumption'))
                    ctx.update(self.static.thermal_geometry(eq, dy, zero_sag_mm=info.get('zero_sag_mm'), simulated=sim))
                    if info.get('load_anomaly') or joint.get('load_anomaly') or joint.get('static_applicable') is False:
                        reject = 'load_anomaly'
                    elif ctx['signed_sag_mm'] + (info.get('min_offset_mm', dy) - dy) <= 0:
                        reject = 'nonpositive_absolute_sag'
                    elif ctx['amplitude_mm'] is None or not math.isfinite(ctx['amplitude_mm']):
                        reject = 'amplitude_unavailable'
                    elif ctx['amplitude_mm'] >= limit:
                        reject = 'strong_vibration'
                except (TypeError, ValueError, AttributeError):
                    reject = 'invalid_thermal_geometry'
            contexts.append(dict(ctx, rejection=reject))
            accepted.append(reject is None)
        joint.update(static_contexts=contexts, static_valid_sides=accepted, static_valid=all(accepted))

    def update(self, joint, t1):
        if 'static_inputs' in joint and 'static_contexts' not in joint:
            self.prepare_static(joint)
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
        sag_guided = joint.get('selection_basis') == 'sag_guidance'
        window_local = sag_guided or joint.get('dual_frequency_paths', False)
        reference = {} if window_local else (self.span.get("modal_reference") or {})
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
        if sag_guided:
            mode_verified = False  # A sag-constrained peak is not a mode certificate.
        eligible = f is not None and (mode_verified or not p.get("require_verified_mode", True))
        if eligible:
            if window_local:
                self.confirmation_count = 1  # Window-local choice; no cross-window frequency match.
            else:
                close = (self.previous_candidate is not None and
                         abs(f/self.previous_candidate-1) <= p.get("tracking_frequency_tolerance", 0.08))
                self.confirmation_count = self.confirmation_count+1 if close else 1
            self.previous_candidate = f
            if window_local or self.confirmation_count >= p.get("confirmation_windows", 2):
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
                                         side_valid[i], t1, joint.get('static_contexts', [None, None])[i])
        sag_current_valid = (len(sag_forces) == 2 and
                             all(not s['held'] for s in sag_forces.values()))
        sag_total = (sum(s['horizontal_force_kN'] for s in sag_forces.values())
                     if sag_current_valid else None)
        # Static estimates never overwrite self.force (frequency channel).
        if source != "held":
            self.updated_at, self.origin = float(t1), source
        diff = (offsets[0]-offsets[1] if offsets is not None
                and all(v is not None for v in offsets) else None)
        return {
            "sag_forces": sag_forces, "static_initial": self.static.initial,
            "sag_total_force_kN": sag_total,
            "sag_total_valid": sag_current_valid,
            "sag_formula_reference_hz": (math.sqrt(sag_total*1000/(4*p['mu_total_kg_m']*self.span['L_m']**2))
                                         if sag_total is not None else None),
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
            "force_method_label": ("垂度约束候选频率·模型估算（非一阶认证）" +
                                   ("；保持旧值" if source == "held" else "") if sag_guided else
                                   "频率法模型估算（已匹配模态参考）" if mode_verified else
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
