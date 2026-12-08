"""Reproducible joint-force regression: .venv/Scripts/python.exe test_paired_force.py"""
import copy
import json
import queue
import threading
import unittest

import numpy as np

from marker_subpixel_tracker.gate_core import evaluate_pair
from marker_subpixel_tracker.spectrum import run_spectrum_analyzer
from utils.cable_force import load_force_config, PairedForceEstimator
from utils.common import SENTINEL

P = load_force_config()
# Explicit compatibility profile for legacy state-machine assertions below.
P["paired_model"].update(require_verified_mode=False, confirmation_windows=1,
                         allow_empirical_sag_fallback=True)
FS = 20
T = np.arange(600) / FS


def rows(y, pid="M1", start=0, cam="test"):
    return [dict(cam_id=cam, pid=pid, t=(i+start)/FS, frame_id=i+start,
                 source_fps=FS, raw_track_id=pid, measurement_valid=True,
                 continuous=True, source="ecc", dy_mm=float(v), dx_mm=0.,
                 dy_px=float(v), dx_px=0.) for i, v in enumerate(y)]


def joint(a, b, **kwargs):
    return evaluate_pair(rows(a), rows(b, "M2"), P["paired_model"], 30, **kwargs)


class StaticModelRegression(unittest.TestCase):
    def test_exact_initial_and_inverse(self):
        from utils.cable_force import CableStatics
        m = CableStatics(P["static_model"], 16.81379)
        self.assertAlmostEqual(m.initial["natural_length_m"], 16.774159227863624, places=10)
        self.assertAlmostEqual(m.initial["bare"]["sag_mm"], 6.347581505, places=7)
        initial = m.initial["installed"]
        self.assertAlmostEqual(initial["horizontal_force_kN"], 61.9314623022, places=7)
        self.assertAlmostEqual(initial["sag_mm"], 90.0305857237, places=7)
        for d in (70, initial["sag_mm"], 110):
            inverse = m.invert_sag(d)
            self.assertAlmostEqual(inverse["sag_mm"], d, places=8)
        self.assertAlmostEqual(m.invert_sag(initial["sag_mm"])["horizontal_force_kN"],
                               initial["horizontal_force_kN"], places=8)
        self.assertGreater(m.invert_sag(80)["horizontal_force_kN"],
                           m.invert_sag(100)["horizontal_force_kN"])
        for d in (0, -1, float("nan"), 3000):
            with self.assertRaises(ValueError): m.invert_sag(d)

    def test_config_recalculates_per_span(self):
        from utils.cable_force import CableStatics
        config = load_force_config()
        self.assertAlmostEqual(config["paired_model"]["mu_total_kg_m"], 32.18)
        span = dict(config["paired_spans"][0], L_m=15.)
        state = PairedForceEstimator(config, span)
        initial = CableStatics(config["static_model"], 15.).initial["installed"]
        r = state.update({}, 0)
        self.assertAlmostEqual(r["cable_force_kN"], 2*initial["horizontal_force_kN"], places=5)

    def test_slow_accumulation_and_partial_window(self):
        state = PairedForceEstimator(P, P["paired_spans"][0])
        for offset in (2., 4., 5.):
            r = state.update(joint(np.full(600, offset), np.zeros(600)), offset*30)
            self.assertTrue(r["sag_forces"]["M1"]["held"])
        r = state.update(joint(np.full(600, 6.), np.zeros(600)), 180)
        self.assertFalse(r["sag_forces"]["M1"]["held"])
        before = r["sag_forces"]["M1"]["cable_force_kN"]
        partial = joint(np.full(600, 20.), np.zeros(600), complete=False)
        r = state.update(partial, 200)
        self.assertEqual(r["sag_forces"]["M1"]["cable_force_kN"], before)

    def test_dashboard_initial_single_span(self):
        from unittest.mock import patch
        from pathlib import Path
        import dashboard
        with patch.object(dashboard, "load_json", return_value={"targets": [{"pid": "M1"}, {"pid": "M2"}]}), \
             patch.object(dashboard, "load_spectrum_rows", return_value=[]):
            result = dashboard._marker_init_analysis(Path("unused"))
        self.assertEqual(set(result), {"S1"})
        self.assertEqual(set(result["S1"]["sag_forces"]), {"M1", "M2"})
        self.assertAlmostEqual(result["S1"]["sag_forces"]["M1"]["cable_force_kN"], 61.931462, places=6)
        self.assertAlmostEqual(result["S1"]["static_initial"]["installed"]["sag_mm"],
                               90.030586, places=6)
        self.assertEqual(result["S1"]["deflection_mm"], 0.0)

    def test_model_switch_and_validation(self):
        from utils.cable_force import CableStatics
        cfg = dict(P["static_model"], model="shallow_parabola")
        m = CableStatics(cfg, 16.81379)
        initial = m.initial["installed"]
        self.assertLess(abs(initial["horizontal_force_kN"]-61.93146), .02)
        self.assertAlmostEqual(m.invert_sag(initial["sag_mm"])["horizontal_force_kN"],
                               initial["horizontal_force_kN"], places=8)
        for changes in (dict(model="typo"), dict(E_MPa=0), dict(deadband_mm=-1)):
            with self.assertRaises(ValueError): CableStatics(dict(cfg, **changes), 16.8)

    def test_independent_sides_and_invalid_hold(self):
        state = PairedForceEstimator(P, P["paired_spans"][0])
        a = rows(np.full(600, 6.))
        result = evaluate_pair(a, [], P["paired_model"], 30)
        self.assertEqual(result["static_valid_sides"], [True, False])
        r = state.update(result, 30)
        self.assertFalse(r["sag_forces"]["M1"]["held"])
        self.assertTrue(r["sag_forces"]["M2"]["held"])
        force = r["sag_forces"]["M1"]["cable_force_kN"]
        r = state.update(dict(valid=True, f1_hz=2, offsets_mm=[-100, 6],
                         static_valid_sides=[True, True]), 60)
        self.assertEqual(r["sag_forces"]["M1"]["cable_force_kN"], force)
        self.assertFalse(r["sag_forces"]["M2"]["held"])
        frequency_force = r["cable_force_kN"]
        r = state.update(dict(valid=False, offsets_mm=[12, None],
                         static_valid_sides=[True, False]), 90)
        self.assertEqual(r["cable_force_kN"], frequency_force)
        self.assertLess(r["sag_forces"]["M1"]["cable_force_kN"], force)
        json.dumps(r, allow_nan=False)


class TargetSelectionRegression(unittest.TestCase):
    def candidate(self, f, opposite=False):
        return dict(f_hz=f, modal_vector=[[1., 0.], [-1. if opposite else 1., 0.]])

    def window(self, candidates, start=0):
        return dict(credible_vibration_candidates=candidates, complete_window=True,
                    freq=[0., .125], valid=len(candidates)==1,
                    f1_hz=candidates[0]['f_hz'] if len(candidates)==1 else None,
                    pid='S1', axis='joint', t0=start, t1=start+30)

    def test_causal_continuity_and_conflict(self):
        from marker_subpixel_tracker.target_branch import TargetBranchSelector
        selector = TargetBranchSelector()
        a = self.window([self.candidate(1.7)])
        selector.update(a, 0)
        b = self.window([self.candidate(1.71), self.candidate(1.95, True)], 30)
        selector.update(b, 1)
        self.assertEqual(b['target_frequency_hz'], 1.71)
        c = self.window([self.candidate(1.70), self.candidate(1.78)], 60)
        selector.update(c, 2)
        self.assertFalse(c['valid'])
        self.assertEqual(c['selection_status'], 'conflict')

    def test_offline_future_is_separate(self):
        from marker_subpixel_tracker.target_branch import TargetBranchSelector, offline_backtrack
        a = self.window([self.candidate(1.7), self.candidate(1.95, True)])
        b = self.window([self.candidate(1.71)], 30)
        selector = TargetBranchSelector()
        selector.update(a, 0); selector.update(b, 1)
        result = offline_backtrack([a, b])
        self.assertFalse(a['valid'])
        self.assertFalse(result[0]['valid'])
        self.assertEqual(result[0]['offline_target_frequency_hz'], 1.7)
        self.assertTrue(result[0]['offline_uses_future'])

    def test_gap_and_opposite_seed(self):
        from marker_subpixel_tracker.target_branch import TargetBranchSelector
        selector = TargetBranchSelector()
        a = self.window([self.candidate(1.7, True)])
        selector.update(a, 0)
        self.assertTrue(a['valid'])
        empty = self.window([], 30); selector.update(empty, 1)
        b = self.window([self.candidate(1.72, True)], 60); selector.update(b, 2)
        self.assertEqual(b['selection_basis'], 'causal_continuity')
        c = self.window([self.candidate(1.73, True)], 180); selector.update(c, 6)
        self.assertEqual(c['selection_basis'], 'provisional_single_candidate')


class InterpolationRegression(unittest.TestCase):
    def test_healthy_peaks_keep_original_result(self):
        import math
        from sensor_data.accelerometer.frequency_gate import refine_logparabola
        rng = np.random.default_rng(42)
        f = np.array([1.5, 1.6, 1.7])
        for _ in range(1000):
            a, c = rng.uniform(.01, 10, 2)
            b = max(a, c) + rng.uniform(.01, 10)
            la, lb, lc = math.log(a), math.log(b), math.log(c)
            expected = float(f[1] + .5*(la-lc)/(la-2*lb+lc)*(f[1]-f[0]))
            self.assertEqual(refine_logparabola(f, np.array([a, b, c]), 1), expected)

    def test_recorded_slope_returns_original_bin(self):
        from sensor_data.accelerometer.frequency_gate import refine_logparabola
        f = np.array([1.4666666666666666, 1.6, 1.7333333333333334])
        power = np.array([344.319994, 310.839767, 274.386542])
        self.assertEqual(refine_logparabola(f, power, 1), 1.6)
        self.assertEqual(refine_logparabola(f, power[::-1], 1), 1.6)

    def test_boundaries_flat_peaks_and_invalid_power(self):
        from sensor_data.accelerometer.frequency_gate import refine_logparabola
        f = np.array([1., 2., 3.])
        for power in ([1, 1, 1], [0, 2, 1], [1, 0, 1], [1, -1, 1],
                      [1, np.nan, 1], [1, np.inf, 1], [np.inf, 2, 1]):
            with self.subTest(power=power):
                self.assertEqual(refine_logparabola(f, np.array(power), 1), 2.)
        self.assertEqual(refine_logparabola(f, np.array([1., 2., 1.]), 0), 1.)
        self.assertEqual(refine_logparabola(f, np.array([1., 2., 1.]), 2), 3.)
        self.assertEqual(refine_logparabola(np.array([2.]), np.array([1.]), 0), 2.)
        # Equal-height neighbours are allowed; exactly half a bin is not an overshoot.
        self.assertEqual(refine_logparabola(f, np.array([2., 2., 1.]), 1), 1.5)
        self.assertEqual(refine_logparabola(f, np.array([1., 2., 2.]), 1), 2.5)

    def test_half_bin_and_nonfinite_fit_guards(self):
        from unittest.mock import patch
        from sensor_data.accelerometer.frequency_gate import refine_logparabola
        f = np.array([1., 2., 3.])
        power = np.array([1., 2., 1.])
        # A true positive local peak cannot normally exceed half a bin.
        # Inject an abnormal fit to exercise the defensive fallback separately.
        for logs in ([0., 1., 1.5], [0., 1., float('nan')]):
            with patch('sensor_data.accelerometer.frequency_gate.math.log', side_effect=logs):
                self.assertEqual(refine_logparabola(f, power, 1), 2.)
        for grid in (np.array([2., 2., 2.]), np.array([3., 2., 1.])):
            self.assertEqual(refine_logparabola(grid, power, 1), 2.)


class PairedRegression(unittest.TestCase):
    def test_fixed_duration_subwindows(self):
        from sensor_data.accelerometer import frequency_gate as fg
        from marker_subpixel_tracker.gate_core import evaluate_window, load_gate_config
        for window, count in ((15, 2), (30, 4)):
            t = np.arange(window * FS) / FS
            y = np.sin(2*np.pi*2*t)
            result = evaluate_pair(rows(y), rows(y, "M2"), P["paired_model"], window)
            self.assertTrue(result["valid"], result)
            self.assertEqual(result["stability_subwindows"], count)
            self.assertEqual(result["stability_min_subs"], 2)
            self.assertAlmostEqual(result["stability_subwindow_s"], 7.5)
            self.assertEqual(result["welch_segment_s"], 8.0)
            cfg = load_gate_config("video_calibration/marker_cam_01_calib.json")
            single = evaluate_window(t, y, y, 5, cfg=cfg, window_s=window)
            self.assertEqual(single["gates"]["G2"]["n_sub"], count)
            self.assertAlmostEqual(single["gates"]["G2"]["subwindow_s"], 7.5)
            params = dict(fg.DEFAULTS, window_s=window)
            sensor = fg.analyze_window(0, t, 10*y, FS, params, 1.286)
            self.assertEqual(len(sensor["sub_freqs"]), count)
            self.assertTrue(sensor["g2"], sensor)

    def test_fdd_candidates_and_force_update_without_calibration(self):
        y = np.sin(2*np.pi*2*T)
        result = joint(y, 3*y)
        self.assertEqual(result["method"], "fdd")
        self.assertEqual(len(result["singular_values"]), 2)
        self.assertTrue(any(c["accepted"] and not c["amplitude_ratio_is_gate"] for c in result["candidates"]))
        json.dumps(result, allow_nan=False)
        config = load_force_config()
        self.assertFalse(config["paired_model"]["require_verified_mode"])
        state = PairedForceEstimator(config, config["paired_spans"][0])
        r = state.update(result, 30)
        # Default: no excitation calibration required; frequency method updates directly.
        self.assertFalse(r["force_held"])
        self.assertEqual(r["force_source"], "frequency_model")
        self.assertEqual(r["force_status"], "updated_model_estimate")
        self.assertFalse(r["mode_verified"])
        self.assertIn("未做激励标定", r["force_method_label"])
        self.assertAlmostEqual(r["cable_force_kN"], 4*32.18*16.81379**2*4/1000, places=3)
        self.assertAlmostEqual(r["relative_force_index"], 1.0)
        held = state.update(dict(valid=False, reason="bad_frame"), 60)
        self.assertTrue(held["force_held"])
        self.assertEqual(held["force_status"], "held_previous_estimate")
        self.assertEqual(held["cable_force_kN"], r["cable_force_kN"])
        # Strict profile remains available and keeps the old safe behaviour.
        strict = copy.deepcopy(config)
        strict["paired_model"].update(require_verified_mode=True, confirmation_windows=2)
        state = PairedForceEstimator(strict, strict["paired_spans"][0])
        r = state.update(result, 30)
        self.assertTrue(r["force_held"])
        self.assertIsNotNone(r["candidate_force_kN"])
        self.assertEqual(r["force_status"], "initial_theoretical")
        span = dict(strict["paired_spans"][0], modal_reference=dict(verified=True,
                    f1_hz=result["f1_hz"], vector=result["selected_modal_vector"]))
        state = PairedForceEstimator(strict, span)
        self.assertTrue(state.update(result, 30)["force_held"])
        r = state.update(result, 60)
        self.assertFalse(r["force_held"])
        self.assertTrue(r["mode_verified"])
        anti = joint(y, -y)
        self.assertTrue(any(c["mode_kind"] == "opposite_phase" for c in anti["candidates"]))
        self.assertTrue(anti["valid"])
        ambiguous = joint(y+np.sin(2*np.pi*2.6*T), 3*y+3*np.sin(2*np.pi*2.6*T))
        self.assertFalse(ambiguous["valid"])
        self.assertEqual(ambiguous["reason"], "ambiguous_joint_peaks")

    def test_absent_span_is_not_reported(self):
        iq, oq = queue.Queue(), queue.Queue()
        wave = np.sin(2*np.pi*2*np.arange(600)/FS)
        for i in range(600):
            iq.put(rows(wave, "M1")[i])
            iq.put(rows(wave, "M2")[i])
        iq.put(dict(kind="camera_done", cam_id="single"))
        iq.put(SENTINEL)
        run_spectrum_analyzer(30, 5, 32, iq, oq, threading.Event())
        spans = [m["data"]["pid"] for m in list(oq.queue)
                 if m["kind"] == "spectrum" and m["data"]["axis"] == "joint"]
        self.assertEqual(spans, ["S1"])  # S2 not in view, never a missing-side record

    def test_antiphase_frequency_and_force_eligible_without_mode_certificate(self):
        y = np.sin(2*np.pi*2*T)
        r = joint(y, -y)
        self.assertTrue(r["valid"])
        self.assertAlmostEqual(r["f1_hz"], 2, places=3)
        state = PairedForceEstimator(P, P["paired_spans"][0])
        force = state.update(r, 30)
        self.assertEqual(force["force_source"], "frequency_model")
        self.assertFalse(force["force_held"])
        self.assertFalse(force["mode_verified"])
        credible = r["credible_vibration_candidates"]
        self.assertTrue(credible)
        c = min(credible, key=lambda c: abs(c["f_hz"]-2))
        self.assertAlmostEqual(c["phase_deg"], 180)
        self.assertEqual(c["failures"], [])
        self.assertFalse(c["physical_mode_verified"])
        self.assertTrue(c["neighbourhood_mac"])
        json.dumps(r, allow_nan=False)

    def test_complex_mac_and_diagnostic_branch_tracking(self):
        from marker_subpixel_tracker.gate_core import complex_mac, CandidateBranchTracker
        self.assertAlmostEqual(complex_mac([1, 1], [2j, 2j]), 1)
        self.assertAlmostEqual(complex_mac([1, 1], [1, -1]), 0)
        def record(f=2., reverse=False, complete=True):
            return dict(complete_window=complete, credible_vibration_candidates=[
                dict(f_hz=f, modal_vector=[[1, 0], [-1 if reverse else 1, 0]])])
        tracker = CandidateBranchTracker()
        first = record()
        tracker.update(first, 0)
        second = record(2.05)
        tracker.update(second, 1)
        a, b = first["credible_vibration_candidates"][0], second["credible_vibration_candidates"][0]
        self.assertEqual(a["diagnostic_branch_id"], b["diagnostic_branch_id"])
        self.assertEqual(b["tracking_windows"], 2)
        anti = record(2.05, reverse=True)
        tracker.update(anti, 2)
        self.assertNotEqual(b["diagnostic_branch_id"], anti["credible_vibration_candidates"][0]["diagnostic_branch_id"])
        gap = record(2.05, reverse=True)
        tracker.update(gap, 4)
        self.assertEqual(gap["credible_vibration_candidates"][0]["tracking_windows"], 1)
        tracker.update(record(complete=False), 5)
        reset = record()
        tracker.update(reset, 6)
        self.assertEqual(reset["credible_vibration_candidates"][0]["tracking_windows"], 1)
        other = CandidateBranchTracker()
        independent = record()
        other.update(independent, 0)
        self.assertEqual(independent["credible_vibration_candidates"][0]["diagnostic_branch_id"], 1)

    def test_same_phase(self):
        y = np.sin(2*np.pi*2*T)
        r = joint(y, y)
        self.assertTrue(r["valid"], r)
        self.assertAlmostEqual(r["f1_hz"], 2, places=3)

    def test_opposite_and_asymmetric(self):
        y = np.sin(2*np.pi*2*T)
        self.assertTrue(joint(y, -y)["valid"])
        self.assertTrue(joint(y, 3*y)["valid"])  # same phase does not imply equal amplitude

    def test_mixed_modes(self):
        bend = np.sin(2*np.pi*1.6*T)
        twist = 2*np.sin(2*np.pi*2.6*T)
        r = joint(bend+twist, bend-twist)
        self.assertFalse(r["valid"], r)
        self.assertEqual(r["reason"], "ambiguous_joint_peaks")
        self.assertIsNone(r["f1_hz"])
        self.assertTrue(any(c["mode_kind"] == "same_phase" for c in r["credible_vibration_candidates"]))
        self.assertTrue(any(c["mode_kind"] == "opposite_phase" for c in r["credible_vibration_candidates"]))

    def test_ambiguous(self):
        y = np.sin(2*np.pi*1.5*T)+np.sin(2*np.pi*2.5*T)
        r = joint(y, y)
        self.assertEqual(r["reason"], "ambiguous_joint_peaks")

    def test_noise_and_low_amplitude(self):
        rng = np.random.default_rng(12)
        self.assertFalse(joint(rng.normal(size=600), rng.normal(size=600))["valid"])
        y = .01*np.sin(2*np.pi*2*T)
        self.assertFalse(joint(y, y)["valid"])

    def test_quality(self):
        y = np.sin(2*np.pi*2*T)
        a, b = rows(y), rows(y, "M2")
        del b[100]
        self.assertTrue(evaluate_pair(a, b, P["paired_model"], 30)["valid"])
        b = rows(y, "M2")
        for s in b[100:104]:
            s["source"] = "hold"
        self.assertFalse(evaluate_pair(a, b, P["paired_model"], 30)["valid"])
        b = rows(y, "M2")
        b[100]["raw_track_id"] = "other"
        self.assertFalse(evaluate_pair(a, b, P["paired_model"], 30)["static_valid"])
        self.assertFalse(joint(y, y, complete=False)["static_valid"])
        self.assertFalse(evaluate_pair(a, [], P["paired_model"], 30)["valid"])

    def test_static_state(self):
        state = PairedForceEstimator(P, P["paired_spans"][0])
        r = state.update(joint(np.full(600, 5.), np.full(600, -5.)), 30)
        initial = r["cable_force_kN"]
        self.assertAlmostEqual(initial, 123.862924604, places=5)
        self.assertTrue(all(s["held"] for s in r["sag_forces"].values()))
        r = state.update(joint(np.full(600, 6.), np.full(600, -6.)), 60)
        low, high = [r["sag_forces"][p]["cable_force_kN"] for p in ("M1", "M2")]
        self.assertLess(low, initial/2)
        self.assertGreater(high, initial/2)
        self.assertEqual(r["cable_force_kN"], initial)
        r = state.update(joint(np.full(600, 9.), np.full(600, -9.)), 90)
        self.assertEqual(r["sag_forces"]["M1"]["cable_force_kN"], low)
        r = state.update(joint(np.zeros(600), np.zeros(600)), 120)
        self.assertGreater(r["sag_forces"]["M1"]["cable_force_kN"], low)
        self.assertLess(r["sag_forces"]["M2"]["cable_force_kN"], high)
        self.assertEqual(r["cable_force_kN"], initial)
        self.assertTrue(r["force_held"])
        y = np.sin(2*np.pi*2*T)
        r = state.update(joint(y, y), 180)
        self.assertEqual(r["force_source"], "frequency_model")
        self.assertTrue(r["force_source_changed"])

    def test_queue_complete_partial_and_camera_isolation(self):
        iq, oq = queue.Queue(), queue.Queue()
        # Camera A: full 30s then 29s tail, despite >95% coverage the tail must fail.
        # Camera B: independent static span (no shared state).
        for cam, n, offset in (("A", 1180, 0), ("B", 600, 5)):
            series = {pid: rows(np.sin(2*np.pi*2*np.arange(n)/FS) if cam == "A"
                                else np.full(n, offset), pid, cam=cam)
                      for pid in ("M1", "M2", "M3", "M4")}
            for i in range(n):
                for pid in series:
                    iq.put(series[pid][i])
            iq.put(dict(kind="camera_done", cam_id=cam))
        iq.put(SENTINEL)
        run_spectrum_analyzer(30, 5, 32, iq, oq, threading.Event())
        output = list(oq.queue)
        spectra = [m for m in output if m["kind"] == "spectrum"]
        paired = [m for m in spectra if m["data"]["axis"] == "joint"]
        self.assertEqual(len(paired), 6)
        for m in paired:
            d = m["data"]
            json.dumps(d, allow_nan=False)
            self.assertEqual(d["parameters_status"], "pending_confirmation")
            if d["complete_window"]:
                self.assertTrue(d["branch_tracking"]["diagnostic_only"])
                self.assertTrue(all("diagnostic_branch_id" in c for c in d["credible_vibration_candidates"]))
            if m["cam_id"] == "A" and d["t0"] == 30:
                self.assertEqual(d["t1"], 59)
                self.assertFalse(d["complete_window"])
                self.assertFalse(d["valid"])
                self.assertTrue(d["force_held"])
            elif m["cam_id"] == "A":
                self.assertTrue(d["valid"])
            else:
                self.assertAlmostEqual(d["cable_force_kN"], 123.862924604, places=5)
                self.assertEqual(d["force_status"], "initial_theoretical")
        self.assertTrue(all("cable_force_kN" not in m["data"] for m in spectra
                            if m["data"]["axis"] != "joint"))

    def test_dashboard_joint_analysis(self):
        import dashboard
        sample = dict(pid="S1", axis="joint", cable_force_kN=110.,
                      parameters_status="pending_confirmation", f1_hz=None)
        result = dashboard._marker_analysis([sample], {}, {})
        self.assertEqual(result["S1"], sample)

    def test_marker_deflection_alarm_retained(self):
        iq, oq = queue.Queue(), queue.Queue()
        for s in rows(np.full(600, 5.)):
            iq.put(s)
        iq.put(SENTINEL)
        run_spectrum_analyzer(30, 5, 32, iq, oq, threading.Event(), deflection_threshold=4)
        events = [m for m in list(oq.queue) if m["kind"] == "event"]
        self.assertEqual(len(events), 1)
        self.assertIn("deflection", events[0]["triggered"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
