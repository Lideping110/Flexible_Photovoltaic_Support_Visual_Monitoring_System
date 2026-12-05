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
        self.assertEqual(r["force_status"], "initial_assumption")
        span = dict(strict["paired_spans"][0], modal_reference=dict(verified=True,
                    f1_hz=result["f1_hz"], vector=result["selected_modal_vector"]))
        state = PairedForceEstimator(strict, span)
        self.assertTrue(state.update(result, 30)["force_held"])
        r = state.update(result, 60)
        self.assertFalse(r["force_held"])
        self.assertTrue(r["mode_verified"])
        anti = joint(y, -y)
        self.assertTrue(any(c["mode_kind"] == "opposite_phase" for c in anti["candidates"]))
        self.assertFalse(anti["valid"])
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

    def test_same_phase(self):
        y = np.sin(2*np.pi*2*T)
        r = joint(y, y)
        self.assertTrue(r["valid"], r)
        self.assertAlmostEqual(r["f1_hz"], 2, places=3)

    def test_opposite_and_asymmetric(self):
        y = np.sin(2*np.pi*2*T)
        self.assertFalse(joint(y, -y)["valid"])
        self.assertTrue(joint(y, 3*y)["valid"])  # same phase does not imply equal amplitude

    def test_mixed_modes(self):
        bend = np.sin(2*np.pi*1.6*T)
        twist = 2*np.sin(2*np.pi*2.6*T)
        r = joint(bend+twist, bend-twist)
        self.assertTrue(r["valid"], r)
        self.assertAlmostEqual(r["f1_hz"], 1.6, delta=.03)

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
        self.assertEqual(r["cable_force_kN"], 110)
        for end in (60, 90):
            r = state.update(joint(np.zeros(600), np.zeros(600)), end)
            self.assertEqual(r["cable_force_kN"], 110)
            self.assertTrue(r["force_held"])
        r = state.update(joint(np.full(600, 5.), np.full(600, 5.)), 120)
        self.assertEqual(r["cable_force_kN"], 100)
        r = state.update(joint(np.full(600, 5.), np.full(600, 5.)), 150)
        self.assertEqual(r["cable_force_kN"], 100)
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
            if m["cam_id"] == "A" and d["t0"] == 30:
                self.assertEqual(d["t1"], 59)
                self.assertFalse(d["complete_window"])
                self.assertFalse(d["valid"])
                self.assertTrue(d["force_held"])
            elif m["cam_id"] == "A":
                self.assertTrue(d["valid"])
            else:
                self.assertEqual(d["cable_force_kN"], 120)
                self.assertEqual(d["force_status"], "initial_assumption")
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
