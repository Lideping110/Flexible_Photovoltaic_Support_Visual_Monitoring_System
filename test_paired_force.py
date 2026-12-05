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
    def test_same_phase(self):
        y = np.sin(2*np.pi*2*T)
        r = joint(y, y)
        self.assertTrue(r["valid"], r)
        self.assertAlmostEqual(r["f1_hz"], 2, places=3)

    def test_opposite_and_asymmetric(self):
        y = np.sin(2*np.pi*2*T)
        self.assertFalse(joint(y, -y)["valid"])
        self.assertFalse(joint(y, 3*y)["valid"])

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
                self.assertEqual(d["cable_force_kN"], 100)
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
