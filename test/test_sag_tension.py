"""Sag force quantity and hold-state regression."""
import unittest
from utils.cable_force import CableStatics, SagForceState, load_force_config


class SagTensionTests(unittest.TestCase):
    def test_static_gate_does_not_disable_independent_peak(self):
        import math
        from marker_subpixel_tracker.gate_core import evaluate_pair
        from marker_subpixel_tracker.target_branch import make_target_selector, select_dual_frequencies
        from utils.cable_force import PairedForceEstimator
        cfg = load_force_config()
        span = cfg['paired_spans'][0]
        est = PairedForceEstimator(cfg, span)
        eq = est.static.installed_at_temperature(2)
        def signal(amp):
            return [dict(frame_id=i, raw_track_id=1, source_fps=20., measurement_valid=True,
                         continuous=True, dy_mm=amp*math.sin(2*math.pi*1.8*i/20),
                         zero_sag_mm=eq['sag_mm'], thermal_sample=dict(temperature_c=2)) for i in range(600)]
        calm = signal(1)
        a = evaluate_pair(calm, calm, cfg['paired_model'], 30)
        first = est.update(a, 30)['sag_forces']['M1']
        self.assertAlmostEqual(first['cable_force_kN'], eq['mean_axial_tension_kN'], places=5)
        for reason, rows in [('strong_vibration', signal(30)), ('load_anomaly', [dict(x, load_anomaly=True) for x in calm]),
                             ('nonpositive_absolute_sag', [dict(x, dy_mm=-100.) for x in calm]),
                             ('mixed_reference', [dict(x, capture_epoch=i//300) for i,x in enumerate(calm)])]:
            joint = evaluate_pair(rows, calm, cfg['paired_model'], 30)
            est.prepare_static(joint, 20)
            select_dual_frequencies(joint, make_target_selector(cfg, span), 1)
            self.assertIsNone(joint['sag_selected_frequency_hz'])
            if reason == 'strong_vibration':
                self.assertTrue(joint['valid'])
            forces = est.update(joint, 60)['sag_forces']
            self.assertEqual(forces['M1']['reason'], reason)
            self.assertTrue(forces['M1']['held'])
            self.assertEqual(forces['M1']['updated_at'], 30)
            self.assertFalse(forces['M2']['held'])

    def test_mean_and_components_hold_together(self):
        cfg = load_force_config()
        model = CableStatics(cfg['static_model'], cfg['paired_spans'][0]['L_m'])
        state = SagForceState(model)
        initial = state.update(None, False, 0)
        self.assertEqual(initial['force_quantity'], 'mean_axial_tension')
        for row in (initial, state.update(15, True, 30)):
            self.assertLess(row['horizontal_force_kN'], row['mean_axial_tension_kN'])
            self.assertLess(row['mean_axial_tension_kN'], row['end_force_kN'])
            self.assertEqual(row['cable_force_kN'], row['mean_axial_tension_kN'])
        accepted = state.update(30, True, 60)
        held = state.update(None, False, 90)
        for key in ('cable_force_kN', 'mean_axial_tension_kN', 'horizontal_force_kN', 'end_force_kN'):
            self.assertEqual(accepted[key], held[key])
        result = model.invert_sag(model.initial['installed']['sag_mm'] + 30)
        mean_from_length = model.EA * (result['arc_length_m'] / result['inferred_natural_length_m'] - 1) / 1000
        self.assertAlmostEqual(result['mean_axial_tension_kN'], mean_from_length, places=8)


if __name__ == '__main__':
    unittest.main()
