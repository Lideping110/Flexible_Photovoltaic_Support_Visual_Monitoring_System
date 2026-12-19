"""Weather adapter and frame-aligned force regression; no external paid requests."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dashboard_environment import EnvironmentService


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.folder = self.root / 'output/marker/cam'
        self.folder.mkdir(parents=True)
        self.cam = {'cam': {'branch': 'marker', 'source_type': 'file'}}
        rows = [{'pid': 'M1', 'ts': 0, 'frame_id': 0, 'reference_frame_id': 0,
                 'source': 'baseline_initial', 'measurement_valid': True, 'continuous': True, 'cum_dy_mm': 0},
                {'pid': 'M1', 'ts': 1, 'frame_id': 20, 'reference_frame_id': 0,
                 'measurement_valid': True, 'continuous': True, 'cum_dy_mm': 10},
                {'pid': 'M1', 'ts': 2, 'frame_id': 40, 'reference_frame_id': 0,
                 'measurement_valid': False, 'continuous': False, 'cum_dy_mm': 20}]
        (self.folder / 'displacement.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.service = EnvironmentService(self.root, self.root / 'output', self.cam)

    def tearDown(self):
        self.tmp.cleanup()

    def test_replay_does_not_query_current_weather(self):
        with patch.object(self.service, 'weather', side_effect=AssertionError('must not query')):
            a = self.service.elongation('cam', .5)
            b = self.service.elongation('cam', 1)
        self.assertEqual(a['cables'][0]['frame_id'], 0)
        self.assertGreater(b['cables'][0]['mean_axial_tension_kN'], a['cables'][0]['mean_axial_tension_kN'])
        self.assertEqual(b['temperature_basis'], 'historical_design_assumption')
        row = b['cables'][0]
        self.assertAlmostEqual(row['corrected_natural_length_m'], row['initial_natural_length_m'])
        self.assertAlmostEqual(row['corrected_sag_mm'], row['initial_sag_mm'])
        self.assertIsNone(self.service.elongation('cam', 2)['cables'][0]['mean_axial_tension_kN'])
        self.assertEqual(self.service.elongation('cam', 9)['cables'][0]['reason'], 'stale_measurement')

    def test_replay_temperature_modes(self):
        original = self.service.elongation('cam', 1)['cables'][0]
        manual = self.service.elongation('cam', 1, 'manual', 2)['cables'][0]
        self.assertEqual(manual['calculation_temperature_c'], 2)
        self.assertLess(manual['signed_sag_mm'], original['signed_sag_mm'])
        self.assertAlmostEqual(manual['signed_sag_mm'], manual['corrected_sag_mm'] + 10)
        self.assertGreater(manual['mean_axial_tension_kN'], original['mean_axial_tension_kN'])
        with patch.object(self.service, 'weather', return_value={'available': True, 'temperature_c': 2, 'location': {'level': 3}}):
            air = self.service.elongation('cam', 1, 'current_air')['cables'][0]
        self.assertEqual(air['mean_axial_tension_kN'], manual['mean_axial_tension_kN'])
        with patch.object(self.service, 'weather', return_value={'available': False}):
            with self.assertRaises(ValueError):
                self.service.elongation('cam', 1, 'current_air')
        for value in (float('nan'), float('inf'), 101, -91, None):
            with self.assertRaises(ValueError):
                self.service.elongation('cam', 1, 'manual', value)
        self.cam['cam']['source_type'] = 'stream'
        with self.assertRaises(ValueError):
            self.service.elongation('cam', 1, 'manual', 2)

    def test_restored_reference_and_epoch_isolation(self):
        path = self.folder / 'displacement.jsonl'
        r = dict(pid='M1', ts=1, measurement_valid=True, continuous=True, capture_epoch=1,
                 source='ecc_fixed', cum_dy_mm=0, reference_frame_id=8, restored_reference_frame_id=8,
                 thermal_sample=dict(temperature_c=2, basis='air_temperature_proxy'),
                 zero_sag_mm=self.service.models['M1'].installed_at_temperature(2)['sag_mm'])
        path.write_text(json.dumps(r)+'\n'+json.dumps(dict(r, ts=2, capture_epoch=2, restored_reference_frame_id=None)))
        report = self.service.elongation('cam', 1)
        self.assertEqual(report['temperature_c'], 2)
        self.assertEqual(report['cables'][0]['tension_increment_kN'], 0)
        self.assertEqual(self.service.elongation('cam', 2)['cables'][0]['reason'], 'missing_or_unmatched_baseline')

    def test_dynamic_force_uses_current_natural_length(self):
        m = self.service.models['M1']
        for temp in (2, 20, 45):
            eq = m.installed_at_temperature(temp)
            r = dict(pid='M1', thermal_sample={'temperature_c':temp}, measurement_valid=True,
                     continuous=True, reference_frame_id=7, load_anomaly=True)
            forces = []
            for d in (eq['sag_mm'], 0, -120, 120, -160):
                r['cum_dy_mm'] = d - m.initial['installed']['sag_mm']
                f = self.service.frame_tension(r, 7)
                self.assertTrue(f['valid'])
                self.assertAlmostEqual(f['natural_length_m'], eq['natural_length_m'])
                self.assertAlmostEqual(f['mean_axial_tension_kN'], m.EA*f['elastic_extension_mm']/1e6/eq['natural_length_m'])
                self.assertAlmostEqual(f['mean_axial_tension_kN'] - eq['mean_axial_tension_kN'], f['tension_increment_kN'])
                forces.append(f['mean_axial_tension_kN'])
            self.assertEqual(forces[0], eq['mean_axial_tension_kN'])
            self.assertLess(forces[1], forces[0])
            self.assertEqual(forces[2], forces[3])
            self.assertGreater(forces[4], forces[2])
            self.assertIsNone(self.service.frame_tension(r, 8))
            self.assertIsNone(self.service.frame_tension(dict(r, continuous=False), 7))

    def test_live_temperature_and_fallback(self):
        self.cam['cam']['source_type'] = 'stream'
        with patch.object(self.service, 'weather', return_value={'available': True, 'temperature_c': 5, 'location': {'level': 3}}):
            result = self.service.elongation('cam', 1)
        self.assertEqual(result['temperature_basis'], 'air_temperature_proxy')
        self.assertEqual(result['temperature_c'], 5)
        row = result['cables'][0]
        self.assertEqual(row['calculation_temperature_c'], 5)
        self.assertLess(row['corrected_natural_length_m'], row['initial_natural_length_m'])
        self.assertLess(row['corrected_sag_mm'], row['initial_sag_mm'])
        self.assertAlmostEqual(row['signed_sag_mm'], row['initial_sag_mm'] + 10)
        model = self.service.models['M1']
        expected = model.installed_at_temperature(5)
        self.assertAlmostEqual(row['corrected_natural_length_m'], expected['natural_length_m'])
        self.assertAlmostEqual(row['corrected_sag_mm'], expected['sag_mm'])
        with patch.object(self.service, 'weather', return_value={'available': False}):
            result = self.service.elongation('cam', 1)
        self.assertEqual(result['temperature_basis'], 'weather_unavailable_design_assumption')

    def test_weather_timestamp_and_region_validation(self):
        doc = {'result': {'realtime': [{'adcode': '320300', 'update_time': datetime.now(timezone.utc).isoformat(), 'infos': {'temperature': 2}}]}}
        with patch.object(self.service, '_request', return_value=doc):
            self.assertTrue(self.service.weather()['available'])
            doc['result']['realtime'][0]['update_time'] = '2020-01-01T00:00:00+08:00'
            self.assertFalse(self.service.weather()['available'])
        self.assertIsNone(self.service.weather()['temperature_c'])

    def test_key_is_local_backend_config_not_environment(self):
        with patch.dict('os.environ', {'PV_TENCENT_MAP_KEY': 'ignored-environment-value'}):
            with self.assertRaises(ValueError):
                self.service._weather_key()
        folder = self.root / 'frontend'
        folder.mkdir()
        config = folder / 'weather.local.json'
        config.write_text(json.dumps({'tencent_map_key': 'test-only-local-key'}))
        self.assertEqual(self.service._weather_key(), 'test-only-local-key')
        config.write_text('{broken')
        with self.assertRaises(ValueError):
            self.service._weather_key()

    def test_district_save_and_restore(self):
        doc = {'result': [[{'id': '320312', 'fullname': '铜山区', 'address': '江苏省徐州市铜山区', 'level': 3}]]}
        with patch.object(self.service, '_request', return_value=doc):
            self.service.select('320312')
        other = EnvironmentService(self.root, self.root / 'output', self.cam)
        self.assertEqual(other.selection['id'], '320312')


if __name__ == '__main__':
    unittest.main()
