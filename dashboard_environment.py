"""District weather and live per-frame elongation estimates; no alarm writes."""
import bisect
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from utils.cable_force import CableStatics, load_force_config


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class EnvironmentService:
    def __init__(self, root, output_dir, cameras, *, force_path=None, window_s=30., amp_threshold=20.):
        self.root, self.output_dir, self.cameras = Path(root), Path(output_dir), cameras
        self.config = load_force_config(force_path)
        self.window_s, self.amp_threshold = window_s, amp_threshold
        self.models = {}
        for span in self.config.get('paired_spans', []):
            model = CableStatics(self.config['static_model'], span['L_m'])
            for pid in (span['low'], span['high']):
                self.models[pid] = model
        self.cache, self.rows = {}, {}
        self.lock = threading.RLock()
        self.selection_path = self.root / 'local_state' / 'weather_location.json'
        self.selection = {'id': '320300', 'fullname': '江苏省 / 徐州市（请选择区县）', 'level': 2}
        try:
            selection = json.loads(self.selection_path.read_text(encoding='utf-8'))
            if isinstance(selection, dict) and selection.get('id') and selection.get('level') == 3:
                self.selection = selection
        except (OSError, ValueError):
            pass

    def _weather_key(self):
        # 仅服务端读取；不得放到 frontend/public 或使用 VITE_ 变量导入前端。
        path = self.root / 'frontend' / 'weather.local.json'
        try:
            doc = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            raise ValueError('请在 frontend/weather.local.json 配置 tencent_map_key') from None
        except (OSError, ValueError):
            raise ValueError('frontend/weather.local.json 无法读取或 JSON 格式错误') from None
        key = doc.get('tencent_map_key') if isinstance(doc, dict) else None
        if not isinstance(key, str) or not key.strip():
            raise ValueError('请在 frontend/weather.local.json 填写 tencent_map_key')
        return key.strip()

    def _request(self, endpoint, params, ttl):
        key = self._weather_key()
        cache_key = (endpoint, tuple(sorted(params.items())))
        with self.lock:
            cached = self.cache.get(cache_key)
            if cached and cached[0] > time.monotonic():
                if isinstance(cached[1], str):
                    raise ValueError(cached[1])
                return cached[1]
            # 串行合并同一轮请求；失败缓存60秒，不让页面轮询放大外部请求。
            try:
                query = urlencode(dict(params, key=key))
                req = Request('https://apis.map.qq.com' + endpoint + '?' + query,
                              headers={'User-Agent': 'PVMonitor/1.0'})
                with urlopen(req, timeout=5) as response:
                    doc = json.load(response)
                if doc.get('status') != 0:
                    raise ValueError('天气/区划服务拒绝请求，请检查应用授权及额度')
            except Exception:
                message = '天气/区划查询失败，请检查应用凭据、权限、额度或网络'
                self.cache[cache_key] = (time.monotonic() + 60, message)
                raise ValueError(message) from None
            self.cache[cache_key] = (time.monotonic() + ttl, doc)
            return doc

    def districts(self, parent=''):
        if parent and not re.fullmatch(r'\d{6}', parent):
            raise ValueError('区划代码格式错误')
        doc = self._request('/ws/district/v1/getchildren', {'id': parent} if parent else {}, 86400)
        return [{'id': str(x['id']), 'fullname': x['fullname']} for x in doc['result'][0]]

    def select(self, code):
        if not isinstance(code, str) or not re.fullmatch(r'\d{6}', code):
            raise ValueError('区划代码格式错误')
        doc = self._request('/ws/district/v1/search', {'keyword': code}, 86400)
        row = next((x for x in doc['result'][0] if str(x['id']) == code and x.get('level') == 3), None)
        if not row:
            raise ValueError('请选择区县级地区')
        selection = {'id': code, 'fullname': row.get('address') or row['fullname'], 'level': 3}
        with self.lock:
            self.selection_path.parent.mkdir(exist_ok=True, parents=True)
            temp = self.selection_path.with_suffix('.tmp')
            with temp.open('w', encoding='utf-8') as f:
                json.dump(selection, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, self.selection_path)
            self.selection = selection
        return selection

    def weather(self):
        with self.lock:
            selection = dict(self.selection)
        base = {'location': selection, 'source': '腾讯位置服务', 'available': False,
                'temperature_c': None, 'observed_at': None}
        try:
            doc = self._request('/ws/weather/v1/', {'adcode': selection['id'], 'type': 'now'}, 600)
            row = doc['result']['realtime'][0]
            temperature = row['infos']['temperature']
            stamp = row['update_time']
            observed = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
            if observed.tzinfo is None:
                from datetime import timedelta
                observed = observed.replace(tzinfo=timezone(timedelta(hours=8)))
            age = time.time() - observed.timestamp()
            if str(row['adcode']) != selection['id'] or not finite(temperature) or not -90 <= temperature <= 65 or not -300 <= age <= 7200:
                raise ValueError('天气地区不匹配或数据已过期，未用于计算')
            return dict(base, available=True, temperature_c=temperature, observed_at=stamp,
                        weather=row['infos'].get('weather'), age_s=max(0, age))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return dict(base, error=str(exc) if isinstance(exc, ValueError) else '天气响应格式不正确')

    def temperature_snapshot(self, live):
        design = self.config['static_model']['design_temperature_c']
        sample = dict(temperature_c=design, basis='historical_design_assumption')
        if live:
            sample['basis'] = 'weather_unavailable_design_assumption'
            try:
                if self.selection_path.exists():
                    self.selection = json.loads(self.selection_path.read_text(encoding='utf-8'))
                w = self.weather()
                if w['available'] and w['location']['level'] == 3:
                    sample.update(temperature_c=w['temperature_c'], basis='air_temperature_proxy',
                                  observed_at=w['observed_at'], adcode=w['location']['id'])
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                pass  # Never block measurement on a weather failure.
        return sample

    def zero_snapshot(self, sample):
        return dict(sample, sag_by_pid_mm={pid: m.installed_at_temperature(sample['temperature_c'])['sag_mm']
                                           for pid, m in self.models.items()})

    def frame_tension(self, record, fixed_frame_id):
        """Per-frame production estimate, independent of static and spectral gates."""
        pid = record['pid']
        if not self.config.get('enabled') or pid not in self.models:
            return None
        if (not record.get('measurement_valid') or not record.get('continuous') or
                record.get('source') == 'hold' or not finite(record.get('cum_dy_mm')) or
                fixed_frame_id is None or record.get('reference_frame_id') != fixed_frame_id):
            return None
        model = self.models[pid]
        try:
            temp = record['thermal_sample']['temperature_c']
            key = (pid, temp)
            if not hasattr(self, '_equilibria'):
                self._equilibria = {}
            if key not in self._equilibria:
                if len(self._equilibria) >= 64:
                    self._equilibria.clear()
                self._equilibria[key] = model.installed_at_temperature(temp)
            eq = self._equilibria[key]
            geometry = model.thermal_geometry(eq, record['cum_dy_mm'], zero_sag_mm=record.get('zero_sag_mm'))
            estimate = model.incremental_tension(eq, geometry)
            return {k: estimate[k] for k in ('valid', 'reason', 'natural_length_m', 'signed_sag_mm',
                    'elastic_extension_mm', 'arc_increment_mm', 'tension_increment_kN', 'mean_axial_tension_kN')}
        except (TypeError, KeyError, ValueError):
            return None

    def _read_rows(self, cam):
        path = self.output_dir / 'marker' / cam / 'displacement.jsonl'
        try:
            stat = path.stat()
        except OSError:
            return {}
        signature = (stat.st_mtime_ns, stat.st_size)
        with self.lock:
            old = self.rows.get(cam)
            if old and old[0] == signature:
                return old[1]
            groups = {}
            with path.open(encoding='utf-8') as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue  # 正在写入的末行下次重新读取，不发布半条记录
                    if row.get('pid') in self.models and finite(row.get('ts')):
                        groups.setdefault(row['pid'], []).append(row)
            indexed = {}
            for pid, rows in groups.items():
                rows.sort(key=lambda x: x['ts'])
                anchors = [r for r in rows if r.get('source') == 'baseline_initial'
                           and r.get('measurement_valid') is True and r.get('continuous') is True
                           and r.get('cum_dy_mm') == 0]
                by_epoch = {}
                for a in anchors:
                    by_epoch.setdefault(a.get('capture_epoch'), []).append(a)
                indexed[pid] = ([r['ts'] for r in rows], rows, by_epoch)
            self.rows[cam] = (signature, indexed)
            return indexed

    def _simulate_sag(self, indexed, t, temperature):
        """Separate fixed-window simulation. Never change recorded frequencies or forces."""
        from marker_subpixel_tracker.gate_core import static_window_inputs
        from utils.cable_force import PairedForceEstimator
        w = self.window_s
        count = int(t // w)
        result = dict(t0=(count-1)*w if count else None, t1=count*w, spans={})
        if not count:
            return result
        def samples(pid, start):
            if pid not in indexed:
                return []
            times, rows, anchors = indexed[pid]
            data = []
            for r in rows[bisect.bisect_left(times, start):bisect.bisect_left(times, start+w)]:
                ref = self._anchor(r, anchors)
                valid = ref is not None and r['ts'] >= ref['ts'] and r.get('measurement_valid') is True
                data.append(dict(r, dy_mm=r.get('cum_dy_mm'), measurement_valid=valid))
            return data
        for span in self.config['paired_spans']:
            if not {span['low'], span['high']}.intersection(indexed):
                continue
            estimator = PairedForceEstimator(self.config, span)
            for state in estimator.sag_states.values():
                state.force_state = estimator.static.installed_at_temperature(temperature)
                state.force = state.force_state['mean_axial_tension_kN']
            for k in range(count):
                joint = static_window_inputs(samples(span['low'], k*w), samples(span['high'], k*w),
                                             self.config['paired_model'], w, True)
                estimator.prepare_static(joint, self.amp_threshold, temperature)
                physical = estimator.update(joint, (k+1)*w)
            result['spans'][span['id']] = {'sag_forces': physical.get('sag_forces', {})}
        return result

    @staticmethod
    def _anchor(row, anchors):
        candidates = anchors.get(row.get('capture_epoch'), [])
        anchor = candidates[0] if len(candidates) == 1 else None
        restored = row.get('restored_reference_frame_id')
        if not candidates and restored is not None:
            anchor = dict(frame_id=restored, ts=row['ts'])
        if anchor and anchor.get('frame_id') is not None and row.get('reference_frame_id') == anchor['frame_id']:
            return anchor
        return None

    def elongation(self, cam, t=None, temperature_mode='historical', manual_temperature=None):
        if cam not in self.cameras or self.cameras[cam].get('branch') != 'marker':
            raise ValueError('未知测振相机')
        if t is not None and (not finite(t) or t < 0):
            raise ValueError('播放时间无效')
        live = self.cameras[cam]['source_type'] == 'stream'
        if temperature_mode not in {'historical', 'current_air', 'manual'}:
            raise ValueError('未知回放温度模式')
        if live and temperature_mode != 'historical':
            raise ValueError('温度模拟仅用于历史视频回放')
        if temperature_mode == 'manual' and (not finite(manual_temperature) or not -90 <= manual_temperature <= 100):
            raise ValueError('手动温度须为 -90 至 100°C 的有限数值')
        if temperature_mode != 'manual' and manual_temperature is not None:
            raise ValueError('仅手动模式允许指定温度')
        weather = self.weather() if live or temperature_mode == 'current_air' else None
        design = self.config['static_model'].get('design_temperature_c', 20)
        use_air = bool(live and weather['available'] and weather['location'].get('level') == 3)
        temperature = weather['temperature_c'] if use_air else design
        basis = 'air_temperature_proxy' if use_air else 'historical_design_assumption' if not live else 'weather_unavailable_design_assumption'
        if not live and temperature_mode == 'current_air':
            if not weather['available'] or weather['location'].get('level') != 3:
                raise ValueError('当前气温模拟不可用：请选择区县并确认天气有效；未回退为设计温度')
            temperature, basis = weather['temperature_c'], 'replay_current_air_simulation'
        elif not live and temperature_mode == 'manual':
            temperature, basis = manual_temperature, 'replay_manual_simulation'
        indexed = self._read_rows(cam)
        newest_ts = max((v[0][-1] for v in indexed.values()), default=0)
        try:
            live_age = time.time() - (self.output_dir / 'marker' / cam / 'displacement.jsonl').stat().st_mtime
        except OSError:
            live_age = math.inf
        result = []
        thermal_states = {}
        for pid, (times, rows, anchors) in indexed.items():
            index = len(rows) - 1 if t is None else bisect.bisect_right(times, t) - 1
            if index < 0:
                continue
            row, model = rows[index], self.models[pid]
            anchor = self._anchor(row, anchors)
            out = {k: row.get(k) for k in ('pid', 'ts', 'frame_id', 'cum_dy_mm')}
            recorded = row.get('thermal_sample') or {}
            if temperature_mode == 'historical' and recorded and (not isinstance(recorded, dict) or
                    not finite(recorded.get('temperature_c')) or not -90 <= recorded['temperature_c'] <= 100):
                out.update(valid=False, mean_axial_tension_kN=None, reason='invalid_thermal_geometry',
                           calculation_temperature_c=None, temperature_basis='invalid_record')
                result.append(out)
                continue
            use_record = temperature_mode == 'historical' and finite(recorded.get('temperature_c'))
            row_temp = recorded['temperature_c'] if use_record else temperature
            row_basis = recorded.get('basis', 'recorded_temperature') if use_record else basis
            cache_key = (model, row_temp)
            if cache_key not in thermal_states:
                thermal_states[cache_key] = model.installed_at_temperature(row_temp)
            thermal = thermal_states[cache_key]
            zero = row.get('zero_sag_mm')
            simulated = temperature_mode != 'historical'
            out.update(valid=False, mean_axial_tension_kN=None, reason='invalid_displacement',
                       initial_natural_length_m=model.initial['natural_length_m'],
                       initial_sag_mm=model.initial['installed']['sag_mm'],
                       corrected_natural_length_m=thermal['natural_length_m'],
                       corrected_sag_mm=thermal['sag_mm'],
                       initial_arc_length_m=model.initial['installed']['arc_length_m'],
                       corrected_arc_length_m=thermal['arc_length_m'],
                       corrected_tension_kN=thermal['mean_axial_tension_kN'],
                       zero_basis=row.get('zero_basis', 'legacy_design_assumption'),
                       zero_temperature_c=row.get('zero_temperature_c'),
                       calculation_temperature_c=row_temp, temperature_basis=row_basis)
            target_ts = newest_ts if t is None else t
            if (live and live_age > 10) or target_ts - row['ts'] > 1:
                out['reason'] = 'stale_measurement'
            elif anchor is None or row.get('reference_frame_id') != anchor.get('frame_id'):
                out['reason'] = 'missing_or_unmatched_baseline'
            elif (row.get('measurement_valid') is True and row.get('continuous') is True
                  and finite(row.get('cum_dy_mm')) and row['ts'] >= anchor['ts']):
                try:
                    geometry = model.thermal_geometry(thermal, row['cum_dy_mm'], zero_sag_mm=zero, simulated=simulated)
                    out.update(model.incremental_tension(thermal, geometry))
                except ValueError as exc:
                    out['reason'] = str(exc)
            result.append(out)
        temps = {r['calculation_temperature_c'] for r in result}
        bases = {r['temperature_basis'] for r in result}
        simulation = None if temperature_mode == 'historical' else self._simulate_sag(indexed, newest_ts if t is None else min(t, newest_ts), temperature)
        return {'cam_id': cam, 'mode': 'live' if live else 'replay', 'requested_t': t,
                'temperature_c': next(iter(temps), temperature) if len(temps) <= 1 else None,
                'temperature_basis': next(iter(bases), basis) if len(bases) <= 1 else 'per_row',
                'simulated_window': simulation,
                'baseline_source': 'temperature_equilibrium' if simulation is not None else 'per_row_zero_basis',
                'shape_verified': False, 'alarm_enabled': False, 'cables': result,
                'weather': weather, 'computed_at': time.time()}
