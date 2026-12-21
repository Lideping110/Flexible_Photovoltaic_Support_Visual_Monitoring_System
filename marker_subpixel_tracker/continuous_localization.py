"""固定首参考的连续定位；只依赖 OpenCV 和 NumPy，不读取离线实验。

worker 每个 pid 每帧调用一次 resolve；缺检测调用 hold。只有
measurement_valid=True 才能作为可靠测量，不能把 center 非空等同于可靠。
center 是全帧坐标 ndarray，其他返回值均为有限 JSON 安全的 Python 值。
本模块不管理位移零点；较晚初始化不能要求 worker 重置已有零点。
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np


_NUMERIC_ERRORS = (cv2.error, ValueError, FloatingPointError, OverflowError,
                   np.linalg.LinAlgError)
_RADIUS = 12
_YY, _XX = np.mgrid[-12:13, -12:13]
_APPEARANCE_MASK = _XX * _XX + _YY * _YY <= 64


def _vector(value, size):
    if value is None:
        return None
    try:
        out = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError, OverflowError):
        return None
    return out.copy() if out.shape == (size,) and np.isfinite(out).all() else None


def _patch(gray, xy, radius=12):
    """拒绝边界填充，不把 getRectSubPix 的边界复制误当观测。"""
    h, w = gray.shape
    x, y = xy
    if not (radius <= x <= w - 1 - radius and
            radius <= y <= h - 1 - radius):
        raise ValueError('patch_bounds')
    out = cv2.getRectSubPix(gray, (radius * 2 + 1, radius * 2 + 1),
                            (float(x), float(y)))
    if not np.isfinite(out).all():
        raise ValueError('nonfinite_patch')
    return out


def _textured(patch):
    # 只排除数值退化，不引入改变实验召回率的额外纹理强度门。
    return bool(np.isfinite(patch).all() and float(np.var(patch)) > 0)


def _appearance(gray, xy, template):
    cur = _patch(gray, xy).astype(np.float64)
    a = (template.astype(np.float64) * 255)[_APPEARANCE_MASK]
    b = cur[_APPEARANCE_MASK]
    if float(np.var(a)) <= 0 or float(np.var(b)) <= 0:
        raise ValueError('degenerate_appearance')
    design = np.stack([a, np.ones_like(a)], axis=1)
    gain, bias = np.linalg.lstsq(design, b, rcond=None)[0]
    rmse = float(np.sqrt(np.mean((b - (gain * a + bias)) ** 2)))
    corr = float(np.corrcoef(a, b)[0, 1])
    gy, gx = np.gradient(_patch(gray, xy, 5).astype(np.float64))
    gradients = np.stack([gx.ravel(), gy.ravel()], axis=1)
    tensor = gradients.T @ gradients
    condition = float(np.linalg.cond(tensor))
    values = {'template_rmse': rmse, 'template_correlation': corr,
              'gradient_condition': condition, 'gain': float(gain),
              'bias': float(bias)}
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError('nonfinite_appearance')
    return values


def _ecc(gray, seed, reference, source):
    """返回 (候选中心或 None, JSON 安全诊断)，严格沿用已验证门。"""
    attempt = {'source': source, 'ok': False}
    if not np.isfinite(seed).all():
        attempt['reason'] = 'nonfinite_seed'
        return None, attempt
    attempt['seed'] = seed.tolist()
    try:
        current = _patch(gray, seed).astype(np.float32) / 255
        if not _textured(current):
            raise ValueError('degenerate_patch')
        warp = np.eye(2, 3, dtype=np.float32)
        cc, warp = cv2.findTransformECC(
            reference['template'], current, warp, cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 45, 1e-5),
            None, 3)
        if not np.isfinite(cc) or not np.isfinite(warp).all():
            raise ValueError('nonfinite_registration')
        shift = warp[:, 2].astype(np.float64)
        xy = seed + shift
        attempt.update(ecc_cc=float(cc), translation=shift.tolist(),
                       translation_norm=float(np.linalg.norm(shift)))
        attempt.update(_appearance(gray, xy, reference['template']))
        gates = []
        if not cc > .85:
            gates.append('ecc_cc')
        if not np.linalg.norm(shift) < 7:
            gates.append('translation_norm')
        if not attempt['template_rmse'] < 24:
            gates.append('template_rmse')
        if not attempt['template_correlation'] > .88:
            gates.append('template_correlation')
        if not attempt['gradient_condition'] < 30:
            gates.append('gradient_condition')
        attempt.update(ok=not gates, failed_gates=gates,
                       reason=','.join(gates) if gates else 'pass')
        return (xy if attempt['ok'] else None), attempt
    except _NUMERIC_ERRORS as exc:
        attempt['reason'] = str(exc).split('\n')[0]
        return None, attempt


def _ncc(gray, box_center, reference):
    attempt = {'source': 'ecc_ncc', 'ok': False}
    try:
        left, top = np.round(box_center - 35).astype(int)
        h, w = gray.shape
        if left < 0 or top < 0 or left + 71 > w or top + 71 > h:
            raise ValueError('roi_bounds')
        roi = gray[top:top + 71, left:left + 71].astype(np.float32) / 255
        if not _textured(roi) or not _textured(reference['template']):
            raise ValueError('degenerate_ncc')
        scores = cv2.matchTemplate(roi, reference['template'], cv2.TM_CCOEFF_NORMED)
        if not np.isfinite(scores).all():
            raise ValueError('nonfinite_ncc')
        _, peak, _, loc = cv2.minMaxLoc(scores)
        seed = np.array([left + loc[0] + 12, top + loc[1] + 12], dtype=float)
        xy, attempt = _ecc(gray, seed, reference, 'ecc_ncc')
        # NCC 不另设峰值门；仅最终 ECC 与外观门决定通过。
        attempt.update(ncc_peak=float(peak), roi=[int(left), int(top), 71, 71])
        return xy, attempt
    except _NUMERIC_ERRORS as exc:
        attempt['reason'] = str(exc).split('\n')[0]
        return None, attempt


class ContinuousLocalizer:
    """cfg 直接传 localization.ecc 字典；默认启用。

    resolve(pid, gray, box, baseline_center, baseline_continuous, frame_id,
            raw_id) 消费二维 uint8/float32、0..255 灰度帧和 xyxy 框。
    hold(pid, frame_id) 在缺检测时保持最近输出，并累计 held_frames。
    last(pid) 返回最近结果的副本（无状态返回 None），不推进帧号。
    states 按稳定 pid 隔离；调用方需要整段重启时应新建实例。

    source: baseline_initial / ecc_fixed / ecc_ncc / ecc_short /
            baseline_fallback / bootstrap_degraded / hold / baseline_compatibility。
    quality: reliable / degraded / held；只有前三种 source 为可靠测量。
    固定模板始终以首次可靠 baseline 为中心，anchor=0，跟踪同一个点；
    没有离线多帧 X 几何锚定，不建立或重置 worker 的位移零点。
    """

    def __init__(self, cfg=None):
        self.cfg = dict(cfg or {})
        self.enabled = bool(self.cfg.get('enabled', True))
        self.short_reference_max_age_frames = int(
            self.cfg.get('short_reference_max_age_frames', 5))
        if self.short_reference_max_age_frames < 0:
            raise ValueError('short_reference_max_age_frames 必须非负')
        self.states = {}

    def attach_init(self, init_dir, cam_id):
        """只恢复 fixed；普通重启禁止补建未提交的 pid，不触碰位移零点。"""
        if not self.enabled:
            return
        self.init_dir = Path(init_dir)
        self.cam_id = cam_id
        self.fixed_manifest = self.init_dir / 'ecc_fixed.json'
        self.fixed_entries = {}
        self.fixed_readonly = False
        try:
            files = {p.name for p in self.init_dir.glob('ecc_fixed*')}
            state_path = self.init_dir / 'init_state.json'
            if state_path.with_suffix('.json.tmp').exists():
                raise ValueError('存在未完成的身份初始化临时文件')
            if not files and not state_path.exists() and not (self.init_dir / 'init_frame.jpg').exists():
                return
            if not self.fixed_manifest.is_file() or not state_path.is_file():
                raise ValueError('旧初始化或崩溃残包：缺少模板清单或 init_state.json')
            saved = json.loads(state_path.read_text(encoding='utf-8'))
            if saved['cam_id'] != cam_id or saved['branch'] != 'marker':
                raise ValueError('初始化相机/分支不匹配')
            manifest = json.loads(self.fixed_manifest.read_text(encoding='utf-8'))
            if manifest['version'] != 1 or manifest['cam_id'] != cam_id:
                raise ValueError('模板版本/相机不匹配')
            entries = manifest['targets']
            if not isinstance(entries, dict):
                raise ValueError('模板清单格式错误')
            saved_pids = {t['pid'] for t in saved['targets']}
            if not set(entries).issubset(saved_pids):
                raise ValueError('模板与身份初始化不一致（可能为崩溃残包）')
            expected = {'ecc_fixed.json'}
            for pid, entry in entries.items():
                name = self._fixed_name(pid)
                expected.add(name)
                path = self.init_dir / name
                if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                    raise ValueError(f'{pid} 模板哈希不匹配')
                template = np.load(path, allow_pickle=False)
                reference = dict(entry['reference'], template=template)
                self._validate_fixed(reference)
                self._state(pid)['fixed'] = reference
                # PNG 仅供人查看；旧版只有 NPY 的初始化包仍可读取，不在重启时改写。
                if 'preview_sha256' in entry:
                    preview = path.with_suffix('.png')
                    expected.add(preview.name)
                    if hashlib.sha256(preview.read_bytes()).hexdigest() != entry['preview_sha256']:
                        raise ValueError(f'{pid} 模板预览哈希不匹配')
            if files != expected:
                raise ValueError('模板文件缺失、多余或存在未完成临时文件')
            # 清单中尚未建立的 pid 明确封存，重启不能用新首帧补建。
            self.fixed_entries = entries
            self.fixed_readonly = True
        except Exception as exc:
            raise RuntimeError(f'ECC 固定模板加载失败 ({self.init_dir}): {exc}；请使用 --refresh-init') from exc

    @staticmethod
    def _fixed_name(pid):
        if not isinstance(pid, str) or re.fullmatch(r'[A-Za-z0-9_-]+', pid) is None:
            raise ValueError('非法模板 pid')
        return f'ecc_fixed_{pid}.npy'

    @staticmethod
    def _validate_fixed(reference):
        template = reference['template']
        if (template.shape != (25, 25) or template.dtype != np.dtype('float32')
                or not np.isfinite(template).all()
                or np.min(template) < 0 or np.max(template) > 1
                or not _textured(template)
                or float(np.var(template[_APPEARANCE_MASK])) <= 0):
            raise ValueError('模板尺寸/dtype/有限性/范围/纹理错误')
        for key in ('center', 'box_center'):
            xy = _vector(reference[key], 2)
            if xy is None or (xy < 0).any():
                raise ValueError(f'模板坐标错误: {key}')
            reference[key] = xy
        if (type(reference['frame_id']) is not int or reference['frame_id'] < 0
                or type(reference['raw_id']) is not int):
            raise ValueError('模板诊断帧号/raw_id 错误')

    @staticmethod
    def _atomic_fixed(path, writer):
        tmp = path.with_name(path.name + '.tmp')
        with tmp.open('xb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)

    def _save_fixed(self, pid, reference):
        if not hasattr(self, 'init_dir'):
            return
        try:
            self._validate_fixed(reference)
            path = self.init_dir / self._fixed_name(pid)
            if path.exists() or pid in self.fixed_entries:
                raise ValueError('禁止覆盖既有固定模板')
            preview = path.with_suffix('.png')
            if preview.exists():
                raise ValueError('禁止覆盖既有模板预览')
            image = np.rint(reference['template'] * 255).clip(0, 255).astype(np.uint8)
            ok, encoded = cv2.imencode('.png', image)
            if not ok:
                raise ValueError('模板 PNG 编码失败')
            self._atomic_fixed(path, lambda f: np.save(f, reference['template'], allow_pickle=False))
            self._atomic_fixed(preview, lambda f: f.write(encoded.tobytes()))
            entry = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'preview_sha256': hashlib.sha256(preview.read_bytes()).hexdigest(),
                     'reference': {k: (v.tolist() if isinstance(v, np.ndarray) else int(v))
                                   for k, v in reference.items() if k != 'template'}}
            entries = dict(self.fixed_entries, **{pid: entry})
            manifest = {'version': 1, 'cam_id': self.cam_id, 'targets': entries}
            data = json.dumps(manifest, ensure_ascii=False, allow_nan=False, sort_keys=True).encode('utf-8')
            self._atomic_fixed(self.fixed_manifest, lambda f: f.write(data))
            self.fixed_entries = entries
        except Exception as exc:
            raise RuntimeError(f'ECC 固定模板保存失败 ({pid}): {exc}；请使用 --refresh-init') from exc

    def _state(self, pid):
        return self.states.setdefault(pid, {
            'fixed': None, 'short': None, 'last': None, 'held_frames': 0,
            'last_frame_id': None, 'max_frame_id': None, 'raw_id': None})

    def _advance(self, state, frame_id, raw_id=None, has_raw=False):
        events = []
        previous = state['last_frame_id']
        if previous is not None and frame_id <= previous:
            state['short'] = None
            events.append('frame_not_monotonic_short_cleared')
        if has_raw and previous is not None and raw_id != state['raw_id']:
            state['short'] = None
            events.append('raw_id_changed_short_cleared_fixed_preserved')
        can_update = state['max_frame_id'] is None or frame_id > state['max_frame_id']
        state['max_frame_id'] = max(frame_id, state['max_frame_id']) if state['max_frame_id'] is not None else frame_id
        state['last_frame_id'] = frame_id
        if has_raw:
            state['raw_id'] = raw_id
        return can_update, events

    def _result(self, state, center, source, quality, valid, frame_id,
                reason, baseline=None, baseline_continuous=False,
                attempts=None, reference_frame_id=None):
        result = {
            'center': None if center is None else np.asarray(center, dtype=float).copy(),
            'source': source, 'quality': quality, 'measurement_valid': bool(valid),
            'continuous': bool(valid), 'held_frames': int(state['held_frames']),
            'frame_id': int(frame_id), 'reference_frame_id': reference_frame_id,
            'reason': reason,
            'baseline_center': None if baseline is None else baseline.tolist(),
            'baseline_continuous': bool(baseline_continuous),
            'attempts': attempts or []}
        if reference_frame_id is None and state['fixed'] is not None:
            result['reference_frame_id'] = int(state['fixed']['frame_id'])
        if attempts:
            for key in ('ecc_cc', 'template_correlation', 'template_rmse',
                        'gradient_condition'):
                if key in attempts[-1]:
                    result[key] = attempts[-1][key]
        state['last'] = copy.deepcopy(result)
        return result

    def last(self, pid):
        """读取最近输出副本，不更新可靠参考、不增加保持计数。"""
        state = self.states.get(pid)
        return None if state is None else copy.deepcopy(state['last'])

    def hold(self, pid, frame_id, reason='missing_detection'):
        """缺检测也每帧调用；不能作为 measurement_valid 测量消费。"""
        state = self._state(pid)
        _, events = self._advance(state, int(frame_id))
        return self._hold_result(state, int(frame_id), ';'.join(events + [reason]))

    def _hold_result(self, state, frame_id, reason, baseline=None,
                     baseline_continuous=False, attempts=None):
        last = state['last']
        state['held_frames'] += 1
        return self._result(state, None if last is None else last['center'],
                            'hold', 'held', False, frame_id, reason, baseline,
                            baseline_continuous, attempts)

    def _reference(self, gray, xy, box_center, frame_id, raw_id):
        template = _patch(gray, xy).astype(np.float32) / 255
        if not _textured(template):
            raise ValueError('degenerate_reference')
        # 圆域不能退化，否则后续 gain/bias 回归没有可辨识性。
        if float(np.var(template[_APPEARANCE_MASK])) <= 0:
            raise ValueError('degenerate_reference_appearance')
        return {'template': template, 'center': xy.copy(),
                'box_center': box_center.copy(), 'frame_id': int(frame_id),
                'raw_id': int(raw_id)}

    def verify_fixed(self, pid, gray, box):
        """Check historical appearance without updating any short-term reference."""
        fixed = self.states.get(pid, {}).get('fixed')
        if fixed is None:
            return False
        box = np.asarray(box, dtype=float)
        center = (box[:2] + box[2:]) / 2
        xy, _ = _ecc(gray, center + fixed['center'] - fixed['box_center'], fixed, 'ecc_fixed')
        if xy is None:
            xy, _ = _ncc(gray, center, fixed)
        return xy is not None and bool(np.all(xy >= box[:2]) and np.all(xy <= box[2:]))

    def resolve(self, pid, gray, box, baseline_center, baseline_continuous,
                frame_id, raw_id):
        state = self._state(pid)
        if self.enabled and getattr(self, 'fixed_readonly', False) and state['fixed'] is None:
            raise RuntimeError(f'ECC 固定模板缺少 pid={pid}（新增或上次尚未完成）；请使用 --refresh-init')
        frame_id = int(frame_id)
        can_update, events = self._advance(state, frame_id, raw_id, True)
        baseline = _vector(baseline_center, 2)
        box = _vector(box, 4)
        inside = bool(baseline is not None and box is not None and
                      box[0] <= baseline[0] <= box[2] and
                      box[1] <= baseline[1] <= box[3])
        attempts = []
        if not self.enabled:
            state['held_frames'] = 0
            return self._result(state, baseline, 'baseline_compatibility',
                                'reliable' if baseline is not None and baseline_continuous else 'degraded',
                                baseline is not None and baseline_continuous,
                                frame_id, 'ecc_disabled', baseline, baseline_continuous)
        gray = np.asarray(gray)
        image_ok = gray.ndim == 2 and gray.size > 0 and gray.dtype in (np.uint8, np.float32)
        box_ok = box is not None and box[2] > box[0] and box[3] > box[1]
        if image_ok and box_ok:
            box_center = (box[:2] + box[2:]) / 2
            fixed = state['fixed']
            if fixed is None and inside and baseline_continuous and can_update:
                try:
                    fixed = self._reference(gray, baseline, box_center, frame_id, raw_id)
                    self._save_fixed(pid, fixed)
                    state['fixed'] = fixed
                    state['short'] = fixed
                    state['held_frames'] = 0
                    return self._result(state, baseline, 'baseline_initial', 'reliable',
                                        True, frame_id, ';'.join(events + ['initial_baseline_anchor_zero']),
                                        baseline, baseline_continuous)
                except _NUMERIC_ERRORS as exc:
                    events.append('initialization_rejected:' + str(exc).split('\n')[0])
            elif fixed is not None:
                seed = box_center + fixed['center'] - fixed['box_center']
                xy, attempt = _ecc(gray, seed, fixed, 'ecc_fixed')
                attempts.append(attempt)
                if xy is None:
                    xy, attempt = _ncc(gray, box_center, fixed)
                    attempts.append(attempt)
                if xy is not None:
                    if can_update:
                        try:
                            state['short'] = self._reference(gray, xy, box_center, frame_id, raw_id)
                        except _NUMERIC_ERRORS as exc:
                            events.append('short_update_rejected:' + str(exc).split('\n')[0])
                    state['held_frames'] = 0
                    return self._result(state, xy, attempt['source'], 'reliable', True,
                                        frame_id, ';'.join(events + ['pass']), baseline,
                                        baseline_continuous, attempts)
                short = state['short']
                if (short is not None and short['raw_id'] == raw_id and
                        0 < frame_id - short['frame_id'] <= self.short_reference_max_age_frames):
                    # q_t = q_s + u；框位移仅提供种子，ECC 残差补回总位移 u。
                    seed = short['center'] + box_center - short['box_center']
                    xy, attempt = _ecc(gray, seed, short, 'ecc_short')
                    attempts.append(attempt)
                    if xy is not None:
                        state['held_frames'] = 0
                        return self._result(state, xy, 'ecc_short', 'degraded', False,
                                            frame_id, ';'.join(events + ['short_without_independent_geometry']),
                                            baseline, baseline_continuous, attempts,
                                            int(short['frame_id']))
        else:
            events.append('invalid_gray_or_box')
        if inside:
            state['held_frames'] = 0
            source = 'baseline_fallback' if state['fixed'] is not None else 'bootstrap_degraded'
            return self._result(state, baseline, source, 'degraded', False, frame_id,
                                ';'.join(events + ['baseline_unvalidated']), baseline,
                                baseline_continuous, attempts)
        return self._hold_result(state, frame_id,
                                 ';'.join(events + ['no_valid_candidate']), baseline,
                                 baseline_continuous, attempts)
