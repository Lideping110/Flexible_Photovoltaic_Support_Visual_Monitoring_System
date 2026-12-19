"""Inspect old/new diameter fits on the exact first decoded video frame.

No production files are modified. Old function is read from a Git revision;
only its function definition is compiled, not the entire historical module.
"""
import argparse
import ast
from datetime import datetime
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import marker_subpixel_tracker.features as features

ROOT = Path(__file__).resolve().parent


def save_png(path, image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise IOError(f'Cannot encode {path}')
    data.tofile(str(path))


def historical_function(revision):
    source = subprocess.check_output(
        ['git', 'show', f'{revision}:marker_subpixel_tracker/features.py'],
        cwd=ROOT, text=True, encoding='utf-8')
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'measure_outer_diameter_px')
    namespace = dict(vars(features))
    exec(compile(ast.Module(body=[node], type_ignores=[]),
                 '<historical diameter function>', 'exec'), namespace)
    return namespace['measure_outer_diameter_px'], source


def pack(result):
    if result is None:
        return None
    diameter, center, radius = result
    return dict(diameter_px=float(diameter), center_px=[float(v) for v in center],
                radius_px=float(radius), mm_per_px=100./float(diameter))


def main():
    parser = argparse.ArgumentParser(description='首帧新旧外径拟合局部放大对照，不修改主线')
    parser.add_argument('--video', type=Path,
                        default=ROOT/'marker_video/1203/back/capture_20261203_144000.mp4')
    parser.add_argument('--init-state', type=Path, default=ROOT/
                        'output/back10_sag_full_20261214_170707/capture_20261203_144000/run/marker/marker_cam_01/init/init_state.json')
    parser.add_argument('--old-ref', default='HEAD', help='包含旧外径函数的Git版本；默认HEAD')
    parser.add_argument('--pids', nargs='+', help='仅输出指定目标，例如M1 M3')
    parser.add_argument('--zoom', type=int, default=6)
    parser.add_argument('--margin', type=int, default=24, help='拟合圆和检测框外额外保留的原图像素')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.zoom < 1 or args.margin < 0:
        parser.error('zoom must be positive; margin must be nonnegative')
    state = json.loads(args.init_state.read_text(encoding='utf-8'))
    targets = [t for t in state['targets'] if not args.pids or t['pid'] in args.pids]
    if not targets:
        parser.error('No matching targets')
    cap = cv2.VideoCapture(str(args.video))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise RuntimeError('Cannot decode video first frame')
    old_fn, old_source = historical_function(args.old_ref)
    revision = subprocess.check_output(['git', 'rev-parse', args.old_ref], cwd=ROOT,
                                       text=True).strip()
    out = args.output or ROOT/'output'/('circle_inspection_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if not out.parent.is_dir():
        raise FileNotFoundError(f'Parent directory must exist: {out.parent}')
    out.mkdir(exist_ok=False)
    save_png(out/'source_frame_000000.png', frame)
    results = []
    colors = {'old': (0, 0, 255), 'new': (0, 210, 0)}
    for target in targets:
        box = np.asarray(target['box'], dtype=float)
        fits = {'old': pack(old_fn(frame, box)),
                'new': pack(features.measure_outer_diameter_px(frame, box))}
        bounds = [box.tolist()]
        for fit in fits.values():
            if fit:
                cx, cy = fit['center_px']; r = fit['radius_px']
                bounds.append([cx-r, cy-r, cx+r, cy+r])
        a = np.array(bounds)
        x0 = max(0, int(np.floor(a[:, 0].min()))-args.margin)
        y0 = max(0, int(np.floor(a[:, 1].min()))-args.margin)
        x1 = min(frame.shape[1], int(np.ceil(a[:, 2].max()))+args.margin+1)
        y1 = min(frame.shape[0], int(np.ceil(a[:, 3].max()))+args.margin+1)
        crop = frame[y0:y1, x0:x1]
        enlarged = cv2.resize(crop, None, fx=args.zoom, fy=args.zoom,
                              interpolation=cv2.INTER_NEAREST)
        def point(x, y):
            # Align with nearest-neighbour enlarged source pixel centers.
            return (round((x-x0+.5)*args.zoom-.5), round((y-y0+.5)*args.zoom-.5))
        def panel(title, modes):
            image = enlarged.copy()
            if modes:
                cv2.rectangle(image, point(box[0], box[1]), point(box[2], box[3]),
                              (0, 220, 255), 1, cv2.LINE_AA)
                center = target.get('baseline', {}).get('center')
                if center:
                    cv2.drawMarker(image, point(*center), (255, 255, 0),
                                   cv2.MARKER_CROSS, 22, 1, cv2.LINE_AA)
                for mode in modes:
                    fit = fits[mode]
                    if fit:
                        c = point(*fit['center_px'])
                        cv2.circle(image, c, round(fit['radius_px']*args.zoom),
                                   colors[mode], 2, cv2.LINE_AA)
                        cv2.drawMarker(image, c, colors[mode], cv2.MARKER_CROSS,
                                       14, 1, cv2.LINE_AA)
            canvas = cv2.copyMakeBorder(image, 66, 0, 0, 0, cv2.BORDER_CONSTANT,
                                        value=(25, 25, 25))
            cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, 'RED=old GREEN=new YELLOW=box CYAN=measurement',
                        (8, 49), cv2.FONT_HERSHEY_SIMPLEX, .38,
                        (230, 230, 230), 1, cv2.LINE_AA)
            return canvas
        panels = [panel(target['pid']+' | RAW (nearest-neighbor zoom)', []),
                  panel('OLD fit', ['old']), panel('NEW fit', ['new']),
                  panel('BOTH fits', ['old', 'new'])]
        sheet = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        save_png(out/f"{target['pid']}_comparison.png", sheet)
        save_png(out/f"{target['pid']}_raw_zoom.png", enlarged)
        for mode, fit in fits.items():
            if fit:
                cx, cy = fit['center_px']
                fit['center_inside_box'] = bool(box[0] <= cx <= box[2] and box[1] <= cy <= box[3])
        results.append(dict(pid=target['pid'], detection_box=box.tolist(),
                            measurement_center=target.get('baseline', {}).get('center'),
                            crop_bounds=[x0, y0, x1, y1], fits=fits))
    import hashlib
    report = dict(video=str(args.video.resolve()), frame_id=0,
                  init_state=str(args.init_state.resolve()), old_revision=revision,
                  old_features_sha256=hashlib.sha256(old_source.encode()).hexdigest(),
                  current_features_sha256=hashlib.sha256(Path(features.__file__).read_bytes()).hexdigest(),
                  zoom=args.zoom, interpolation='nearest-neighbor; no added image detail',
                  note='Default init state must correspond to frame 0 of this video. Fits are calibration circles, not displacement measurement centers.',
                  markers=results)
    (out/'comparison_metadata.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                               encoding='utf-8')
    print('OUTPUT', out)
    for row in results:
        print(row['pid'], json.dumps(row['fits'], ensure_ascii=False))


if __name__ == '__main__':
    main()
