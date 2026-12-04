# -*- coding: utf-8 -*-
"""离线只读验收，不导入实验脚本、不调用生产 main、不写任何结果文件。

用法：python verify_seed_validation_20261204.py 新output绝对路径 --schema adapter.json
先执行 --describe-schema 查看适配契约。未知schema或未配置检查项退出2，不能算验收通过。
适配文件由主执行者按最终schema填写；点路径只解释字典键，{method}/{video}/{folder}
可用于统计路径；逐帧文件路径相对视频folder，其他文件路径相对新output。
"""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'output/batch_baseline_ecc_20261203_185123'

CONTRACT = {
    'videos': 'videos', 'video': 'video', 'folder': 'folder',
    'rows_file': 'per_frame_results.jsonl', 'frame': 'frame_id', 'pid': 'pid',
    'methods': ['baseline', 'previous_valid', 'wide_ncc', 'cascade'],
    'result': 'results.{method}', 'ok': 'ok', 'xy': 'xy',
    'cascade': 'cascade', 'selected': 'selected_method',
    'cascade_attempts': 'attempts',
    'original_selected_value': 'original',
    'stat_paths': {
        'pass': 'seeds.{method}.all_pass',
        'recovered': 'seeds.{method}.recovered_original_failures',
        'lost': 'seeds.{method}.lost_original_successes'
    },
    'global_stat_paths': {
        'pass': 'seeds.{method}.all_pass',
        'recovered': 'seeds.{method}.recovered_original_failures',
        'lost': 'seeds.{method}.lost_original_successes'
    },
    'hash_manifest': {'file': 'summary.json', 'path': 'integrity.before_sha256',
                      'base': 'repo'},
    'required_protected': [],
    'required_artifacts': ['index.html'],
    'stateful_methods': {
        'previous_valid': {'seed': 'seed', 'provenance': 'seed_source'}
    },
    'source_dir': 'babiao/1202'
}


class Incomplete(Exception):
    pass


def get(obj, path):
    for key in path.split('.') if path else []:
        if not isinstance(obj, dict) or key not in obj:
            raise Incomplete('缺少schema字段：' + path)
        obj = obj[key]
    return obj


def load(path):
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise AssertionError(f'{path}:{number} JSON损坏') from exc


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def finite_xy(value):
    return (isinstance(value, list) and len(value) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) for x in value))


def result_ok(result, schema):
    value = get(result, schema['ok'])
    require(isinstance(value, bool), 'ok必须是JSON布尔值')
    if value:
        require(finite_xy(get(result, schema['xy'])), 'PASS坐标必须是有限二维数值')
    return value


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.add(attrs['id'])
        for name in ('href', 'src', 'poster'):
            if attrs.get(name):
                self.links.append(attrs[name])
        if attrs.get('srcset'):
            raise Incomplete('存在srcset，需要增加对应链接适配，不能跳过')


def inspect_html(output):
    pages = list(output.rglob('*.html')) + list(output.rglob('*.htm'))
    require(any(p.name.lower() == 'index.html' for p in pages), '缺少index.html')
    parsed = {}
    for page in pages:
        parser = Links()
        parser.feed(page.read_text(encoding='utf-8-sig'))
        parsed[page.resolve()] = parser
    count = 0
    for page, parser in parsed.items():
        for link in parser.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            require(not url.path.startswith('/'), f'不是相对链接：{page}: {link}')
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            require(target.exists(), f'链接目标不存在：{page}: {link}')
            if url.fragment and target in parsed:
                require(unquote(url.fragment) in parsed[target].ids,
                        f'HTML锚点不存在：{page}: {link}')
            count += 1
    return count


def inspect_media(paths):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise Incomplete('媒体验收需要opencv-python和numpy') from exc
    decoded = {}
    images = videos = 0
    for path in sorted(set(p.resolve() for p in paths)):
        require(path.is_file() and path.stat().st_size > 0, f'媒体缺失或空文件：{path}')
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}:
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            require(image is not None and image.size > 0, f'图像不可解码：{path}')
            images += 1
        else:
            cap = cv2.VideoCapture(str(path))
            try:
                require(cap.isOpened(), f'视频不可打开：{path}')
                metadata = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                count = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    require(frame is not None and frame.size > 0, f'空视频帧：{path}:{count}')
                    count += 1
                require(count > 0, f'视频没有可解码帧：{path}')
                require(metadata <= 0 or count == metadata,
                        f'视频提前截断：{path} 解码{count}/元数据{metadata}')
                decoded[path] = count
                videos += 1
            finally:
                cap.release()
    return {'images': images, 'videos': videos}, decoded


def compare_stats(container, paths, counts, context, method):
    for metric in ('pass', 'recovered', 'lost'):
        if metric not in paths:
            raise Incomplete('未配置统计检查：' + metric)
        path = paths[metric].format(method=method, **context)
        actual = get(container, path)
        require(actual == counts[metric],
                f'统计不符 {context} {method} {metric}: 声明{actual}，复算{counts[metric]}')


def verify(output, schema):
    for field in CONTRACT:
        if field not in schema:
            raise Incomplete('适配契约未配置：' + field)
    require(output.is_absolute() and output.is_dir(), '新output必须是已存在的绝对目录')
    require(output.resolve() != OLD.resolve(), '不得把旧output当作新结果')
    summary = load(output / 'summary.json')
    old_summary = load(OLD / 'summary.json')
    old_videos = {v['video']: v for v in old_summary['videos']}
    videos = get(summary, schema['videos'])
    names = [get(v, schema['video']) for v in videos]
    require(len(names) == len(set(names)) == 12, '应恰好12个唯一视频')
    require(set(names) == set(old_videos), '视频集合必须和旧批次完全一致')
    methods = schema['methods']
    require(methods and len(methods) == len(set(methods)), '方法集合为空或重复')
    require(schema['cascade'] in methods, '级联方法未包含在methods')
    if not schema['required_protected']:
        raise Incomplete('required_protected必须显式列出需保护的生产文件，不能默认跳过')
    manifest_config = schema['hash_manifest']
    manifest = get(load(output / manifest_config['file']), manifest_config['path'])
    require(isinstance(manifest, dict) and bool(manifest), '保护hash清单为空')
    hash_base = {'repo': ROOT, 'output': output}.get(manifest_config['base'])
    if hash_base is None:
        raise Incomplete('hash_manifest.base仅支持repo或output')
    protected = {(hash_base / name).resolve(): digest for name, digest in manifest.items()}
    required = {OLD / 'summary.json'}
    required.update((ROOT / p).resolve() for p in schema['required_protected'])
    sources = {}
    totals = {method: Counter() for method in methods}
    source_total = target_total = 0
    for video in videos:
        name = get(video, schema['video'])
        folder = get(video, schema['folder'])
        old = old_videos[name]
        expected_frames = old['source']['decoded_frames']
        source_total += expected_frames
        source = (ROOT / schema['source_dir'] / name).resolve()
        sources[source] = expected_frames
        old_path = OLD / old['folder'] / 'per_frame_results.jsonl'
        required.update({source, old_path.resolve()})
        originals = {(r['frame_id'], r['pid']): r['ecc'] for r in rows(old_path)}
        expected_keys = {(fid, pid) for fid in range(expected_frames) for pid in ('M1', 'M2', 'M3', 'M4')}
        require(set(originals) == expected_keys, f'旧结果覆盖异常：{name}')
        seen = set()
        counts = {method: Counter() for method in methods}
        for row in rows(output / folder / schema['rows_file']):
            key = (get(row, schema['frame']), get(row, schema['pid']))
            require(key in originals and key not in seen, f'重复或越界目标帧：{name}:{key}')
            seen.add(key)
            original = originals[key]
            results = {method: get(row, schema['result'].format(method=method)) for method in methods}
            for method, result in results.items():
                ok = result_ok(result, schema)
                counts[method].update({'pass': int(ok),
                                       'recovered': int(ok and not original['ok']),
                                       'lost': int(not ok and original['ok'])})
            cascade = results[schema['cascade']]
            selected = get(cascade, schema['selected'])
            attempts = get(cascade, schema['cascade_attempts'])
            require(isinstance(attempts, dict), f'级联attempts应为方法到结果的字典：{name}:{key}')
            if original['ok']:
                require(result_ok(cascade, schema), f'级联丢失原PASS：{name}:{key}')
                require(get(cascade, schema['xy']) == original['xy'], f'级联改动原PASS坐标：{name}:{key}')
                require(selected == schema['original_selected_value'], f'原PASS来源不可溯源：{name}:{key}')
            else:
                require(bool(attempts), f'原FAIL缺少级联尝试记录：{name}:{key}')
                for candidate, attempt in attempts.items():
                    require(candidate in results and candidate != schema['cascade'], f'未知级联候选：{candidate}')
                    require(attempt == results[candidate], f'级联候选与独立结果不一致：{name}:{key}:{candidate}')
                if result_ok(cascade, schema):
                    require(selected in attempts and result_ok(attempts[selected], schema), f'恢复结果无有效来源：{name}:{key}')
                    require(get(cascade, schema['xy']) == get(attempts[selected], schema['xy']), f'恢复坐标和来源不一致：{name}:{key}')
                else:
                    require(not any(result_ok(a, schema) for a in attempts.values()), f'级联忽略成功候选：{name}:{key}')
            for method, fields in schema['stateful_methods'].items():
                result = results[method]
                require(finite_xy(get(result, fields['seed'])), f'状态方法缺少有限seed：{method}:{key}')
                provenance = get(result, fields['provenance'])
                require(isinstance(provenance, (str, dict)) and bool(provenance), f'状态方法缺少来源：{method}:{key}')
        require(seen == expected_keys, f'目标帧遗漏：{name} {len(seen)}/{len(expected_keys)}')
        target_total += len(seen)
        for method in methods:
            compare_stats(video, schema['stat_paths'], counts[method], {'video': name, 'folder': folder}, method)
            totals[method].update(counts[method])
    require(source_total == 20400, f'源帧总量应为20400，实际{source_total}')
    require(target_total == 81600, f'目标帧总量应为81600，实际{target_total}')
    for method in methods:
        compare_stats(summary, schema['global_stat_paths'], totals[method], {}, method)
    require(required <= protected.keys(), '保护hash清单缺失：' + str(sorted(str(p) for p in required - protected.keys())))
    for path, digest in protected.items():
        require(isinstance(digest, str) and len(digest) == 64, f'不是SHA256：{path}')
        require(path.is_file() and sha(path) == digest.lower(), f'来源hash改变或文件缺失：{path}')
    for artifact in schema['required_artifacts']:
        require((output / artifact).is_file(), '必需产物不存在：' + artifact)
    suffixes = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}
    media = [p for p in output.rglob('*') if p.is_file() and p.suffix.lower() in suffixes]
    require(any(p.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.webm'} for p in media), '新输出无视频')
    require(any(p.suffix.lower() in {'.png', '.jpg', '.jpeg'} for p in media), '新输出无图像')
    media_report, decoded = inspect_media(media + list(sources))
    for path, expected in sources.items():
        require(decoded[path] == expected, f'源视频帧数改变：{path}')
    links = inspect_html(output)
    # 验收期间再次计算，避免只在启动时证明来源未改变。
    for path, digest in protected.items():
        require(sha(path) == digest.lower(), f'验收期间来源hash变化：{path}')
    return {'status': 'PASS', 'source_frames': source_total, 'target_frames': target_total,
            'methods': totals, 'protected_files': len(protected), 'relative_links': links,
            'media': media_report,
            'limitations': ['SHA256与运行前清单比对；不单独证明清单的生成时点。',
                            '状态来源字段检查不等于重放状态递推；如需重放应补充最终schema适配。',
                            'PASS和恢复只表示既有质量门，不是真实几何中心正确性的证明。']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('--schema', type=Path)
    parser.add_argument('--describe-schema', action='store_true')
    args = parser.parse_args()
    if args.describe_schema:
        print(json.dumps(CONTRACT, ensure_ascii=False, indent=2))
        return 0
    try:
        if args.output is None or args.schema is None:
            raise Incomplete('必须提供新output绝对路径及--schema适配文件；--describe-schema可查看契约')
        report = verify(args.output, load(args.schema))
    except Incomplete as exc:
        print(json.dumps({'status': 'INCOMPLETE_SCHEMA', 'message': str(exc)}, ensure_ascii=False))
        return 2
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({'status': 'FAIL', 'message': str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
