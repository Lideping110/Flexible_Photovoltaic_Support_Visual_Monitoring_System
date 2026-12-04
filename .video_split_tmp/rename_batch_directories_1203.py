import hashlib
import html
import json
import re
import struct
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path('D:/Flexible_Photovoltaic_Support_Visual_Monitoring_System')
BASE = ROOT / 'output/batch_baseline_ecc_20261203_185123'
MANIFEST = BASE / 'directory_rename_manifest.json'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_manifest(data):
    MANIFEST.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []

    def handle_starttag(self, tag, attrs):
        self.refs.extend(value for key, value in attrs if key in ('href', 'src') and value)

    handle_startendtag = handle_starttag


assert BASE.is_dir() and not MANIFEST.exists(), '批次不存在或manifest已存在，拒绝覆盖'
summary_text = (BASE / 'summary.json').read_text(encoding='utf-8')
index_text = (BASE / 'index.html').read_text(encoding='utf-8')
delivery_text = (BASE / 'delivery_verification.json').read_text(encoding='utf-8')
summary = json.loads(summary_text)
delivery = json.loads(delivery_text)
mapping = [{'old': v['folder'], 'new': Path(v['video']).stem, 'video': v['video'],
            'historical_runtime_absolute_path': str(BASE / v['folder']),
            'current_delivery_absolute_path': str(BASE / Path(v['video']).stem)} for v in summary['videos']]
assert len(mapping) == 12
assert [m['old'] for m in mapping] == [f'{i:02d}' for i in range(1, 13)]
assert len({m['new'].casefold() for m in mapping}) == 12
for m in mapping:
    assert (BASE / m['old']).is_dir() and not (BASE / m['new']).exists()
    assert m['new'] not in ('.', '..') and not any(c in m['new'] for c in '/\\:*?"<>|')
print(json.dumps(mapping, ensure_ascii=False, indent=2), flush=True)

# 缓存批次所有文件哈希；目录内文件一律不改内容。
before = {}
for f in sorted(BASE.rglob('*')):
    if f.is_file():
        before[f.relative_to(BASE).as_posix()] = {'bytes': f.stat().st_size, 'sha256': digest(f)}
protected = json.loads((BASE / 'input_hashes_before.json').read_text(encoding='utf-8'))
protected_current = {}
for name in protected:
    f = ROOT / name
    if f.suffix.lower() != '.mp4':
        protected_current[name] = digest(f) if f.is_file() else None

manifest = {
    'schema_version': 1,
    'created_at': datetime.now().astimezone().isoformat(),
    'status': 'prepared',
    'naming_convention': '目录名严格等于summary.json videos[].video的stem，保留全角冒号；Path.rename，目标存在即停止，不覆盖。',
    'mapping': mapping,
    'historical_path_policy': 'provenance、log、encoding_command、config、input_hashes、历史审计输入/哈希键中的旧绝对路径及相对路径均为运行/审计当时路径，原文保留。目录映射用于定位当前交付文件，不声称算法运行于新路径。summary和delivery_verification的既有数值结论仍属于原运行；此次只改交付索引字段。',
    'historical_audit_files_preserved': ['baseline_identity_check.json', 'quality_audit_all.json', 'quality_audit_01_07.json', 'review/validation.json', 'hash_verification.json', 'input_hashes_before.json', 'input_hashes_after.json', 'parameters.json'],
    'before_files': before,
    'protected_nonvideo_current_sha256': protected_current,
    'protected_files_already_missing_before_rename': [name for name, value in protected_current.items() if value is None],
    'protected_note': '既有124项保护清单不改写；本次比较非视频保护文件操作前后当前哈希，不重置或伪造历史哈希。外部源视频及巨大旧视频未写入、未重新哈希。',
    'templates': [],
    'renamed': [],
}
for m in mapping:
    audit = json.loads((BASE / m['old'] / 'reference_anchor_audit.json').read_text(encoding='utf-8'))
    entry = {'folder': m['new'], 'video': m['video'], 'targets': {}}
    for pid in ('M1', 'M2', 'M3', 'M4'):
        f = BASE / m['old'] / (pid + '_fixed_reference.png')
        with f.open('rb') as stream:
            header = stream.read(24)
        assert header[:8] == b'\x89PNG\r\n\x1a\n'
        width, height = struct.unpack('>II', header[16:24])
        assert (width, height) == (25, 25), (m['old'], pid, width, height)
        a = audit[pid]
        assert a['ok'] and not a['fallback_to_baseline']
        entry['targets'][pid] = {'template_size_px': [width, height], 'frame0_crop_origin_xy': a['origin'],
                                 'geometric_anchor_xy': a['anchor'], 'anchor_minus_origin_xy': a['offset']}
    manifest['templates'].append(entry)
manifest['template_coordinate_definition'] = 'origin是首帧25×25亚像素裁剪的中心坐标（不是左上角）；anchor是多帧、多尺度X模型拟合映射到参考帧后聚合的几何交点；offset=anchor-origin，二者不是同一概念。仅核查既有PNG头及审计数据，不重跑算法。'
save_manifest(manifest)
for m in mapping:
    assert not (BASE / m['new']).exists(), '目标冲突，停止'
    (BASE / m['old']).rename(BASE / m['new'])
    manifest['renamed'].append(m['old'])
    save_manifest(manifest)

new_index = index_text
new_summary = summary_text
new_delivery = delivery_text
changes = []
for m in mapping:
    old, new = m['old'], m['new']
    new_index = re.sub(r'((?:href|src)=["\'])' + re.escape(old) + r'/', lambda match: match[1] + new + '/', new_index)
    new_summary, count = re.subn(r'("folder"\s*:\s*)"' + old + '"', lambda match: match[1] + json.dumps(new, ensure_ascii=False), new_summary)
    assert count == 1
    for row in delivery['output_video_validations']:
        if row['path'].startswith(old + '/'):
            previous = row['path']
            current = new + previous[len(old):]
            new_delivery = new_delivery.replace(json.dumps(previous, ensure_ascii=False), json.dumps(current, ensure_ascii=False))
            changes.append({'old': previous, 'new': current})

# 只替换可见文字中的编号指引，不改历史JSON内容。
def visible_rewrite(match):
    text = match[1]
    for m in mapping:
        old, new = m['old'], m['new']
        text = re.sub(r'(?<![\w：])' + old + r'(?=/M[1-4]|唯一|与原有主线|。|；)', lambda _: new, text)
    text = text.replace('未修改summary、metrics或生产代码', '原质量审计未修改summary、metrics或生产代码；此次目录整理仅更新交付索引元数据')
    return '>' + text + '<'
new_index = re.sub(r'>([^<>]*)<', visible_rewrite, new_index)
note = '<div class="note"><h2>交付目录命名说明</h2><p>12段目录现按源视频stem命名，保留全角冒号；历史编号与当前目录对应关系、全部文件SHA-256及48个25×25模板的origin/anchor坐标见<a href="directory_rename_manifest.json">目录改名清单</a>。运行时配置、命令、日志、历史审计路径与哈希保持原文；其中旧路径不是当前交付路径。origin为首帧裁剪中心，anchor为拟合几何交点，并非同一概念。本次未重跑算法。</p></div>'
new_index = new_index.replace('</h1>', '</h1>' + note, 1)
(BASE / 'index.html').write_text(new_index, encoding='utf-8')
(BASE / 'summary.json').write_text(new_summary, encoding='utf-8')
(BASE / 'delivery_verification.json').write_text(new_delivery, encoding='utf-8')
manifest['modified_delivery_files'] = ['index.html', 'summary.json', 'delivery_verification.json']
manifest['delivery_relative_path_changes'] = changes
manifest['status'] = 'renamed_verifying'
save_manifest(manifest)

stats = []
for m in mapping:
    old_files = {k[len(m['old']) + 1:]: v for k, v in before.items() if k.startswith(m['old'] + '/')}
    current_files = {}
    for f in sorted((BASE / m['new']).rglob('*')):
        if f.is_file():
            current_files[f.relative_to(BASE / m['new']).as_posix()] = {'bytes': f.stat().st_size, 'sha256': digest(f)}
    assert current_files == old_files, m
    stats.append({'old': m['old'], 'new': m['new'], 'file_count_before': len(old_files), 'file_count_after': len(current_files),
                  'bytes_before': sum(v['bytes'] for v in old_files.values()), 'bytes_after': sum(v['bytes'] for v in current_files.values()),
                  'all_sha256_equal': True, 'mp4_count': sum(k.lower().endswith('.mp4') for k in old_files),
                  'png_count': sum(k.lower().endswith('.png') for k in old_files)})
for name, record in before.items():
    if name.split('/')[0] in {m['old'] for m in mapping} or name in manifest['modified_delivery_files']:
        continue
    assert digest(BASE / name) == record['sha256'], name
for name, value in protected_current.items():
    current = digest(ROOT / name) if (ROOT / name).is_file() else None
    assert current == value, name
links = []
for page in BASE.rglob('*.html'):
    parser = Links()
    parser.feed(page.read_text(encoding='utf-8'))
    for ref in parser.refs:
        u = urlsplit(ref)
        assert not u.scheme and not u.netloc, ('非本地链接', ref)
        target = page.parent / unquote(u.path)
        assert target.exists(), (page, ref)
        links.append({'page': page.relative_to(BASE).as_posix(), 'reference': ref, 'exists': True})
for row in json.loads(new_delivery)['output_video_validations']:
    assert (BASE / row['path']).is_file(), row['path']
assert all(v['folder'] == Path(v['video']).stem for v in json.loads(new_summary)['videos'])
assert not any((BASE / m['old']).exists() for m in mapping)
manifest.update(status='completed', completed_at=datetime.now().astimezone().isoformat(), directory_integrity=stats,
                html_link_verification={'parser': 'html.parser.HTMLParser', 'count': len(links), 'missing': [], 'links': links},
                protected_nonvideo_files_unchanged=True, unchanged_other_batch_files=True,
                template_count=48, all_templates_25x25=True)
save_manifest(manifest)
print('COMPLETED', json.dumps({'directories': stats, 'links': len(links), 'protected_nonvideo': len(protected_current), 'templates': 48}, ensure_ascii=False), flush=True)
