"""仅从既有结果重绘总览，不导入或执行实验与生产算法。"""
import hashlib
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/ecc_seed_validation_20261204_081148'
COLORS = dict(zip(('original', 'box', 'baseline', 'previous', 'ncc', 'cascade'),
                  ('#777777', '#2166ac', '#a6611a', '#7b3294', '#008b8b', '#d73027')))
LABELS = dict(zip(COLORS, ('原ECC旧结果', '原检测框初值复跑', 'baseline初值ECC',
                         '上一有效ECC初值（失锁后box重捕获）', '粗匹配初值ECC', '分级重试最终结果')))
RUG_COLOR = '#8b0000'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def snapshot(paths):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def main():
    summary_path = OUT / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    videos = summary['videos']
    assert len(videos) == 12
    inputs = [OUT / v['folder'] / 'per_frame_results.jsonl' for v in videos]
    assert len(set(inputs)) == 12
    manifest = json.loads((OUT / 'input_hashes_before.json').read_text(encoding='utf-8'))
    # 本次不解码源视频；保护全部既有清单文件（包括源视频）及历史脚本、当前批次数据/报告。
    protected = {ROOT / name for name in manifest}
    protected.update((ROOT / '.video_split_tmp').glob('*.py'))
    protected.discard(Path(__file__).resolve())
    protected.update(p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl', '.md'))
    protected.discard(OUT / 'overview_legend_validation.json')
    before = snapshot(protected)
    input_before = snapshot(inputs)
    overview = OUT / 'overview_12x4.png'
    review = OUT / 'review'
    assert OUT.is_dir()
    review.mkdir(exist_ok=True)
    backup = review / 'overview_12x4_before_legend_fix.png'
    old_hash = sha(overview)
    with overview.open('rb') as src, backup.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    assert sha(backup) == old_hash

    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei'], 'axes.unicode_minus': False,
                         'font.size': 8})
    fig, axes = plt.subplots(12, 4, figsize=(24, 34), dpi=150)
    fig.subplots_adjust(left=.045, right=.99, bottom=.025, top=.935, hspace=.64, wspace=.24)
    title = fig.suptitle('各方案失败处断线；底部红竖线仅表示最终级联缺失：全批1帧', fontsize=17, y=.993)
    note = fig.text(.5, .979, '原方案567失败已恢复566；dy / px；质量PASS不等于真实精度；时间为各视频内秒数',
                    ha='center', fontsize=11)
    legend = fig.legend([Line2D([], [], color=COLORS[m], lw=2) for m in COLORS],
                        [LABELS[m] for m in COLORS], loc='upper center', bbox_to_anchor=(.5, .969),
                        ncol=3, fontsize=11, frameon=True, columnspacing=2.5, handlelength=3)
    totals = {m: 0 for m in COLORS}
    panels = []
    events = []
    recovered = 0
    rug_count = 0
    for row, video in enumerate(videos):
        groups = {f'M{i}': [] for i in range(1, 5)}
        with inputs[row].open(encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                groups[record['pid']].append(record)
        stem = Path(video['video']).stem
        assert stem == video['folder']
        for col, (pid, records) in enumerate(groups.items()):
            ax = axes[row, col]
            t = [r['time_s'] for r in records]
            counts = {}
            for method, color in COLORS.items():
                counts[method] = sum(not r['results'][method]['ok'] for r in records)
                metric = video['metrics'][pid][method]
                assert len(records) == metric['frames']
                assert counts[method] == metric['frames'] - metric['pass']
                totals[method] += counts[method]
                y = [r['dy_px'][method] if r['results'][method]['ok'] else math.nan for r in records]
                y = [math.nan if value is None else value for value in y]
                ax.plot(t, y, color=color, lw=.65, alpha=.9)
            failed = [r for r in records if not r['results']['cascade']['ok']]
            if failed:
                ax.plot([r['time_s'] for r in failed], [.025] * len(failed), '|',
                        color=RUG_COLOR, markersize=9, markeredgewidth=1.6,
                        transform=ax.get_xaxis_transform(), clip_on=True)
                rug_count += len(failed)
            for r in failed:
                events.append({'video_stem': stem, 'pid': pid, 'frame_id': r['frame_id'], 'time_s': r['time_s']})
            recovered += sum(not r['results']['original']['ok'] and r['results']['cascade']['ok'] for r in records)
            panel_title = f'{stem} / {pid} · 最终FAIL {len(failed)}'
            ax.set_title(panel_title, fontsize=9, pad=7)
            ax.set_ylabel('dy / px')
            ax.set_xlabel('时间 / s', labelpad=2)
            ax.grid(alpha=.2)
            panels.append({'title': panel_title, 'video_stem': stem, 'pid': pid, 'fail_counts': counts})
    assert totals == {'original': 567, 'box': 567, 'baseline': 20, 'previous': 1, 'ncc': 1, 'cascade': 1}
    assert events == [{'video_stem': '47：30-49：30', 'pid': 'M3', 'frame_id': 1704, 'time_s': 85.2}]
    assert recovered == 566 and rug_count == 1
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # 以渲染后的边界验证总标题、注释、图例及首行子图不重叠。
    title_box, note_box, legend_box = [artist.get_window_extent(renderer) for artist in (title, note, legend)]
    first_row_top = max(ax.get_tightbbox(renderer).y1 for ax in axes[0])
    assert title_box.y0 > note_box.y1 > note_box.y0 > legend_box.y1
    assert legend_box.y0 > first_row_top
    fig.savefig(overview, dpi=150)
    plt.close(fig)
    with Image.open(overview) as image:
        image.verify()
    with Image.open(overview) as image:
        image.load()
        size = list(image.size)
        assert image.format == 'PNG' and size == [3600, 5100]
    after = snapshot(protected)
    input_after = snapshot(inputs)
    assert before == after and input_before == input_after
    result = {
        'status': 'PASS', 'scope': '仅展示修正，未运行算法，未修改原报告或哈希口径',
        'colors': COLORS, 'legend_labels': LABELS, 'rug': {'method': 'cascade', 'color': RUG_COLOR, 'count': rug_count},
        'fail_counts': totals, 'recovered_original_failures': recovered, 'final_unique_event': events[0],
        'panels': panels, 'subplot_count': len(panels), 'layout_no_top_overlap': True,
        'png': {'path': str(overview), 'size_px': size, 'verify_and_full_decode': True, 'sha256': sha(overview)},
        'backup': {'path': str(backup), 'sha256': sha(backup), 'original_sha256': old_hash, 'exclusive_create': True},
        'per_frame_hashes_before': input_before, 'per_frame_hashes_after': input_after,
        'per_frame_hashes_unchanged': input_before == input_after,
        'protected_file_count': len(before), 'protected_hashes_before': before, 'protected_hashes_after': after,
        'protected_hashes_unchanged': before == after,
    }
    validation = OUT / 'overview_legend_validation.json'
    with validation.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({'status': result['status'], 'size_px': size, 'fail_counts': totals,
                      'protected_file_count': len(before), 'per_frame_count': len(inputs),
                      'final_unique_event': events[0]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
