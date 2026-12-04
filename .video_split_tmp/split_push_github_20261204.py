"""把未推送提交按文件体积拆成小提交，逐批正常推送；不删文件、不重写远程历史。
拆分链从 origin/main 当前 HEAD 出发，最终 tree 与本地 HEAD 完全一致。
原提交保存在 backup/current-head-cc794e3 分支。
"""
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
ENV = os.environ.copy()
ENV.pop('PYTHONPATH', None)
ENV['PYTHONDONTWRITEBYTECODE'] = '1'
BATCH_BYTES = 60 * 1024 * 1024


def git(*args, extra_env=None, input_bytes=None):
    env = ENV.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.check_output(['git', *args], cwd=str(ROOT), env=env, input=input_bytes)


def main():
    base = git('rev-parse', 'origin/main').decode().strip()
    head = git('rev-parse', 'HEAD').decode().strip()
    head_tree = git('rev-parse', 'HEAD^{tree}').decode().strip()
    assert git('rev-parse', 'backup/current-head-cc794e3').decode().strip() == head
    assert git('rev-parse', base + '^{commit}')
    entries = {}
    for rec in git('ls-tree', '-r', '-z', 'HEAD').split(b'\x00'):
        if not rec:
            continue
        meta, path = rec.split(b'\t', 1)
        mode, typ, sha = meta.split()
        entries[path.decode('utf-8', 'surrogateescape')] = (mode.decode(), sha.decode())
    diff = git('diff', '--name-only', '-z', '--no-renames', base, 'HEAD')
    changed = [p.decode('utf-8', 'surrogateescape') for p in diff.split(b'\x00') if p]
    sizes = {}
    for path in changed:
        sizes[path] = int(git('cat-file', '-s', entries[path][1]).decode()) if path in entries else 0
    batches = []
    current, current_bytes = [], 0
    for path in sorted(changed, key=lambda p: (-sizes[p], p)):
        if current and current_bytes + sizes[path] > BATCH_BYTES:
            batches.append(current)
            current, current_bytes = [], 0
        current.append(path)
        current_bytes += sizes[path]
    if current:
        batches.append(current)
    index_path = ROOT / '.git' / 'split_push_index_20261204'
    if index_path.exists():
        index_path.unlink()
    index_env = {'GIT_INDEX_FILE': str(index_path)}
    git('read-tree', base, extra_env=index_env)
    previous, commits = base, []
    for i, batch in enumerate(batches, 1):
        for path in batch:
            if path in entries:
                mode, sha = entries[path]
                git('update-index', '--add', '--cacheinfo', mode, sha, path, extra_env=index_env)
            else:
                git('update-index', '--force-remove', path, extra_env=index_env)
        tree = git('write-tree', extra_env=index_env).decode().strip()
        commit = git('commit-tree', tree, '-p', previous, '-m', f'sync batch {i}/{len(batches)}').decode().strip()
        commits.append(commit)
        previous = commit
    assert git('rev-parse', previous + '^{tree}').decode().strip() == head_tree
    out = ROOT / 'output' / ('github_split_plan_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False)
    report = {
        'base': base, 'original_head': head, 'head_tree': head_tree,
        'split_tip': previous, 'split_tree': git('rev-parse', previous + '^{tree}').decode().strip(),
        'batch_count': len(batches), 'file_count': len(changed),
        'total_bytes': sum(sizes.values()), 'batch_bytes_limit': BATCH_BYTES,
        'commits': commits,
        'batches': [{'index': i, 'commit': c, 'file_count': len(b), 'bytes': sum(sizes[p] for p in b),
                     'sample': b[:6]} for i, (c, b) in enumerate(zip(commits, batches), 1)],
    }
    (out / 'plan.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(str(out / 'plan.json'))
    print(json.dumps({k: report[k] for k in ('batch_count', 'file_count', 'total_bytes', 'split_tip')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
