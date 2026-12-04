"""逐个把拆分提交推到 origin/main，带重试和断点续传；不删除文件、不强制推送。"""
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
ENV = os.environ.copy()
ENV.pop('PYTHONPATH', None)
ENV['PYTHONDONTWRITEBYTECODE'] = '1'
PLAN = ROOT / 'output/github_split_plan_20261204_134511/plan.json'


def git(*args, timeout=None):
    return subprocess.run(['git', '-c', 'http.version=HTTP/1.1', *args], cwd=str(ROOT), env=ENV,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=timeout, text=True, errors='replace')


def remote_head(retries=12):
    last = ''
    for attempt in range(1, retries + 1):
        r = subprocess.run(['git', '-c', 'http.version=HTTP/1.1', 'ls-remote', '--heads', 'origin', 'main'],
                           cwd=str(ROOT), env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=90, errors='replace')
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.split()[0]
        last = (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else 'empty'
        print(f'REMOTE_HEAD_RETRY {attempt}/{retries}: {last}', flush=True)
        time.sleep(min(2 * attempt, 10))
    raise RuntimeError('无法读取远程 main: ' + last)


def main():
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    commits = plan['commits']
    log_path = PLAN.parent / 'push_progress.json'
    progress = {'started_at': datetime.now().astimezone().isoformat(),
                'base': plan['base'], 'target_tip': plan['split_tip'],
                'pushed': [], 'failed': None, 'done': False}
    if log_path.exists():
        progress = json.loads(log_path.read_text(encoding='utf-8'))
    current = remote_head()
    print('REMOTE_HEAD', current, flush=True)
    # 断点：远程已前进到某个拆分提交则从下一批继续
    start_index = 0
    for i, commit in enumerate(commits, 1):
        if commit == current:
            start_index = i
    if current == plan['base']:
        start_index = 0
    elif start_index == 0:
        raise RuntimeError(f'远程 {current} 不在拆分链中，停止以避免非快进推送')
    print('START_INDEX', start_index, flush=True)
    for i, commit in enumerate(commits, 1):
        if i <= start_index:
            continue
        ok = False
        for attempt in range(1, 6):
            try:
                print(f'PUSH {i}/{len(commits)} {commit} attempt={attempt}', flush=True)
                r = git('push', 'origin', commit + ':refs/heads/main', timeout=1800)
                tail = (r.stdout or '').strip().splitlines()[-4:]
                print('\n'.join(tail), flush=True)
                if r.returncode == 0:
                    ok = True
                    break
            except subprocess.TimeoutExpired:
                print(f'_TIMEOUT {i} attempt={attempt}', flush=True)
            try:
                head = remote_head(retries=6)
                print(f'REMOTE_HEAD_AFTER {head}', flush=True)
            except RuntimeError as exc:
                print(f'REMOTE_HEAD_QUERY_FAILED: {exc}', flush=True)
            time.sleep(min(2 * attempt, 10))
        if not ok:
            try:
                failed_head = remote_head(retries=6)
            except RuntimeError:
                failed_head = 'unknown'
            progress['failed'] = {'index': i, 'commit': commit, 'remote_head': failed_head}
            log_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding='utf-8')
            print('STOPPED at batch', i, flush=True)
            return
        progress['pushed'].append({'index': i, 'commit': commit, 'at': datetime.now().astimezone().isoformat()})
        log_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding='utf-8')
    final = remote_head()
    if final != plan['split_tip']:
        progress['failed'] = {'index': None, 'commit': None, 'remote_head': final, 'reason': 'tip mismatch'}
        log_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding='utf-8')
        raise RuntimeError(f'远程终点不匹配: {final} != {plan["split_tip"]}')
    # 同步本地 main / origin/main 到拆分链终点；tree 与原点相同，不改动任何工作区文件。
    subprocess.check_call(['git', 'update-ref', 'refs/heads/main', plan['split_tip']], cwd=str(ROOT), env=ENV)
    subprocess.check_call(['git', 'update-ref', 'refs/remotes/origin/main', plan['split_tip']], cwd=str(ROOT), env=ENV)
    progress['done'] = True
    progress['finished_at'] = datetime.now().astimezone().isoformat()
    progress['remote_tip'] = final
    log_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding='utf-8')
    print('DONE', final, flush=True)


if __name__ == '__main__':
    main()
