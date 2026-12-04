"""Finish remaining changes via DIRECT connection (no proxy), batched + retry, no force."""
import os, subprocess, json, time, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = os.environ.copy()
env.pop('PYTHONPATH', None)
for k in ('HTTPS_PROXY','HTTP_PROXY','https_proxy','http_proxy','ALL_PROXY','all_proxy'):
    env.pop(k, None)
OUT = ROOT/'output/github_sync_finish_20261204'
OUT.mkdir(exist_ok=True)

def git(*args, timeout=None):
    return subprocess.run(['git','-c','http.version=HTTP/1.1',*args],cwd=ROOT,env=env,
                          capture_output=True,text=True,timeout=timeout)

def need(*args):
    r = git(*args)
    return r.stdout.strip()

def push_with_retry(retries=15):
    for i in range(1, retries+1):
        r = git('push','origin','main', timeout=240)
        tail=(r.stderr or r.stdout).strip().splitlines()
        print(f'  push try {i}:', 'OK' if r.returncode==0 else (tail[-1] if tail else ''), flush=True)
        if r.returncode==0:
            return True
        time.sleep(min(2*i, 10))
    return False

def remote_head():
    for i in range(1, 10):
        r = git('ls-remote','--heads','origin','main', timeout=90)
        if r.returncode==0 and r.stdout.strip():
            return r.stdout.split()[0]
        time.sleep(min(2*i, 8))
    return None

def main():
    base = need('rev-parse','HEAD')
    print('BASE', base, flush=True)
    raw = subprocess.check_output(['git','status','--porcelain=v1','-z','--untracked-files=all'],cwd=ROOT,env=env)
    records=[(x[:2].decode(), x[3:].decode('utf-8')) for x in raw.split(b'\0') if x]
    # 排除本同步脚本自身产生的进度文件，避免自我引用
    records=[(s,p) for s,p in records if not p.startswith('output/github_sync_finish_20261204/')]
    assert all(s in (' M',' D','??') for s,_ in records), set(s for s,_ in records)
    deletes={p for s,p in records if s==' D'}
    paths=[p for _,p in records]
    before={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths if p not in deletes}
    batches=[]; cur=[]; size=0
    for p in sorted(paths, key=lambda x:(-((ROOT/x).stat().st_size if x not in deletes else 0), x)):
        n=(ROOT/p).stat().st_size if p not in deletes else 0
        if cur and size+n > 18*1024*1024:
            batches.append(cur); cur=[]; size=0
        cur.append(p); size+=n
    if cur: batches.append(cur)
    report={'base':base,'files':len(paths),'deletes':len(deletes),'batches':len(batches),'items':[],'done':False}
    def save(): (OUT/'progress.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    save()
    print('BATCHES',len(batches),flush=True)
    for i,b in enumerate(batches,1):
        for p in b:
            if p in deletes: assert not (ROOT/p).exists(),p
            else: assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==before[p],p
        # 分批 add，避免 Windows CreateProcess 命令行长度限制 (WinError 206)
        for j in range(0, len(b), 40):
            a=git('add','--',*b[j:j+40])
            assert a.returncode==0, a.stderr
        c=git('commit','-m',f'Sync results batch finish {i}/{len(batches)}')
        assert c.returncode==0, c.stderr
        commit=need('rev-parse','HEAD')
        entry={'index':i,'commit':commit,'files':len(b),'pushed':False}
        report['items'].append(entry); save()
        print('BATCH',i,'/',len(batches),commit,flush=True)
        if not push_with_retry():
            print('STOPPED: push failed batch',i,flush=True)
            save(); return
        entry['pushed']=True; save()
    remote=remote_head()
    local=need('rev-parse','HEAD')
    actual_deletes={p.decode('utf-8') for p in subprocess.check_output(
        ['git','diff','--name-only','-z','--diff-filter=D',base,'HEAD'],cwd=ROOT,env=env).split(b'\0') if p}
    report.update(done=(remote==local), remote_tip=remote, local_tip=local,
                  deletes_synced=len(actual_deletes), files_unchanged=True)
    save()
    print('FINAL',remote,local,'done=',report['done'],flush=True)

if __name__=='__main__':
    main()
