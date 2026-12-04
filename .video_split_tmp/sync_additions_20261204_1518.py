"""Only add/modify paths from initial status, never stage deletions. Stop on network failure."""
from pathlib import Path
import subprocess,json,os,hashlib
ROOT=Path(__file__).resolve().parents[1]
ENV=os.environ.copy(); ENV.pop('PYTHONPATH',None); ENV['GIT_TERMINAL_PROMPT']='0'
BASE='f4c0f185aff5187ac29e80c00548927be914a390'
def run(args,check=True,**kw):
 return subprocess.run(['git',*args],cwd=ROOT,env=ENV,check=check,**kw)
def read(args):
 return subprocess.check_output(['git',*args],cwd=ROOT,env=ENV)
raw=read(['status','--porcelain=v1','-z','--untracked-files=all'])
records=[(x[:2].decode(),x[3:].decode('utf-8')) for x in raw.split(b'\0') if x]
assert read(['rev-parse','HEAD']).decode().strip()==BASE
assert all(s[0]==' ' or s=='??' for s,p in records),'Unexpected staged changes'
paths=[p for s,p in records]
assert len(paths)==905,len(paths)
deleted={p for s,p in records if 'D' in s}
before={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths if p not in deleted}
batches=[]; batch=[]; size=0
for p in sorted(paths,key=lambda x:(-((ROOT/x).stat().st_size if x not in deleted else 0),x)):
 n=(ROOT/p).stat().st_size if p not in deleted else 0
 if batch and size+n>20*1024*1024: batches.append(batch); batch=[]; size=0
 batch.append(p); size+=n
if batch:batches.append(batch)
out=ROOT/'output/github_sync_20261204_1518'; out.mkdir(exist_ok=False)
report={'base':BASE,'file_count':len(paths),'batch_count':len(batches),'user_confirmed_deletions':sorted(deleted),'batches':[],'done':False}
def save(): (out/'progress.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
save()
print('BATCHES',len(batches),flush=True)
for i,b in enumerate(batches,1):
 for p in b:
  if p in deleted: assert not (ROOT/p).exists(),p
  else: assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==before[p],p
 run(['add','--',*b])
 run(['commit','-m',f'Sync new results batch {i}/{len(batches)}'])
 commit=read(['rev-parse','HEAD']).decode().strip()
 entry={'index':i,'commit':commit,'files':len(b),'pushed':False}; report['batches'].append(entry);save()
 print('PUSH',i,len(batches),commit,flush=True)
 r=run(['-c','http.version=HTTP/1.1','push','origin','main'],check=False,timeout=300)
 if r.returncode: save(); raise SystemExit(r.returncode)
 entry['pushed']=True;save()
 print('DONE_BATCH',i,flush=True)
remote=read(['-c','http.version=HTTP/1.1','ls-remote','--heads','origin','main']).decode().split()[0]
assert remote==read(['rev-parse','HEAD']).decode().strip()
actual_deleted={p.decode('utf-8') for p in read(['diff','--name-only','-z','--diff-filter=D',BASE,'HEAD']).split(b'\0') if p}
assert actual_deleted==deleted
for p,h in before.items(): assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
report.update(done=True,remote_tip=remote,local_files_unchanged=True,confirmed_deletions_synced=len(deleted));save()
print('ALL_DONE',remote,flush=True)
