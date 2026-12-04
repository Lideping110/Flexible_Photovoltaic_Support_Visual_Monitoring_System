# -*- coding: utf-8 -*-
"""独立离线实验；不导入生产模块、不更新配置或现有产物。"""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / 'babiao/1202/04：50-06：50.mp4'
BASE = ROOT / 'output/marker/marker_cam_01/displacement.jsonl'
BAD = {'M1': [121,157,158,159], 'M3': [81,82,450], 'M4': [321,323]}
STABLE = [0,20,40,60,100]
METHODS = ['eight_neighbor','gray_saddle','fixed_ecc','blurred_x']
cv2.setNumThreads(1)

def clean(x):
    if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, (np.floating,float)): return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    return x

def save(path, value):
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2),encoding='utf-8')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def manifest(exclude):
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').split('\0')
    paths={ROOT/p for p in tracked if p}
    paths.update((ROOT/'output').rglob('*'))
    paths.add(VIDEO)
    return {str(p.relative_to(ROOT)):sha(p) if p.is_file() else 'MISSING' for p in sorted(paths) if not p.is_dir() and not p.is_relative_to(exclude) and '.venv' not in p.parts}

def patch(g,p,r):
    return cv2.getRectSubPix(g,(2*r+1,2*r+1),(float(p[0]),float(p[1]))).astype(np.float64)

def geometry(g,p):
    q=patch(g,p,5); gy,gx=np.gradient(q); a=np.stack([gx.ravel(),gy.ravel()],axis=1)
    h=a.T@a
    return float(np.linalg.cond(h)),float(np.linalg.eigvalsh(h)[0])

def eight(g,seed):
    seeds=np.array([np.round(seed)+[dx,dy] for dy in (-1,0,1) for dx in (-1,0,1)],np.float32)
    pts=seeds.copy().reshape(-1,1,2)
    cv2.cornerSubPix(g,pts,(2,2),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,40,0.001))
    pts=pts.reshape(-1,2); moved=np.linalg.norm(pts-seeds,axis=1)
    valid=(moved>0.1)&(np.linalg.norm(pts-seed,axis=1)<6)
    ids=np.flatnonzero(valid)
    if not len(ids): return {'xy':seed,'ok':False,'reason':'所有种子回退或越界','moved':moved}
    counts=[np.sum(np.linalg.norm(pts[ids]-pts[i],axis=1)<0.5) for i in ids]
    i=ids[int(np.argmax(counts))]; cluster=pts[ids][np.linalg.norm(pts[ids]-pts[i],axis=1)<0.5]
    return {'xy':np.median(cluster,axis=0),'ok':len(cluster)>=3,'support':len(cluster),'returned_seed_count':int(np.sum(moved<=0.1)),'cluster_spread':float(np.max(np.linalg.norm(cluster-np.median(cluster,axis=0),axis=1))),'seeds':seeds,'solutions':pts}

DESIGNS={}
for r in [2,3,4,5]:
    yy,xx=np.mgrid[-r:r+1,-r:r+1]; x=xx.ravel()/r; y=yy.ravel()/r
    A=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],axis=1)
    w=np.exp(-(x*x+y*y)/0.8)
    DESIGNS[r]=(A,w,np.linalg.pinv(A*np.sqrt(w[:,None])))

def saddle(g,seed):
    fits=[]
    for r,(a,w,pinv) in DESIGNS.items():
        center=np.asarray(seed,dtype=float).copy()
        for _ in range(3):
            vals=patch(g,center,r).ravel(); c=pinv@(vals*np.sqrt(w))
            h=np.array([[2*c[3],c[4]],[c[4],2*c[5]]]); det=np.linalg.det(h); cond=np.linalg.cond(h)
            if det>=-1e-5 or cond>30: break
            step=-np.linalg.solve(h,c[1:3])*r
            if np.linalg.norm(step)>r or np.linalg.norm(center+step-seed)>6: break
            center+=step
            if np.linalg.norm(step)<0.01: break
        ok=bool(det < -1e-5 and cond<30 and np.linalg.norm(step)<r and np.linalg.norm(center-seed)<6)
        rms=float(np.sqrt(np.average((vals-a@c)**2,weights=w)))
        fits.append({'radius':r,'xy':center,'ok':ok,'hessian_det':det/(r**4),'condition':cond,'gray_rmse':rms})
    good=[f for f in fits if f['ok']]
    if not good: return {'xy':seed,'ok':False,'scales':fits,'reason':'无合法负Hessian行列式解'}
    xy=np.median([f['xy'] for f in good],axis=0)
    spread=max(np.linalg.norm(f['xy']-xy) for f in good)
    return {'xy':xy,'ok':len(good)>=3 and spread<1.0,'multiscale_spread':spread,'scales':fits}

def xfit(g,seed,r=4,init=None,nfev=28):
    yy,xx=np.mgrid[-r:r+1,-r:r+1]; xx=xx.ravel(); yy=yy.ravel(); values=patch(g,seed,r).ravel()/255
    mask=xx*xx+yy*yy<=r*r; xx=xx[mask]; yy=yy[mask]; values=values[mask]
    weights=np.exp(-(xx*xx+yy*yy)/(r*r))**0.5
    # 两条无限直线分割的反向黑白象限，经erf软化；非完整成像PSF积分模型。
    def model(p):
        dx=xx-p[0]; dy=yy-p[1]
        u=dx*np.cos(p[2])+dy*np.sin(p[2]); v=dx*np.cos(p[3])+dy*np.sin(p[3])
        return p[5]+p[6]*erf(u/p[4])*erf(v/p[4])+p[7]*xx/r+p[8]*yy/r
    def fun(p): return (model(p)-values)*weights
    if init is None: init=[0,0,0,np.pi/2,1.2,0.5,0.4,0,0]
    else: init=[0,0,*init[2:]]
    low=[-4,-4,-np.pi,-np.pi,0.35,-0.3,-1.0,-0.4,-0.4]
    high=[4,4,2*np.pi,2*np.pi,4.0,1.3,1.0,0.4,0.4]
    res=least_squares(fun,init,bounds=(low,high),max_nfev=nfev,ftol=1e-5,xtol=1e-5,gtol=1e-5)
    p=res.x; rms=float(np.sqrt(np.mean((model(p)-values)**2))*255)
    j=res.jac; s=np.linalg.svd(j,compute_uv=False); cond=float(s[0]/max(s[-1],1e-12))
    # 含亮度/姿态参数的边缘化位置协方差，仅相对噪声假设下诊断，不是精度真值。
    cov=np.linalg.pinv(j.T@j)*np.mean(res.fun**2)
    se=float(np.sqrt(max(np.linalg.eigvalsh(cov[:2,:2]))))
    angle=abs(np.sin(p[3]-p[2]))
    ok=bool(res.success and rms<28 and se<0.65 and cond<500 and angle>0.45 and np.max(np.abs(p[:2]))<3.8)
    return {'xy':np.asarray(seed)+p[:2],'ok':ok,'gray_rmse':rms,'jacobian_condition':cond,'position_se_proxy':se,'angle_sine':angle,'parameters':p,'nfev':res.nfev,'solver_success':res.success}

def ecc(g,seed,ref):
    r=ref['radius']; current=patch(g,seed,r).astype(np.float32)/255
    warp=np.eye(2,3,dtype=np.float32)
    try:
        cc,warp=cv2.findTransformECC(ref['template'],current,warp,cv2.MOTION_TRANSLATION,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,45,1e-5),None,3)
        xy=np.asarray(seed)+warp[:,2]+ref['anchor']
        ok=bool(cc>0.85 and np.linalg.norm(warp[:,2])<7)
        return {'xy':xy,'ok':ok,'ecc':cc,'translation':warp[:,2]}
    except cv2.error as e: return {'xy':seed,'ok':False,'ecc':None,'reason':str(e).split('\n')[0]}

def appearance(g,xy,ref):
    cur=patch(g,np.asarray(xy)-ref['anchor'],ref['radius'])
    template=ref['template'].astype(float)*255
    yy,xx=np.mgrid[-ref['radius']:ref['radius']+1,-ref['radius']:ref['radius']+1]
    mask=xx*xx+yy*yy<=8**2
    a=template[mask]; b=cur[mask]; design=np.stack([a,np.ones_like(a)],axis=1)
    gain,bias=np.linalg.lstsq(design,b,rcond=None)[0]
    rmse=float(np.sqrt(np.mean((b-(gain*a+bias))**2)))
    corr=float(np.corrcoef(a,b)[0,1])
    cond,energy=geometry(g,xy)
    return {'template_rmse':rmse,'template_correlation':corr,'gain':gain,'bias':bias,'gradient_condition':cond,'gradient_min_eigenvalue':energy}

def stats(vals):
    a=np.asarray(vals,dtype=float); a=a[np.isfinite(a)]
    if not len(a): return {'n':0}
    return {'n':len(a),'median':float(np.median(a)),'mean':float(np.mean(a)),'p95':float(np.percentile(a,95)),'max':float(np.max(a))}

def put(im,text,xy,color=(240,240,240),scale=0.55):
    cv2.putText(im,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(im,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pilot',action='store_true'); args=ap.parse_args()
    name='localization_comparison_1203'+('_pilot' if args.pilot else '')
    out=ROOT/'output'/name
    if out.exists(): out=out.with_name(name+'_'+time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False)
    print('OUTPUT',out,flush=True)
    before=manifest(out); save(out/'input_hashes_before.json',before)
    rows=[json.loads(line) for line in BASE.read_text(encoding='utf-8').splitlines() if line.strip()]
    lookup={(int(r['frame_id']),r['pid']):r for r in rows}; pids=sorted({r['pid'] for r in rows})
    cap=cv2.VideoCapture(str(VIDEO)); assert cap.isOpened()
    fps=cap.get(cv2.CAP_PROP_FPS); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); size=(int(cap.get(3)),int(cap.get(4)))
    assert total==2400 and size==(1920,1080)
    refs={}; anchor_audit={}; reference_frames={}
    for f in STABLE:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,img=cap.read(); assert ok
        reference_frames[f]=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    for pid in pids:
        b=lookup[(0,pid)]; origin=np.array([b['cx'],b['cy']]); r=12
        ref={'template':patch(reference_frames[0],origin,r).astype(np.float32)/255,'radius':r,'anchor':np.zeros(2)}
        fits=[]
        for f in STABLE:
            row=lookup[(f,pid)]; seed=np.array([row['cx'],row['cy']]); g=reference_frames[f]
            reg=ecc(g,seed,ref); translation=reg['xy']-origin
            # 同一参考坐标中比较多帧、多半径几何拟合，不平均视频轨迹。
            starts=[xfit(g,seed,6,init=[0,0,a,a+np.pi/2,1.2,0.5,0.4,0,0],nfev=60) for a in [0,np.pi/4]]
            initial=min(starts,key=lambda x:x['gray_rmse'])
            for radius in [3,4,5]:
                fit=xfit(g,seed,radius,initial['parameters'],nfev=60)
                fits.append({'frame':f,'radius':radius,'fit':fit,'reference_xy':fit['xy']-translation,'ecc':reg})
        good=[v['reference_xy'] for v in fits if v['fit']['ok'] and v['ecc']['ok']]
        anchor=np.median(good,axis=0) if good else origin
        ref['anchor']=anchor-origin
        ref['x_parameters']=min(fits,key=lambda v:v['fit']['gray_rmse'])['fit']['parameters']
        refs[pid]=ref
        anchor_audit[pid]={'baseline_frame0':origin,'geometric_anchor':anchor,'offset':ref['anchor'],'valid_fits':len(good),'spread':stats([np.linalg.norm(v-anchor) for v in good]),'fits':fits,'fallback_to_baseline':not bool(good)}
        cv2.imwrite(str(out/(pid+'_fixed_reference.png')),(ref['template']*255).astype(np.uint8))
    save(out/'reference_anchor_audit.json',anchor_audit)
    print('ANCHORS',json.dumps(clean({p:{k:v for k,v in a.items() if k not in ['fits']} for p,a in anchor_audit.items()}),ensure_ascii=False),flush=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    selected_frames=set(range(0,2400,60))|set(STABLE)|{f for fs in BAD.values() for f in fs}
    results=[]; contacts=[]; start=time.time(); decoded=0
    writer=None
    if not args.pilot:
        writer=cv2.VideoWriter(str(out/'annotated_intermediate.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
        assert writer.isOpened()
    stream=(out/'per_frame_results.jsonl').open('w',encoding='utf-8')
    while True:
        ok,img=cap.read()
        if not ok: break
        fid=decoded; decoded+=1
        if args.pilot and fid not in selected_frames: continue
        g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        frame_records=[]
        for pid in pids:
            b=lookup[(fid,pid)]; baseline=np.array([b['cx'],b['cy']]); ref=refs[pid]
            box=np.asarray(b['box']); center=(box[:2]+box[2:])/2
            first=lookup[(0,pid)]; firstbox=np.asarray(first['box']); seed=center+(np.array([first['cx'],first['cy']])-(firstbox[:2]+firstbox[2:])/2)
            er=ecc(g,seed,ref)
            # 每帧独立定位；ECC仅以该帧检测框初始化，其他局部拟合以ECC几何锚点初始化。
            local_seed=er['xy'] if er['ok'] else seed
            methods={'eight_neighbor':eight(g,baseline),'gray_saddle':saddle(g,local_seed),'fixed_ecc':er,'blurred_x':xfit(g,local_seed,4,ref['x_parameters'])}
            for method,v in methods.items(): v.update(appearance(g,v['xy'],ref))
            base_quality=appearance(g,baseline,ref)
            # 图像质量门控：固定模板配准优先；显式失败不悄悄返回baseline或平滑。
            valid=er['ok'] and er['template_rmse']<24 and er['template_correlation']>0.88 and er['gradient_condition']<30
            chosen=er.copy(); chosen['ok']=bool(valid); chosen['method']='fixed_ecc'; chosen['reason']='固定模板相关与光度残差/梯度条件门控' if valid else '质量门未通过，显示暂定坐标但标记FAIL'
            rec={'frame_id':fid,'time_s':fid/fps,'pid':pid,'known_bad':fid in BAD.get(pid,[]),'baseline':{'xy':baseline,'continuous':b['continuous'],**base_quality},'box_seed':seed,'methods':methods,'selected':chosen,'delta_from_baseline':float(np.linalg.norm(chosen['xy']-baseline))}
            stream.write(json.dumps(clean(rec),ensure_ascii=False)+'\n'); results.append(rec); frame_records.append(rec)
            if writer:
                bx,by=np.round(baseline).astype(int); cx,cy=np.round(chosen['xy']).astype(int)
                cv2.drawMarker(img,(bx,by),(0,180,255),cv2.MARKER_CROSS,14,1)
                cv2.circle(img,(cx,cy),5,(0,255,80) if valid else (0,0,255),1,cv2.LINE_AA)
                put(img,f'{pid} B {bx},{by}  ECC {chosen["xy"][0]:.2f},{chosen["xy"][1]:.2f} {"PASS" if valid else "FAIL"}',(max(3,cx-100),max(65,cy-25)),(0,255,80) if valid else (0,0,255),0.42)
            if rec['known_bad'] or (fid in [60,600,1200,1800,2399]):
                # 左右使用同一原始图像，不添加热力图或真值推断。
                crop_center=np.round(seed).astype(int); rad=18
                raw=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)[crop_center[1]-rad:crop_center[1]+rad+1,crop_center[0]-rad:crop_center[0]+rad+1]
                panels=[]
                for label,point,col in [('baseline',baseline,(0,180,255)),('candidate ECC',chosen['xy'],(0,255,80) if valid else (0,0,255))]:
                    tile=cv2.resize(raw,(296,296),interpolation=cv2.INTER_NEAREST)
                    xy=(np.asarray(point)-(crop_center-rad))*8+3.5
                    cv2.drawMarker(tile,tuple(np.round(xy).astype(int)),col,cv2.MARKER_CROSS,23,1)
                    tile=cv2.copyMakeBorder(tile,48,42,4,4,cv2.BORDER_CONSTANT,value=(24,24,24))
                    put(tile,f'{pid} f{fid} {fid/fps:.2f}s {label}',(7,20),col,0.46)
                    put(tile,f'{point[0]:.3f}, {point[1]:.3f}',(7,40),col,0.48)
                    put(tile,f'{"known event" if rec["known_bad"] else "control"} | {"PASS" if valid else "FAIL"}',(7,368),col,0.46)
                    panels.append(tile)
                contacts.append((fid,pid,np.hstack(panels)))
        if writer:
            cv2.rectangle(img,(0,0),(1920,50),(15,15,15),-1)
            put(img,f'f{fid:04d}/2399  t={fid/fps:.2f}s | orange + baseline | green circle fixed-template ECC PASS | red circle FAIL | NO GROUND TRUTH',(18,31),scale=0.65)
            writer.write(img)
        if fid%200==0: print(f'PROGRESS {fid}/{total} elapsed={time.time()-start:.1f}s',flush=True)
    stream.close(); cap.release()
    if writer: writer.release()
    assert decoded==2400,decoded
    # 合成已知平移：对真实参考纹理重采样，比较相对位移误差；不能验证绝对交点锚定。
    synthetic=[]
    for pid in pids:
        g=reference_frames[0]; b=lookup[(0,pid)]; origin=np.array([b['cx'],b['cy']]); ref=refs[pid]
        image=patch(g,origin,30).astype(np.uint8); anchor=np.array([30.,30.])+ref['anchor']
        sr={**ref}; reference_res={}
        def algorithms(im,seed):
            e=ecc(im,seed-ref['anchor'],sr)
            return {'eight_neighbor':eight(im,seed),'gray_saddle':saddle(im,seed),'fixed_ecc':e,'blurred_x':xfit(im,seed,4,ref['x_parameters'])}
        reference_res=algorithms(image,anchor)
        for dx,dy in [(0.2,0.3),(-0.4,0.6),(0.75,-0.25),(1.2,-1.1),(-1.7,1.4)]:
            shifted=cv2.warpAffine(image,np.array([[1,0,dx],[0,1,dy]],np.float32),(61,61),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
            rr=algorithms(shifted,anchor+np.array([round(dx),round(dy)]))
            for method,v in rr.items():
                error=v['xy']-reference_res[method]['xy']-[dx,dy]
                synthetic.append({'pid':pid,'method':method,'shift':[dx,dy],'error':error,'norm':np.linalg.norm(error),'ok':bool(v['ok'] and reference_res[method]['ok'])})
    save(out/'synthetic_shift_test.json',synthetic)
    summary={}
    for method in METHODS:
        group={}
        for subset,rr in [('all',results),('known_bad',[v for v in results if v['known_bad']]),('other_frames',[v for v in results if not v['known_bad']]),('baseline_continuous_other',[v for v in results if not v['known_bad'] and v['baseline']['continuous']])]:
            vals=[v['methods'][method] for v in rr]
            group[subset]={'count':len(vals),'pass_count':sum(v['ok'] for v in vals),'template_rmse':stats([v['template_rmse'] for v in vals]),'delta_baseline':stats([np.linalg.norm(v['methods'][method]['xy']-v['baseline']['xy']) for v in rr]),'gradient_condition':stats([v['gradient_condition'] for v in vals])}
        group['synthetic_shift_error']=stats([v['norm'] for v in synthetic if v['method']==method])
        group['synthetic_pass_count']=sum(v['ok'] for v in synthetic if v['method']==method)
        summary[method]=group
    per_pid={pid:{'selected_pass':sum(v['selected']['ok'] for v in results if v['pid']==pid),'count':sum(v['pid']==pid for v in results),'delta_baseline':stats([v['delta_from_baseline'] for v in results if v['pid']==pid])} for pid in pids}
    known=[{k:v for k,v in row.items() if k not in ['box_seed']} for row in results if row['known_bad']]
    metrics={'video':{'source':str(VIDEO),'fps':fps,'source_decoded_frames':decoded,'size':size},'pilot':args.pilot,'methods':summary,'per_pid':per_pid,'selected_method':'fixed_ecc','selected_fail_count':sum(not v['selected']['ok'] for v in results),'selected_fail_frames':[{'frame_id':v['frame_id'],'pid':v['pid'],'quality':v['selected']} for v in results if not v['selected']['ok']],'known_events':known,'baseline_quality':{'template_rmse':stats([v['baseline']['template_rmse'] for v in results])},'elapsed_algorithm_seconds':time.time()-start}
    save(out/'metrics.json',metrics)
    # 分页对照图，避免一张无限长大图。
    contacts.sort(key=lambda v:(v[0],v[1]))
    for page in range(math.ceil(len(contacts)/12)):
        tiles=[v[2] for v in contacts[page*12:(page+1)*12]]
        while len(tiles)%3: tiles.append(np.zeros_like(tiles[0]))
        sheet=np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)])
        cv2.imwrite(str(out/f'contact_sheet_{page+1:02d}.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,95])
    save(out/'parameters.json',{'script':str(Path(__file__)),'python':os.sys.version,'opencv':cv2.__version__,'numpy':np.__version__,'eight_neighbor':{'seeds':'round(baseline)+[-1,0,1]^2','window_half':2,'iterations':40,'epsilon':0.001,'returned_seed_epsilon':0.1,'cluster_radius':0.5,'min_support':3},'gray_saddle':{'radii':[2,3,4,5],'weights':'exp(-(x_norm^2+y_norm^2)/0.8)','iterations':3,'negative_hessian_determinant':True,'max_hessian_condition':30,'minimum_scales':3,'max_scale_spread':1.0},'fixed_ecc':{'implementation':'OpenCV findTransformECC, MOTION_TRANSLATION; NOT IC-GN','reference_frame':0,'patch_radius':12,'gaussFiltSize':3,'max_iterations':45,'epsilon':1e-5,'reference_anchor_frames':STABLE,'anchor_x_model_radii':[3,4,5],'gate':{'ecc_min':0.85,'template_corr_min':0.88,'template_rmse_max':24,'gradient_condition_max':30}},'blurred_x':{'model':'offset+amplitude*erf(u/blur)*erf(v/blur)+linear illumination; two independent line normals; approximate PSF','radius':4,'parameters':['dx','dy','angle_u','angle_v','blur','offset','amplitude','illumination_x','illumination_y'],'max_nfev':28,'gray_rmse_max':28,'jacobian_condition_max':500,'se_proxy_max':0.65},'selection':'固定模板ECC质量门控，无时序滤波，无baseline隐式回退；局部其他算法以ECC初始化；eight以当帧baseline初始化','healthy_definition':'other_frames仅排除已知事件，不保证其余帧真实健康；另列baseline continuous子集','synthetic':'真实纹理INTER_CUBIC平移；20例，每方法；只检验相对位移，不证明绝对交点准确'})
    after=manifest(out); save(out/'input_hashes_after.json',after)
    changed={k:{'before':v,'after':after.get(k)} for k,v in before.items() if after.get(k)!=v}
    new_existing_scope=[k for k in after if k not in before]
    verification={'before_count':len(before),'after_count':len(after),'unchanged':not changed and not new_existing_scope,'changed':changed,'new_in_protected_scope':new_existing_scope,'video_sha256':before[str(VIDEO.relative_to(ROOT))],'baseline_sha256':before[str(BASE.relative_to(ROOT))]}
    save(out/'hash_verification.json',verification)
    report=['# 独立亚像素定位算法比较','',f'输出目录：`{out}`','', '## 结论与限制','固定模板平移ECC作为暂定候选，非IC-GN。它利用更大纹理支持，避免仅凭八邻域一致性误认尖端。所有帧独立由当帧检测框初始化；没有时序平滑、轨迹插值或跳点钳制。质量门未通过时仍显示暂定坐标并明确FAIL，不用baseline隐式填补。', '','无人工真值，不能判定绝对精度、不能宣称尖端交点已正确。选用ECC是工程暂定选择，不是已证明所有帧最准确。X模型是两条直线反向象限的erf乘积近似，不是完整物理PSF或任意靶标形状模型。模板锚点采用5帧、3尺度X几何拟合经ECC映回参考帧后中位数；这是固定参考坐标的标定，不是时间轨迹平滑。模型系统偏差会传给ECC，参见reference_anchor_audit.json。','', '## 方法与公平性','1. 八邻域：中心+8种子cornerSubPix，记录回退种子数及聚类；一致收敛不保证正确。','2. 灰度鞍点：直接对灰度加权二次拟合，多尺度，Hessian行列式必须为负；非结构响应拟合。','3. 固定模板ECC：OpenCV平移ECC（非IC-GN）；24+1像素模板、45迭代、图像残差和梯度条件门控。','4. 近似模糊X：非线性最小二乘，含中心、两条线法向、共同模糊、光度及线性照明，记录雅可比条件数和位置不确定性代理。','八邻域以baseline初始化，其余几何方法以当帧ECC初始化，因此并非完全独立的全局定位算法。没有用平滑度排名。模板残差天然偏向ECC，不能据此独立证明几何真值。','', '## 全视频统计','pass为各方法自身质量门，不能跨算法当统一准确率。other_frames仅指非已知坏帧；不保证真正健康。','', '|算法|有效/总数|模板RMSE中位/P95 灰度级|相对baseline位移中位/P95 px|合成位移误差中位/P95 px|','|---|---:|---:|---:|---:|']
    for method in METHODS:
        s=summary[method]; a=s['all']; sy=s['synthetic_shift_error']
        report.append(f'|{method}|{a["pass_count"]}/{a["count"]}|{a["template_rmse"]["median"]:.3f}/{a["template_rmse"]["p95"]:.3f}|{a["delta_baseline"]["median"]:.3f}/{a["delta_baseline"]["p95"]:.3f}|{sy["median"]:.3f}/{sy["p95"]:.3f}|')
    report+=['','完整已知事件/其他帧/continuous子集统计见metrics.json；所有帧残差、条件数、多种子和多尺度解见per_frame_results.jsonl。合成平移仅20例，INTER_CUBIC重采样也引入误差，不能验证绝对位置。','', '## 已知事件坐标','|目标/帧|baseline x,y|ECC x,y|门控|','|---|---|---|---|']
    for v in known:
        b=v['baseline']['xy']; c=v['selected']['xy']; report.append(f'|{v["pid"]}/{v["frame_id"]}|{b[0]:.4f}, {b[1]:.4f}|{c[0]:.4f}, {c[1]:.4f}|{"PASS" if v["selected"]["ok"] else "FAIL"}|')
    report+=['','## 产物与完整性',f'输入解码帧数：{decoded}，fps={fps}，尺寸={size}。候选门控失败 {metrics["selected_fail_count"]} 个目标帧。',f'保护范围：实验前已存在的所有Git跟踪文件、output文件及输入视频，共{len(before)}项，缺失文件也记录。前后SHA256一致：{verification["unchanged"]}。不重置用户原有未提交修改，不导入生产模块。','视频编码与完整解码校验将在video_validation.json补充。contact sheet橙色baseline、绿色候选，红色失败；没有热力图或伪真值。','不得宣称正确帧零变化：本实验实际改变正常段坐标，已统计偏移。真实运动、局部形变、缩放旋转、模糊改变和模板锚定偏差仍需人工交点真值验证。']
    (out/'report.md').write_text('\n'.join(report),encoding='utf-8')
    print('SUMMARY',json.dumps(clean({'methods':summary,'per_pid':per_pid,'fail':metrics['selected_fail_count'],'hash':verification,'output':str(out)}),ensure_ascii=False),flush=True)

if __name__=='__main__': main()
