# -*- coding: utf-8 -*-
"""单帧专项离线诊断，所有新产物限制在本目录。"""
import os,sys,json,hashlib,importlib.util,html
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'.video_split_tmp/batch_ecc_dependencies'))
spec=importlib.util.spec_from_file_location('seed',ROOT/'.video_split_tmp/ecc_seed_validation_20261204.py'); S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S); E=S.E
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
OLD=ROOT/'output/batch_baseline_ecc_20261203_185123/47：30-49：30'
SEED=ROOT/'output/ecc_seed_validation_20261204_081148/47：30-49：30'
VIDEO=ROOT/'babiao/1202/47：30-49：30.mp4'
def save(name,obj): S.save(OUT/name,obj)
def records(p): return [json.loads(l) for l in p.open(encoding='utf-8') if l.strip()]
audit=S.load(OLD/'reference_anchor_audit.json')['M3']; origin=np.array(audit['origin']); offset=np.array(audit['offset']); anchor=np.array(audit['anchor'])
old={r['frame_id']:r for r in records(SEED/'per_frame_results.jsonl') if r['pid']=='M3'}
protected=[VIDEO,OLD/'reference_anchor_audit.json',OLD/'per_frame_results.jsonl',SEED/'per_frame_results.jsonl',ROOT/'.video_split_tmp/ecc_seed_validation_20261204.py',ROOT/'.video_split_tmp/localization_comparison_1203_experiment.py']
protected+=list(ROOT.glob('*.yaml'))
protected+= [ROOT/p for p in __import__('subprocess').check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').split('\0') if p and (ROOT/p).is_file()]
protected=sorted(set(protected)); before={str(p.relative_to(ROOT)):S.digest(p) for p in protected}; save('input_hashes_before.json',before)
cap=cv2.VideoCapture(str(VIDEO)); frames={}; fid=0
while fid<=1745:
    ok,img=cap.read(); assert ok
    if fid==0 or 1663<=fid<=1745: frames[fid]=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    fid+=1
cap.release()
ref={'radius':12,'template':E.patch(frames[0],origin,12).astype(np.float32)/255,'anchor':offset}
np.save(OUT/'fixed_template_exact.npy',ref['template'])
params={'target':'M3 fid1704 85.20s','replay':[1664,1744],'fixed_gates':{'ecc_gt':.85,'translation_lt':7,'rmse_lt':24,'correlation_gt':.88,'gradient_condition_lt':30},'short_mapping':'c_t=c_s+u; q_t=q_s+u=c_t+(q_s-c_s), c_s=q_s-original_offset；不在短参考重新归零','short_source':'仅上一帧原固定模板box或ncc PASS，绝不使用救援候选更新短模板；年龄1帧','rescue_predeclared_diagnostic_gates':{'short_original_quality':True,'geometry_distance_lt_px':.5,'geometry_multistart_multiscale_spread_lt_px':.5,'backward_mapping_distance_lt_px':.5},'warning':'附加0.5px为预设诊断约束，未经独立标定，不是上线阈值；未来帧只用于离线验证；所有位置为图像实测，不用插值冒充测量'}
save('parameters.json',params)
def geom(g,seed):
    initial=[]
    for angle in [0,np.pi/4]: initial.append(E.xfit(g,seed,6,init=[0,0,angle,angle+np.pi/2,1.2,.5,.4,0,0],nfev=80))
    best=min(initial,key=lambda x:x['gray_rmse'])
    fits=[E.xfit(g,seed+np.array(d),r,init=best['parameters'],nfev=80) for r in [3,4,5,6] for d in [(0,0),(-.5,0),(.5,0),(0,-.5),(0,.5)]]
    good=[f for f in fits if f['ok']]; xy=np.median([f['xy'] for f in good],axis=0) if good else np.array(seed)
    spread=max([np.linalg.norm(f['xy']-xy) for f in good],default=np.inf)
    return {'xy':xy,'ok':len(good)>=12 and spread<.5,'spread':spread,'valid':len(good),'fits':fits,'initial':initial,'saddle':E.saddle(g,seed),'eight':E.eight(g,seed)}
def reliable(f):
    for name in ['box','ncc']:
        if old[f]['results'][name]['ok']: return old[f]['results'][name]
    return None
def short(f,s):
    source=reliable(s)
    if source is None: return {'ok':False,'source_fid':s,'reason':'源帧原固定门不通过'}
    qs=np.array(source['xy']); cs=qs-offset
    local={'radius':12,'template':E.patch(frames[s],cs,12).astype(np.float32)/255,'anchor':qs-cs}
    result=S.run(frames[f],cs,local); result.update(source_fid=s,source_xy=qs,template_center=cs,anchor_offset=qs-cs,template_sha256=hashlib.sha256(local['template'].tobytes()).hexdigest(),mapping='q_t = q_s + registration_translation')
    return result
rows=[]
for f in range(1664,1745):
    g=frames[f]; original=S.run(g,np.array(old[f]['results']['box']['seed']),ref)
    prev=short(f,f-1); future=short(f,f+1)
    geo=geom(g,np.array(original['xy']))
    q=np.array(prev['xy']) if 'xy' in prev else np.array(original['xy'])
    distance=float(np.linalg.norm(q-geo['xy'])); bidir=float(np.linalg.norm(q-np.array(future['xy']))) if 'xy' in future else np.inf
    online=bool(prev['ok'] and geo['ok'] and distance<.5)
    offline=bool(online and future['ok'] and bidir<.5)
    kept=reliable(f)
    cascade={'ok':bool(kept is not None or online),'xy':np.array(kept['xy']) if kept else q,'stage':'原固定门PASS保留' if kept else ('过去短参考候选' if online else '拒绝')}
    rec={'frame_id':f,'time_s':f/20,'fixed':original,'past_short':prev,'future_short_offline_only':future,'geometry':geo,'geometry_difference_px':distance,'bidirectional_difference_px':bidir,'online_diagnostic_candidate':online,'offline_double_validation':offline,'selective':cascade,'baseline':old[f]['baseline_raw']}
    rows.append(rec)
    if f%10==0: print('FRAME',f,flush=True)
save('per_frame_diagnostics.json',rows)
# 固定模板appearance口径诊断，不把变化后的门算作原门召回。
r1704=next(r for r in rows if r['frame_id']==1704); diagnostics=[]
for f in [0,1700,1701,1702,1703,1704,1705,1706,1707,1708,1709,1710]:
    q=origin if f==0 else np.array(old[f]['results']['box']['xy'])-offset
    a=E.patch(frames[0],origin,12); b=E.patch(frames[f],q,12)
    yy,xx=np.mgrid[-12:13,-12:13]; masks={str(rad):xx*xx+yy*yy<=rad*rad for rad in [4,6,8,10,12,17]}
    photo={}
    for name,mask in masks.items():
        av=a[mask]; bv=b[mask]; gain,bias=np.linalg.lstsq(np.c_[av,np.ones_like(av)],bv,rcond=None)[0]; residual=bv-(gain*av+bias)
        photo[name]={'corr':float(np.corrcoef(av,bv)[0,1]),'gain':gain,'bias':bias,'rmse':float(np.sqrt(np.mean(residual**2))),'raw_rmse':float(np.sqrt(np.mean((bv-av)**2))),'residual_abs_p95':float(np.percentile(np.abs(residual),95)),'pixels':len(av)}
    integer=frames[f][int(round(q[1]))-12:int(round(q[1]))+13,int(round(q[0]))-12:int(round(q[0]))+13].copy()
    cv2.imencode('.png',integer)[1].tofile(str(OUT/f'raw_integer_roi_f{f}.png'))
    diagnostics.append({'frame_id':f,'aligned_center':q,'mean':float(b.mean()),'std':float(b.std()),'laplacian_variance':float(cv2.Laplacian(integer,cv2.CV_64F).var()),'gradient_energy':float(sum(np.mean(v*v) for v in np.gradient(integer.astype(float)))),'photometric_by_radius':photo})
save('photometric_diagnostics.json',diagnostics)
# 大模板仍保留原物理参考点。
large=[]
for rad in [16,20,24]:
    local={'radius':rad,'template':E.patch(frames[0],origin,rad).astype(np.float32)/255,'anchor':offset}
    ee=S.run(frames[1704],np.array(old[1704]['results']['box']['seed']),local); ee['radius']=rad; large.append(ee)
save('large_template_diagnostics.json',large)
# 原像素固定ROI，最近邻放大；不进行美化。
fixed_center=np.round(np.array(old[1704]['results']['box']['xy'])).astype(int)
fig,axs=plt.subplots(3,4,figsize=(14,11)); crop_radius=18
for ax,f in zip(axs.ravel(),[0]+list(range(1700,1711))):
    center=np.round(anchor).astype(int) if f==0 else fixed_center
    x,y=center; patch=frames[f][y-crop_radius:y+crop_radius+1,x-crop_radius:x+crop_radius+1]
    ax.imshow(patch,cmap='gray',vmin=0,vmax=255,interpolation='nearest',extent=[x-crop_radius-.5,x+crop_radius+.5,y+crop_radius+.5,y-crop_radius-.5]);ax.set_title(f'fid {f} 原始像素 固定ROI');ax.set_xlim(x-12,x+12);ax.set_ylim(y+12,y-12)
    if f!=0:
        row=next(r for r in rows if r['frame_id']==f)
        for key,col,mark in [('fixed','red','+'),('past_short','cyan','x'),('geometry','lime','1')]:
            if 'xy' in row[key]: q=row[key]['xy'];ax.plot(q[0],q[1],marker=mark,color=col,ms=10)
fig.suptitle('红+ 固定参考；青× 过去短参考；绿 独立X几何。原始像素，无真值。');fig.tight_layout();fig.savefig(OUT/'raw_roi_and_localizations.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(3,1,figsize=(15,11),sharex=True)
for i,(name,col) in enumerate([('fixed','#999999'),('past_short','#007c9a'),('geometry','#289048'),('selective','#d54535')]):
    y=[r[name]['xy'][1]-anchor[1] if r[name]['ok'] else np.nan for r in rows]; t=[r['time_s'] for r in rows];axs[0].plot(t,y,label=name,color=col,lw=1)
    fail=[r['time_s'] for r in rows if not r[name]['ok']];axs[0].plot(fail,[.02+i*.035]*len(fail),'|',color=col,transform=axs[0].get_xaxis_transform())
axs[0].set_ylabel('共同anchor dy / px');axs[0].legend(ncol=4);axs[0].set_title('81帧：FAIL断线+底部rug，保留原PASS，短参考不重新归零')
axs[1].plot(t,[r['geometry_difference_px'] for r in rows],label='过去短参考 vs X几何');axs[1].plot(t,[r['bidirectional_difference_px'] for r in rows],label='过去 vs 未来短参考（离线）');axs[1].axhline(.5,ls='--',color='gray');axs[1].set_ylabel('一致性差 / px');axs[1].legend()
axs[2].step(t,[0 if r['selective']['stage']=='原固定门PASS保留' else 1 if r['online_diagnostic_candidate'] else 2 for r in rows],where='mid');axs[2].set_yticks([0,1,2],['原固定PASS','过去短参考候选','拒绝']);axs[2].set_xlabel('视频时间 / s')
for ax in axs:ax.axvline(85.2,color='purple',ls=':');ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(OUT/'dy_81_frames.png',dpi=150);plt.close(fig)
summary={'target':r1704,'control':{k:{'pass':sum(r[k]['ok'] for r in rows),'lost_original_pass':sum(reliable(r['frame_id']) is not None and not r[k]['ok'] for r in rows)} for k in ['fixed','past_short','geometry','selective']},'selective_healthy_coordinate_max_difference':max([np.linalg.norm(np.array(r['selective']['xy'])-np.array(reliable(r['frame_id'])['xy'])) for r in rows if reliable(r['frame_id']) is not None]),'online_candidates':sum(r['online_diagnostic_candidate'] for r in rows),'offline_double_validation':sum(r['offline_double_validation'] for r in rows),'anchor':anchor,'origin':origin,'offset':offset,'large_templates':large,'all_methods_1704_from_existing_batch':old[1704]['results']}
save('summary.json',summary)
after={str(p.relative_to(ROOT)):S.digest(p) for p in protected};save('hash_verification.json',{'unchanged':before==after,'count':len(before),'before':before,'after':after});assert before==after
report='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>M3单帧召回实证</title><style>body{max-width:1350px;margin:30px auto;background:#f4f6f9;color:#233047;font:16px Microsoft YaHei}section{background:white;padding:24px;margin:20px 0}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#175da4}</style><section><h1>M3 fid1704 / 85.20秒：单帧专项离线诊断</h1><p>原固定模板原门失败不改写。ECC内部cc来自高斯滤波后的25×25配准优化；外观corr来自重新亚像素裁片、半径8圆域、未高斯滤波像素，二者不是相同指标。gain/bias已在线性回归消除，单纯全局亮度变化不能解释残余相关下降。改变外观半径/更大模板只列诊断，不算原门召回。</p><p>短参考使用上一帧原门可靠实测点，q_t=q_s+u，保留原anchor；禁止用候选更新参考。未来帧仅用于离线反向验证。独立X模型由当前帧原像素拟合，多初值多尺度检查；平滑和插值均未当作真值。</p><p>没有人工中心真值，不能给100%准确认证。模糊/压缩/遮挡原因不能仅靠一张图推断：本报告提供原像素、对比度、梯度能量、Laplacian方差、分半径光度残差；不能单凭方差变化把异常归因于编码或遮挡。新增0.5px约束未经独立标定，尚不可上线，需全12段静止/激励回放、外部真值与污染漂移测试。</p></section><section><h2>81帧回放</h2><img src="dy_81_frames.png"><h2>1700—1710原始像素及三方法定位</h2><img src="raw_roi_and_localizations.png"></section><section><h2>实测汇总</h2><pre>SUMMARY</pre><p><a href="per_frame_diagnostics.json">81帧全部原始坐标/门/拟合</a> · <a href="photometric_diagnostics.json">光度与纹理量化</a> · <a href="parameters.json">参数与映射</a> · <a href="hash_verification.json">SHA256保护</a> · <a href="large_template_diagnostics.json">大模板诊断</a></p></section></html>'''
compact={'anchor':anchor,'offset':offset,'control':summary['control'],'target':{k:r1704[k] for k in ['frame_id','geometry_difference_px','bidirectional_difference_px','online_diagnostic_candidate','offline_double_validation']},'target_methods':{k:{j:v for j,v in r1704[k].items() if j in ['xy','ok','ecc','template_correlation','template_rmse','spread','valid','failed_gates','source_fid']} for k in ['fixed','past_short','future_short_offline_only','geometry','selective']},'healthy_preserved_max_difference':summary['selective_healthy_coordinate_max_difference']}
(OUT/'index.html').write_text(report.replace('SUMMARY',html.escape(json.dumps(E.clean(compact),ensure_ascii=False,indent=2))),encoding='utf-8')
save('compact_results.json',compact)
print(json.dumps(E.clean(compact),ensure_ascii=False,indent=2),flush=True)
