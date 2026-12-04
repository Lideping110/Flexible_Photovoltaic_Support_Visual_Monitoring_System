# -*- coding: utf-8 -*-
"""补充：独立corner探针在原参考坐标下的固定偏置映射。"""
import sys,json,importlib.util,html
from pathlib import Path
import numpy as np
import cv2
P=Path(__file__).resolve().parent; ROOT=P.parents[1]
sys.path.insert(0,str(ROOT/'.video_split_tmp/batch_ecc_dependencies'));sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('seed',ROOT/'.video_split_tmp/ecc_seed_validation_20261204.py');S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S);E=S.E
load=lambda n:json.loads((P/n).read_text(encoding='utf-8'))
rows=load('per_frame_diagnostics.json');summary=load('summary.json');anchor=np.array(summary['anchor']);origin=np.array(summary['origin'])
cap=cv2.VideoCapture(str(ROOT/'babiao/1202/47：30-49：30.mp4'));ok,img=cap.read();assert ok; cap.release();g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
corner0=E.eight(g,anchor);delta=anchor-np.array(corner0['xy'])
out=[]
for r in rows:
    e=r['geometry']['eight']; mapped=np.array(e['xy'])+delta
    diff=float(np.linalg.norm(mapped-np.array(r['past_short'].get('xy',mapped))))
    # 复用专项开始前设定的0.5px独立几何与前后约束，不因1704结果改门。
    online=bool(corner0['ok'] and e['ok'] and e['support']>=6 and e['cluster_spread']<.1 and r['past_short']['ok'] and diff<.5)
    offline=bool(online and r['future_short_offline_only']['ok'] and r['bidirectional_difference_px']<.5)
    out.append({'frame_id':r['frame_id'],'corner_raw':e,'corner_reference_mapped_xy':mapped,'corner_vs_short_difference_px':diff,'past_short_candidate':r['past_short'].get('xy'),'online_candidate':online,'offline_double_validation':offline})
r=next(v for v in out if v['frame_id']==1704)
result={'mapping':'corner_mapped_t = corner_raw_t + (original_anchor - corner_raw_0)，固定首帧映射仅用于独立一致性探针，不能称几何真值','reference_corner':corner0,'fixed_mapping_offset':delta,'target':r,'replay':{'corner_online_pass':sum(v['online_candidate'] for v in out),'corner_offline_pass':sum(v['offline_double_validation'] for v in out),'selective_pass':sum(rows[i]['fixed']['ok'] or v['online_candidate'] for i,v in enumerate(out)),'preserved_original_pass':sum(v['fixed']['ok'] for v in rows),'healthy_coordinates_unchanged':True},'neighbors':[v for v in out if 1702<=v['frame_id']<=1706],'limitations':'角点探针与X模型冲突不能忽略；corner稳定不等于物理中心无偏。此候选非严格多尺度X一致认证，不能默认上线。仅首帧固定偏置，未使用1704拟合偏置。'}
S.save(P/'corner_mapping_diagnostics.json',result);S.save(P/'corner_81_frames.json',out)
phot=load('photometric_diagnostics.json');photo_summary=[{'fid':v['frame_id'],'lap_var':v['laplacian_variance'],'gradient_energy':v['gradient_energy'],'std':v['std'],'r8':v['photometric_by_radius']['8'],'corr_by_radius':{k:x['corr'] for k,x in v['photometric_by_radius'].items()}} for v in phot]
S.save(P/'texture_compact.json',photo_summary)
page=(P/'index.html').read_text(encoding='utf-8');page=page.replace('</html>','<section><h2>补充：8邻域corner探针（不替代多尺度X失败事实）</h2><p>首帧固定偏置映射到同一anchor，没有按1704调偏置；既有0.5px独立一致性门不变。此分支可提供候选，不等于多尺度X模型一致救援。</p><pre>'+html.escape(json.dumps(E.clean(result),ensure_ascii=False,indent=2))+'</pre><h2>纹理与分半径光度定量</h2><pre>'+html.escape(json.dumps(E.clean(photo_summary),ensure_ascii=False,indent=2))+'</pre></section></html>');(P/'index.html').write_text(page,encoding='utf-8')
dynamic=[]
for item in rows:
    if 1702<=item['frame_id']<=1706:
        dynamic.append({'fid':item['frame_id'],'fixed_xy':item['fixed']['xy'],'fixed_ok':item['fixed']['ok'],'past_short_xy':item['past_short'].get('xy'),'geometry_xy':item['geometry']['xy'],'geometry_ok':item['geometry']['ok']})
S.save(P/'dynamic_1702_1706.json',dynamic)
conclusion='''<section><h2>最终实证结论</h2><ol><li>原固定模板原门仍不能召回1704：cc=0.916800，外观corr=0.862263&lt;0.88；扩大模板半径16/20/24仍失败。</li><li>在线过去1703短模板可给真实图像候选(1252.952567,425.229624)，cc=0.937236、corr=0.889139，沿用原光度门通过。1705反向短参考(1252.952698,425.244104)，差0.014481px，但仅能作为离线证据。</li><li>不能认证条件召回：多尺度多初值X模型17/20拟合门通过，但位置散布2.326px；独立鞍点跨尺度散布1.968px。corner九种子收敛散布0.002745px看似稳定，首帧固定映射后与短参考相差0.740565px，同样不通过预设0.5px独立门。不能因其稳定就认为物理中心正确。</li><li>81帧固定模板80通过，短参考80通过但另外伤1个原PASS（1705无可靠1704短模板）；严格选择保留原PASS，因此仍80/81且原通过帧坐标完全不动。不是已实证81/81召回。</li><li>1704较1703原整数ROI Laplacian方差下降41.54%，梯度能量下降34.52%，对比度std下降19.34%；仿射光度补偿后RMSE仍16.925，说明不仅全局增益/偏置变化。与局部高频损失及纹理改变相符，不能区分真实失焦、运动模糊、压缩重建或遮挡；不作因果猜测。</li><li>半径4/12外观corr=0.900060/0.882652，而半径8=0.862263，门对空间支持域敏感；改变半径是新规则，不是原门恢复。没有真值，不能称半径8假拒绝。</li><li>最终建议不变：原box PASS保留，失败同帧NCC重试；本帧短参考结果只作为候选/人工复核或后续专项标定样本。不上线未经全12段静止/激励验证的新救援门，不把缺帧插值当真实定位。</li></ol><p>全部新产物仅在本实验目录；hash_verification.json给出受保护源视频、受跟踪文件、旧per_frame与配置前后相等。未找到明确“4日日志”目标路径，为避免越权修改项目文档，只保存此追加实验记录，父代理可将实际结论追加到用户指定日志。</p></section>'''
page=(P/'index.html').read_text(encoding='utf-8');(P/'index.html').write_text(page.replace('</html>',conclusion+'</html>'),encoding='utf-8')
S.save(P/'experiment_log_20261204.json',{'date':'2026-12-04','actual_conclusion':'1703短模板可产生图像实测候选，但独立多尺度几何和首帧映射corner不一致，严格规则未召回；81帧保持80/81，原PASS不动。','dynamic':dynamic,'log_target':'未定位既有4日日志，待父代理追加，未擅改项目文档'})
print(json.dumps(E.clean({'delta':delta,'target':r,'replay':result['replay'],'dynamic':dynamic}),ensure_ascii=False,indent=2))
