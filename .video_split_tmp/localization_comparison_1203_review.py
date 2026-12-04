# -*- coding: utf-8 -*-
"""补充候选分歧和各算法失败状态可视对照。"""
import sys,json,hashlib
from pathlib import Path
import cv2
import numpy as np
root=Path(__file__).resolve().parents[1]; out=Path(sys.argv[1]).resolve()
assert out.parent==root/'output'
rows=[json.loads(x) for x in (out/'per_frame_results.jsonl').read_text(encoding='utf-8').splitlines()]
methods=['eight_neighbor','gray_saddle','fixed_ecc','blurred_x']
for r in rows:
    r['ecc_x_disagreement']=float(np.linalg.norm(np.array(r['methods']['fixed_ecc']['xy'])-r['methods']['blurred_x']['xy']))
worst=sorted(rows,key=lambda r:r['delta_from_baseline'],reverse=True)[:12]
disagree=sorted(rows,key=lambda r:r['ecc_x_disagreement'],reverse=True)[:12]
review={'max_baseline_disagreement':[{'pid':r['pid'],'frame_id':r['frame_id'],'delta':r['delta_from_baseline'],'baseline':r['baseline']['xy'],'candidate':r['selected']['xy'],'continuous':r['baseline']['continuous']} for r in worst], 'max_ecc_x_disagreement':[{'pid':r['pid'],'frame_id':r['frame_id'],'delta':r['ecc_x_disagreement'],'ecc':r['selected']['xy'],'x':r['methods']['blurred_x']['xy'],'x_pass':r['methods']['blurred_x']['ok']} for r in disagree], 'visual_inspection':'当前模型不能读取图片；对照图已生成但未宣称人工目视验收。', 'zero_delta_bitwise_count':sum(r['baseline']['xy']==r['selected']['xy'] for r in rows)}
(out/'additional_quality_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
selected={(r['frame_id'],r['pid']):r for r in rows if r['known_bad']}
for r in worst[:6]+disagree[:6]: selected[(r['frame_id'],r['pid'])]=r
cap=cv2.VideoCapture(str(root/'babiao/1202/04：50-06：50.mp4'))
images=[]
def text(im,s,pos,col=(245,245,245)):
    cv2.putText(im,s,pos,cv2.FONT_HERSHEY_SIMPLEX,.46,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(im,s,pos,cv2.FONT_HERSHEY_SIMPLEX,.46,col,1,cv2.LINE_AA)
for (fid,pid),r in sorted(selected.items()):
    cap.set(cv2.CAP_PROP_POS_FRAMES,fid); ok,img=cap.read(); assert ok
    seed=np.round(r['box_seed']).astype(int); radius=15
    raw=img[seed[1]-radius:seed[1]+radius+1,seed[0]-radius:seed[0]+radius+1]
    panels=[]
    entries=[('baseline',r['baseline']['xy'],bool(r['baseline']['continuous']))]+[(m,r['methods'][m]['xy'],r['methods'][m]['ok']) for m in methods]
    for method,xy,passed in entries:
        col=(0,180,255) if method=='baseline' else ((50,255,70) if passed else (40,40,255))
        tile=cv2.resize(raw,(248,248),interpolation=cv2.INTER_NEAREST)
        point=np.round((np.array(xy)-(seed-radius))*8+3.5).astype(int)
        cv2.drawMarker(tile,tuple(point),col,cv2.MARKER_CROSS,21,1)
        tile=cv2.copyMakeBorder(tile,62,22,3,3,cv2.BORDER_CONSTANT,value=(25,25,25))
        text(tile,f'{pid} f{fid} {fid/20:.2f}s',(6,18))
        text(tile,f'{method} {"PASS" if passed else "FAIL"}',(6,37),col)
        text(tile,f'{xy[0]:.3f}, {xy[1]:.3f}',(6,56),col)
        text(tile,'NO GROUND TRUTH',(6,326))
        panels.append(tile)
    images.append(np.hstack(panels))
cap.release()
for i in range(0,len(images),6):
    name=out/f'all_methods_review_{i//6+1:02d}.jpg'; assert not name.exists()
    cv2.imwrite(str(name),np.vstack(images[i:i+6]),[cv2.IMWRITE_JPEG_QUALITY,94])
# 报告追加健康子集及分歧风险，不抹去失败。
metrics=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
lines=['','## 补充：非已知事件与分歧复核','|算法|非已知事件通过/9591|已知事件通过/9|非已知事件模板RMSE中位/P95|','|---|---:|---:|---:|']
for m in methods:
    a=metrics['methods'][m]['other_frames']; b=metrics['methods'][m]['known_bad']
    lines.append(f'|{m}|{a["pass_count"]}/9591|{b["pass_count"]}/9|{a["template_rmse"]["median"]:.3f}/{a["template_rmse"]["p95"]:.3f}|')
lines+=['','候选与baseline最大分歧：']
for r in worst[:5]: lines.append(f'- {r["pid"]} f{r["frame_id"]}: {r["delta_from_baseline"]:.3f}px，baseline continuous={r["baseline"]["continuous"]}；尚无真值判定哪一个正确。')
lines+=['',f'ECC与局部X最大分歧：{disagree[0]["ecc_x_disagreement"]:.3f}px（{disagree[0]["pid"]} f{disagree[0]["frame_id"]}）。详见additional_quality_review.json。','基线与候选坐标逐值完全相等的目标帧数：'+str(review['zero_delta_bitwise_count'])+'/9600；绝不宣称健康帧零变化。','all_methods_review_*.jpg补充baseline、八邻域、鞍点、ECC、X五列，明确各自PASS/FAIL；包含已知事件、最大baseline差异及ECC-X分歧。这里PASS仅是方法内质量门，不代表物理正确。','当前模型无法读取图片，未完成人工目视验收；应由用户复核contact sheet与视频。','全量统计中的RMSE和合成误差包含失败样本，不隐藏失败。20例合成测试通过数：八邻域20、灰度鞍点15、ECC20、X20；鞍点误差中位更低但覆盖率不足。','生产文件在运行前已有用户修改；前后哈希对比的是本次任务启动时状态，而非Git HEAD。','初次pilot发现大尺度拟合受外围纹理影响，最终改用鞍点半径2/3/4/5，X局部半径4，参考锚定半径3/4/5；pilot保留在独立目录，不覆盖。']
report=out/'report.md'; report.write_text(report.read_text(encoding='utf-8')+'\n'.join(lines)+'\n',encoding='utf-8')
# 将实际执行脚本指纹存档，便于复现实验。
script_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'.video_split_tmp').glob('localization_comparison_1203_*.py')}
(out/'experiment_script_hashes.json').write_text(json.dumps(script_hashes,indent=2),encoding='utf-8')
print(json.dumps(review,ensure_ascii=False),flush=True)
