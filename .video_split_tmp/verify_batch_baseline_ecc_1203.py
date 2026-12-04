# -*- coding: utf-8 -*-
"""批次完成后独立复核原始记录、配置、哈希与全部输出视频。"""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/batch_baseline_ecc_20261203_185123'
cv2.setNumThreads(1)


def save(path,value): path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def sha(path):
    if not path.is_file(): return 'MISSING'
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    assert 'finished_at' in summary and len(summary['videos'])==12 and summary['success_count']==12
    validations=[]; differences=[]; total_frames=0; all_rows=0; fails=0; noncontinuous=0; missing=0; table=[]
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))
    for video in summary['videos']:
        directory=OUT/video['folder']; raw=[json.loads(line) for line in (directory/'main_output/marker/marker_cam_01/displacement.jsonl').open(encoding='utf-8')]; lookup={(r['frame_id'],r['pid']):r for r in raw}; rows=[json.loads(line) for line in (directory/'per_frame_results.jsonl').open(encoding='utf-8')]
        expected_frames=video['source']['decoded_frames']; pids=sorted(video['targets']); assert len(rows)==expected_frames*len(pids)
        first_b={}; first_c={}; dy=[]
        for r in rows:
            b=lookup.get((r['frame_id'],r['pid'])); assert r['baseline_raw']==b
            pid=r['pid']
            if b and b.get('cum_dy_mm') is not None:
                first_b.setdefault(pid,b['cum_dy_mm']); assert abs(r['baseline_dy_mm']-(b['cum_dy_mm']-first_b[pid]))<1e-10
            if r['ecc']['ok'] and b and b.get('mm_per_px') is not None:
                first_c.setdefault(pid,r['ecc']['xy'][1]); value=(r['ecc']['xy'][1]-first_c[pid])*b['mm_per_px']; assert abs(value-r['ecc_dy_mm'])<1e-10
            else: assert r['ecc_dy_mm'] is None
            if r['baseline_dy_mm'] is not None and r['ecc_dy_mm'] is not None: dy.append(r['ecc_dy_mm']-r['baseline_dy_mm'])
            if not r['ecc']['ok']: fails+=1
            if b is None: missing+=1
            elif not b['continuous']: noncontinuous+=1
        provenance=json.loads((directory/'run_provenance.json').read_text(encoding='utf-8')); assert provenance['baseline_reused'] is False and provenance['config_other_parameters_identical']
        assert provenance['environment']['PYTHONPATH'] is None and provenance['environment']['PYTHONDONTWRITEBYTECODE']=='1'
        assert sha(directory/'config.yaml')==provenance['config_sha256']
        config=yaml.safe_load((directory/'config.yaml').read_text(encoding='utf-8')); config['runtime']['output_dir']=cfg['runtime']['output_dir']
        for camera,original in zip(config['cameras'],cfg['cameras']):
            if camera['id']=='marker_cam_01': camera['url']=original['url']
            elif 'enabled' in original: camera['enabled']=original['enabled']
            else: camera.pop('enabled',None)
        assert cfg==config
        for path in sorted(directory.rglob('*.mp4')):
            cap=cv2.VideoCapture(str(path)); assert cap.isOpened(),str(path); count=0; fps=cap.get(5); width=int(cap.get(3)); height=int(cap.get(4))
            while True:
                ok,frame=cap.read()
                if not ok: break
                count+=1
            cap.release(); assert count>0,str(path)
            if path.name in ['baseline_vs_candidate_h264.mp4','marker_cam_01_annotated.mp4']: assert count==expected_frames
            validations.append({'path':path.relative_to(OUT).as_posix(),'decoded_frames':count,'fps':fps,'width':width,'height':height})
            print('DECODED',path.relative_to(OUT),count,flush=True)
        total_frames+=expected_frames; all_rows+=len(rows); differences.extend(dy)
        table.append({'video':video['video'],'frames':expected_frames,'dy_difference_rms_mm':float(np.sqrt(np.mean(np.array(dy)**2))) if dy else None,'paired_points':len(dy),'ecc_fail':video['ecc_fail_count']})
    before=json.loads((OUT/'input_hashes_before.json').read_text(encoding='utf-8')); changed={}
    for name,value in before.items():
        actual=sha(ROOT/name)
        if actual!=value: changed[name]={'before':value,'after':actual}
    assert not changed,changed
    result={'success_count':12,'failure_count':0,'source_frames':total_frames,'target_frame_records':all_rows,'paired_valid_points':len(differences),'dy_difference_rms_mm':float(np.sqrt(np.mean(np.array(differences)**2))),'ecc_fail_including_missing':fails,'baseline_missing':missing,'baseline_noncontinuous':noncontinuous,'baseline_raw_exact_match':True,'baseline_displacement_exact_match':True,'ecc_displacement_exact_match':True,'configuration_parameters_exact_match':True,'protected_hashes_unchanged':True,'protected_file_count':len(before),'output_videos_fully_decoded':len(validations),'output_decoded_frames_including_clips':sum(v['decoded_frames'] for v in validations),'per_video':table,'output_video_validations':validations,'limitations':['无真值，RMS仅方法差，不是精度误差','未修改G2；主链日志保留既有标定采样率告警','未进行人工视觉验收；模板锚点和成像变化有系统偏差风险']}
    save(OUT/'delivery_verification.json',result)
    summary['delivery_verification']={k:v for k,v in result.items() if k!='output_video_validations'}; save(OUT/'summary.json',summary)
    path=OUT/'index.html'; page=path.read_text(encoding='utf-8'); addition='<div class="note"><h2>独立交付复核</h2><p>12/12成功；源视频共'+str(total_frames)+'帧；'+str(all_rows)+'条目标帧记录；ECC失败/缺失'+str(fails)+'条。全部'+str(len(validations))+'个输出视频（含振动留存）已完整解码。逐帧baseline原记录和位移、ECC位移换算、独立配置参数均逐条核对一致；'+str(len(before))+'项保护哈希一致。</p><p>全批次配对dy方法差RMS：'+format(result['dy_difference_rms_mm'],'.6f')+' mm（不是精度误差）。<a href="delivery_verification.json">完整复核详情</a></p><p>主链原有标定采样率告警保留，未修复或改动G2。未进行人工视觉验收。</p><table><tr><th>视频</th><th>帧数</th><th>配对dy方法差RMS/mm</th><th>ECC失败</th></tr>'
    import html
    for v in table: addition+='<tr><td>'+html.escape(v['video'])+'</td><td>'+str(v['frames'])+'</td><td>'+format(v['dy_difference_rms_mm'],'.6f')+'</td><td>'+str(v['ecc_fail'])+'</td></tr>'
    addition+='</table></div>'; page=page.replace('</html>',addition+'</html>'); path.write_text(page,encoding='utf-8')
    print('VERIFICATION',json.dumps({k:v for k,v in result.items() if k!='output_video_validations'},ensure_ascii=False),flush=True)


if __name__=='__main__': main()
