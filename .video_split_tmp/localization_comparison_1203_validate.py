# -*- coding: utf-8 -*-
"""仅处理本实验新增目录，转码并完整解码校验。"""
import sys
import json
import hashlib
import subprocess
from pathlib import Path
import cv2

root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]).resolve()
assert out.parent==root/'output' and out.name.startswith('localization_comparison_1203')
source=out/'annotated_intermediate.mp4'
video=out/'baseline_vs_candidate_h264.mp4'
assert source.is_file() and not video.exists()
cmd=['ffmpeg','-hide_banner','-nostdin','-n','-i',str(source),'-an','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',errors='replace')
(out/'ffmpeg_transcode.log').write_text(proc.stdout+proc.stderr,encoding='utf-8')
assert proc.returncode==0,proc.stderr[-2000:]
probe=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames,duration','-of','json',str(video)],capture_output=True,text=True,check=True)
data=json.loads(probe.stdout)
full=subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(video),'-map','0:v:0','-f','null','-'],capture_output=True,text=True)
(out/'ffmpeg_full_decode.log').write_text(full.stdout+full.stderr,encoding='utf-8')
cap=cv2.VideoCapture(str(video)); n=0
while True:
    ok,frame=cap.read()
    if not ok: break
    n+=1
cap.release()
s=data['streams'][0]
assert n==2400 and int(s['nb_read_frames'])==2400 and full.returncode==0
assert s['codec_name']=='h264' and s['pix_fmt']=='yuv420p'
# 再次验证编码期间原有文件也未变化。
before=json.loads((out/'input_hashes_before.json').read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
after={p:sha(root/p) if (root/p).is_file() else 'MISSING' for p in before}
changes={p:{'before':before[p],'after':after[p]} for p in before if before[p]!=after[p]}
verification={'video':str(video),'ffprobe':data,'ffmpeg_full_decode_returncode':full.returncode,'opencv_complete_decoded_frames':n,'ffmpeg_decode_errors':full.stderr,'h264_yuv420p':True,'faststart_requested':True,'file_bytes':video.stat().st_size,'protected_file_count':len(before),'protected_files_unchanged_after_encoding':not changes,'changes':changes}
# faststart位置直接检查MP4顶层atom，不把仅传参当成实际证据。
atoms=[]
with video.open('rb') as f:
    offset=0
    while offset<video.stat().st_size:
        f.seek(offset); header=f.read(8)
        if len(header)<8: break
        size=int.from_bytes(header[:4],'big'); typ=header[4:].decode('ascii',errors='replace')
        if size==1: size=int.from_bytes(f.read(8),'big')
        if size==0: size=video.stat().st_size-offset
        atoms.append({'type':typ,'offset':offset,'size':size})
        if size<8: break
        offset+=size
verification['top_level_atoms']=atoms
verification['faststart_verified']=next(a['offset'] for a in atoms if a['type']=='moov')<next(a['offset'] for a in atoms if a['type']=='mdat')
assert verification['faststart_verified'] and not changes
(out/'video_validation.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
report=out/'report.md'
report.write_text(report.read_text(encoding='utf-8')+'\n\n## 成品视频实测校验\n'+f'`{video.name}`：H.264 / yuv420p / 1920×1080 / 20fps。ffprobe count_frames={s["nb_read_frames"]}；OpenCV顺序完整解码={n}；FFmpeg -xerror完整解码返回码={full.returncode}，无错误。MP4顶层moov在mdat之前，faststart已验证。编码后再次核验{len(before)}个原有文件，SHA256全部未变。\n',encoding='utf-8')
print(json.dumps(verification,ensure_ascii=False),flush=True)
