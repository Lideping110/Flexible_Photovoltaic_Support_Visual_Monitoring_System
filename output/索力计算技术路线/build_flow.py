from pathlib import Path
import html
root = Path(__file__).resolve().parent
parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">', '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="#63758B"/></marker></defs>', '<rect width="1280" height="720" fill="#FFFFFF"/>']
def text(x,y,s,size=20,color='#1A2230',weight=400):
    parts.append(f'<text x="{x}" y="{y}" font-family="Microsoft YaHei, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(s)}</text>')
def box(x,y,w,h,title,sub='',fill='#F0F5FC',stroke='#A9BDDA'):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}"/>')
    text(x+16,y+27,title,22,'#1E4FA8',600)
    if sub: text(x+16,y+52,sub,17,'#4A5568')
def arrow(x1,y1,x2,y2,dash=False):
    parts.append(f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="#63758B" stroke-width="2" marker-end="url(#arrow)"'+(' stroke-dasharray="6 4"' if dash else '')+'/>')
text(60,85,'柔性光伏支架视觉索力计算技术路线',34,'#1E4FA8',600)
text(60,115,'同一30 s窗口：垂度反算与独立选频并行，垂度参考另行约束谱峰选择',19,'#4A5568')
box(60,140,1160,65,'视频采集 → 靶标检测与身份匹配 → 亚像素 / ECC跟踪 → 像素位移换算为毫米','100 mm外圈标定；相对初始帧的竖向位移；按跨配对 S1：M1/M2，S2：M3/M4')
arrow(245,205,245,250); arrow(850,205,850,250)
box(60,250,370,65,'① 垂度法：30 s窗内位移均值','保留静态分量，计算各侧相对下沉 Δdᵢ')
box(480,250,740,65,'② 频谱分析：同窗双通道位移序列','数据质量检查 → 公共时间网格 → 去趋势 → 0.3 Hz高通')
arrow(245,315,245,335); arrow(850,315,850,335)
box(60,335,370,65,'绝对垂度 → 弹性悬链线逆解','dᵢ = d₀,ᵢ + Δdᵢ；逐索水平力 Hᵢ')
box(480,335,740,65,'双通道互功率谱 / FDD → 同窗合格候选峰池','RMS ≥ 0.2 mm；峰显著性 ≥ 8.5；相干性 ≥ 0.7')
arrow(245,400,245,425); arrow(655,400,655,425); arrow(1045,400,1045,425)
box(60,425,370,65,'逐索力相加：HΣ = H₁ + H₂','每个有效窗重新逆解，无垂度更新死区')
box(480,425,350,65,'③ 垂度约束选频','使用同窗合格峰池，不直接显示公式值')
box(870,425,350,65,'独立选频：原始谱峰功率最强','不受垂度参考频带及100 mm门限制')
arrow(245,490,245,510); arrow(655,490,655,510); arrow(1045,490,1045,510)
box(60,510,370,65,'公式参考频率 fref','fref = √[1000HΣ / (4μΣL²)]')
box(480,510,350,65,'参考 ±10% 内选最近合格峰','任一侧振幅 >100 mm则停用此项选峰')
box(870,510,350,65,'频率法估算总索力 Hf','Hf = 4μΣL²fpeak² / 1000  （kN）')
arrow(430,543,480,543,True)
text(60,610,'输出：逐索力、垂度法总力 ｜ 约束频率 / 公式参考频率 ｜ 独立峰频率、频率法估算总力',20,'#1E4FA8',600)
text(60,642,'当前配置：L = 16.81379 m，μΣ = 32.18 kg/m；相位仅诊断，不做固定频带或跨窗匹配。',16,'#4A5568')
text(60,678,'口径：d₀来自安装后理论初态；频率未做一阶振型认证，索力结果为模型估算。',16,'#4A5568')
parts.append('</svg>')
svg='\n'.join(parts)
(root/'索力计算技术路线.svg').write_text(svg,encoding='utf-8')
# Inline SVG is the vector source, not a rendered screenshot.
jsx=svg.replace(' xmlns="http://www.w3.org/2000/svg"','').replace('font-family=','fontFamily=').replace('font-size=','fontSize=').replace('font-weight=','fontWeight=').replace('stroke-width=','strokeWidth=').replace('marker-end=','markerEnd=').replace('stroke-dasharray=','strokeDasharray=')
jsx=jsx.replace('width="1280" height="720" viewBox="0 0 1280 720"', 'width="1160" height="600" viewBox="45 45 1190 650"')
(root/'slides/01.slide').write_text('<Slide style={{ padding: 60, backgroundColor: "#FFFFFF" }}>\n'+jsx+'\n</Slide>',encoding='utf-8')
