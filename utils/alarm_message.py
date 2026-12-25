"""One display model for managed alarms, shared by the dashboard and DingTalk."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
import re


BEIJING = timezone(timedelta(hours=8))
LEVELS = ('一般', '较高', '严重')
RULE = '提醒等级按本次最大实测绝对值与阈值之比划分：低于 1.5 倍为一般，达到 1.5 倍为较高，达到 2 倍为严重。仅用于安排复核顺序，不代表结构安全鉴定。'
LABELS = {'delta_lr_deg': '左右倾角变化', 'delta_fb_deg': '前后倾角变化', 'delta_total_deg': '总倾角变化',
          'amplitude_mm': '振幅', 'deflection_mm': '挠度'}


def _label(value):
    # Display names are user input. Do not allow a name to inject another line, mention or link.
    text = ' '.join(str(value or '').split())
    text = re.sub(r'(?i)(?:[a-z]+://|[a-z]:[\\/]|www\.)\S+', '（地址已隐藏）', text)
    return text.replace('@', '＠')[:160]


def _clock(seconds):
    ticks = round(seconds * 100)
    hours, rest = divmod(ticks, 360000)
    minutes, rest = divmod(rest, 6000)
    sec, fraction = divmod(rest, 100)
    return f'{hours:02d}:{minutes:02d}:{sec:02d}' + (f'.{fraction:02d}' if fraction else '')


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _location(cfg, pole, pid, replay):
    location = _label(cfg.get('location'))
    parts = [location] if location else []
    view = _label(cfg.get('view'))
    if view and view not in ('default', location) and not replay:
        parts.append(view)
    if not pole:
        for span in cfg.get('spans') or []:
            for key, side in [('low', '低侧'), ('high', '高侧')]:
                if span.get(key) == pid and span.get('id'):
                    parts.append(f"跨段 {_label(span['id'])} {side}")
    parts.append(('立柱 ' if pole else '靶标 ') + _label(pid))
    return ' · '.join(parts)


def _reading(hit, pole):
    value, limit = hit['value'], hit['limit']
    unit = '°' if pole else ' mm'
    label = LABELS.get(hit.get('metric')) or ('倾角变化' if pole else '实测值')
    excess = abs(value) / limit - 1
    relative = '达到阈值' if excess == 0 else ('超出不足 0.1%' if excess < .001 else f'超出 {excess:.1%}')
    return label, f'{value:.6g}{unit}（阈值 {limit:.6g}{unit}，{relative}）'


@dataclass(frozen=True)
class Notice:
    name: str
    location: str
    replay: bool
    level: int
    alarm_type: str
    when: str
    fields: list[tuple[str, str]]

    @property
    def severity(self):
        return LEVELS[self.level - 1]

    @property
    def headline(self):
        prefix = '视频回放 · 非实时｜' if self.replay else ''
        return f'【监测告警】{prefix}{self.alarm_type}｜{self.severity}'

    def text(self, with_image, *, hosted=False):
        lines = [self.headline, *(f'{k}：{v}' for k, v in self.fields)]
        if with_image:
            detail = '（显示在同一条消息末尾）' if hosted else '（链接约 30 分钟有效，请勿转发）'
            lines.append('报警证据：' + self.image_label + detail)
        else:
            lines.append('报警证据：本条未附图，请在告警中心查看对应证据图。')
        return '\n'.join(lines)

    @property
    def image_label(self):
        return '回放证据图' if self.replay else '现场证据图'

    def markdown_details(self):
        # Escape dynamic values so they cannot add their own formatting or media.
        lines = [f'### {self.headline}']
        for key, value in self.fields:
            safe = re.sub(r'([\\`*_{}\[\]()<>#+!|~])', r'\\\1', value)
            lines.append(f'**{key}：** {safe}')
        return '\n\n'.join(lines)

    def message(self, image_url):
        if not image_url:
            return dict(msgtype='text', text=dict(content=self.text(False)))
        text = '\n\n'.join([self.markdown_details(), '**报警证据**', f'![{self.image_label}]({image_url})',
                            '> 图片链接约 30 分钟有效，请勿转发。'])
        return dict(msgtype='markdown', markdown=dict(title=f'{self.headline}｜{self.name}', text=text))


def build(task, route, cfg, info, processed_at, *, replay):
    """Use only the run's saved snapshot and trigger values, never today's thresholds or the send time."""
    pole = task == 'pole'
    name = _label(cfg.get('name')) or _label(route)
    hits = info['hits']
    integrity = hits[0].get('metric') == 'target_count'
    ratio = 1 if integrity else max(abs(h['value']) / h['limit'] for h in hits)
    # Avoid demoting exact decimal boundaries such as 0.3 / 0.2 by one floating point ULP.
    level = 1 + sum(ratio >= bound or math.isclose(ratio, bound, rel_tol=1e-12) for bound in (1.5, 2))
    metrics = {h.get('metric') for h in hits}
    if integrity:
        alarm_type = ('立柱' if pole else '靶标') + '数量或身份异常'
    elif pole:
        alarm_type = '立柱倾角变化超限'
    elif metrics == {'amplitude_mm'}:
        alarm_type = '支架振幅超限'
    elif metrics == {'deflection_mm'}:
        alarm_type = '支架挠度超限'
    else:
        alarm_type = '支架振幅、挠度超限'
    task_name = '立柱分析' if pole else '支架分析'
    # ts, t0 and t1 use a source-relative clock; only the adjudication job has a wall-clock timestamp.
    when = datetime.fromtimestamp(processed_at, BEIJING).strftime('%Y-%m-%d %H:%M:%S') if _finite(processed_at) else ''
    location = _location(cfg, pole, info['pid'], replay)
    fields = [('视频名称' if replay else '相机名称', name),
              ('监测位置', location),
              ('分析任务', task_name + (' · 视频回放' if replay else ' · 实时监测')),
              ('判警时间', when + '（北京时间）' if when else '历史记录未保存判警时间')]
    t0, t1, ts = info.get('t0'), info.get('t1'), info.get('ts')
    if _finite(t0) and _finite(t1):
        fields.append(('视频区间' if replay else '分析窗口', f'{_clock(t0)}–{_clock(t1)}（证据图为窗内代表帧）'))
    elif _finite(ts) and (replay or not when):
        fields.append(('视频位置' if replay else '采集时标', _clock(ts)))
    if integrity:
        fields.extend([('检测异常', hits[0]['detail']), ('复核建议', '请核对画面、预期数量、遮挡和目标对应关系。' + ('这是视频回放，不代表现场现状。' if replay else ''))])
        return Notice(name, location, replay, level, alarm_type, when, fields)
    fields.append(('严重程度', LEVELS[level-1] + '（按超限幅度）'))
    fields.extend(_reading(hit, pole) for hit in hits)
    if replay:
        advice = '请回看对应视频并核对拍摄时间，不能据此判断现场当前状态。'
    elif pole:
        advice = '请核对该立柱与基准画面，复查倾角趋势及相机是否移位。'
    else:
        advice = '请复核该测点及相邻测点的变化趋势，检查靶标是否松动或被遮挡。'
    if not replay and level >= 2:
        advice = ('请立即联系现场负责人，' if level == 3 else '请优先') + advice.removeprefix('请')
    fields.append(('复核建议', advice))
    return Notice(name, location, replay, level, alarm_type, when, fields)


def examples():
    pole = build('pole', 'demo', {'name':'1号方阵01号相机', 'location':'北区第 3 排', 'view':'东侧'},
                 dict(pid='P1', ts=105, hits=[dict(metric='delta_lr_deg', value=-3.2, limit=2)]),
                 1767225600, replay=False)
    marker = build('marker', 'demo', {'name':'2号方阵支架巡检视频', 'location':'南区第 5 排', 'spans':[{'id':'S2','high':'M4'}]},
                   dict(pid='M4', t0=90, t1=120, hits=[dict(metric='amplitude_mm', value=21, limit=10),
                                                        dict(metric='deflection_mm', value=18, limit=15)]),
                   1767225660, replay=True)
    return [dict(task=label, text=n.text(False), image=n.text(True), hosted=n.text(True, hosted=True))
            for label, n in [('立柱分析', pole), ('支架分析', marker)]]
