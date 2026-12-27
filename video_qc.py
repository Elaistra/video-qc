"""离线检查视频规格、画面异常与音频指标，并生成抽帧证据报告。
退出码：0 表示无不通过项，1 表示存在不通过项，2 表示执行失败。批量取最高退出码。
"""

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import count
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


PASS, WARN, FAIL, SKIP = '通过', '警告', '不通过', '不适用'
RESULTS = ('无不通过项', '存在不通过项', '执行失败')
NUMBER = r'-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?|[+-]?inf'
THUMB_SIZE = 64
FLASH_WINDOW = 0.12

AUDIO_CHECK = '- [ ] **声音与同步**：连续试听开头、中段重拍与结尾，确认人声/配乐响度舒适、无爆音破音且音画卡点准确。\n'
MANUAL = """### 通用人工复核清单（可按需勾选）

- [ ] **画面与构图**：检查首帧起势与末帧收尾是否完整，无黑屏淡入、误裁切或画面比例变形。
- [ ] **动态与瑕疵**：抽查高潮动作/切镜处是否存在明显穿模、闪烁、局部鬼影、压缩块或掉帧卡顿。
- [ ] **色彩与曝光**：核对肤色与主体曝光是否正常，高光无断层、暗部无死黑、无明显偏灰或色域错位。
{audio_check}- [ ] **发布与授权**：确认字幕/封面安全区无遮挡，涉及的音频、模型、贴图与字体素材已按要求署名或获权。
"""


@dataclass
class Job:
    path: Path
    source: Path | None = None
    out: Path | None = None
    problem: str | None = None


@dataclass
class Row:
    name: str
    status: str
    measured: str
    basis: str


@dataclass
class Timing:
    times: np.ndarray
    end: float
    step: float
    mode: str
    rate: float
    valid: bool


def local_tool(name):
    env_key = f'{name.upper()}_BIN'
    env_path = os.environ.get(env_key)
    if env_path and Path(env_path).is_file():
        return env_path
    executable = shutil.which(name)
    if executable:
        return executable
    if name == 'ffmpeg':
        try:
            import imageio_ffmpeg
            bundled = imageio_ffmpeg.get_ffmpeg_exe()
            if bundled and Path(bundled).is_file():
                return bundled
        except Exception:
            pass
    raise RuntimeError(
        f'找不到 {name}，请先安装 FFmpeg 并将其加入系统 PATH，或设置环境变量 {env_key}。'
    )


def number(value):
    try:
        result = float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return result


def probe(executable, source, *options):
    command = [executable, '-v', 'error', '-protocol_whitelist', 'file',
               *options, '-of', 'json', str(source)]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode or result.stderr:
        reason = result.stderr.decode('utf-8', 'replace').strip()
        raise RuntimeError(f'ffprobe 检查失败（{result.returncode}）\n{reason}')
    return json.loads(result.stdout)


def ffmpeg_input(executable, source, level='info'):
    return [executable, '-hide_banner', '-nostdin', '-nostats', '-xerror',
            '-loglevel', level, '-protocol_whitelist', 'file,pipe', '-i', str(source)]


def check_process(code, log, operation):
    if code:
        raise RuntimeError(f'{operation}失败（FFmpeg 退出码 {code}）\n{log[-2800:]}')


def streamed(command, directory, operation, consume):
    with TemporaryFile(dir=directory) as errors:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as process:
            try:
                data = consume(process.stdout)
            except BaseException:
                process.kill()
                raise
            code = process.wait()
        errors.seek(0)
        log = errors.read().decode('utf-8', 'replace')
    check_process(code, log, operation)
    return data, log


def primary(streams):
    return next((s for s in streams if s.get('disposition', {}).get('default')), None) or streams[0]


def timecode(seconds):
    millis = round(max(0, seconds) * 1000)
    minutes, remainder = divmod(millis, 60_000)
    hours, minutes = divmod(minutes, 60)
    sec, millis = divmod(remainder, 1000)
    return f'{hours:02}:{minutes:02}:{sec:02}.{millis:03}'


def video_timing(executable, source, video):
    frames = probe(executable, source, '-select_streams', str(video['index']),
                   '-show_frames', '-show_entries', 'frame=best_effort_timestamp,pts,duration,pkt_duration').get('frames', [])
    if not frames:
        raise RuntimeError('视频轨没有可解码帧。')
    base = number(video.get('time_base')) or 0
    tick_values = [number(frame.get('best_effort_timestamp', frame.get('pts'))) for frame in frames]
    nominal = number(video.get('avg_frame_rate')) or number(video.get('r_frame_rate')) or 0
    step = 1 / nominal if nominal else 0
    valid = base > 0 and all(value is not None for value in tick_values)
    times = ((np.array(tick_values) - tick_values[0]) * base if valid
             else np.arange(len(frames), dtype=float) * step)
    gaps = np.diff(times)
    positive = gaps[gaps > 0]
    if positive.size:
        step = float(np.median(positive))
    last = frames[-1]
    tail = (number(last.get('duration', last.get('pkt_duration'))) or 0) * base or step
    end = float(times[-1]) + tail
    if not valid or gaps.size == 0 or np.any(gaps <= 0):
        mode = '无法判定'
    else:
        # 允许容器时间基产生的 33/34 ms 交替，并校验整个时间轴是否贴合均匀网格。
        expected = float(times[-1]) / len(gaps)
        tolerance = max(base * 1.1, expected * 0.01)
        drift = np.max(np.abs(times - np.arange(len(times)) * expected))
        mode = 'CFR' if drift <= tolerance and np.max(np.abs(gaps - expected)) <= tolerance else 'VFR'
    rate = (len(gaps) / float(times[-1]) if valid and gaps.size and times[-1] > 0 else nominal)
    return Timing(times, end, step, mode, rate, valid)


def picture_deltas(pipe, timing, flash_threshold):
    previous = None
    changes = []
    flashes = set()
    transitions = deque()
    max_flash_frames = max(1, round(FLASH_WINDOW / timing.step)) if timing.step else 4
    frame_bytes = THUMB_SIZE * THUMB_SIZE
    while raw := pipe.read(frame_bytes):
        if len(raw) != frame_bytes:
            raise RuntimeError('画面分析帧读取不完整。')
        frame = np.frombuffer(raw, dtype=np.uint8).astype(np.int16)
        if previous is not None:
            delta = frame - previous
            changes.append(float(np.abs(delta).mean()) / 255)
            luminance = float(delta.mean()) / 255
            if abs(luminance) >= flash_threshold:
                index = len(changes)
                while transitions and index - transitions[0][0] > max_flash_frames:
                    transitions.popleft()
                for start, initial_change, before in transitions:
                    if timing.valid and index < len(timing.times):
                        if timing.times[index] - timing.times[start] > FLASH_WINDOW:
                            continue
                    if initial_change * luminance < 0 and np.abs(frame - before).mean() / 255 <= flash_threshold / 2:
                        flashes.add(start)
                transitions.append((index, luminance, previous))
        previous = frame
    return np.asarray(changes), sorted(flashes)


def intervals(log, start_key, end_key, end_time):
    pattern = re.compile(rf'\b({re.escape(start_key)}|{re.escape(end_key)}):\s*({NUMBER})', re.I)
    start = None
    found = []
    for key, value in pattern.findall(log):
        if key == start_key:
            start = max(0, float(value))
        elif start is not None:
            found.append((start, max(start, float(value))))
            start = None
    if start is not None:
        found.append((start, max(start, end_time)))
    return found


def list_intervals(found):
    return ' / '.join(f'{timecode(a)}–{timecode(b)}（{b-a:.3f} s）' for a, b in found)


def scan_picture(executable, source, video, timing, args, directory):
    times, end, step, valid = timing.times, timing.end, timing.step, timing.valid
    # 读取 blackdetect 的逐帧边界元数据，末尾黑场用最后一帧结束时间闭合。
    filters = ('setpts=PTS-STARTPTS,blackdetect=d=0:pic_th=0.98:pix_th=0.10,'
               'metadata=mode=print:key=lavfi.black_start,metadata=mode=print:key=lavfi.black_end,'
               f'freezedetect=n=-60dB:d={args.freeze_min},'
               f'scale={THUMB_SIZE}:{THUMB_SIZE}:flags=area,format=gray')
    command = [*ffmpeg_input(executable, source), '-map', f"0:{video['index']}",
               '-vf', filters, '-fps_mode', 'passthrough', '-threads:v', '1',
               '-c:v', 'rawvideo', '-f', 'rawvideo', 'pipe:1']
    (changes, flashes), log = streamed(command, directory, '逐帧画面分析',
                                       lambda pipe: picture_deltas(pipe, timing, args.flash_threshold))
    if changes.size + 1 != len(times):
        raise RuntimeError(f'探测与解码帧数不一致（{len(times)} / {changes.size + 1}）。')
    boundary_log = re.sub(r'lavfi\.(black_start|black_end)=', r'\1:', '\n'.join(
        line for line in log.splitlines() if 'lavfi.black_' in line))
    black = intervals(boundary_log, 'black_start', 'black_end', end)
    if not boundary_log:
        black = intervals(log, 'black_start', 'black_end', end)
    freezes = intervals(log, 'freeze_start', 'freeze_end', end)
    opening = bool(black and black[0][0] <= 0.000001)
    black = [(a, b) for a, b in black if b - a >= args.black_min - 1e-6 or a <= 0.000001]
    rows = [Row('首帧黑屏', FAIL if opening else PASS,
                timecode(0) + (' 黑屏' if opening else ' 未检出黑屏'), '默认禁止首帧黑屏淡入。缓慢淡入仍需目检。'),
            Row('黑场片段', WARN if black else PASS, list_intervals(black) or '未检出',
                f'blackdetect，画面 ≥98% 为黑像素，最短 {args.black_min:g} s，首帧黑场单列。'),
            Row('冻帧', WARN if freezes else PASS, list_intervals(freezes) or '未检出',
                f'freezedetect，最短 {args.freeze_min:g} s，相似度噪声阈值 -60 dB。定格镜头需复核。')]
    jumps = []
    for index in np.flatnonzero(changes >= args.jump_threshold):
        left = changes[max(0, index - 4):index]
        right = changes[index + 1:index + 5]
        nearby = np.concatenate((left, right))
        if not nearby.size or changes[index] >= 2 * float(np.median(nearby)):
            jumps.append(int(index) + 1)
    gap_indices = np.flatnonzero((np.diff(times) > step * 1.5) | (np.diff(times) <= 0)) + 1 if valid and step > 0 else []
    hint = '' if valid else '（时间码按标称帧率估算）'
    for title, indices, rule in [
        ('明显闪烁候选', flashes, f'{FLASH_WINDOW:g} s 内平均亮度出现反向突变，各 ≥{args.flash_threshold:g}，且回到近似原画面。局部闪烁需目检。'),
        ('跳帧／切镜候选', jumps, f'帧间平均绝对差 ≥{args.jump_threshold:g} 且至少为附近差异中位数两倍。正常切镜、快速动作可触发。'),
        ('帧时间戳间隔异常', gap_indices, '相邻时间戳重复、倒退或超过中位间隔 1.5 倍。VFR 也可能出现长间隔。'),
    ]:
        hits = ', '.join(timecode(times[i]) for i in indices[:30])
        unavailable = title == '帧时间戳间隔异常' and not valid
        value = f'{len(indices)} 处，{hits}' + ('（仅列前 30 处）' if len(indices) > 30 else '') if len(indices) else '未检出'
        rows.append(Row(title, WARN if len(indices) or unavailable else PASS,
                        '时间戳缺失，无法核验' if unavailable else value + hint, rule))
    return rows, (int(np.argmax(changes)) + 1 if changes.size else None)


def sample_peaks(pipe, channels):
    count = 0
    peak = 0.0
    rails = 0
    triplets = 0
    previous = np.empty((0, channels), dtype=np.float32)
    while raw := pipe.read(4096 * channels * 4):
        if len(raw) % (channels * 4):
            raise RuntimeError('解码 PCM 数据不完整。')
        block = np.frombuffer(raw, dtype='<f4').reshape(-1, channels)
        count += block.shape[0]
        magnitude = np.abs(block)
        peak = max(peak, float(np.max(magnitude)))
        threshold = 1 - 1 / 32768
        rails += int(np.count_nonzero(magnitude >= threshold))
        joined = np.concatenate((previous, block))
        for full_scale in (joined >= threshold, joined <= -threshold):
            triplets += int(np.count_nonzero(full_scale[:-2] & full_scale[1:-1] & full_scale[2:]))
        previous = joined[-2:]
    return count, peak, rails, triplets


def scan_audio(executable, source, audio, args, directory):
    rate = int(audio.get('sample_rate', 0))
    channels = int(audio.get('channels', 0))
    if rate <= 0 or channels <= 0:
        return [Row('声音分析', WARN, '采样率或声道数未知', '无法测量该主音轨。')], None
    filters = f'asetpts=N/SR/TB,silencedetect=n={args.silence_db}dB:d=0.01,ebur128=peak=true:framelog=verbose'
    command = [*ffmpeg_input(executable, source), '-map', f"0:{audio['index']}",
               '-af', filters, '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1']
    (samples, peak, rails, triplets), log = streamed(
        command, directory, '声音分析', lambda pipe: sample_peaks(pipe, channels))
    if samples == 0:
        return [Row('声音分析', FAIL, '主音轨没有可解码音频样本', '有声交付需有可播放音频。')], None
    end = samples / rate
    silent = intervals(log, 'silence_start', 'silence_end', end)
    head = min(end, silent[0][1]) if silent and silent[0][0] <= 1.5 / rate else 0
    tail = max(0, end - silent[-1][0]) if silent and silent[-1][1] >= end - 1.5 / rate else 0
    integrated = re.search(rf'^\s*I:\s*({NUMBER})\s+LUFS', log, re.M | re.I)
    true_peak = re.search(rf'True peak:\s*Peak:\s*({NUMBER})\s+dB', log, re.I)
    lufs = float(integrated[1]) if integrated else None
    tp = float(true_peak[1]) if true_peak else None
    lufs_ok = lufs is not None and lufs > -70
    lufs_text = f'{lufs:.1f} LUFS' if lufs_ok else '未取得有效积分值（低于门限、样本过短或滤镜未返回）'
    tp_text = f'{tp:.1f} dBTP' if tp is not None else '未测得'
    peak_db = f'{20 * math.log10(peak):.2f} dBFS' if peak > 0 else '−∞ dBFS'
    whole_silent = head >= end - 1.5 / rate and bool(silent)
    longest_edge = max(head, tail)
    warn_silence = longest_edge > 0 and longest_edge >= args.silence_warn
    silence_status = FAIL if whole_silent else WARN if warn_silence else PASS
    rows = [Row('整体响度', PASS if lufs_ok else WARN, lufs_text, 'ebur128 积分响度（常见平台参考 -14 LUFS 左右）。'),
            Row('真峰值', WARN if tp is None or tp >= 0 else PASS, tp_text,
                'ebur128 过采样测真峰值。≥0 dBTP 为削波/失真预警。'),
            Row('首尾静音', silence_status, f'开头 {head:.3f} s，结尾 {tail:.3f} s' + ('，整轨静音' if whole_silent else ''),
                f'silencedetect 门限 {args.silence_db:g} dBFS，最短 0.01 s。检出首尾静音且时长 ≥{args.silence_warn:g} s 时提醒核查。'),
            Row('削波候选', WARN if rails or triplets else PASS,
                f'样本峰值 {peak_db}，满幅样本 {rails} 个，同声道同号连续满幅三样本组 {triplets} 组（可重叠）。',
                '解码 PCM |样本| ≥ 32767/32768。满幅和平顶需结合试听。有损压缩可能掩盖源削波。')]
    return rows, end


def specifications(video, audios, media, timing, args, packet_bytes):
    mode, rate = timing.mode, timing.rate
    width, height = video['width'], video['height']
    rotation = next((number(s.get('rotation')) for s in video.get('side_data_list', [])
                     if 'rotation' in s), None)
    if rotation is None:
        rotation = number(video.get('tags', {}).get('rotate')) or 0
    sar = number(str(video.get('sample_aspect_ratio', '')).replace(':', '/')) or 1
    aspect = width * sar / height
    display_width, display_height = width, height
    if abs(rotation) % 180 == 90:
        display_width, display_height = height, width
        aspect = 1 / aspect
    auto_target = '1080x1920' if aspect < 1 else '1920x1080'
    target = args.target or auto_target
    target_width, target_height = map(int, target.lower().split('x'))
    matched_size = (display_width, display_height) == (target_width, target_height)
    matched_aspect = abs(aspect / (target_width / target_height) - 1) <= 0.001
    size_status = FAIL if not matched_size or not matched_aspect else WARN if rotation % 90 else PASS
    container_duration = number(media.get('duration'))
    stream_duration = number(video.get('duration'))
    duration = stream_duration or timing.end
    mode_status = PASS if mode == 'CFR' else WARN
    if args.fps and mode == 'VFR':
        mode_status = FAIL
    if args.fps:
        rate_status = (PASS if abs(rate - args.fps) <= args.fps * 0.0005 else FAIL) if rate else WARN
        rate_basis = f'指定 {args.fps} fps（允许 0.05% 时间基误差）。'
    else:
        rate_status = PASS if rate and min(abs(rate - 30), abs(rate - 60)) <= 0.1 else WARN
        rate_basis = '未指定验收帧率时，默认按 30／60 fps（含常见分数帧率）提示复核。'
    fields = [('矩阵', video.get('color_space')), ('原色', video.get('color_primaries')),
              ('传递', video.get('color_transfer'))]
    missing_tags = {None, 'unknown', 'unspecified', 'reserved', 'N/A'}
    wrong_color = any(value not in missing_tags and value != 'bt709' for _, value in fields)
    incomplete_color = any(value in missing_tags for _, value in fields)
    conversion = ', '.join(f'{label} {value if value not in missing_tags else "未标注"}' for label, value in fields)

    def measured(value, suffix, places):
        return f'{value:.{places}f} {suffix}' if value is not None else '未知'

    def bitrate(value):
        return measured(value / 1e6 if value else None, 'Mb/s', 3)

    video_bitrate = number(video.get('bit_rate'))
    estimated_bitrate = packet_bytes * 8 / duration if packet_bytes and duration > 0 else None
    video_rate_text = bitrate(video_bitrate or estimated_bitrate)
    if not video_bitrate and estimated_bitrate:
        video_rate_text += '（按包大小／时长估算）'
    media_bitrate = number(media.get('bit_rate'))
    if media_bitrate is None and container_duration:
        media_bitrate = (number(media.get('size')) or 0) * 8 / container_duration
    rows = [
        Row('分辨率和画幅', size_status,
            f'{display_width}×{display_height} 显示，{width}×{height} 存储，SAR {sar:g}，旋转 {rotation:g}°',
            f'目标 {target}（{"命令指定" if args.target else "按显示方向选默认尺寸"}）。可通过 --target WxH 自定义。'),
        Row('帧率', rate_status, f'{measured(rate, "fps", 3)}，轨道平均值 {video.get("avg_frame_rate", "未知")}', rate_basis),
        Row('恒定／可变帧率', mode_status, mode, '按逐帧显示时间戳核验，允许时间基舍入误差。'),
        Row('时长', PASS if duration > 0 else WARN,
            f'容器 {measured(container_duration, "s", 3)}，主视频轨 {measured(duration, "s", 3)}',
            '无硬性秒数限制，完整起势与收尾需人工核验。'),
        Row('编码', PASS if video.get('codec_name') else WARN,
            f'{video.get("codec_name", "未知")} / {video.get("profile", "未知")}', '记录主视频轨编码与档次。'),
        Row('码率', PASS if video_bitrate or estimated_bitrate else WARN,
            f'主视频轨 {video_rate_text}，容器 {bitrate(media_bitrate)}', '建议保持足够码率防平台二压，压缩观感需复核。'),
        Row('像素格式', PASS if video.get('pix_fmt') else WARN, video.get('pix_fmt', '未知'), '网页及移动端最通用为 yuv420p。'),
        Row('BT.709 标记', FAIL if wrong_color else WARN if incomplete_color else PASS,
            f'{conversion}，范围 {video.get("color_range", "未标注")}', '核对矩阵、原色和传递特性，避免平台播放偏色。'),
        Row('音频轨', PASS if audios or args.allow_no_audio else FAIL, f'{len(audios)} 条' if audios else '无',
            '--allow-no-audio 已允许无音轨交付。' if not audios and args.allow_no_audio else '有声交付需包含可核验音轨。'),
    ]
    for audio in audios:
        hz = audio.get('sample_rate', '未知')
        channels = audio.get('channels', '未知')
        rows.append(Row(f'音轨 #{audio["index"]} 规格', PASS if number(hz) and number(channels) else WARN,
                        f'{audio.get("codec_name", "未知")}，{hz} Hz，{channels} 声道，{audio.get("channel_layout", "布局未标注")}，码率 {bitrate(number(audio.get("bit_rate")))}',
                        '记录音频编码、采样率、声道与码率。'))
    return rows


def av_timing(video, audio, timing, audio_end):
    video_duration = number(video.get('duration')) or (timing.end if timing.valid else None)
    audio_duration = number(audio.get('duration')) or audio_end
    v_start = number(video.get('start_time'))
    a_start = number(audio.get('start_time'))
    if video_duration is None or audio_duration is None:
        return Row('音画时长差', WARN, '轨道时长不足以计算', '需人工复核起点、重拍和收尾。')
    start = a_start - v_start if a_start is not None and v_start is not None else None
    duration = audio_duration - video_duration
    end = start + duration if start is not None else None
    threshold = max(timing.step, 0.02)
    exceeded = max(abs(x) for x in (start, duration, end) if x is not None) > threshold + 1e-6
    offsets = '，'.join(f'{label} {delta * 1000:+.1f} ms' if delta is not None else f'{label} 未知'
                      for label, delta in [('起点', start), ('时长', duration), ('结束点', end)])
    return Row('音画时长差', WARN if exceeded or start is None else PASS, offsets,
               f'差值为音轨减视频轨。超过一帧（最低 20 ms，本片 {threshold * 1000:.1f} ms）提示结合实际卡点复核。')


def extract_evidence(executable, source, video, timing, motion, args, directory):
    times, end, valid = timing.times, timing.end, timing.valid
    count = min(args.frames, len(times))
    grid = np.linspace(0, max(0, times[-1]), count)
    # 稳定排序后查找最近帧，兼容重复或倒退的时间戳。
    order = np.argsort(times, kind='stable')
    sorted_times = times[order]

    def nearest(seconds):
        right = min(int(np.searchsorted(sorted_times, seconds)), len(times) - 1)
        left = max(0, right - 1)
        position = min((right, left), key=lambda i: abs(sorted_times[i] - seconds))
        return int(order[position])

    sampled = [nearest(seconds) for seconds in grid]
    sampled[0], sampled[-1] = 0, len(times) - 1
    keys = [('首帧／起势候选', 'keyframe_start.jpg', 0)]
    if len(times) > 1 and times[-1] > 0:
        if end >= 1:
            keys.append(('约第 1 秒', 'keyframe_1s.jpg', nearest(1)))
        keys.append(('时间中点', 'keyframe_middle.jpg', nearest(times[-1] / 2)))
    if motion is not None:
        keys.append(('最大帧间变化候选', 'keyframe_motion_peak.jpg', motion))
    keys.append(('末帧／收势候选', 'keyframe_end.jpg', len(times) - 1))
    for index, seconds in enumerate(args.keyframe, 1):
        keys.append((f'指定 {seconds:g} s', f'keyframe_custom_{index:02}.jpg', nearest(seconds)))
    requested = sorted(set(sampled) | {frame for _, _, frame in keys})
    select = '+'.join(f'eq(n\\,{frame})' for frame in requested)
    command = [*ffmpeg_input(executable, source, 'error'), '-map', f"0:{video['index']}",
               '-vf', f'select={select}', '-fps_mode', 'passthrough', '-frames:v', str(len(requested)),
               '-q:v', '2', 'frame_%03d.jpg']
    result = subprocess.run(command, cwd=directory, capture_output=True, check=False)
    check_process(result.returncode, result.stderr.decode('utf-8', 'replace'), '关键帧提取')
    files = {frame: directory / f'frame_{index:03}.jpg' for index, frame in enumerate(requested, 1)}
    if not all(file.is_file() for file in files.values()):
        raise RuntimeError('FFmpeg 抽帧数量与请求不一致。')
    for _, filename, frame in keys:
        shutil.copyfile(files[frame], directory / filename)

    with Image.open(files[sampled[0]]) as first:
        portrait = first.height > first.width
    tile_width, tile_height = (185, 285) if portrait else (245, 146)
    columns = 5 if count % 5 == 0 else 4
    columns = min(columns, count)
    pad, label_height = 8, 24
    width = columns * (tile_width + pad) + pad
    height = math.ceil(count / columns) * (tile_height + label_height + pad) + pad
    sheet = Image.new('RGB', (width, height), '#17191e')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for index, frame in enumerate(sampled):
        row, col = divmod(index, columns)
        x = pad + col * (tile_width + pad)
        y = pad + row * (tile_height + label_height + pad)
        with Image.open(files[frame]) as photo:
            tile = ImageOps.contain(photo, (tile_width, tile_height), Image.Resampling.LANCZOS)
            sheet.paste(tile, (x + (tile_width - tile.width) // 2, y + (tile_height - tile.height) // 2))
        draw.text((x + 4, y + tile_height + 3), timecode(times[frame]), fill='#f3f5f8', font=font)
    sheet.save(directory / 'contact_sheet.jpg', quality=91)
    notes = [f'在首末帧时间之间每隔 {grid[1] - grid[0]:.3f} s 取最近一帧。' if count > 1 else '全片只有一帧。']
    if count < args.frames:
        notes.append(f'源片仅 {len(times)} 帧，实际输出 {count} 格。')
    if len(set(sampled)) < count:
        notes.append(f'{count} 格覆盖 {len(set(sampled))} 个不同的源帧，时间点过近时会复用最近帧。')
    if not valid:
        notes.append('时间戳不完整，时间码按标称帧率估算。')
    if end < 1:
        notes.append('视频轨不足 1 s，省略第 1 秒单帧。')
    return keys, ''.join(notes)


def write_report(directory, source, video, audio, timing, groups, keys, evidence_note, include_checklist=True,
                 marked=False):
    times = timing.times
    all_rows = [row for _, rows in groups for row in rows]
    counts = {status: sum(row.status == status for row in all_rows) for status in (PASS, WARN, FAIL)}
    skipped = sum(row.status == SKIP for row in all_rows)
    if skipped:
        counts[SKIP] = skipped
    track = f'主视频轨 #{video["index"]}，{len(times)} 帧'
    if audio:
        track += f'，主音轨 #{audio["index"]}'
    lines = ['# 视频质检报告', '', f'视频 `{source.name}`', '', track, '',
             '## 自动检查', '', ' · '.join(f'{status} {count}' for status, count in counts.items()), '',
             '通过表示达到所列阈值、未检出该类问题或成功读取规格；警告需结合抽帧和试听人工复核。', '']
    for name, rows in groups:
        lines.extend([f'### {name}', '', '| 检查项 | 结果 | 实测 | 判定依据 |', '| --- | --- | --- | --- |'])
        for row in rows:
            cells = [str(cell).replace('|', r'\|').replace('\n', ' ')
                     for cell in (row.name, row.status, row.measured, row.basis)]
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
    lines.extend(['## 抽帧证据', '', evidence_note, '', '[打开接触表](contact_sheet.jpg)', ''])
    lines.extend(f'- [{label}]({filename}) · {timecode(times[frame])} · F{frame}' for label, filename, frame in keys)
    lines.extend(['', '时间码以主视频首帧为零点。需要排查特定时刻时可用 `--keyframe 秒` 追加导出。'])
    if include_checklist:
        lines.extend(['', '## 人工检查清单', '', MANUAL.format(audio_check='' if skipped and not audio else AUDIO_CHECK)])
    report = directory / 'qc_report.md'
    content = '\n'.join(lines)
    if marked:
        body = content.encode('utf-8')
        report.write_bytes(page_marker(source_token(source), body) + body)
    else:
        report.write_text(content, encoding='utf-8')
    return counts


def resolution_spec(value):
    match = re.fullmatch(r'(\d+)x(\d+)', value.strip(), re.I)
    if not match or int(match[1]) <= 0 or int(match[2]) <= 0:
        raise argparse.ArgumentTypeError('目标分辨率格式应为 宽x高，例如 1080x1920 或 3840x2160。')
    return f'{int(match[1])}x{int(match[2])}'


def ratio(value):
    parsed = float(value)
    if not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError('必须大于 0 且不超过 1。')
    return parsed


def seconds(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError('必须是有限的非负秒数。')
    return parsed


def negative_db(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed >= 0:
        raise argparse.ArgumentTypeError('必须是负的 dBFS 数值。')
    return parsed


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', nargs='+', type=Path, help='一个或多个待检本地视频')
    parser.add_argument('--out', type=Path, help='输出目录，默认在视频旁。批量时为每个视频创建独立子目录')
    parser.add_argument('--allow-no-audio', action='store_true', help='允许无音轨样片。有音轨时照常检查整轨静音等问题')
    parser.add_argument('--target', type=resolution_spec, help='目标交付尺寸（如 1080x1920、1920x1080、3840x2160），省略时按横竖屏默认')
    parser.add_argument('--fps', type=int, choices=[24, 25, 30, 50, 60], help='指定恒定交付帧率')
    parser.add_argument('--frames', type=int, choices=range(16, 25), default=20, metavar='16..24', help='接触表格数（默认 20）')
    parser.add_argument('--keyframe', type=seconds, action='append', default=[], metavar='秒', help='追加指定时间的关键帧，可重复')
    parser.add_argument('--flash-threshold', type=ratio, default=0.16, help='闪烁亮度变化阈值，0–1（默认 0.16）')
    parser.add_argument('--jump-threshold', type=ratio, default=0.22, help='跳帧亮度差阈值，0–1（默认 0.22）')
    parser.add_argument('--black-min', type=seconds, default=0.1, help='黑场片段报告最短秒数（默认 0.1）')
    parser.add_argument('--freeze-min', type=seconds, default=0.5, help='冻帧检测最短秒数（默认 0.5）')
    parser.add_argument('--silence-db', type=negative_db, default=-50, help='静音阈值 dBFS（默认 -50）')
    parser.add_argument('--silence-warn', type=seconds, default=0.1, help='首尾静音提醒阈值秒数（默认 0.1）')
    parser.add_argument('--no-checklist', action='store_true', help='报告末尾不附加人工复核清单')
    return parser.parse_intermixed_args()


def source_token(source):
    # 所在路径和扩展名都参与区分，倒序重跑或增减批次成员时不会对调目录。
    return hashlib.sha256(os.path.normcase(str(source)).encode('utf-8', 'surrogatepass')).hexdigest()[:12]


WRITING = '.video-qc-writing'


def reusable_directory(directory, token, protected, reservation=None):
    report = directory / 'qc_report.md'
    return (not any(entry != reservation for entry in directory.iterdir())
            or (report.is_file() and page_available(report, token, protected)))


def output_directory(source, output, batch, protected):
    if not batch and output:
        return output.resolve()
    token = source_token(source)
    parent = output.resolve() if output else source.parent
    # 默认单片先尝试原目录，冲突时按完整源路径区分，避免与批量目录混用。
    name = f'{source.name[:80]}_{token}_qc' if batch else f'{source.name[:80]}_qc_{token}'
    for number in count(1 if batch else 0):
        suffix = f'_{number}' if number > 1 else ''
        directory = parent / (f'{name}{suffix}' if number else f'{source.stem}_qc')
        if directory.resolve() != directory:
            if not batch:
                continue
            raise RuntimeError(f'批量输出子目录指向其他位置：{directory}')
        if not directory.exists():
            return directory
        if (directory.is_dir() and not os.path.lexists(directory / WRITING)
                and reusable_directory(directory, token, protected)):
            return directory


def ensure_output_safe(out, protected):
    if out in protected or any(p in protected and not p.is_dir() for p in out.parents):
        raise RuntimeError(f'输出目录与输入路径冲突：{out}')


@contextmanager
def reserve_output(job, args, protected):
    batch = len(args.video) > 1
    if not batch and args.out:
        job.out.mkdir(parents=True, exist_ok=True)
        yield job.out
        return
    # 多个窗口可能在探测视频时选中同一空目录。独占后复核，直到最后一份报告落盘。
    token = source_token(job.source)
    while True:
        out = job.out
        ensure_output_safe(out, protected)
        out.mkdir(parents=True, exist_ok=True)
        reservation = out / WRITING
        if reservation in protected:
            raise RuntimeError(f'输出位置与输入路径冲突：{reservation}')
        try:
            reservation.mkdir()
        except FileExistsError:
            pass
        else:
            try:
                if reusable_directory(out, token, protected, reservation):
                    yield out
                    return
            finally:
                reservation.rmdir()
        job.out = output_directory(job.source, args.out, batch, protected)


def check_one(job, args, protected):
    source = job.source
    if not source.is_file():
        raise RuntimeError('输入路径必须是存在的视频文件。')
    ensure_output_safe(job.out, protected)
    ffmpeg, ffprobe = local_tool('ffmpeg'), local_tool('ffprobe')
    metadata = probe(ffprobe, source, '-show_streams', '-show_format')
    streams = metadata.get('streams', [])
    videos = [s for s in streams if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')]
    if not videos:
        raise RuntimeError('输入没有可检查的视频轨。')
    video = primary(videos)
    audios = [s for s in streams if s.get('codec_type') == 'audio']
    audio = primary(audios) if audios else None
    timing = video_timing(ffprobe, source, video)
    packet_bytes = 0
    if not number(video.get('bit_rate')):
        packets = probe(ffprobe, source, '-select_streams', str(video['index']),
                        '-show_packets', '-show_entries', 'packet=size').get('packets', [])
        packet_bytes = sum(int(packet.get('size', 0)) for packet in packets)
    specs = specifications(video, audios, metadata.get('format', {}), timing, args, packet_bytes)
    with reserve_output(job, args, protected) as out, TemporaryDirectory(prefix='.video_qc_', dir=out) as work:
        directory = Path(work)
        visual, motion = scan_picture(ffmpeg, source, video, timing, args, directory)
        if audio:
            sound, audio_end = scan_audio(ffmpeg, source, audio, args, directory)
            sound.append(av_timing(video, audio, timing, audio_end))
        elif args.allow_no_audio:
            sound = [Row('声音分析', SKIP, '无音轨，已跳过', '--allow-no-audio 下无需检测响度、静音、削波与音画时长差。')]
        else:
            sound = [Row('声音分析', WARN, '无音轨，无法测量', '响度、静音、削波与音画时长差均待核验。')]
        keys, evidence_note = extract_evidence(ffmpeg, source, video, timing, motion, args, directory)
        groups = [('规格', specs), ('画面', visual), ('声音', sound)]
        protect_report = len(args.video) > 1 or args.out is None
        counts = write_report(
            directory, source, video, audio, timing, groups, keys, evidence_note,
            include_checklist=not args.no_checklist, marked=protect_report,
        )
        outputs = [filename for _, filename, _ in keys] + ['contact_sheet.jpg', 'qc_report.md']
        for filename in outputs:
            destination = out / filename
            if destination in protected or destination.resolve() in protected:
                raise RuntimeError(f'输出文件与输入路径冲突：{destination}')
        if protect_report and not page_available(out / 'qc_report.md', source_token(source), protected):
            raise RuntimeError('质检过程中报告发生变动，已保留原文件，请重新运行。')
        for filename in outputs:
            (directory / filename).replace(out / filename)
    print(' · '.join(f'{status} {count}' for status, count in counts.items()))
    if len(args.video) == 1 and args.out is None and out.name != f'{source.stem}_qc':
        print('默认位置已有其他内容，已保留原目录。本次报告另存到以下位置。')
    print(out / 'qc_report.md')
    return 1 if counts[FAIL] else 0


def page_marker(owner, body):
    return f'<!-- video-qc {owner} v1 {hashlib.sha256(body).hexdigest()} -->\n'.encode('ascii')


def page_available(path, owner, protected):
    if path in protected or path.is_symlink():
        return False
    if not path.exists():
        return True
    if not path.is_file() or path.resolve() in protected:
        return False
    # 仅更新本工具为同一来源生成的完整内容，保留勾选记录和手记。
    try:
        with path.open('rb') as page:
            marker = page.readline(128)
            return (marker.startswith(f'<!-- video-qc {owner} v1 '.encode('ascii'))
                    and marker == page_marker(owner, page.read()))
    except OSError:
        return False


def write_batch_index(output, jobs, results, protected, summary):
    root = output.resolve()
    ensure_output_safe(root, protected)
    root.mkdir(parents=True, exist_ok=True)
    lines = ['# 视频批量质检报告', '', summary, '', '无不通过项的片子仍可能有警告，请打开单片报告复核。', '']
    for job, code in zip(jobs, results):
        name = str(job.path).replace('\n', ' ').replace('\r', ' ')
        fence = '`' * (1 + max((len(run) for run in re.findall(r'`+', name)), default=0))
        line = f'- **{RESULTS[code]}** · {fence} {name} {fence}'
        if code != 2:
            relative = (job.out / 'qc_report.md').relative_to(root).as_posix()
            line += f' · [打开报告]({quote(relative)})'
            if not job.out.name.endswith('_qc'):
                line += ' · 已另存，原目录保留'
        lines.append(line)
    body = ('\n'.join(lines) + '\n').encode('utf-8')
    with TemporaryDirectory(prefix='.video_qc_', dir=root) as work:
        staged = Path(work) / 'batch_report.md'
        staged.write_bytes(page_marker('batch', body) + body)
        for number in count(1):
            suffix = '' if number == 1 else f'_{number}'
            destination = root / f'batch_report{suffix}.md'
            if page_available(destination, 'batch', protected):
                staged.replace(destination)
                return destination


def main():
    args = parse_options()
    batch = len(args.video) > 1
    # 在写第一份报告之前登记所有输入，包括失效链接、缺失路径和不可解码文件。
    protected = set()
    jobs = [Job(path) for path in args.video]
    for job in jobs:
        try:
            protected.add(job.path.absolute())
            protected.add(job.path.parent.resolve() / job.path.name)
            job.source = job.path.resolve()
            protected.add(job.source)
        except (OSError, RuntimeError, ValueError) as error:
            job.problem = str(error)

    owners = {}
    for job in jobs:
        if job.problem is not None:
            continue
        try:
            job.out = output_directory(job.source, args.out, batch, protected)
            owners.setdefault(job.out, set()).add(job.source)
        except (OSError, RuntimeError, ValueError) as error:
            job.problem = str(error)

    results = []
    for index, job in enumerate(jobs, 1):
        try:
            if job.problem is not None:
                raise RuntimeError(job.problem)
            if len(owners[job.out]) > 1:
                raise RuntimeError(f'多个输入的输出目录冲突：{job.out}')
            code = check_one(job, args, protected)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            print(f'质检未能完成：{job.path}（{error}）', file=sys.stderr)
            code = 2
        results.append(code)
        if batch:
            print(f'[{index}/{len(jobs)}] {RESULTS[code]} · {job.path}', flush=True)
    if batch:
        totals = (f'批量汇总：无不通过项 {results.count(0)} · 存在不通过项 {results.count(1)} · '
                  f'执行失败 {results.count(2)}')
        summary = f'{totals} · 退出码 {max(results)}'
        if args.out:
            try:
                index_path = write_batch_index(args.out, jobs, results, protected, summary)
            except (OSError, RuntimeError, ValueError) as error:
                print(f'{totals} · 退出码 2')
                print(f'批量汇总写入失败：{error}', file=sys.stderr)
                return 2
        print(summary)
        if args.out:
            print(index_path)
    return max(results)


if __name__ == '__main__':
    raise SystemExit(main())
