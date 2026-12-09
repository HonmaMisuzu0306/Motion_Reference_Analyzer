import hashlib
import json
from pathlib import Path
from typing import Literal


def _audio_overview_markdown(audio: dict) -> list[str]:
    if not audio:
        return []
    status = audio.get('message') or {
        'ok': '已分析',
        'pending': '待分析',
    }.get(audio.get('status'), '不可用')
    bpm = audio.get('tempo_bpm')
    return [
        '',
        '## 音频概览',
        '',
        f'- 音频状态：{status}',
        f'- BPM（估计）：{bpm if bpm is not None else "不可用"}',
        f"- 节拍数：{len(audio.get('beat_times') or [])}",
        '',
    ]


def export_selection(record: dict, format: Literal['json', 'markdown'], directory: Path) -> Path:
    if format not in ('json', 'markdown'):
        raise ValueError('导出格式无效')
    if record['status'] not in ('done', 'completed_with_warnings'):
        raise ValueError('仅能导出已完成的记录')
    directory.mkdir(parents=True, exist_ok=True)
    filename = hashlib.sha256(record['id'].encode()).hexdigest()[:20]
    path = directory / f"MRA-{record['kind']}-{filename}.{'json' if format == 'json' else 'md'}"
    data = {
        'schema_version': 1,
        **{
            key: record.get(key)
            for key in (
                'id',
                'kind',
                'source_hash',
                'request',
                'status',
                'result',
                'versions',
                'warnings',
                'created_at',
            )
        },
    }
    if format == 'json':
        content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    else:
        result, time = record['result'], record['result'].get('time', {})
        lines = [
            '# MRA 切片记录',
            '',
            f"- 类型：{'参考单帧' if record['kind'] == 'frame' else '片段切片'}",
            f"- 源视频 SHA256：{record['source_hash']}",
        ]
        if record['kind'] == 'frame':
            lines.append(f"- 源时间：{time.get('actual_time', 0):.3f} 秒")
        else:
            lines.append(f"- 起止时间：{time.get('start', 0):.3f} — {time.get('end', 0):.3f} 秒")
            lines.extend(_audio_overview_markdown(result.get('audio', {})))
            geometry = result.get('display_geometry') or {}
            fps = geometry.get('fps') if isinstance(geometry, dict) else None
            fps_val = float(fps) if isinstance(fps, (int, float)) and fps > 0 else 0.0
            for shot in result.get('shots', []):
                lines.extend(['', f"## {shot.get('shot_id', '镜头')}", ''])
                shot_time = shot.get('time') or {}
                s_start = float(shot_time.get('start', 0.0))
                s_end = float(shot_time.get('end', s_start))
                s_dur = float(shot_time.get('duration', max(0.0, s_end - s_start)))
                if fps_val > 0:
                    start_frame = round(s_start * fps_val)
                    end_frame = round(s_end * fps_val)
                    frame_count = max(1, end_frame - start_frame)
                    lines.append(
                        f"- 起止时间：{s_start:.3f}s - {s_end:.3f}s"
                        f"（持续 {s_dur:.3f}s，帧号 {start_frame} - {end_frame}，约 {frame_count} 帧）"
                    )
                else:
                    lines.append(f"- 起止时间：{s_start:.3f}s - {s_end:.3f}s（持续 {s_dur:.3f}s）")
                lines.append(f"- 代表帧数：{len(shot.get('frames') or [])}")
        if record.get('warnings'):
            lines.extend(['', '## 提示', '', *[f'- {w}' for w in record.get('warnings', [])]])
        content = '\n'.join(lines)
    path.write_text(content, encoding='utf-8')
    return path
