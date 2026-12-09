"""Run on a private snapshot and write only the independent record's assets."""
from PIL import Image

from schemas import Shot
from selection.frames import locate_frame
from selection.media import analyze_range_audio, detect_range_scenes, sample_range_frames
from selection.models import JobSnapshot
from video.scene_features import SCENE_DETECT_VERSION
from video.timing import VIDEO_CLOCK_VERSION

PIPELINE_VERSION = 'selection-pipeline-v8-lightweight'


def _save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame.image[:, :, ::-1]).save(path)


def run_selection(snapshot: JobSnapshot, report) -> dict:
    config, assets, request = snapshot.config, snapshot.assets_dir, snapshot.request
    assets.mkdir(parents=True, exist_ok=True)

    versions = {
        'pipeline': PIPELINE_VERSION,
        'video_clock': {'version': VIDEO_CLOCK_VERSION},
        'sampling': 'actual-pts-half-open-v1',
    }
    if request.kind == 'clip':
        versions['scene_detection'] = SCENE_DETECT_VERSION

    warnings, partial_failures = [], []
    result = {
        'schema_version': 1,
        'kind': request.kind,
        'source_hash': snapshot.source_hash,
        'versions': versions,
        'warnings': warnings,
        'partial_failures': partial_failures,
    }

    if request.kind == 'frame':
        report('frame', 0, 1, '定位并保存参考单帧')
        frame = locate_frame(snapshot.source_path, request.frame.requested_time, pts=request.frame.pts)
        if frame.identity != request.frame:
            raise ValueError('源帧身份已改变，请重新定位')
        image = assets / 'frame.png'
        _save(frame, image)
        result['time'] = frame.identity.model_dump()
        result['frame'] = {
            'image': 'frame.png',
            'width': int(frame.image.shape[1]),
            'height': int(frame.image.shape[0]),
        }
    else:
        start, end = request.start, request.end
        result['time'] = {'start': start, 'end': end, 'duration': end - start}
        report('scenes', 0, 1, '检测选区内的切镜与转场区间')
        transitions, panels = [], []
        ranges = detect_range_scenes(
            snapshot.source_path,
            start,
            end,
            transition_events=transitions,
            panel_events=panels,
        )
        if panels:
            result['panel_events'] = panels
        confirmed = [event for event in transitions if event['cut'] is not None]
        if confirmed:
            result['scene_transitions'] = confirmed

        shots, identities = [], {}
        for i, time in enumerate(ranges, 1):
            shot = Shot(
                shot_id=f'shot_{i:03d}',
                time=time,
                pipeline_version=PIPELINE_VERSION,
                provider_versions=versions,
            )
            report('shots', i - 1, len(ranges), f'提取片段镜头 {i}/{len(ranges)}')
            frames = sample_range_frames(snapshot.source_path, time.start, time.end, 3)
            if not frames:
                raise ValueError('局部镜头没有可解码帧')
            identities[shot.shot_id] = [f.identity.model_dump() for f in frames]
            for j, frame in enumerate(frames, 1):
                name = f'frame_{j:02d}.png'
                _save(frame, assets / 'shots' / shot.shot_id / name)
                shot.frames.append(name)

            shots.append(shot)

        report('audio', 0, 1, '分析选区波形与节拍')
        audio = analyze_range_audio(
            snapshot.source_path,
            request.start,
            request.end,
            sample_rate=config.audio_sample_rate,
            hop_length=config.audio_hop_length,
        )
        if audio.status != 'ok':
            warnings.append(audio.message)

        result.update(
            shots=[{**s.model_dump(), 'frame_identities': identities[s.shot_id]} for s in shots],
            audio=audio.model_dump(),
        )

    report('saving', 1, 1, '保存切片记录')
    return result
