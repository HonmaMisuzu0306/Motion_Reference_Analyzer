import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import type { AudioAnalysis, PanelReplacement, SceneTransition, SelectionMarker } from '../services/api';
import type { SeekRequest } from '../workbench/PreviewPanel';
import { AudioStrip, clockTime, PanelStrip, RecordLanes, RulerTicks, SceneStrip, TransitionStrip, type TimelineScene } from './TimelineTracks';
import {
  canMergeScene,
  canSplitAt,
  clampCutTime,
  findSceneIndexAt,
  mergeSceneWithNext,
  moveCut,
  splitCutAt,
} from './cutEditing';
import './timeline.css';

type TimeRange = { start: number; end: number };
export interface RangeTimelineProps {
  duration: number;
  range: TimeRange;
  scenes?: readonly TimelineScene[];
  records?: readonly SelectionMarker[];
  onRangeChange: (range: TimeRange) => void;
  onPickScene?: (scene: TimelineScene) => void;
  onSeek?: (time: number) => void;
  onOpenRecord?: (id: string) => void;
  onPickTransition?: (event: SceneTransition) => void;
  activePanel?: string;
  onPickPanel?: (event: PanelReplacement) => void;
  onEditCuts?: (cuts: number[]) => void;
  cutEditing?: boolean;
  canUndoCut?: boolean;
  canRedoCut?: boolean;
  onUndoCut?: () => void;
  onRedoCut?: () => void;
  cutNotice?: string;
}

type View = { start: number; span: number };
type Gesture = 'scrub' | 'scene' | 'range' | 'start' | 'end' | 'move' | 'pan' | 'overview' | 'cut';
interface Drag {
  kind: Gesture;
  id: number;
  rect: DOMRect;
  x: number;
  time: number;
  view: View;
  range: TimeRange;
  cutIndex?: number;
  lastSeek?: number;
}

const noScenes: readonly TimelineScene[] = [];
const noRecords: readonly SelectionMarker[] = [];
const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));
const seconds = (value: number) => Number(value.toFixed(6));
const fractionAt = (x: number, rect: DOMRect) => clamp((x - rect.left) / rect.width, 0, 1);

function reveal(view: View | null, time: number, duration: number) {
  if (!view || view.span >= duration || (time >= view.start && time <= view.start + view.span)) return view;
  return {...view, start: clamp(Math.floor(time / view.span) * view.span, 0, duration - view.span)};
}

function keyboardTime(event: KeyboardEvent, time: number, step: number, min: number, max: number) {
  const delta = step * (event.shiftKey ? 10 : 1);
  let next;
  switch (event.key) {
    case 'Home': next = min; break;
    case 'End': next = max; break;
    case 'ArrowLeft': case 'ArrowDown': next = time - delta; break;
    case 'ArrowRight': case 'ArrowUp': next = time + delta; break;
    default: return null;
  }
  event.preventDefault();
  return clamp(seconds(next), min, max);
}

export function SelectionTimeline({duration, range, scenes = noScenes, records = noRecords, playhead, fps,
  seekRequest, selectedScene, audio, disabled, onRangeChange, onPickScene, onSeek, onOpenRecord, onPickTransition,
  activePanel, onPickPanel, onEditCuts, cutEditing = false, canUndoCut = false, canRedoCut = false,
  onUndoCut, onRedoCut, cutNotice}: RangeTimelineProps & {
  playhead: number; fps?: number; seekRequest?: SeekRequest; selectedScene?: TimeRange | null; audio?: AudioAnalysis; disabled: boolean;
}) {
  const root = useRef<HTMLDivElement>(null), ruler = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null), followPlayback = useRef(true);
  const helpId = useId();
  const [view, setView] = useState<View | null>(null);
  const panels = useMemo(() => scenes.flatMap(scene => scene.panel_events ?? [])
    .sort((a, b) => a.start - b.start || a.region[0] - b.region[0] || a.region[1] - b.region[1] || a.end - b.end), [scenes]);
  const [width, setWidth] = useState(800);
  const [draft, setDraft] = useState<TimeRange | null>(null), [scrub, setScrub] = useState<number | null>(null);
  const [draftCut, setDraftCut] = useState<{ index: number; time: number } | null>(null);
  const span = Math.min(duration, view?.span ?? duration);
  const start = clamp(view?.start ?? 0, 0, duration - span), end = start + span;
  const frame = fps && Number.isFinite(fps) && fps > 0 ? 1 / fps : 1 / 30;
  const minSpan = Math.min(duration, frame * 2);
  const shown = draft ?? range, head = scrub ?? playhead;
  const valid = range.start >= 0 && range.end <= duration && range.start < range.end;
  const inView = (time: number) => time >= start && time <= end && span > 0;
  const percent = (time: number) => span > 0 ? clamp((time - start) / span * 100, 0, 100) : 0;
  const rangeVisible = shown.end > shown.start && shown.start < end && shown.end > start;
  const cutControlsDisabled = disabled || cutEditing || !onEditCuts;
  const splitTarget = useMemo(() => canSplitAt(scenes, head, frame), [scenes, head, frame]);
  const activeSceneIndex = useMemo(
    () => findSceneIndexAt(scenes, head, selectedScene),
    [scenes, head, selectedScene],
  );
  const mergeAvailable = canMergeScene(scenes, activeSceneIndex);

  useEffect(() => {
    const element = ruler.current;
    if (!element) return;
    function measure() {
      const measured = element!.getBoundingClientRect().width;
      if (measured > 0) setWidth(Math.round(measured));
    }
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (followPlayback.current && !drag.current) setView(current => reveal(current, playhead, duration));
  }, [playhead, duration]);
  useEffect(() => {
    if (!seekRequest) return;
    followPlayback.current = true;
    setView(current => reveal(current, seekRequest.time, duration));
  }, [seekRequest?.sequence, seekRequest?.time, duration]);
  useEffect(() => {
    if ((disabled || cutEditing) && drag.current && ['scene', 'range', 'start', 'end', 'move', 'cut'].includes(drag.current.kind)) {
      drag.current = null;
      setDraft(null);
      setDraftCut(null);
    }
  }, [disabled, cutEditing]);

  function positionView(left: number, length: number, follow: boolean) {
    followPlayback.current = follow;
    setView(length >= duration ? null : {start: clamp(left, 0, duration - length), span: length});
  }
  function zoom(factor: number, at: number) {
    const length = clamp(span * factor, minSpan, duration);
    const left = clamp(at - (span ? (at - start) / span : .5) * length, 0, duration - length);
    positionView(left, length, playhead >= left && playhead <= left + length);
  }
  function zoomSelection() {
    const length = clamp((range.end - range.start) * 1.25, minSpan, duration);
    const left = clamp((range.start + range.end - length) / 2, 0, duration - length);
    positionView(left, length, playhead >= left && playhead <= left + length);
  }
  useEffect(() => {
    const element = root.current;
    function wheel(event: WheelEvent) {
      const lane = event.target instanceof Element ? event.target.closest<HTMLElement>('[data-time-lane]') : null;
      if (!lane || !span || drag.current) return;
      const rect = lane.getBoundingClientRect();
      if (!rect.width) return;
      event.preventDefault();
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.width : 1;
      if (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
        positionView(start + (event.deltaX || event.deltaY) * unit / rect.width * span, span, false);
      } else {
        const fraction = fractionAt(event.clientX, rect);
        const anchor = lane.dataset.timeLane === 'overview' ? clamp(fraction * duration, start, end) : start + fraction * span;
        zoom(2 ** clamp(event.deltaY * unit / 240, -3, 3), anchor);
      }
    }
    element?.addEventListener('wheel', wheel, {passive: false});
    return () => element?.removeEventListener('wheel', wheel);
  }, [start, span, duration, minSpan, playhead]);

  const sceneAt = (time: number) => scenes.find(scene => scene.start <= time &&
    (time < scene.end || (time === duration && time === scene.end)));
  function selectRange(next: TimeRange) {
    onRangeChange({start: next.start, end: next.end});
    onSeek?.(next.start);
  }
  function pickScene(scene: TimelineScene) {
    if (onPickScene) onPickScene(scene);
    else selectRange(scene);
  }
  function sceneKeys(event: KeyboardEvent) {
    if (disabled || !scenes.length || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    let scene;
    if (event.key === 'ArrowRight') {
      scene = scenes.find(item => !valid || item.end > range.end) ?? scenes[scenes.length - 1];
    } else {
      const index = scenes.findIndex(item => item.start >= range.start);
      scene = scenes[index < 0 ? scenes.length - 1 : Math.max(0, index - 1)];
    }
    if (event.shiftKey && valid) selectRange({start: Math.min(range.start, scene.start), end: Math.max(range.end, scene.end)});
    else pickScene(scene);
  }
  function draggedRange(origin: Drag, time: number, pixels: number): TimeRange | null {
    const from = Math.min(origin.time, time), to = Math.max(origin.time, time);
    if (from === to) return null;
    if (origin.kind === 'scene') {
      const first = sceneAt(from), last = scenes.find(scene => scene.start < to && scene.end >= to);
      if (first && last && first !== last) return {start: first.start, end: last.end};
    }
    return pixels >= 2 ? {start: from, end: to} : null;
  }
  function editRange(kind: 'start' | 'end' | 'move', original: TimeRange, time: number): TimeRange {
    if (kind === 'start') return {...original, start: clamp(time, 0, Math.max(0, original.end - frame))};
    if (kind === 'end') return {...original, end: clamp(time, Math.min(duration, original.start + frame), duration)};
    const length = original.end - original.start;
    const left = clamp(time, 0, duration - length);
    return {start: left, end: Math.min(duration, seconds(left + length))};
  }
  function rangeKeys(event: KeyboardEvent, kind: 'start' | 'end' | 'move') {
    if (disabled || !valid) return;
    const time = keyboardTime(event, kind === 'end' ? range.end : range.start, frame, 0, duration);
    if (time !== null) onRangeChange(editRange(kind, range, time));
  }

  function cancel() {
    drag.current = null;
    setDraft(null);
    setScrub(null);
    setDraftCut(null);
  }
  function updateDrag(event: PointerEvent, finish: boolean) {
    const origin = drag.current;
    if (!origin || origin.id !== event.pointerId) return;
    const fraction = fractionAt(event.clientX, origin.rect);
    const time = clamp(seconds(origin.view.start + fraction * origin.view.span), 0, duration);
    switch (origin.kind) {
      case 'scrub':
        setScrub(time);
        if (origin.lastSeek !== time) { origin.lastSeek = time; onSeek?.(time); }
        break;
      case 'pan':
        positionView(origin.view.start - (event.clientX - origin.x) / origin.rect.width * origin.view.span, origin.view.span, false);
        break;
      case 'overview':
        positionView(fraction * duration - origin.time, origin.view.span, false);
        break;
      case 'cut': {
        const cutIndex = origin.cutIndex;
        if (cutIndex == null || !onEditCuts) break;
        const clamped = clampCutTime(scenes, cutIndex, time, duration, frame);
        if (clamped === null) break;
        if (finish) {
          const next = moveCut(scenes, cutIndex, clamped, duration, frame);
          if (next) onEditCuts(next);
        } else {
          setDraftCut({ index: cutIndex, time: clamped });
          if (origin.lastSeek !== clamped) {
            origin.lastSeek = clamped;
            onSeek?.(clamped);
          }
        }
        break;
      }
      case 'start': case 'end': case 'move': {
        const delta = (event.clientX - origin.x) / origin.rect.width * origin.view.span;
        if (delta === 0) { setDraft(null); break; }
        const edge = origin.kind === 'end' ? origin.range.end : origin.range.start;
        const next = editRange(origin.kind, origin.range, seconds(edge + delta));
        if (finish) onRangeChange(next);
        else setDraft(next);
        break;
      }
      case 'scene': case 'range': {
        const next = draggedRange(origin, time, Math.abs(event.clientX - origin.x));
        if (!finish) setDraft(next);
        else if (next) selectRange(next);
        else {
          const scene = origin.kind === 'scene' ? sceneAt(time) : undefined;
          if (scene) pickScene(scene);
          else onSeek?.(time);
        }
        break;
      }
    }
    if (finish) cancel();
  }
  function pointerDown(event: PointerEvent) {
    if (drag.current || span <= 0 || (event.button !== 0 && event.button !== 1) || !(event.target instanceof Element)) return;
    const lane = event.target.closest<HTMLElement>('[data-time-lane]');
    if (!lane) return;
    if (lane.dataset.timeLane === 'panel' && event.button === 0) return;
    const control = event.target.closest<HTMLElement>('[data-drag]');
    const kind = event.button === 1 ? 'pan' : (control?.dataset.drag ?? lane.dataset.timeLane) as Gesture;
    if ((kind === 'scrub' && !onSeek) || (kind === 'cut' && cutControlsDisabled) || (disabled && !['pan', 'overview', 'scrub'].includes(kind))) return;
    const rect = lane.getBoundingClientRect();
    if (!rect.width) return;
    event.preventDefault();
    if (event.button === 0) (control ?? lane).focus({preventScroll: true});
    const fraction = fractionAt(event.clientX, rect);
    let time = clamp(seconds(start + fraction * span), 0, duration);
    if (kind === 'overview') {
      const grab = fraction * duration - start;
      time = grab >= 0 && grab <= span ? grab : span / 2;
    }
    const cutIndex = kind === 'cut' && control?.dataset.cutIndex != null ? Number(control.dataset.cutIndex) : undefined;
    drag.current = {kind, id: event.pointerId, rect, x: event.clientX, time, view: {start, span}, range, cutIndex};
    lane.setPointerCapture?.(event.pointerId);
    if (kind === 'scrub' || kind === 'overview') updateDrag(event, false);
  }
  const endDrag = (event: PointerEvent) => { if (drag.current?.id === event.pointerId) cancel(); };
  const zoomAnchor = inView(head) ? head : start + span / 2;
  return <div className="selection-timeline" ref={root} role="group" aria-label="选区时间轴"
    onPointerDown={pointerDown} onPointerMove={event => updateDrag(event, false)} onPointerUp={event => updateDrag(event, true)}
    onPointerCancel={endDrag} onLostPointerCapture={endDrag}>
    <div className="timeline-toolbar">
      <span className="timeline-time tc" title="源视频播放头时间">{clockTime(draftCut ? draftCut.time : head)}</span>
      <span className="timeline-window mono" title="当前显示的源视频时间段">{clockTime(start)} – {clockTime(end)}</span>
      {onEditCuts && (
        <div className="timeline-cut-actions" role="group" aria-label="切点编辑">
          <button
            type="button"
            disabled={cutControlsDisabled || !splitTarget}
            title={splitTarget ? `在 ${clockTime(splitTarget.cutTime)} 拆分镜头` : '将播放头移到镜头内部后可拆分'}
            onClick={() => {
              const next = splitCutAt(scenes, head, frame);
              if (next) onEditCuts(next);
            }}
          >
            拆分镜头
          </button>
          <button
            type="button"
            disabled={cutControlsDisabled || !mergeAvailable}
            title={mergeAvailable ? '将当前镜头与下一个镜头合并' : '选中的是最后一个镜头，无法向后合并'}
            onClick={() => {
              const next = mergeSceneWithNext(scenes, activeSceneIndex);
              if (next) onEditCuts(next);
            }}
          >
            合并下镜
          </button>
          <button
            type="button"
            disabled={cutControlsDisabled || !canUndoCut}
            title="撤销上次切点修改 (Ctrl+Z)"
            onClick={() => onUndoCut?.()}
          >
            撤销
          </button>
          <button
            type="button"
            disabled={cutControlsDisabled || !canRedoCut}
            title="重做切点修改 (Ctrl+Y)"
            onClick={() => onRedoCut?.()}
          >
            重做
          </button>
          {(cutEditing || cutNotice) && (
            <span className="timeline-cut-status" role="status">
              {cutEditing ? '正在更新受影响的镜头…' : cutNotice}
            </span>
          )}
        </div>
      )}
      <span className="timeline-help" id={helpId}>
        {onEditCuts ? '滚轮缩放 · 中键平移 · 拖动切点微调' : '滚轮缩放 · 中键平移 · 镜头轨拖选'}
      </span>
      <div className="timeline-zoom">
        <button type="button" aria-label="缩小时间轴" title="缩小时间轴" disabled={span >= duration} onClick={() => zoom(2, zoomAnchor)}>−</button>
        <button type="button" aria-label="放大时间轴" title="放大时间轴" disabled={span <= minSpan} onClick={() => zoom(.5, zoomAnchor)}>＋</button>
        <button type="button" disabled={!valid} onClick={zoomSelection}>放大选区</button>
        <button type="button" disabled={span >= duration} onClick={() => positionView(0, duration, true)}>显示全片</button>
      </div>
    </div>
    <div className="timeline-tracks">
      <div className="timeline-row"><span className="timeline-label">源时间</span>
        <div className="timeline-ruler" data-time-lane="scrub" ref={ruler} role="group" aria-label="时间刻度">
          <RulerTicks start={start} end={end} width={width} fps={fps}/>
          <div role="slider" data-drag="scrub" aria-label="播放头" className="timeline-seek" tabIndex={onSeek ? 0 : -1}
            aria-valuemin={0} aria-valuemax={duration} aria-valuenow={head} aria-valuetext={clockTime(head)} aria-disabled={!onSeek}
            title="点击或拖动预览，方向键逐帧移动" onKeyDown={event => {
              if (!onSeek) return;
              const time = keyboardTime(event, playhead, frame, 0, duration);
              if (time !== null) onSeek(time);
            }}/>
        </div>
      </div>
      <div className="timeline-row"><span className="timeline-label">选区</span>
        <div className="timeline-range-lane" data-time-lane="range" title="拖动空白处选段，拖动两端调整入出点">
          {rangeVisible && <div className="timeline-range-bar" data-drag="move" title="拖动整个选区" role="slider" aria-label="平移选区"
            tabIndex={disabled ? -1 : 0} aria-disabled={disabled} aria-valuemin={0} aria-valuemax={duration - (shown.end - shown.start)}
            aria-valuenow={shown.start} aria-valuetext={clockTime(shown.start) + ' – ' + clockTime(shown.end)}
            style={{left: percent(shown.start) + '%', width: percent(shown.end) - percent(shown.start) + '%'}}
            onKeyDown={event => rangeKeys(event, 'move')}/>}
          {(['start', 'end'] as const).map(edge => rangeVisible && inView(shown[edge]) && <div key={edge} data-drag={edge}
            className={'timeline-handle ' + edge} role="slider" aria-label={edge === 'start' ? '选区入点' : '选区出点'}
            title={(edge === 'start' ? '入点 ' : '出点 ') + clockTime(shown[edge])}
            tabIndex={disabled ? -1 : 0} aria-disabled={disabled} aria-valuemin={edge === 'start' ? 0 : shown.start}
            aria-valuemax={edge === 'start' ? shown.end : duration} aria-valuenow={shown[edge]} aria-valuetext={clockTime(shown[edge])}
            style={{left: 'clamp(0px, calc(' + percent(shown[edge]) + '% - ' + (edge === 'start' ? 9 : 1) + 'px), calc(100% - 10px))'}}
            onKeyDown={event => rangeKeys(event, edge)}/>)}
        </div>
      </div>
      <div className="timeline-row"><span className="timeline-label">镜头</span>
        <div className="timeline-scene-lane" data-time-lane="scene" role="group" aria-label="镜头时间轴"
          aria-disabled={disabled} aria-describedby={helpId} tabIndex={disabled || !scenes.length ? -1 : 0}
          title="点击选镜头，跨镜头拖动扩选；方向键选镜头，Shift 加方向键扩选" onKeyDown={sceneKeys}>
          {selectedScene && selectedScene.end > start && selectedScene.start < end && <span className="timeline-selected-scene"
            style={{left: percent(selectedScene.start) + '%', width: percent(selectedScene.end) - percent(selectedScene.start) + '%'}}/>}
          <SceneStrip scenes={scenes} start={start} end={end} width={width}/>
          {onEditCuts && scenes.slice(0, -1).map((scene, cutIndex) => {
            const cutTime = scene.end;
            if (!inView(cutTime)) return null;
            const leftBound = (cutIndex === 0 ? 0 : scenes[cutIndex].start) + Math.max(0.02, frame);
            const rightBound = (cutIndex === scenes.length - 2 ? duration : scenes[cutIndex + 1].end) - Math.max(0.02, frame);
            const isDragging = draftCut?.index === cutIndex;
            return (
              <div
                key={`cut-${cutIndex}-${cutTime}`}
                data-drag="cut"
                data-cut-index={cutIndex}
                className={`timeline-cut-handle${isDragging ? ' dragging' : ''}`}
                role="slider"
                aria-label={`调整切点 ${cutIndex + 1}`}
                aria-disabled={cutControlsDisabled}
                aria-valuemin={leftBound}
                aria-valuemax={rightBound}
                aria-valuenow={isDragging ? draftCut.time : cutTime}
                aria-valuetext={clockTime(isDragging ? draftCut.time : cutTime)}
                tabIndex={cutControlsDisabled ? -1 : 0}
                title={`拖动调整切点 ${cutIndex + 1} (${clockTime(cutTime)})，方向键逐帧微调`}
                style={{ left: `${percent(cutTime)}%` }}
                onKeyDown={event => {
                  if (cutControlsDisabled) return;
                  const nextTime = keyboardTime(event, cutTime, frame, leftBound, rightBound);
                  if (nextTime !== null) {
                    const nextCuts = moveCut(scenes, cutIndex, nextTime, duration, frame);
                    if (nextCuts) onEditCuts(nextCuts);
                  }
                }}
              />
            );
          })}
          {draftCut && inView(draftCut.time) && (
            <span className="timeline-cut-preview" style={{ left: `${percent(draftCut.time)}%` }} aria-hidden="true" />
          )}
        </div>
      </div>
      {scenes.some(scene => scene.transition_in) && <div className="timeline-row"><span className="timeline-label">转场</span>
        <TransitionStrip scenes={scenes} start={start} end={end} width={width} disabled={disabled} onPick={event=>{selectRange(event);onPickTransition?.(event)}}/>
      </div>}
      {!!panels.length && <div className="timeline-row"><span className="timeline-label">换画</span>
        <PanelStrip events={panels} activeKey={activePanel} start={start} end={end} width={width} disabled={disabled}
          onPick={event => onPickPanel ? onPickPanel(event) : selectRange(event)}/>
      </div>}
      <div className="timeline-row"><span className="timeline-label">音频</span>
        <div className="timeline-audio-lane" data-time-lane="scrub" title="点击或拖动定位原片">
          {audio && <AudioStrip audio={audio} start={start} end={end} width={width}/>}
        </div>
      </div>
      <div className="timeline-row"><span className="timeline-label">记录</span>
        <RecordLanes records={records} start={start} end={end} width={width} onOpen={onOpenRecord}/>
      </div>
      {inView(head) && <div className="timeline-overlay" aria-hidden="true"><i style={{left: percent(head) + '%'}}/></div>}
    </div>
    <div className="timeline-row timeline-navigation"><span className="timeline-label">全片</span>
      <div data-time-lane="overview" className="timeline-overview" role="slider" aria-label="时间轴视窗"
        title="拖动视窗平移；点击两侧快速定位视窗" tabIndex={0} aria-valuemin={0} aria-valuemax={duration - span}
        aria-valuenow={start} aria-valuetext={clockTime(start) + ' – ' + clockTime(end)} onKeyDown={event => {
          const next = keyboardTime(event, start, span / 10, 0, duration - span);
          if (next !== null) positionView(next, span, false);
        }}>
        {duration > 0 && <><span style={{left: start / duration * 100 + '%', width: span / duration * 100 + '%'}}/>
          <i style={{left: clamp(head / duration, 0, 1) * 100 + '%'}}/></>}
      </div>
    </div>
  </div>;
}
