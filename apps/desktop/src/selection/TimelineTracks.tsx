import { memo, useMemo } from 'react';
import type { AudioAnalysis, BrowseScene, PanelReplacement, SceneTransition, SelectionMarker } from '../services/api';
import { panelKey, panelPosition } from './PanelReview';

export type TimelineScene = Pick<BrowseScene, 'shot_id' | 'start' | 'end' | 'transition_in' | 'panel_events'> & {beat_sync?: boolean | null};
interface TrackView { start: number; end: number; width: number }

export function clockTime(time: number, milliseconds = true) {
  const ms = Math.round(Math.max(0, time) * 1000);
  const seconds = Math.floor(ms / 1000);
  const minutes = Math.floor(seconds / 60);
  const hours = Math.floor(minutes / 60);
  const mm = String(minutes % 60).padStart(2, '0');
  const ss = String(seconds % 60).padStart(2, '0');
  return (hours ? hours + ':' : '') + mm + ':' + ss + (milliseconds ? '.' + String(ms % 1000).padStart(3, '0') : '');
}

function niceStep(target: number) {
  const magnitude = 10 ** Math.floor(Math.log10(target));
  return ([1, 2, 5, 10].find(unit => unit * magnitude >= target) ?? 10) * magnitude;
}

export const RulerTicks = memo(function RulerTicks({start, end, width, fps}: TrackView & {fps?: number}) {
  if (end <= start) return null;
  const target = (end - start) / Math.max(2, Math.floor(width / 88));
  const frames = fps && target < .5 ? Math.max(1, niceStep(target * fps)) : 0;
  const seconds = [1,2,5,10,15,30,60,120,300,600,900,1800,3600];
  const major = frames && fps ? frames / fps
    : (target < 1 ? niceStep(target) : seconds.find(step => step >= target) ?? niceStep(target));
  const subdivisions = frames ? (frames % 5 === 0 ? 5 : frames % 2 === 0 ? 2 : 1) : 5;
  const minor = major / subdivisions;
  const ticks = [];
  for (let i = Math.ceil(start / minor - 1e-8); i <= Math.floor(end / minor + 1e-8); i++) {
    const time = i * minor;
    const x = Math.max(0, Math.min(1, (time - start) / (end - start)));
    const labeled = i % subdivisions === 0;
    const label = frames && fps ? Math.round(time * fps) + 'f' : clockTime(time, major < 1);
    ticks.push(<span key={i} className={'timeline-tick' + (labeled ? ' major' : '')} style={{left:x * 100 + '%'}}>
      {labeled && <b className={x * width > width - 62 ? 'align-end' : undefined}>{label}</b>}
    </span>);
  }
  return <>{ticks}</>;
});

export const SceneStrip = memo(function SceneStrip({scenes, start, end, width}: TrackView & {scenes: readonly TimelineScene[]}) {
  if (end <= start) return null;
  const x = (time: number) => Math.round((time - start) / (end - start) * width);
  const cuts: string[] = [], synced: string[] = [], offBeat: string[] = [];
  const labels = [];
  let lastCut = -1;
  for (const scene of scenes) {
    if (scene.end <= start) continue;
    if (scene.start >= end) break;
    const left = Math.max(0, x(scene.start)), right = Math.min(width, x(scene.end));
    if (scene.start >= start && left !== lastCut) {
      cuts.push('M' + left + ' 1v21');
      lastCut = left;
    }
    if (right <= left) continue;
    if (scene.beat_sync != null) (scene.beat_sync ? synced : offBeat).push('M' + left + ' 20H' + right);
    if (right - left >= 49) {
      labels.push(<span className="timeline-shot-label" key={scene.shot_id + ':' + scene.start}
        style={{left:left / width * 100 + '%', width:(right - left) / width * 100 + '%'}}>{scene.shot_id}</span>);
    }
  }
  return <>
    <svg className="timeline-shots" aria-hidden="true" viewBox={'0 0 ' + width + ' 23'} preserveAspectRatio="none">
      <path className="timeline-synced" d={synced.join(' ')}/>
      <path className="timeline-offbeat" d={offBeat.join(' ')}/>
      <path className="timeline-cuts" d={cuts.join(' ')}/>
    </svg>
    {labels}
  </>;
});

export const TransitionStrip = memo(function TransitionStrip({scenes, start, end, width, disabled, onPick}: TrackView & {
  scenes: readonly TimelineScene[]; disabled: boolean; onPick: (event: SceneTransition) => void;
}) {
  if (end <= start) return null;
  const occupied = new Set<number>();
  const buttons = [];
  for (const scene of scenes) {
    const event = scene.transition_in;
    if (!event || event.start >= end || event.end <= start) continue;
    const left = (Math.max(start, event.start) - start) / (end - start) * 100;
    const right = (Math.min(end, event.end) - start) / (end - start) * 100;
    const pixel = Math.max(0, Math.min(width, (event.cut - start) / (end - start) * width));
    const bucket = Math.floor(pixel / 16);
    if (occupied.has(bucket)) continue;
    occupied.add(bucket);
    const label = '选取转场 [' + clockTime(event.start) + ', ' + clockTime(event.end) + ')';
    buttons.push(<button type="button" key={scene.shot_id + ':' + event.cut} className="timeline-transition"
      disabled={disabled} aria-label={label} title={label} style={{left:left + '%', width:right - left + '%'}}
      onClick={() => onPick(event)}>转场</button>);
  }
  return <div className="timeline-transition-lane" role="group" aria-label="转场时间轴" aria-disabled={disabled}>{buttons}</div>;
});

export function PanelStrip({events, activeKey, start, end, width, disabled, onPick}: TrackView & {
  events: readonly PanelReplacement[]; activeKey?: string; disabled: boolean; onPick: (event: PanelReplacement) => void;
}) {
  const rows = useMemo(() => {
    const occupied: number[] = [], buttons = [];
    for (const [index, event] of events.entries()) {
      if (event.start >= end || end <= start) break;
      if (event.end <= start) continue;
      const x = (Math.max(start, event.start) - start) / (end - start) * width;
      const right = (Math.min(end, event.end) - start) / (end - start) * width;
      const hit = Math.min(width, Math.max(16, right - x)), left = Math.min(x, width - hit);
      let row = occupied.findIndex(previousEnd => previousEnd <= left);
      if (row < 0) row = occupied.length;
      occupied[row] = left + hit;
      const key = panelKey(event);
      const label = `选取换画 ${index + 1} · ${panelPosition(event)}画框 [${clockTime(event.start)}, ${clockTime(event.end)})`;
      buttons.push(<button key={key} value={index} type="button" className="timeline-panel-event" disabled={disabled}
        aria-label={label} title={label} aria-pressed={key === activeKey}
        style={{left: left / width * 100 + '%', width: hit / width * 100 + '%', top: row * 19}}>
        <span style={{left: (x - left) / hit * 100 + '%', width: (right - x) / hit * 100 + '%'}}>{index + 1}</span>
      </button>);
    }
    return {height: Math.max(1, occupied.length) * 19, buttons};
  }, [events, activeKey, start, end, width, disabled]);
  return <div className="timeline-panel-lane" data-time-lane="panel" role="group" aria-label="换画时间轴"
    style={{height: rows.height}} onClick={click => {
      const button = click.target instanceof Element && click.target.closest('button');
      if (button && !disabled) onPick(events[Number(button.value)]);
    }}>{rows.buttons}</div>;
}

export const AudioStrip = memo(function AudioStrip({audio, start, end, width}: TrackView & {audio: AudioAnalysis}) {
  const maxRms = useMemo(() => audio.waveform.reduce((peak, point) => Math.max(peak, point.rms), .0001), [audio.waveform]);
  if (end <= start) return null;
  const x = (time: number) => Math.max(0, Math.min(width, Math.round((time - start) / (end - start) * width)));
  const wave: string[] = [];
  // Each stored RMS value describes the interval up to the next sample, also when zoomed between samples.
  audio.waveform.forEach((point, index, points) => {
    const until = points[index + 1]?.time ?? audio.duration;
    if (point.time >= end || until <= start) return;
    const left = x(point.time), right = x(until);
    const amplitude = Math.round(point.rms / maxRms * 8);
    if (right > left && amplitude > 0) wave.push('M' + left + ' ' + (9 - amplitude) + 'H' + right + 'v' + (amplitude * 2) + 'H' + left + 'Z');
  });
  function events(times: number[], y: number) {
    const path: string[] = [];
    let last = -1;
    for (const time of times) {
      if (time < start) continue;
      if (time > end) break;
      const pixel = x(time);
      if (pixel !== last) path.push('M' + pixel + ' ' + y + 'v5');
      last = pixel;
    }
    return path.join(' ');
  }
  return <svg className="timeline-audio" role="img" aria-label="音量包络、节拍与瞬态"
    viewBox={'0 0 ' + width + ' 31'} preserveAspectRatio="none">
    <path className="timeline-audio-axis" d={'M0 9H' + width}/>
    <path className="timeline-wave" d={wave.join(' ')}/>
    <path className="timeline-beats" d={events(audio.beat_times, 19)}/>
    <path className="timeline-onsets" d={events(audio.onset_times, 25)}/>
  </svg>;
});

export function RecordLanes({records, start, end, width, onOpen}: TrackView & {
  records: readonly SelectionMarker[]; onOpen?: (id: string) => void;
}) {
  const canOpen = Boolean(onOpen);
  const rows = useMemo(() => {
    if (end <= start) return null;
    const occupied: number[] = [];
    const buttons = records.filter(record => record.kind === 'frame'
      ? record.start >= start && record.start <= end
      : record.start < end && record.end > start
    ).sort((a, b) => a.start - b.start).map(record => {
      const x = (Math.max(start, record.start) - start) / (end - start) * 100;
      const span = record.kind === 'frame' ? 0 : (Math.min(end, record.end) - Math.max(start, record.start)) / (end - start) * 100;
      const hit = Math.min(100, Math.max(16 / width * 100, span)), left = Math.min(x, 100 - hit);
      let row = occupied.findIndex(right => right <= left);
      if (row < 0) row = occupied.length;
      occupied[row] = left + hit;
      const time = record.kind === 'frame' ? record.start.toFixed(3) : record.start.toFixed(3) + ' – ' + record.end.toFixed(3);
      const label = '打开' + (record.kind === 'frame' ? '单帧' : '片段') + '记录，' + time + ' 秒';
      return <button type="button" value={record.id} key={record.id} className={'selection-marker ' + record.kind}
        aria-label={label} title={label} disabled={!canOpen} style={{left: left + '%', width: hit + '%', top: row * 18}}>
        <span style={{left: (x - left) / hit * 100 + '%', width: record.kind === 'clip' ? span / hit * 100 + '%' : undefined}}/>
      </button>;
    });
    return buttons.length ? <div style={{height: occupied.length * 18}}>{buttons}</div> : null;
  }, [records, start, end, width, canOpen]);
  return <div className="selection-record-lanes" role="group" aria-label="已分析记录时间轴" onClick={event => {
    const button = event.target instanceof Element && event.target.closest('button');
    if (button) onOpen?.(button.value);
  }}>{rows}</div>;
}
