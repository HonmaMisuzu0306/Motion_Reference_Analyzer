import { useState, type ComponentProps } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { SelectionTimeline } from './SelectionTimeline';
import type { AudioAnalysis } from '../services/api';

const initialRange = {start: 20, end: 40};

function Timeline({range: initial = initialRange, ...props}: Partial<ComponentProps<typeof SelectionTimeline>>) {
  const [range, setRange] = useState(initial);
  return <SelectionTimeline duration={100} fps={25} playhead={25} disabled={false}
    onRangeChange={setRange} range={range} {...props}/>;
}

function pointerLane(target: HTMLElement) {
  const lane = target.closest<HTMLElement>('[data-time-lane]') ?? target;
  vi.spyOn(lane, 'getBoundingClientRect').mockReturnValue(new DOMRect(20, 10, 500, 24));
  return (type: string, x: number, button = 0) => {
    const event = new MouseEvent(type, {bubbles: true, cancelable: true, clientX: 20 + x, button});
    Object.defineProperty(event, 'pointerId', {value: 1});
    fireEvent(type === 'pointerdown' ? target : lane, event);
  };
}

const slider = (name: string) => screen.getByRole('slider', {name});
const value = (name: string) => Number(slider(name).getAttribute('aria-valuenow'));
const zoomIn = () => fireEvent.click(screen.getByRole('button', {name: '放大时间轴'}));

describe('主时间轴', () => {
  it('转场选取完整区间，仍保留两镜并可分别选择', () => {
    const seek = vi.fn();
    const scenes = [
      {shot_id:'S1',start:0,end:50},
      {shot_id:'S2',start:50,end:100,transition_in:{kind:'transition' as const,start:48,end:52,cut:50}},
    ];
    render(<Timeline scenes={scenes} onSeek={seek}/>);
    const event = screen.getByRole('button', {name:'选取转场 [00:48.000, 00:52.000)'});
    fireEvent.click(event);
    expect([value('选区入点'), value('选区出点')]).toEqual([48, 52]);
    expect(seek).toHaveBeenLastCalledWith(48);
    const lane = screen.getByRole('group', {name:'镜头时间轴'});
    expect(lane.querySelectorAll('.timeline-shot-label')).toHaveLength(2);
    const pointer = pointerLane(lane);
    pointer('pointerdown', 100); pointer('pointerup', 100);
    expect([value('选区入点'), value('选区出点')]).toEqual([0, 50]);
    pointer('pointerdown', 400); pointer('pointerup', 400);
    expect([value('选区入点'), value('选区出点')]).toEqual([50, 100]);
  });

  it('忙碌时转场标记不改变选区或跳转', () => {
    const seek = vi.fn(), change = vi.fn();
    render(<Timeline disabled onSeek={seek} onRangeChange={change} scenes={[
      {shot_id:'S2',start:50,end:100,transition_in:{kind:'wipe' as const,start:48,end:52,cut:50}},
    ]}/>);
    const event = screen.getByRole('button', {name:'选取转场 [00:48.000, 00:52.000)'});
    expect((event as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(event);
    expect(change).not.toHaveBeenCalled();
    expect(seek).not.toHaveBeenCalled();
  });

  it('缩放裁剪转场的可见区间，点击仍使用完整区间', () => {
    const seek = vi.fn();
    render(<Timeline onSeek={seek} scenes={[
      {shot_id:'S2',start:60,end:100,transition_in:{kind:'fade' as const,start:55,end:65,cut:60}},
    ]}/>);
    zoomIn();
    const event = screen.getByRole('button', {name:'选取转场 [00:55.000, 01:05.000)'});
    expect(event.style.left).toBe('85%');
    expect(event.style.width).toBe('15%');
    fireEvent.click(event);
    expect(slider('平移选区').getAttribute('aria-valuetext')).toBe('00:55.000 – 01:05.000');
    expect(seek).toHaveBeenLastCalledWith(55);
  });

  it('密集转场标记按像素分组，DOM数量有界', () => {
    const scenes = Array.from({length:5000}, (_, i) => ({shot_id:'S' + i,start:i / 50,end:(i + 1) / 50,
      transition_in:{kind:'transition' as const,start:i / 50,end:(i + 1) / 50,cut:i / 50}}));
    render(<Timeline scenes={scenes}/>);
    const track = screen.getByRole('group', {name:'转场时间轴'});
    expect(track.querySelectorAll('button').length).toBeGreaterThan(0);
    expect(track.querySelectorAll('button').length).toBeLessThan(60);
  });

  it('拖动播放头在释放前连续预览，释放使用最后的坐标，忙碌时仍可浏览', () => {
    const seek = vi.fn(), change = vi.fn(), pick = vi.fn();
    render(<Timeline disabled onSeek={seek} onRangeChange={change} onPickScene={pick}/>);
    const pointer = pointerLane(slider('播放头'));
    pointer('pointerdown', 80);
    pointer('pointermove', 150);
    expect(seek.mock.calls).toEqual([[16], [30]]);
    expect(value('播放头')).toBe(30);
    pointer('pointerup', 300);
    expect(seek).toHaveBeenLastCalledWith(60);
    expect(change).not.toHaveBeenCalled();
    expect(pick).not.toHaveBeenCalled();
    fireEvent.keyDown(slider('播放头'), {key: 'ArrowRight'});
    expect(seek).toHaveBeenLastCalledWith(25.04);
    zoomIn();
    expect(Number(slider('时间轴视窗').getAttribute('aria-valuemax'))).toBeGreaterThan(0);
  });

  it('两端把手和整段拖移保持另一端或时长，拖过边界时仍保留一帧', () => {
    render(<Timeline/>);
    const start = pointerLane(slider('选区入点'));
    start('pointerdown', 100); start('pointermove', 140);
    expect(value('选区入点')).toBe(28);
    start('pointerup', 150);
    expect([value('选区入点'), value('选区出点')]).toEqual([30, 40]);
    const end = pointerLane(slider('选区出点'));
    end('pointerdown', 200); end('pointerup', 50);
    expect(value('选区出点')).toBeCloseTo(30.04);
    fireEvent.keyDown(slider('选区出点'), {key: 'ArrowRight'});
    expect(value('选区出点')).toBeCloseTo(30.08);
    const move = pointerLane(screen.getByTitle('拖动整个选区'));
    move('pointerdown', 150); move('pointerup', 250);
    expect(value('选区入点')).toBe(50);
    expect(value('选区出点')).toBeCloseTo(50.08);
  });

  it('滚轮缩放固定鼠标下的时间，平移和适配选区均不定位视频', () => {
    const seek = vi.fn(), change = vi.fn();
    render(<Timeline onSeek={seek} onRangeChange={change}/>);
    const ruler = screen.getByRole('group', {name: '时间刻度'});
    pointerLane(ruler);
    fireEvent.wheel(ruler, {deltaY: -120, clientX: 20 + 375});
    const viewport = slider('时间轴视窗');
    const max = Number(viewport.getAttribute('aria-valuemax'));
    const start = value('时间轴视窗');
    expect(max).toBeGreaterThan(0);
    expect(start + .75 * (100 - max)).toBeCloseTo(75);
    const middle = pointerLane(ruler);
    middle('pointerdown', 220, 1); middle('pointermove', 180, 1); middle('pointerup', 180, 1);
    expect(value('时间轴视窗')).toBeGreaterThan(start);
    fireEvent.keyDown(viewport, {key: 'End'});
    expect(value('时间轴视窗')).toBeCloseTo(max);
    const overview = pointerLane(viewport);
    overview('pointerdown', 495); overview('pointerup', 0);
    expect(value('时间轴视窗')).toBeCloseTo(0);
    fireEvent.click(screen.getByRole('button', {name: '放大选区'}));
    expect(value('时间轴视窗')).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole('button', {name: '显示全片'}));
    expect(value('时间轴视窗')).toBe(0);
    expect(Number(viewport.getAttribute('aria-valuemax'))).toBe(0);
    expect(seek).not.toHaveBeenCalled();
    expect(change).not.toHaveBeenCalled();
  });

  it('抓住入出点把手边缘时从原端点计算位移，单击不改动时间', () => {
    render(<Timeline/>);
    const start = pointerLane(slider('选区入点'));
    start('pointerdown', 92); start('pointerup', 92);
    expect(value('选区入点')).toBe(20);
    start('pointerdown', 92); start('pointerup', 102);
    expect(value('选区入点')).toBe(22);
    const end = pointerLane(slider('选区出点'));
    end('pointerdown', 208); end('pointerup', 198);
    expect(value('选区出点')).toBe(38);
  });

  it('深度缩放可辨单帧，同时保持密集切点、波形和节拍的 DOM 有界', () => {
    const scenes = Array.from({length: 5000}, (_, i) => ({
      shot_id: 'S' + i, start: i / 50, end: (i + 1) / 50, beat_sync: i % 2 === 0,
    }));
    const audio: AudioAnalysis = {status:'ok', message:'', duration:100, tempo_bpm:120, beat_regularity:1, cache_hit:false,
      waveform:[{time:0,rms:.1},{time:50,rms:.2}], beat_times:[24.99,70], onset_times:[25.01,80]};
    render(<Timeline scenes={scenes} audio={audio}/>);
    const track = screen.getByRole('group', {name:'选区时间轴'});
    expect(track.querySelectorAll('*').length).toBeLessThan(150);
    for (let i = 0; i < 14; i++) zoomIn();
    expect(100 - Number(slider('时间轴视窗').getAttribute('aria-valuemax'))).toBeLessThan(1);
    expect(screen.getByRole('group', {name:'时间刻度'}).textContent).toMatch(/\d+f/);
    const sound = screen.getByRole('img', {name:'音量包络、节拍与瞬态'});
    expect(sound.querySelector('.timeline-wave')?.getAttribute('d')).toBeTruthy();
    expect(sound.querySelector('.timeline-beats')?.getAttribute('d')).toBeTruthy();
    expect(sound.querySelector('.timeline-onsets')?.getAttribute('d')).toBeTruthy();
  });

  it('正常播放能翻页，手动查看别处时保持视窗，外部重复定位可回到同一目标', () => {
    const props = {duration:100, fps:25, range:initialRange, onRangeChange:vi.fn(), onSeek:vi.fn(), disabled:false};
    const view = render(<SelectionTimeline {...props} playhead={25} seekRequest={{time:25,sequence:1}}/>);
    zoomIn(); zoomIn();
    view.rerender(<SelectionTimeline {...props} playhead={55} seekRequest={{time:25,sequence:1}}/>);
    const following = value('时间轴视窗');
    expect(following).toBeGreaterThan(30);
    fireEvent.keyDown(slider('时间轴视窗'), {key:'Home'});
    view.rerender(<SelectionTimeline {...props} playhead={56} seekRequest={{time:25,sequence:1}}/>);
    expect(value('时间轴视窗')).toBe(0);
    view.rerender(<SelectionTimeline {...props} playhead={56} seekRequest={{time:56,sequence:2}}/>);
    expect(value('时间轴视窗')).toBeGreaterThan(30);
    fireEvent.keyDown(slider('时间轴视窗'), {key:'Home'});
    view.rerender(<SelectionTimeline {...props} playhead={56} seekRequest={{time:56,sequence:3}}/>);
    expect(value('时间轴视窗')).toBeGreaterThan(30);
  });
});
