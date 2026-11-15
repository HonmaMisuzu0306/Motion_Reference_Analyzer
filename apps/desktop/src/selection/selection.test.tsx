import { useState, type ComponentProps } from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { SelectionControls } from './SelectionControls';
import { SelectionTimeline, type RangeTimelineProps } from './SelectionTimeline';
import { rangeError } from './selection';
import { api } from '../services/api';
import { SelectionDetail } from './SelectionDetail';
import type { SelectionRecord } from './selection';

function ControlledSelection({initialRange = {start: 0, end: 5}, source='video', duration=20, scenes, playhead=0, busy=false,
 onPickScene, onOpenRecord, records, onSeek, ...props}: Partial<Omit<ComponentProps<typeof SelectionControls>, 'range'|'onRangeChange'>>
 & Pick<RangeTimelineProps, 'onPickScene'|'onOpenRecord'|'records'|'onSeek'> & {initialRange?: {start: number; end: number}}) {
 const [range, setRange] = useState(initialRange);
 const shared={duration,range,onRangeChange:setRange,scenes,playhead};
 return <><SelectionControls {...shared} source={source} selected={null} busy={busy}
  ensureProject={async()=>1} captureTime={async()=>0} onSubmit={async()=>{}} onPlay={()=>{}}
  {...props}/>
  <SelectionTimeline {...shared} disabled={busy||!source} onSeek={onSeek} onPickScene={onPickScene}
   records={records} onOpenRecord={onOpenRecord}/></>;
}

const scenes = [
 {shot_id:'a',start:0,end:2}, {shot_id:'b',start:2,end:2.25}, {shot_id:'c',start:2.25,end:2.5},
 {shot_id:'d',start:2.5,end:2.75}, {shot_id:'e',start:2.75,end:3}, {shot_id:'f',start:3,end:6},
];

function timelinePointer() {
 const track = screen.getByRole('group', {name:'镜头时间轴'});
 vi.spyOn(track, 'getBoundingClientRect').mockReturnValue(new DOMRect(30, 0, 600, 24));
 Object.defineProperty(track, 'setPointerCapture', {value:vi.fn()});
 return (type: string, x: number) => {
  const event = new MouseEvent(type, {bubbles:true, button:0, clientX:x});
  Object.defineProperty(event, 'pointerId', {value:1});
  fireEvent(track, event);
 };
}

function selectedRange() {
 return ['入点（秒）','出点（秒）'].map(label=>(screen.getByLabelText(label) as HTMLInputElement).valueAsNumber);
}

describe('局部分析选择', () => {
 it('分析当前帧一次点击定位并提交同一准确帧',async()=>{
  const frame={source_hash:'hash',stream_index:0,pts:24,time_base_num:1,time_base_den:24,video_origin:0,requested_time:1.03,actual_time:1};
  const locate=vi.spyOn(api,'framePosition').mockResolvedValue({frame,preview_token:'token',preview_url:'/preview'});
  const capture=vi.fn().mockResolvedValue(1.03),submit=vi.fn().mockResolvedValue(undefined);
  render(<ControlledSelection captureTime={capture} onSubmit={submit}/>);
  fireEvent.click(screen.getByRole('button',{name:'分析当前帧'}));
  await waitFor(()=>expect(submit).toHaveBeenCalledWith({kind:'frame',frame,preview_token:'token'}));
  expect(capture).toHaveBeenCalledTimes(1);expect(locate).toHaveBeenCalledTimes(1);locate.mockRestore();
 });
 it('切换源文件后忽略上一文件仍在等待的取帧操作',async()=>{
  let captured!: (time:number)=>void;
  const capture=()=>new Promise<number>(resolve=>{captured=resolve});
  const ensure=vi.fn().mockResolvedValue(1),submit=vi.fn();
  const view=render(<ControlledSelection key="old" captureTime={capture} ensureProject={ensure} onSubmit={submit}/>);
  fireEvent.click(screen.getByRole('button',{name:'分析当前帧'}));
  view.rerender(<ControlledSelection key="new" source="other" ensureProject={ensure} onSubmit={submit}/>);
  await act(async()=>captured(1));
  expect(ensure).not.toHaveBeenCalled();
  expect(submit).not.toHaveBeenCalled();
 });
 it('部分完成记录可导出、跳到源时间，并重新分析为新记录',async()=>{
  const record:SelectionRecord={id:'old',project_id:1,created_at:new Date().toISOString(),kind:'frame',status:'completed_with_warnings',request:{kind:'frame',preview_token:'old',frame:{source_hash:'hash',stream_index:0,pts:30,time_base_num:1,time_base_den:24,video_origin:0,requested_time:1.25,actual_time:1.25}},result:{schema_version:1,kind:'frame',source_hash:'hash',warnings:['OCR失败'],time:{actual_time:1.25,pts:30},frame:{image:'frame.png',observations:{},typography:{},visual_effects:[],ae_hypothesis:{},ae_recipe:{},text_regions:[],analysis_error:''}},warnings:['OCR失败'],progress:{},error:'',source_available:true};
  const retry=vi.fn().mockResolvedValue(undefined),seek=vi.fn().mockResolvedValue(undefined);
  render(<SelectionDetail record={record} onPlay={()=>{}} onClose={()=>{}} onRetry={retry} onSeek={seek} busy={false}/>);
  expect(screen.getByRole('button',{name:'导出局部 JSON'})).toBeTruthy();
  fireEvent.click(screen.getByRole('button',{name:/跳到源时间/}));await waitFor(()=>expect(seek).toHaveBeenCalledWith(1.25));
  fireEvent.click(screen.getByRole('button',{name:'重新分析为新记录'}));await waitFor(()=>expect(retry).toHaveBeenCalledWith(record));
 });
 it('入出点使用源时间，分析不替换已有镜头', async () => {
  const submit = vi.fn().mockResolvedValue(undefined);
  render(<ControlledSelection playhead={10} captureTime={async()=>10} onSubmit={submit}/>);
  fireEvent.click(screen.getByRole('button',{name:'设为入点'}));
  fireEvent.change(screen.getByLabelText('出点（秒）'),{target:{value:'13.5'}});
  fireEvent.click(screen.getByRole('button',{name:'分析选区'}));
  await waitFor(()=>expect(submit).toHaveBeenCalledWith({kind:'clip',start:10,end:13.5}));
  expect((screen.getByLabelText('入点（秒）') as HTMLInputElement).value).toBe('10');
 });
 it('拒绝反向、超过时长和超过一分钟的范围',()=>{
  expect(rangeError(10,9,20)).toBeTruthy();
  expect(rangeError(0,21,20)).toBeTruthy();
  expect(rangeError(0,61,70)).toBeTruthy();
  expect(rangeError(10,13.5,20)).toBe('');
 });
 it('短选区可单独测量叠化，超出六秒仍可分析普通片段', async()=>{
  const submit=vi.fn().mockResolvedValue(undefined);
  render(<ControlledSelection onSubmit={submit}/>);
  const measure=screen.getByRole('button',{name:'测量叠化'}) as HTMLButtonElement;
  fireEvent.click(measure);
  await waitFor(()=>expect(submit).toHaveBeenCalledWith({kind:'clip',start:0,end:5,measurement:'opacity_blend'}));
  fireEvent.change(screen.getByLabelText('出点（秒）'),{target:{value:'7'}});
  expect(measure.disabled).toBe(true);
  expect((screen.getByRole('button',{name:'分析选区'}) as HTMLButtonElement).disabled).toBe(false);
 });
 it('忙碌期间禁用提交',()=>{
  render(<ControlledSelection busy/>);
  expect((screen.getByRole('button',{name:'分析选区'}) as HTMLButtonElement).disabled).toBe(true);
  expect((screen.getByRole('button',{name:'分析单帧'}) as HTMLButtonElement).disabled).toBe(true);
 });
 it('点击切点选中从该点开始的镜头，只定位视频',()=>{
  const seek=vi.fn(), submit=vi.fn();
  render(<ControlledSelection duration={6} scenes={scenes} onSeek={seek} onSubmit={submit}/>);
  const pointer=timelinePointer();
  pointer('pointerdown',255);pointer('pointerup',255);
  expect(selectedRange()).toEqual([2.25,2.5]);
  expect(seek).toHaveBeenCalledWith(2.25);
  expect(submit).not.toHaveBeenCalled();
 });
 it('单击镜头由工作台同步列表和详情，跨镜头拖选仍设置连续选区',()=>{
  const pick=vi.fn(),seek=vi.fn();
  render(<ControlledSelection duration={6} scenes={scenes} onPickScene={pick} onSeek={seek}/>);
  const pointer=timelinePointer();
  pointer('pointerdown',255);pointer('pointerup',255);
  expect(pick).toHaveBeenCalledWith({shot_id:'c',start:2.25,end:2.5});
  expect(seek).not.toHaveBeenCalled();
  pointer('pointerdown',240);pointer('pointerup',320);
  expect(selectedRange()).toEqual([2,3]);
  expect(pick).toHaveBeenCalledTimes(1);
  expect(seek).toHaveBeenCalledWith(2);
 });
 it('反向拖选四个快切镜头时保留完整一秒，确认分析时仅提交一次',async()=>{
  const submit=vi.fn();
  render(<ControlledSelection duration={6} scenes={scenes} onSubmit={submit}/>);
  const pointer=timelinePointer();
  pointer('pointerdown',320);pointer('pointermove',240);pointer('pointerup',240);
  expect(selectedRange()).toEqual([2,3]);
  expect(screen.getByText(/4 个镜头/)).toBeTruthy();
  expect(submit).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button',{name:'分析选区'}));
  await waitFor(()=>expect(submit).toHaveBeenCalledWith({kind:'clip',start:2,end:3}));
  expect(submit).toHaveBeenCalledTimes(1);
 });
 it('无镜头索引时可自由拖选，超过 60 秒仍保留所选边界',()=>{
  render(<ControlledSelection duration={120}/>);
  const pointer=timelinePointer();
  pointer('pointerdown',80);pointer('pointerup',430);
  expect(selectedRange()).toEqual([10,80]);
  expect(screen.getByText(/片段最长为60秒/)).toBeTruthy();
  expect((screen.getByRole('button',{name:'分析选区'}) as HTMLButtonElement).disabled).toBe(true);
 });
 it('取消拖选不会提交暂选区或改变播放位置',()=>{
  const seek=vi.fn();
  render(<ControlledSelection duration={6} scenes={scenes} onSeek={seek}/>);
  const pointer=timelinePointer();
  pointer('pointerdown',240);pointer('pointermove',320);pointer('pointercancel',320);pointer('pointerup',320);
  expect(selectedRange()).toEqual([0,5]);
  expect(seek).not.toHaveBeenCalled();
 });
 it('放大选区后可在一小时的片源上指向四分之一秒的镜头',()=>{
  const smallShots=[{shot_id:'a',start:120,end:120.5},{shot_id:'b',start:120.5,end:120.75}];
  render(<ControlledSelection duration={3600} initialRange={{start:120,end:121}} scenes={smallShots}/>);
  fireEvent.click(screen.getByRole('button',{name:'放大选区'}));
  const pointer=timelinePointer();
  pointer('pointerdown',330);pointer('pointerup',330);
  expect(selectedRange()).toEqual([120.5,120.75]);
  fireEvent.click(screen.getByRole('button',{name:'显示全片'}));
  expect(selectedRange()).toEqual([120.5,120.75]);
 });
 it('键盘可依次选择镜头并扩展到相邻镜头',()=>{
  render(<ControlledSelection duration={6} scenes={scenes} initialRange={{start:2,end:2.25}}/>);
  const track=screen.getByRole('group',{name:'镜头时间轴'});
  fireEvent.keyDown(track,{key:'ArrowRight'});
  expect(selectedRange()).toEqual([2.25,2.5]);
  fireEvent.keyDown(track,{key:'ArrowLeft',shiftKey:true});
  expect(selectedRange()).toEqual([2,2.5]);
 });
 it('缺失源视频时，同一时刻保存的单帧和片段仍可从时间轴分别打开',()=>{
  const open=vi.fn(),submit=vi.fn();
  render(<ControlledSelection duration={6} source="" onOpenRecord={open} onSubmit={submit} records={[
   {id:'clip-1',kind:'clip',start:2,end:3},{id:'frame-1',kind:'frame',start:2,end:2},
  ]}/>);
  fireEvent.click(screen.getByRole('button',{name:/打开片段记录/}));
  fireEvent.click(screen.getByRole('button',{name:/打开单帧记录/}));
  expect(open.mock.calls).toEqual([['clip-1'],['frame-1']]);
  expect(submit).not.toHaveBeenCalled();
  expect((screen.getByRole('button',{name:'分析选区'}) as HTMLButtonElement).disabled).toBe(true);
 });
});
