import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { Workbench } from './Workbench';
import { api, type VideoInfo } from '../services/api';

vi.mock('../services/api', async importOriginal => {
  const original = await importOriginal<typeof import('../services/api')>();
  return { ...original, api: { ...original.api, sceneIndex: vi.fn(), analyzeVideo: vi.fn() } };
});

const video: VideoInfo = { filename:'fast.mp4', duration:12, width:1280, height:720, fps:30, codec:'h264', bitrate:0, has_audio:false };
const cuts = [{shot_id:'shot_001',start:0,end:4,duration:4},{shot_id:'shot_002',start:4,end:12,duration:8}];

function props() {
  return {
    video, source:'source-A', shots:[], selected:null, busy:false, onSelect:vi.fn(), onAnalyze:vi.fn(),
    detail:()=>null, ensureProject:async()=>1, onSelectionSubmit:vi.fn().mockResolvedValue(undefined),
    selections:{items:[],total:0,selected:null,error:'',busy:false,choose:vi.fn(),created:vi.fn(),more:vi.fn(),clear:vi.fn(),markers:[]},
  };
}

it('可以在后台分镜结束前提交选区，返回的分镜不会重置用户入出点', async()=>{
  let finish!: (data:{video_source_id:string;scenes:typeof cuts})=>void;
  vi.mocked(api.sceneIndex).mockImplementationOnce(()=>new Promise(resolve=>{finish=resolve}));
  const work=props();
  render(<Workbench {...work}/>);
  expect(api.sceneIndex).toHaveBeenCalledWith('source-A');
  fireEvent.change(screen.getByLabelText('入点（秒）'),{target:{value:'3.2'}});
  fireEvent.change(screen.getByLabelText('出点（秒）'),{target:{value:'4.7'}});
  fireEvent.click(screen.getByRole('button',{name:'分析选区'}));
  await waitFor(()=>expect(work.onSelectionSubmit).toHaveBeenCalledWith({kind:'clip',start:3.2,end:4.7}));
  await act(async()=>finish({video_source_id:'source-A',scenes:cuts}));
  expect((screen.getByLabelText('入点（秒）') as HTMLInputElement).value).toBe('3.2');
  const browser=screen.getByRole('complementary',{name:'镜头浏览'});
  fireEvent.click(within(browser).getByRole('button',{name:/shot_002/}));
  expect((screen.getByLabelText('入点（秒）') as HTMLInputElement).value).toBe('4');
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('12');
  expect(work.onSelectionSubmit).toHaveBeenCalledTimes(1);
  expect(api.analyzeVideo).not.toHaveBeenCalled();
});

it('切换素材后丢弃上一份未完成的分镜请求，并可手动重试失败的扫描',async()=>{
  let finish!: (data:{video_source_id:string;scenes:typeof cuts})=>void;
  vi.mocked(api.sceneIndex)
    .mockImplementationOnce(()=>new Promise(resolve=>{finish=resolve}))
    .mockRejectedValueOnce(new Error('unavailable'))
    .mockResolvedValueOnce({video_source_id:'source-B',scenes:[{shot_id:'shot_B',start:0,end:12,duration:12}]});
  const work=props();
  const view=render(<Workbench key="A" {...work}/>);
  view.rerender(<Workbench key="B" {...work} source="source-B"/>);
  fireEvent.click(await screen.findByRole('button',{name:'重试分镜'}));
  const browser=screen.getByRole('complementary',{name:'镜头浏览'});
  expect(await within(browser).findByRole('button',{name:/shot_B/})).toBeTruthy();
  await act(async()=>finish({video_source_id:'source-A',scenes:cuts}));
  expect(within(browser).queryByRole('button',{name:/shot_002/})).toBeNull();
});

it('旧记录的源视频失效时仍可打开详情，并保留当前选区',async()=>{
  vi.mocked(api.sceneIndex).mockResolvedValueOnce({video_source_id:'source-A',scenes:cuts});
  const work=props();
  const marker={id:'saved',kind:'clip' as const,start:7,end:8};
  const choose=vi.fn().mockResolvedValue({source_available:false});
  render(<Workbench {...work} selections={{...work.selections,markers:[marker],choose}}/>);
  await within(screen.getByRole('complementary',{name:'镜头浏览'})).findByRole('button',{name:/shot_002/});
  await act(async()=>fireEvent.click(screen.getByRole('button',{name:/打开片段记录/})));
  expect(choose).toHaveBeenCalledWith(marker.id);
  expect((screen.getByLabelText('入点（秒）') as HTMLInputElement).value).toBe('0');
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('5');
});

it('底部同一条时间轴展示镜头、选区和音频，拖播放头时原片移动且选区保持',async()=>{
  vi.mocked(api.sceneIndex).mockResolvedValueOnce({video_source_id:'source-A',scenes:cuts});
  const work=props();
  const view=render(<Workbench {...work} audio={{status:'ok',message:'',tempo_bpm:120,beat_times:[3,6],onset_times:[3],
    beat_regularity:1,waveform:[{time:3,rms:.8}],duration:12,cache_hit:false}}/>);
  const track=screen.getByRole('region',{name:'工作台时间轴'});
  const ruler=within(track).getByRole('group',{name:'时间刻度'});
  expect(within(track).getByRole('group',{name:'选区时间轴'})).toBeTruthy();
  expect(within(screen.getByRole('region',{name:'单帧与片段选择'})).queryByRole('group',{name:'选区时间轴'})).toBeNull();
  const video=view.container.querySelector('video')!;
  Object.defineProperty(video,'readyState',{configurable:true,value:4});
  const pause=vi.spyOn(video,'pause').mockImplementation(()=>{});
  vi.spyOn(ruler,'getBoundingClientRect').mockReturnValue({left:0,width:600} as DOMRect);
  const pointer=(type:string,clientX:number)=>{
    const event=new MouseEvent(type,{bubbles:true,button:0,clientX});
    Object.defineProperty(event,'pointerId',{value:1});
    fireEvent(ruler,event);
  };
  pointer('pointerdown',150);
  pointer('pointermove',300);
  await waitFor(()=>expect(video.currentTime).toBeCloseTo(6));
  pointer('pointerup',450);
  await waitFor(()=>expect(video.currentTime).toBeCloseTo(9));
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('5');
  expect(work.onSelectionSubmit).not.toHaveBeenCalled();
  pause.mockRestore();
});
