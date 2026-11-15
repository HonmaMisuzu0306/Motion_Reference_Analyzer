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
  await screen.findByRole('button',{name:/选择分镜 shot_002/});
  await act(async()=>fireEvent.click(screen.getByRole('button',{name:/打开片段记录/})));
  expect(choose).toHaveBeenCalledWith(marker.id);
  expect((screen.getByLabelText('入点（秒）') as HTMLInputElement).value).toBe('0');
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('5');
});
