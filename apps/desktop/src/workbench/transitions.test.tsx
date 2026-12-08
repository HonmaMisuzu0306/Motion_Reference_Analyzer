import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { Workbench } from './Workbench';
import { api, type Shot, type VideoInfo } from '../services/api';
import type { SelectionRecord } from '../selection/selection';
import { DEFAULT_LAYOUT } from './layout';

vi.mock('../services/api', async importOriginal => {
  const original = await importOriginal<typeof import('../services/api')>();
  return {...original, api:{...original.api, sceneIndex:vi.fn()}};
});

const video: VideoInfo = {filename:'transition.mp4',duration:20,width:1280,height:720,fps:24,codec:'h264',bitrate:0,has_audio:false};
const transition = {kind:'transition' as const,start:8,end:12,cut:10};
const scenes = [{shot_id:'S1',start:0,end:10,duration:10},
  {shot_id:'S2',start:10,end:20,duration:10,transition_in:transition}];

function analyzedShots(event=transition):Shot[] {
  return scenes.map(scene=>({shot_id:scene.shot_id,time:{start:scene.start,end:scene.end,duration:scene.duration},frames:[],
    provider_versions:scene.transition_in?{scene_transition_in:event}:{},observations:{},motion:{},measured_motion:{},
    motion_summary:{},typography:{},visual_effects:[],ae_hypothesis:{},ae_recipe:{},text_regions:[],typography_tracks:[]}));
}

it.each(['browse', 'analyzed'])('从%s镜头恢复转场，整段直接使用现有选区分析', async mode => {
  vi.mocked(api.sceneIndex).mockResolvedValue({video_source_id:'source',scenes});
  const shots: Shot[] = mode === 'analyzed' ? scenes.map(scene => ({
    shot_id:scene.shot_id,time:{start:scene.start,end:scene.end,duration:scene.duration},frames:[],
    provider_versions:scene.transition_in?{scene_transition_in:scene.transition_in}:{},
    observations:{},motion:{},measured_motion:{},motion_summary:{},typography:{},visual_effects:[],
    ae_hypothesis:{},ae_recipe:{},text_regions:[],typography_tracks:[],
  })) : [];
  const submit = vi.fn().mockResolvedValue(undefined);
  render(<Workbench video={video} source="source" shots={shots} selected={null} busy={false}
    layout={DEFAULT_LAYOUT} setLayout={vi.fn()}
    onSelect={vi.fn()} onAnalyze={vi.fn()} detail={()=>null} ensureProject={async()=>1} onSelectionSubmit={submit}
    selections={{items:[],total:0,selected:null,error:'',busy:false,choose:vi.fn(),created:vi.fn(),more:vi.fn(),clear:vi.fn(),markers:[]}}/>);
  fireEvent.click(await screen.findByRole('button', {name:'选取转场 00:08.000 – 00:12.000'}));
  const details = screen.getByRole('region', {name:'转场详情'});
  expect(within(details).getByText(/源区间 \[8.000, 12.000\) 秒 · 时长 4.000 秒/)).toBeTruthy();
  fireEvent.click(within(details).getByRole('button', {name:'回看切点 10.000 秒'}));
  expect(screen.getByRole('slider', {name:'播放头'}).getAttribute('aria-valuenow')).toBe('10');
  expect((screen.getByLabelText('入点（秒）') as HTMLInputElement).value).toBe('8');
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('12');
  fireEvent.click(screen.getByRole('button', {name:'分析片段'}));
  await waitFor(()=>expect(submit).toHaveBeenCalledWith({kind:'clip',start:8,end:12}));
  const browser = screen.getByRole('complementary', {name:'镜头浏览'});
  expect(within(browser).getAllByRole('button', {name:/S[12]/})).toHaveLength(2);
  fireEvent.click(within(browser).getByRole('button', {name:/S2/}));
  expect(screen.queryByRole('region', {name:'转场详情'})).toBeNull();
  expect((screen.getByLabelText('入点（秒）') as HTMLInputElement).value).toBe('10');
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('20');
});

it('同路径区间更新采用新详情，切素材和打开局部记录清除旧转场详情', async()=>{
  const record:SelectionRecord={id:'saved',project_id:1,kind:'clip',status:'done',request:{kind:'clip',start:6,end:14},
    result:{schema_version:1,kind:'clip',source_hash:'hash',time:{start:6,end:14},warnings:[]},progress:{},error:'',warnings:[],created_at:'2026-11-18T00:00:00Z'};
  const choose=vi.fn().mockResolvedValue(record);
  const props={video,source:'source',shots:analyzedShots(),selected:null,busy:false,onSelect:vi.fn(),onAnalyze:vi.fn(),
    layout:DEFAULT_LAYOUT,setLayout:vi.fn(),
    detail:()=>null,ensureProject:async()=>1,onSelectionSubmit:vi.fn(),
    selections:{items:[],total:0,selected:null,error:'',busy:false,choose,created:vi.fn(),more:vi.fn(),clear:vi.fn(),
      markers:[{id:'saved',kind:'clip' as const,start:6,end:14}]}};
  const view=render(<Workbench {...props}/>);
  fireEvent.click(screen.getByRole('button',{name:'选取转场 00:08.000 – 00:12.000'}));
  expect(screen.getByRole('region',{name:'转场详情'}).textContent).toContain('时长 4.000 秒');
  view.rerender(<Workbench {...props} shots={analyzedShots({...transition,end:13})}/>);
  expect(screen.getByRole('region',{name:'转场详情'}).textContent).toContain('源区间 [8.000, 13.000) 秒 · 时长 5.000 秒');
  view.rerender(<Workbench {...props} source="other-source"/>);
  expect(screen.queryByRole('region',{name:'转场详情'})).toBeNull();
  view.rerender(<Workbench {...props}/>);
  expect(screen.queryByRole('region',{name:'转场详情'})).toBeNull();
  fireEvent.click(screen.getByRole('button',{name:'选取转场 00:08.000 – 00:12.000'}));
  fireEvent.click(screen.getByRole('button',{name:/打开片段记录/}));
  await waitFor(()=>expect(choose).toHaveBeenCalledWith('saved'));
  expect(screen.queryByRole('region',{name:'转场详情'})).toBeNull();
  view.rerender(<Workbench {...props} selections={{...props.selections,selected:record}}/>);
  expect(screen.getByRole('heading',{name:'片段分析 · 已完成'})).toBeTruthy();
});
