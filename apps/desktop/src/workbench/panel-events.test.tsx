import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it, vi } from 'vitest';
import { api, type PanelReplacement, type Shot, type VideoInfo } from '../services/api';
import type { SelectionRecord } from '../selection/selection';
import { Workbench } from './Workbench';
import { DEFAULT_LAYOUT } from './layout';

vi.mock('../services/api', async importOriginal => {
  const original = await importOriginal<typeof import('../services/api')>();
  return {...original, api:{...original.api, sceneIndex:vi.fn(), verifySelectionSource:vi.fn()}};
});

const video: VideoInfo = {filename:'panels.mp4',duration:80,width:1280,height:720,fps:25,codec:'h264',bitrate:0,has_audio:false};
const events: PanelReplacement[] = [
  {type:'panel_replacement',start:8,end:8.08,region:[.05,.2,.24,.4]},
  {type:'panel_replacement',start:8,end:8.04,region:[.68,.2,.23,.4]},
  {type:'panel_replacement',start:8.08,end:8.16,region:[.05,.2,.24,.4]},
];
const scene = {shot_id:'S1',start:0,end:80,duration:80,panel_events:events};
const shot:Shot = {shot_id:'S1',time:{start:0,end:80,duration:80},frames:[],provider_versions:{panel_events:events},
  observations:{},motion:{},measured_motion:{},motion_summary:{},typography:{},visual_effects:[],
  ae_hypothesis:{},ae_recipe:{},text_regions:[],typography_tracks:[]};

function props(){
  return {video, source:'panels',shots:[] as Shot[],selected:null,busy:false,onSelect:vi.fn(),onAnalyze:vi.fn(),detail:()=>null,
    layout:DEFAULT_LAYOUT,setLayout:vi.fn(),
    ensureProject:async()=>1,onSelectionSubmit:vi.fn().mockResolvedValue(undefined),
    selections:{items:[],total:0,selected:null,error:'',busy:false,choose:vi.fn(),created:vi.fn(),more:vi.fn(),clear:vi.fn(),markers:[]}};
}

it.each(['browse','analyzed'])('从 %s 给同镜同刻及紧邻的三个画框事件分别选段',async mode => {
  vi.mocked(api.sceneIndex).mockResolvedValue({video_source_id:'panels',scenes:[scene]});
  const work=props();
  render(<Workbench {...work} shots={mode==='analyzed'?[shot]:[]}/>);
  const track=await screen.findByRole('group',{name:'换画时间轴'});
  const buttons=within(track).getAllByRole('button');
  expect(buttons).toHaveLength(3);
  expect(new Set(buttons.map(button=>button.getAttribute('aria-label'))).size).toBe(3);
  // At full duration all three hit areas occupy the same pixels.
  expect(new Set(buttons.map(button=>button.style.top)).size).toBe(3);
  expect(within(screen.getByRole('complementary',{name:'镜头浏览'})).getAllByRole('button',{name:/S1/})).toHaveLength(1);
  fireEvent.click(buttons[0]);
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('8.08');
  expect(within(screen.getByRole('region',{name:'换画详情'})).getByText(/左侧/)).toBeTruthy();
  const user=userEvent.setup();
  buttons[1].focus();
  await user.keyboard('{Enter}');
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('8.04');
  expect(within(screen.getByRole('region',{name:'换画详情'})).getByText(/右侧/)).toBeTruthy();
  fireEvent.click(screen.getByRole('button',{name:'分析片段'}));
  await waitFor(()=>expect(work.onSelectionSubmit).toHaveBeenCalledWith({kind:'clip',start:8,end:8.04}));
  fireEvent.click(buttons[2]);
  const head=Number(screen.getByRole('slider',{name:'播放头'}).getAttribute('aria-valuenow'));
  expect(head).toBeGreaterThanOrEqual(8.08);
  expect(head).toBeLessThan(8.081);
  fireEvent.click(screen.getByRole('button',{name:'放大选区'}));
  const zoomed=within(track).getAllByRole('button');
  expect(zoomed).toHaveLength(2);
  expect(new Set(zoomed.map(button=>button.style.top)).size).toBe(1);
});

it('新素材分镜请求进行中时移除旧换画轨和详情',async()=>{
  let ready!:(data:{video_source_id:string;scenes:typeof scene[]})=>void;
  vi.mocked(api.sceneIndex).mockResolvedValueOnce({video_source_id:'panels',scenes:[scene]})
    .mockImplementationOnce(()=>new Promise(resolve=>{ready=resolve}));
  const work=props(), view=render(<Workbench {...work}/>);
  const track=await screen.findByRole('group',{name:'换画时间轴'});
  fireEvent.click(within(track).getAllByRole('button')[1]);
  view.rerender(<Workbench {...work} source="different"/>);
  expect(screen.queryByRole('group',{name:'换画时间轴'})).toBeNull();
  expect(screen.queryByRole('region',{name:'换画详情'})).toBeNull();
  await act(async()=>ready({video_source_id:'different',scenes:[]}));
});

it('局部记录可回看每个画框的区间，素材缺失时保留区间并停止回看',async()=>{
  const record:SelectionRecord={id:'local',project_id:1,kind:'clip',status:'done',request:{kind:'clip',start:6,end:12},
    result:{schema_version:1,kind:'clip',source_hash:'hash',time:{start:6,end:12},warnings:[],panel_events:events},
    progress:{},error:'',warnings:[],created_at:'2026-11-24T00:00:00Z'};
  const work=props(), view=render(<Workbench {...work} shots={[shot]} selections={{...work.selections,selected:record}}/>);
  const review=screen.getByRole('group',{name:'局部换画区间'});
  const buttons=within(review).getAllByRole('button',{name:/定位/});
  expect(buttons).toHaveLength(3);
  fireEvent.click(buttons[2]);
  await waitFor(()=>expect(api.verifySelectionSource).toHaveBeenCalledWith('local'));
  const head=Number(screen.getByRole('slider',{name:'播放头'}).getAttribute('aria-valuenow'));
  expect(head).toBeGreaterThanOrEqual(8.08);
  expect(head).toBeLessThan(8.081);
  const media=view.container.querySelector('video')!;
  Object.defineProperty(media,'readyState',{value:1,configurable:true});
  const play=vi.spyOn(media,'play').mockResolvedValue(undefined);
  vi.spyOn(media,'pause').mockImplementation(()=>{});
  fireEvent.loadedMetadata(media);
  fireEvent.click(within(review).getByRole('button',{name:/播放右侧画框/}));
  await waitFor(()=>expect(play).toHaveBeenCalled());
  expect(media.currentTime).toBe(8);
  media.currentTime=8.07;
  fireEvent.timeUpdate(media);
  expect(media.currentTime).toBe(8.04);
  view.rerender(<Workbench {...work} shots={[shot]} selections={{...work.selections,selected:{...record,source_available:false}}}/>);
  expect(within(review).getAllByRole('button').every(b=>(b as HTMLButtonElement).disabled)).toBe(true);
});

