import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { Workbench } from './Workbench';
import { api, type Shot, type VideoInfo } from '../services/api';
import { DEFAULT_LAYOUT } from './layout';

vi.mock('../services/api', async importOriginal => {
  const original = await importOriginal<typeof import('../services/api')>();
  return {
    ...original,
    api: {
      ...original.api,
      sceneIndex: vi.fn(),
      analyzeVideo: vi.fn(),
      saveProject: vi.fn(),
      listShots: vi.fn(),
      curateRangesToLibrary: vi.fn(),
      batchStarLibraryShots: vi.fn(),
    },
  };
});

const video: VideoInfo = { filename:'fast.mp4', duration:12, width:1280, height:720, fps:30, codec:'h264', bitrate:0, has_audio:false };
const cuts = [{shot_id:'shot_001',start:0,end:4,duration:4},{shot_id:'shot_002',start:4,end:12,duration:8}];

function props() {
  return {
    video, source:'source-A', shots:[], selected:null, busy:false, onSelect:vi.fn(), onAnalyze:vi.fn(),
    layout: DEFAULT_LAYOUT, setLayout: vi.fn(),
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
  fireEvent.click(screen.getByRole('button',{name:'保存切片'}));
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
  const view=render(<Workbench {...work} audio={{status:'ok',message:'',tempo_bpm:120,beat_times:[3,6],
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

it('拖到 64 秒后立即分析当前帧，媒体准备前提示重试，就绪后只提交 64 秒的帧',async()=>{
  const scene={shot_id:'all',start:0,end:100,duration:100};
  vi.mocked(api.sceneIndex).mockResolvedValueOnce({video_source_id:'source-A',scenes:[scene]});
  const work=props();
  const frame={source_hash:'hash',stream_index:0,pts:1920,time_base_num:1,time_base_den:30,video_origin:0,requested_time:64,actual_time:64};
  const locate=vi.spyOn(api,'framePosition').mockResolvedValue({frame,preview_token:'only64',preview_url:'/frame'});
  const view=render(<Workbench {...work} video={{...video,duration:100}}/>);
  const player=view.container.querySelector('video')!;
  const pause=vi.spyOn(player,'pause').mockImplementation(()=>{});
  const ruler=screen.getByRole('group',{name:'时间刻度'});
  vi.spyOn(ruler,'getBoundingClientRect').mockReturnValue(new DOMRect(0,0,100,20));
  for(const type of ['pointerdown','pointerup']){
    const event=new MouseEvent(type,{bubbles:true,button:0,clientX:64});
    Object.defineProperty(event,'pointerId',{value:1});
    fireEvent(ruler,event);
  }
  expect(screen.getByRole('slider',{name:'播放头'}).getAttribute('aria-valuenow')).toBe('64');
  fireEvent.click(screen.getByRole('button',{name:'单帧'}));
  const analyze=screen.getByRole('button',{name:'保存此帧'});
  await act(async()=>{fireEvent.click(analyze)});
  expect(locate).not.toHaveBeenCalled();
  expect(work.onSelectionSubmit).not.toHaveBeenCalled();
  expect(screen.getByRole('alert').textContent).toContain('重新取帧');
  Object.defineProperty(player,'readyState',{value:4,configurable:true});
  await act(async()=>{fireEvent.click(analyze)});  // The loadedmetadata handler still has to apply the seek.
  expect(locate).not.toHaveBeenCalled();
  fireEvent.loadedMetadata(player);
  expect(player.currentTime).toBe(64);
  Object.defineProperty(player,'seeking',{value:true,configurable:true});
  fireEvent.click(analyze);
  expect(locate).not.toHaveBeenCalled();
  Object.defineProperty(player,'seeking',{value:false,configurable:true});
  await act(async()=>{fireEvent.seeked(player)});
  expect(locate.mock.calls).toEqual([[1,64]]);
  expect(work.onSelectionSubmit.mock.calls).toEqual([[{kind:'frame',frame,preview_token:'only64'}]]);
  pause.mockRestore();locate.mockRestore();
});

it('镜头列表显示精确帧数，分镜墙平铺镜头卡片且点击可回跳预览，支持快捷键控制', async () => {
  vi.mocked(api.sceneIndex).mockResolvedValueOnce({ video_source_id: 'source-A', scenes: cuts });
  const work = props();
  const view = render(<Workbench {...work} />);

  const browser = screen.getByRole('complementary', { name: '镜头浏览' });
  // 4s * 30fps = 120f, 8s * 30fps = 240f
  expect(await within(browser).findByText('120f · 4.00s')).toBeTruthy();
  expect(within(browser).getByText('240f · 8.00s')).toBeTruthy();

  // Switch to storyboard wall
  fireEvent.click(screen.getByRole('button', { name: '分镜墙' }));
  const wall = screen.getByRole('region', { name: '分镜卡片墙' });
  expect(within(wall).getByText('shot_001')).toBeTruthy();
  expect(within(wall).getByText('shot_002')).toBeTruthy();
  expect(within(wall).getByText('240f')).toBeTruthy();

  // Clicking a card switches back to video preview and selects that shot range
  fireEvent.click(within(wall).getByRole('button', { name: /shot_002 缩略图/ }));
  expect(screen.queryByRole('region', { name: '分镜卡片墙' })).toBeNull();
  expect((screen.getByLabelText('入点（秒）') as HTMLInputElement).value).toBe('4');
  expect((screen.getByLabelText('出点（秒）') as HTMLInputElement).value).toBe('12');

  // Keyboard shortcuts: L toggles loop playback, '.' steps forward 1 frame
  const media = view.container.querySelector('video')!;
  Object.defineProperty(media, 'readyState', { value: 4, configurable: true });
  Object.defineProperty(media, 'duration', { value: 12, configurable: true });
  const pause = vi.spyOn(media, 'pause').mockImplementation(() => {});
  fireEvent.loadedMetadata(media);
  media.currentTime = 4;

  const loopButton = screen.getByRole('button', { name: '循环播放' });
  expect(loopButton.getAttribute('aria-pressed')).toBe('false');
  fireEvent.keyDown(window, { key: 'l' });
  expect(loopButton.getAttribute('aria-pressed')).toBe('true');
  expect(loopButton.textContent).toContain('循环中');

  fireEvent.keyDown(window, { key: '.' });
  expect(media.currentTime).toBeCloseTo(4 + 1 / 30, 5);

  // Shortcuts ignored while typing in an input
  const startInput = screen.getByLabelText('入点（秒）');
  fireEvent.keyDown(startInput, { key: 'l' });
  expect(loopButton.getAttribute('aria-pressed')).toBe('true');

  pause.mockRestore();
});

it('浏览态分镜墙只导入勾选的镜头，收录后保留整片分镜并同步快捷星标', async () => {
  const scenes = [
    cuts[0],
    { shot_id: 'shot_002', start: 4, end: 8, duration: 4 },
    { shot_id: 'shot_003', start: 8, end: 12, duration: 4 },
  ];
  vi.mocked(api.sceneIndex).mockResolvedValueOnce({ video_source_id: 'source-A', scenes });
  vi.mocked(api.curateRangesToLibrary).mockResolvedValueOnce({
    status: 'ok', project_id: 7, curated_count: 2, shot_ids: [31, 33], starred_count: 2,
  });
  vi.mocked(api.batchStarLibraryShots).mockResolvedValueOnce({
    updated_ids: [31], starred: false, starred_count: 1,
  });
  const work = props();
  render(<Workbench {...work} />);
  fireEvent.click(screen.getByRole('button', { name: '分镜墙' }));
  const wall = within(screen.getByRole('region', { name: '分镜卡片墙' }));
  fireEvent.click(await wall.findByRole('button', { name: '批量挑选入库' }));
  fireEvent.click(wall.getByRole('button', { name: /shot_001 缩略图/ }));
  fireEvent.click(wall.getByRole('button', { name: '清空已选' }));
  fireEvent.click(wall.getByRole('button', { name: /shot_001 缩略图/ }));
  fireEvent.click(wall.getByRole('checkbox', { name: '挑选 shot_003' }));
  expect(wall.getByRole<HTMLInputElement>('checkbox', { name: '挑选 shot_001' }).checked).toBe(true);
  expect(wall.getByRole<HTMLInputElement>('checkbox', { name: '挑选 shot_002' }).checked).toBe(false);
  fireEvent.click(wall.getByRole('button', { name: '导入参考库（已选 2 镜）' }));

  expect(await screen.findByText('已将 2 个镜头导入参考库')).toBeTruthy();
  expect(api.curateRangesToLibrary).toHaveBeenCalledWith('source-A', [
    { shot_id: 'shot_001', start: 0, end: 4 },
    { shot_id: 'shot_003', start: 8, end: 12 },
  ]);
  expect(wall.queryByRole('checkbox')).toBeNull();
  expect(wall.getByRole('button', { name: '收入参考库 shot_002' })).toBeTruthy();
  expect(wall.getByRole('button', { name: '移出参考库 shot_003' })).toBeTruthy();
  fireEvent.click(wall.getByRole('button', { name: '移出参考库 shot_001' }));
  expect(await wall.findByRole('button', { name: '收入参考库 shot_001' })).toBeTruthy();
  expect(api.batchStarLibraryShots).toHaveBeenCalledWith([31], false);
  expect(work.onSelect).not.toHaveBeenCalled();

  vi.mocked(api.curateRangesToLibrary).mockResolvedValueOnce({
    status: 'ok', project_id: 7, curated_count: 1, shot_ids: [32], starred_count: 2,
  });
  fireEvent.click(wall.getByRole('button', { name: /shot_002 缩略图/ }));
  fireEvent.click(screen.getByRole('button', { name: '收入参考库' }));
  expect(await screen.findByRole('button', { name: '已入参考库' })).toBeTruthy();
  expect(api.curateRangesToLibrary).toHaveBeenLastCalledWith('source-A', [
    { shot_id: 'shot_002', start: 4, end: 8 },
  ]);
});

it('已分析镜头先补存项目，再用库中编号批量收录', async () => {
  const workingShots: Shot[] = cuts.map(({ shot_id, start, end, duration }, index) => ({
    shot_id,
    time: { start, end, duration },
    frames: ['frame_01.jpg'],
    measured_motion: {},
    library_id: index === 0 ? 41 : null,
  }));
  const savedShots = workingShots.map((shot, index) => ({ ...shot, library_id: 41 + index }));
  vi.mocked(api.saveProject).mockResolvedValueOnce({ project_id: 7 });
  vi.mocked(api.listShots).mockResolvedValueOnce({ shots: savedShots, video_source_id: 'source-A' });
  vi.mocked(api.batchStarLibraryShots).mockResolvedValueOnce({
    updated_ids: [41, 42], starred: true, starred_count: 2,
  });
  const updated = vi.fn();
  render(<Workbench {...props()} shots={workingShots} onShotStarsUpdated={updated} />);
  fireEvent.click(screen.getByRole('button', { name: '分镜墙' }));
  const wall = within(screen.getByRole('region', { name: '分镜卡片墙' }));
  fireEvent.click(wall.getByRole('button', { name: '批量挑选入库' }));
  fireEvent.click(wall.getByRole('checkbox', { name: '挑选 shot_001' }));
  fireEvent.click(wall.getByRole('checkbox', { name: '挑选 shot_002' }));
  fireEvent.click(wall.getByRole('button', { name: '导入参考库（已选 2 镜）' }));

  expect(await screen.findByText('已将 2 个镜头导入参考库')).toBeTruthy();
  expect(api.saveProject).toHaveBeenCalledTimes(1);
  expect(api.batchStarLibraryShots).toHaveBeenCalledWith([41, 42], true);
  expect(updated).toHaveBeenLastCalledWith(savedShots.map((shot) => ({ ...shot, starred: true })));
});
