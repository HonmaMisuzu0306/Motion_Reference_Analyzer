import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';
import App from './App';
import { DEFAULT_LAYOUT, loadLayout, saveLayout } from './workbench/layout';

const state=vi.hoisted(()=>({imported:false,polls:0}));
vi.mock('@tauri-apps/api/core',async original=>({
  ...await original<typeof import('@tauri-apps/api/core')>(),
  isTauri:()=>false, invoke:vi.fn(async()=>'C:/Users/editor/Downloads/mad.mp4'),
}));
vi.mock('./services/api',async original=>{
  const actual=await original<typeof import('./services/api')>();
  const video={filename:'mad.mp4',duration:100,width:1280,height:720,fps:30,codec:'h264',bitrate:0,has_audio:false};
  return {...actual,api:{...actual.api,
    getSession:async()=>({project_id:null}), listProjects:async()=>({projects:[]}),
    listShots:async()=>({video_source_id:'',shots:[]}),
    importVideo:async()=>{state.imported=true;return {status:'ok',video,video_source_id:'same-bytes',shot_count:0}},
    sceneIndex:async()=>new Promise(()=>{}),
    projectStatus:async()=>{
      state.polls++;
      return {status:state.imported?'imported':'idle',video:state.imported?video:null,
        video_source_id:state.imported?'same-bytes':'',video_path:state.imported?'D:/Downloads/mad.mp4':null,
        message:'',progress:null,shot_count:0};
    },
  }};
});

beforeEach(() => {
  state.imported = false;
  state.polls = 0;
  saveLayout(localStorage, DEFAULT_LAYOUT);
});

it('通过 Windows 联接目录导入后，状态轮询解析出的真实路径保留正在编辑的选区',async()=>{
  render(<App/>);
  await waitFor(()=>expect(state.polls).toBeGreaterThan(0));
  fireEvent.click(screen.getByRole('button',{name:'导入视频'}));
  const start=await screen.findByLabelText('入点（秒）');
  fireEvent.change(screen.getByLabelText('出点（秒）'),{target:{value:'77.934'}});
  fireEvent.change(start,{target:{value:'77.8'}});
  expect(screen.getByText('共 0.13 秒')).toBeTruthy();
  const previous=state.polls;
  await waitFor(()=>expect(state.polls).toBeGreaterThan(previous),{timeout:2500});
  expect(screen.getByText('共 0.13 秒')).toBeTruthy();
  expect(screen.getByLabelText('入点（秒）')).toBe(start);
});

it('顶栏仅在分析页显示分析操作，布局按钮与侧栏同步并持久保存', async () => {
  saveLayout(localStorage, {...DEFAULT_LAYOUT, rightWidth: 410, rightCollapsed: true});
  const {container} = render(<App/>);
  const navigation = await screen.findByRole('navigation', {name: '主导航'});
  const topBar = within(container.querySelector('header.app-bar')! as HTMLElement);
  expect(topBar.getByRole('button', {name: '导入视频'}).classList.contains('primary')).toBe(true);
  expect(topBar.queryByText('整片分析')).toBeNull();
  expect(topBar.queryByText('导出')).toBeNull();
  expect(topBar.queryByRole('group', {name: '工作台布局'})).toBeNull();

  fireEvent.click(within(navigation).getByRole('button', {name: '分析'}));
  expect(screen.queryByRole('region', {name: '单帧与片段选择'})).toBeNull();
  expect(topBar.getByText('整片分析', {selector: 'summary'})).toBeTruthy();
  fireEvent.click(topBar.getByText('导出', {selector: 'summary'}));
  expect((topBar.getByRole('button', {name: '导出 JSON'}) as HTMLButtonElement).disabled).toBe(true);
  expect((topBar.getByRole('button', {name: '导出 Markdown'}) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.keyDown(topBar.getByText('导出', {selector: 'summary'}), {key: 'Escape'});

  const left = topBar.getByRole('button', {name: '切换镜头面板'});
  const right = topBar.getByRole('button', {name: '切换详情面板'});
  expect(right.getAttribute('aria-pressed')).toBe('false');
  const browser = within(screen.getByRole('complementary', {name: '镜头浏览'}));
  fireEvent.click(browser.getByRole('button', {name: '记录 (0)'}));
  fireEvent.click(left);
  expect(left.getAttribute('aria-pressed')).toBe('false');
  expect(loadLayout(localStorage).leftCollapsed).toBe(true);
  fireEvent.click(browser.getByRole('button', {name: '展开记录面板'}));
  expect(left.getAttribute('aria-pressed')).toBe('true');
  expect(browser.getByRole('button', {name: '记录 (0)'}).getAttribute('aria-pressed')).toBe('true');

  fireEvent.click(topBar.getByRole('button', {name: '恢复默认布局'}));
  expect(right.getAttribute('aria-pressed')).toBe('true');
  expect(loadLayout(localStorage)).toEqual(DEFAULT_LAYOUT);
  fireEvent.click(left);
  fireEvent.click(within(navigation).getByRole('button', {name: '项目'}));
  expect(topBar.queryByRole('button', {name: '保存'})).toBeNull();
  fireEvent.click(within(navigation).getByRole('button', {name: '分析'}));
  expect(topBar.getByRole('button', {name: '切换镜头面板'}).getAttribute('aria-pressed')).toBe('false');
});
