import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import App from './App';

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

it('通过 Windows 联接目录导入后，状态轮询解析出的真实路径保留正在编辑的选区',async()=>{
  render(<App/>);
  await waitFor(()=>expect(state.polls).toBeGreaterThan(0));
  fireEvent.click(screen.getByRole('button',{name:'导入视频'}));
  const start=await screen.findByLabelText('入点（秒）');
  fireEvent.change(screen.getByLabelText('出点（秒）'),{target:{value:'77.934'}});
  fireEvent.change(start,{target:{value:'77.8'}});
  expect(screen.getByText(/选区 \[77.800, 77.934\)/)).toBeTruthy();
  const previous=state.polls;
  await waitFor(()=>expect(state.polls).toBeGreaterThan(previous),{timeout:2500});
  expect(screen.getByText(/选区 \[77.800, 77.934\)/)).toBeTruthy();
  expect(screen.getByLabelText('入点（秒）')).toBe(start);
});
