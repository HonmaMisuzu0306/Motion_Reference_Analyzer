import { it, expect, vi } from 'vitest';
import { act, render, fireEvent } from '@testing-library/react';
import { PreviewPanel } from './PreviewPanel';
import type { PreviewHandle } from './PreviewPanel';
import { createRef } from 'react';
it('再次选择同镜头仍暂停并跳回起点', () => {
  const pause=vi.spyOn(HTMLMediaElement.prototype,'pause').mockImplementation(()=>{});
  const props={source:'video',seekRequest:{time:4.25,sequence:1},onTimeChange:vi.fn()};
  const view=render(<PreviewPanel {...props}/>);
  const video=view.container.querySelector('video')!;
  Object.defineProperty(video,'readyState',{value:4,configurable:true});
  fireEvent.loadedMetadata(video);
  video.currentTime=4.33;
  view.rerender(<PreviewPanel {...props} seekRequest={{time:4.25,sequence:2}}/>);
  expect(video.currentTime).toBe(4.25);
  expect(pause).toHaveBeenCalled();
  pause.mockRestore();
});

it('片段播放到出点暂停，普通镜头跳转可离开选区',()=>{
 const pause=vi.spyOn(HTMLMediaElement.prototype,'pause').mockImplementation(()=>{});
 const play=vi.spyOn(HTMLMediaElement.prototype,'play').mockResolvedValue();
 const props={source:'video',seekRequest:{time:10,sequence:1},onTimeChange:vi.fn(),playRange:{start:10,end:13.5,sequence:1}};
 const view=render(<PreviewPanel {...props}/>);const video=view.container.querySelector('video')!;
 Object.defineProperty(video,'readyState',{value:4,configurable:true});fireEvent.loadedMetadata(video);
 video.currentTime=13.6;fireEvent.timeUpdate(video);
 expect(video.currentTime).toBe(13.5);expect(pause).toHaveBeenCalled();
 view.rerender(<PreviewPanel {...props} playRange={null} seekRequest={{time:18,sequence:2}}/>);
 expect(video.currentTime).toBe(18);
 pause.mockRestore();play.mockRestore();
});

it('原生拖动到选区外退出片段限制，结束后可普通播放',()=>{
 const pause=vi.spyOn(HTMLMediaElement.prototype,'pause').mockImplementation(()=>{});
 const play=vi.spyOn(HTMLMediaElement.prototype,'play').mockResolvedValue();
 const exit=vi.fn();
 const view=render(<PreviewPanel source="video" seekRequest={{time:0,sequence:0}} onTimeChange={()=>{}} playRange={{start:1,end:2,sequence:1}} onRangeExit={exit}/>);
 const video=view.container.querySelector('video')!;
 Object.defineProperty(video,'readyState',{value:4,configurable:true});fireEvent.loadedMetadata(video);fireEvent.seeked(video);
 video.currentTime=5;fireEvent.seeking(video);fireEvent.timeUpdate(video);
 expect(video.currentTime).toBe(5);expect(exit).toHaveBeenCalledTimes(1);
 fireEvent.play(video);video.currentTime=6;fireEvent.timeUpdate(video);expect(video.currentTime).toBe(6);
 pause.mockRestore();play.mockRestore();
});

it('连续拖动时让正在解码的画面完成，随后跳到最新位置，取帧也等待最终落点', async()=>{
 const pause=vi.spyOn(HTMLMediaElement.prototype,'pause').mockImplementation(()=>{});
 const ref=createRef<PreviewHandle>();
 const props={source:'video',onTimeChange:vi.fn()};
 const view=render(<PreviewPanel ref={ref} {...props} seekRequest={{time:0,sequence:0}}/>);
 const video=view.container.querySelector('video')!;
 let time=0,seeking=false;
 const requests:number[]=[];
 Object.defineProperties(video,{
  readyState:{value:4,configurable:true},
  seeking:{get:()=>seeking,configurable:true},
  currentTime:{get:()=>time,set:(next:number)=>{time=next;seeking=true;requests.push(next)},configurable:true},
 });
 const seek=(next:number)=>view.rerender(<PreviewPanel ref={ref} {...props} seekRequest={{time:next,sequence:next}}/>);
 seek(2);seek(3);seek(4);
 expect(requests).toEqual([2]);
 const selection=ref.current!.captureTime();
 seeking=false;fireEvent.seeked(video);
 expect(requests).toEqual([2,4]);
 seeking=false;fireEvent.seeked(video);
 expect(await selection).toBe(4);
 pause.mockRestore();
});

it('切换素材和解码失败都会结束仍在等待定位的取帧操作', async()=>{
 const pause=vi.spyOn(HTMLMediaElement.prototype,'pause').mockImplementation(()=>{});
 const ref=createRef<PreviewHandle>();
 const props={seekRequest:{time:1,sequence:1},onTimeChange:vi.fn()};
 const view=render(<PreviewPanel ref={ref} source="first" {...props}/>);
 const captureError=vi.fn();
 function waitForFrame(){
  const video=view.container.querySelector('video')!;
  Object.defineProperty(video,'readyState',{value:4,configurable:true});
  fireEvent.loadedMetadata(video);
  Object.defineProperty(video,'seeking',{value:true,configurable:true});
  void ref.current!.captureTime().catch(captureError);
  return video;
 }
 await act(async()=>{waitForFrame()});
 expect(captureError).not.toHaveBeenCalled();
 await act(async()=>view.rerender(<PreviewPanel ref={ref} source="second" {...props}/>));
 expect(captureError).toHaveBeenCalledTimes(1);
 const video=waitForFrame();
 await act(async()=>{fireEvent.error(video)});
 expect(captureError).toHaveBeenCalledTimes(2);
 pause.mockRestore();
});

it('原生播放器手动定位优先于此前排队的时间轴落点',()=>{
 const pause=vi.spyOn(HTMLMediaElement.prototype,'pause').mockImplementation(()=>{});
 const props={source:'v',onTimeChange:vi.fn()};
 const view=render(<PreviewPanel {...props} seekRequest={{time:0,sequence:0}}/>);
 const video=view.container.querySelector('video')!;
 Object.defineProperty(video,'readyState',{value:4,configurable:true});
 view.rerender(<PreviewPanel {...props} seekRequest={{time:2,sequence:1}}/>);
 Object.defineProperty(video,'seeking',{value:true,configurable:true});
 view.rerender(<PreviewPanel {...props} seekRequest={{time:3,sequence:2}}/>);
 video.currentTime=8;fireEvent.seeking(video);
 Object.defineProperty(video,'seeking',{value:false,configurable:true});
 fireEvent.seeked(video);
 expect(video.currentTime).toBe(8);
 pause.mockRestore();
});

it('支持变速播放、单帧步进与循环播放回跳', () => {
  const pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
  const onTimeChange = vi.fn();
  const ref = createRef<PreviewHandle>();
  const view = render(
    <PreviewPanel
      ref={ref}
      source="video"
      fps={24}
      seekRequest={{ time: 2, sequence: 1 }}
      onTimeChange={onTimeChange}
      loopRange={{ start: 2, end: 4 }}
    />,
  );
  const video = view.container.querySelector('video')!;
  Object.defineProperty(video, 'readyState', { value: 4, configurable: true });
  Object.defineProperty(video, 'duration', { value: 10, configurable: true });
  fireEvent.loadedMetadata(video);

  // Playback rate toggle
  fireEvent.click(view.getByRole('button', { name: '0.5x' }));
  expect(video.playbackRate).toBe(0.5);
  fireEvent.click(view.getByRole('button', { name: '0.25x' }));
  expect(video.playbackRate).toBe(0.25);

  // Frame stepping
  video.currentTime = 2;
  fireEvent.click(view.getByRole('button', { name: '下一帧' }));
  expect(video.currentTime).toBeCloseTo(2 + 1 / 24, 5);
  fireEvent.click(view.getByRole('button', { name: '上一帧' }));
  expect(video.currentTime).toBeCloseTo(2, 5);

  // Loop playback jumps back to start when hitting end during playback
  const loopButton = view.getByRole('button', { name: '循环播放' });
  fireEvent.click(loopButton);
  expect(loopButton.getAttribute('aria-pressed')).toBe('true');
  expect(loopButton.textContent).toContain('循环中');

  fireEvent.play(video);
  video.currentTime = 4.05;
  fireEvent.timeUpdate(video);
  expect(video.currentTime).toBe(2);
  expect(play).toHaveBeenCalled();

  pause.mockRestore();
  play.mockRestore();
});
