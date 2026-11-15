import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { api } from '../services/api';
export interface SeekRequest{time:number;sequence:number}
export interface PlayRange{start:number;end:number;sequence:number}
export type CaptureTime = number | {presentedTime:number};
export interface PreviewHandle{captureTime:()=>Promise<CaptureTime>}
export const PreviewPanel=forwardRef<PreviewHandle,{source:string;seekRequest:SeekRequest;onTimeChange:(time:number)=>void;playRange?:PlayRange|null;onRangeExit?:()=>void}>(function PreviewPanel({source,seekRequest,onTimeChange,playRange,onRangeExit},ref){
 const player=useRef<HTMLVideoElement>(null),presented=useRef<number|null>(null);const [error,setError]=useState('');
 const range=useRef(playRange),internalSeek=useRef<number|null>(null);
 const queuedSeek=useRef<{from:number;to:number}|null>(null);
 const awaitingMetadataSeek=useRef(true);
 const waitingCaptures=useRef(new Set<(error?:Error)=>void>());
 function finishCaptures(error?:Error){
  for(const done of waitingCaptures.current)done(error);
  waitingCaptures.current.clear();
 }
 const exitCallback=useRef(onRangeExit);exitCallback.current=onRangeExit;
 function exitRange(){if(range.current){range.current=null;exitCallback.current?.()}}
 function seekTo(video:HTMLVideoElement,time:number){internalSeek.current=time;presented.current=null;video.currentTime=time}
 useEffect(()=>{range.current=playRange},[playRange]);
 const timeCallback=useRef(onTimeChange);timeCallback.current=onTimeChange;
 useImperativeHandle(ref,()=>({captureTime:async()=>{
  const video=player.current;if(!video)throw new Error('尚无可读取的源视频');video.pause();
  if(video.error)throw new Error('源视频解码失败，无法读取当前帧');
  if(video.readyState<1||awaitingMetadataSeek.current)throw new Error('视频正在加载，请在预览就绪后重新取帧');
  if(video.seeking||queuedSeek.current)await new Promise<void>((resolve,reject)=>{
   waitingCaptures.current.add(error=>error?reject(error):resolve());
  });
  return presented.current===null?video.currentTime:{presentedTime:presented.current};
 }}),[]);
 useEffect(()=>{
  setError('');presented.current=null;internalSeek.current=null;queuedSeek.current=null;
  return ()=>finishCaptures(new Error('源视频已切换，请重新取帧'));
 },[source]);
 useEffect(()=>{
  const video=player.current;
  awaitingMetadataSeek.current=!video||video.readyState<1;
  if(!video||awaitingMetadataSeek.current)return;
  exitRange();video.pause();
  // Let the decoder present intermediate frames while the pointer keeps moving.
  if(video.seeking)queuedSeek.current={from:video.currentTime,to:seekRequest.time};
  else{queuedSeek.current=null;seekTo(video,seekRequest.time)}
  timeCallback.current(seekRequest.time);
 },[seekRequest.sequence,seekRequest.time,source]);
 useEffect(()=>{const video=player.current;if(video&&playRange&&video.readyState>=1){queuedSeek.current=null;range.current=playRange;video.pause();seekTo(video,playRange.start);void video.play().catch(err=>setError(`片段无法播放：${String(err)}`))}},[playRange?.sequence,source]);
 function update(video:HTMLVideoElement,time:number,presentedFrame=false){
  if(queuedSeek.current||video.seeking)return;
  if(presentedFrame)presented.current=time;
  if(range.current&&time>=range.current.end){const end=range.current.end;video.pause();if(Math.abs(video.currentTime-end)>0.00001)seekTo(video,end);timeCallback.current(end);exitRange()}
  else timeCallback.current(time);
 }
 useEffect(()=>{
  const video=player.current;if(!video||!video.requestVideoFrameCallback)return;
  let id:number;let cancelled=false;
  const frame=(_:number,metadata:VideoFrameCallbackMetadata)=>{if(cancelled)return;update(video,metadata.mediaTime,true);id=video.requestVideoFrameCallback(frame)};
  id=video.requestVideoFrameCallback(frame);
  return()=>{cancelled=true;video.cancelVideoFrameCallback(id)};
 },[source]);
 return <div className="preview-body">{source?<video ref={player} key={source} controls preload="metadata" src={api.videoSourceUrl(source)}
  onLoadedMetadata={e=>{const video=e.currentTarget;seekTo(video,playRange?.start??seekRequest.time);awaitingMetadataSeek.current=false;timeCallback.current(video.currentTime);if(playRange)void video.play().catch(err=>setError(String(err)))}}
  onSeeking={e=>{presented.current=null;const time=e.currentTarget.currentTime;
   if(queuedSeek.current&&Math.abs(time-queuedSeek.current.from)>0.00001)queuedSeek.current=null;
   if(range.current&&(internalSeek.current===null||Math.abs(time-internalSeek.current)>0.00001)&&(time<range.current.start||time>=range.current.end))exitRange();
  }}
  onSeeked={e=>{
   internalSeek.current=null;
   const next=queuedSeek.current?.to;queuedSeek.current=null;
   if(next!==undefined&&Math.abs(e.currentTarget.currentTime-next)>.000001)seekTo(e.currentTarget,next);
   else finishCaptures();
  }}
  onPlay={e=>{if(range.current&&e.currentTarget.currentTime>=range.current.end)exitRange()}}
  onTimeUpdate={e=>update(e.currentTarget,e.currentTarget.currentTime)}
  onError={()=>{queuedSeek.current=null;finishCaptures(new Error('源视频解码失败，无法读取当前帧'));setError('源视频无法播放。请检查文件是否已移动、被替换，或编码是否受支持。可在项目页重新关联原视频。')}}/>:<div className="workbench-empty"><strong>参考视频预览</strong><p>导入一段参考视频，开始分析镜头、运动与节奏</p></div>}{error&&<p role="alert">{error}</p>}</div>;
});
