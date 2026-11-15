import { useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../services/api';
import { rangeError, type FramePosition, type SelectionRequest } from './selection';
import './selection.css';
import type { CaptureTime } from '../workbench/PreviewPanel';
import { SelectionTimeline, type RangeTimelineProps } from './SelectionTimeline';

export function SelectionControls({source,playhead,selected,busy,ensureProject,captureTime,onSubmit,onPlay,...timeline}:RangeTimelineProps & {
 source:string;playhead:number;selected:{time:{start:number;end:number}}|null;busy:boolean;ensureProject:()=>Promise<number>;
 captureTime:()=>Promise<CaptureTime>;onSubmit:(request:SelectionRequest)=>Promise<void>;onPlay:(start:number,end:number)=>void;
}){
 const {duration,range:{start,end},onRangeChange,scenes}=timeline;
 const [frameTime,setFrameTime]=useState(0),[position,setPosition]=useState<FramePosition|null>(null);
 const [working,setWorking]=useState(false),[error,setError]=useState('');const generation=useRef(0);
 useEffect(()=>{
  setWorking(false);setFrameTime(0);setPosition(null);setError('');
  return ()=>{generation.current++};
 },[source,duration]);
 const disabled=busy||working||!source;
 const invalid=rangeError(start,end,duration);
 const covered=useMemo(()=>scenes?.filter(s=>s.start<end && s.end>start).length??0,[scenes,start,end]);
 async function locate(time:number,direction:'current'|'previous'|'next'='current'){
  const revision=++generation.current;setWorking(true);setError('');
  try{
   if(!Number.isFinite(time)||time<0||time>duration)throw new Error('帧时间超出视频范围');
   const pid=await ensureProject();if(revision!==generation.current)return;
   const data=await api.framePosition(pid,time,direction==='current'?undefined:position?.frame.pts,direction);
   if(revision!==generation.current)return;
   setPosition(data);setFrameTime(data.frame.actual_time);
  }catch(err){if(revision===generation.current){setPosition(null);setError(String(err))}}
  finally{if(revision===generation.current)setWorking(false)}
 }
 async function submit(request:SelectionRequest){
  const revision=++generation.current;setWorking(true);setError('');
  try{await onSubmit(request)}catch(err){if(revision===generation.current)setError(String(err))}
  finally{if(revision===generation.current)setWorking(false)}
 }
 async function currentFrame(analyze=false){
  const revision=++generation.current;setWorking(true);setError('');
  try{const time=await captureTime();if(revision!==generation.current)return;
   const pid=await ensureProject();if(revision!==generation.current)return;
   const data=typeof time==='number'?await api.framePosition(pid,time):await api.framePosition(pid,time.presentedTime,undefined,'presented');
   if(revision!==generation.current)return;setPosition(data);setFrameTime(data.frame.actual_time);
   if(analyze)await onSubmit({kind:'frame',frame:data.frame,preview_token:data.preview_token});
  }catch(err){if(revision===generation.current)setError(String(err))}finally{if(revision===generation.current)setWorking(false)}
 }
 return <section className="selection-controls" aria-label="单帧与片段选择">
  <div className="selection-row"><strong>选区</strong>
   <button className="primary" disabled={disabled||!!invalid} onClick={()=>void submit({kind:'clip',start,end})}>分析选区</button>
   <button disabled={disabled||!!invalid} onClick={()=>onPlay(start,end)}>播放选区</button>
   <button disabled={disabled} onClick={()=>onRangeChange({start:playhead,end})}>设为入点</button>
   <label>入点（秒）<input aria-label="入点（秒）" type="number" min={0} max={duration} step="0.001" value={Number.isNaN(start)?'':start} disabled={disabled} onChange={e=>onRangeChange({start:e.currentTarget.valueAsNumber,end})}/></label>
   <button disabled={disabled} onClick={()=>onRangeChange({start,end:playhead})}>设为出点</button>
   <label>出点（秒）<input aria-label="出点（秒）" type="number" min={0} max={duration} step="0.001" value={Number.isNaN(end)?'':end} disabled={disabled} onChange={e=>onRangeChange({start,end:e.currentTarget.valueAsNumber})}/></label>
   <button disabled={disabled||!selected} onClick={()=>{if(selected)onRangeChange({start:selected.time.start,end:selected.time.end})}}>使用当前镜头</button>
   <button title="选取 6 秒以内的一次叠化，两端各留至少 0.15 秒静止画面。此项只使用本地视频像素。" disabled={disabled||!!invalid||end-start>6} onClick={()=>void submit({kind:'clip',start,end,measurement:'opacity_blend'})}>测量叠化</button>
  </div>
  <SelectionTimeline key={`${source}:${duration}`} {...timeline} playhead={playhead} disabled={disabled}/>
  <p className="muted">{Number.isFinite(start)&&Number.isFinite(end)&&end>start&&
   <span>选区 [{start.toFixed(3)}, {end.toFixed(3)}) 秒 · {(end-start).toFixed(3)} 秒{scenes?.length?` · ${covered} 个镜头`:''} · </span>}
   {invalid?<span className="selection-error" role="status">{invalid}</span>:'最长60秒'} · 结果独立保存{!source?' · 源视频未导入或缺失':''}</p>
  <div className="selection-row"><strong>单帧</strong>
   <button disabled={disabled} onClick={()=>void currentFrame(true)}>分析当前帧</button>
   <button disabled={disabled} onClick={()=>void currentFrame()}>取当前帧</button>
   <label>时间（秒）<input aria-label="单帧时间（秒）" type="number" min={0} max={duration} step="0.001" value={Number.isNaN(frameTime)?'':frameTime} disabled={disabled} onChange={e=>{setFrameTime(e.target.value===''?NaN:Number(e.target.value));setPosition(null)}}/></label>
   <button disabled={disabled} onClick={()=>void locate(frameTime)}>定位帧</button>
   <button disabled={disabled||!position} onClick={()=>void locate(frameTime,'previous')}>上一帧</button>
   <button disabled={disabled||!position} onClick={()=>void locate(frameTime,'next')}>下一帧</button>
   <button disabled={disabled||!position} onClick={()=>position&&void submit({kind:'frame',frame:position.frame,preview_token:position.preview_token})}>分析单帧</button>
  </div>
  {position&&<div className="selection-frame"><img alt="待分析准确单帧" src={api.previewUrl(position.preview_url)}/><span>实际帧 {position.frame.actual_time.toFixed(6)} 秒 · PTS {position.frame.pts}<br/>仅分析静态构图、文字、色彩和效果</span></div>}
  {error&&<p role="alert">{error}</p>}
 </section>;
}
