import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import type { BrowseScene, SelectionMarker } from '../services/api';

type TimeRange = Pick<BrowseScene, 'start'|'end'>;
type TimelineScene = Pick<BrowseScene, 'shot_id'|'start'|'end'>;

export interface RangeTimelineProps {
 duration: number;
 range: TimeRange;
 scenes?: ReadonlyArray<TimelineScene>;
 records?: ReadonlyArray<SelectionMarker>;
 onRangeChange: (range: TimeRange) => void;
 onPickScene?: (scene: TimelineScene) => void;
 onSeek?: (time: number) => void;
 onOpenRecord?: (id: string) => void;
}

const noScenes: readonly TimelineScene[] = [];
const noRecords: readonly SelectionMarker[] = [];

function RecordLanes({records, start, end, onOpen}: {
 records: readonly SelectionMarker[]; start: number; end: number; onOpen?: (id: string) => void;
}) {
 const canOpen=Boolean(onOpen);
 const lanes=useMemo(()=>{
  const occupied: number[] = [];
  const buttons=records.filter(record=>record.kind==='frame'
   ? record.start>=start && record.start<=end
   : record.start<end && record.end>start
  ).sort((a,b)=>a.start-b.start).map(record=>{
   const x = (Math.max(start,record.start)-start)/(end-start)*100;
   const span = record.kind==='frame' ? 0 : (Math.min(end,record.end)-Math.max(start,record.start))/(end-start)*100;
   // Keep even a one-frame result clickable, and give overlapping targets separate rows.
   const width = Math.max(2, span), left = Math.min(x, 100-width);
   let row = occupied.findIndex(right=>right<=left);
   if(row<0) row=occupied.length;
   occupied[row]=left+width;
   const time=record.kind==='frame' ? record.start.toFixed(3) : `${record.start.toFixed(3)} – ${record.end.toFixed(3)}`;
   const label=`打开${record.kind==='frame'?'单帧':'片段'}记录，${time} 秒`;
   return <button type="button" key={record.id} value={record.id} className={`selection-marker ${record.kind}`}
    aria-label={label} title={label} disabled={!canOpen}
    style={{left:`${left}%`,width:`${width}%`,top:row*20}}>
    <span style={{left:`${(x-left)/width*100}%`,width:record.kind==='clip'?`${span/width*100}%`:undefined}}/>
   </button>;
  });
  return buttons.length?<div style={{height:occupied.length*20}}>{buttons}</div>:null;
 },[records,start,end,canOpen]);
 if(!lanes) return null;
 return <div className="selection-record-lanes" role="group" aria-label="已分析记录时间轴" onClick={event=>{
  const button=event.target instanceof Element && event.target.closest('button');
  if(button) onOpen?.(button.value);
 }}>
  {lanes}
 </div>;
}

export function SelectionTimeline({duration, range, scenes=noScenes, records=noRecords, playhead, disabled,
 onRangeChange, onPickScene, onSeek, onOpenRecord}: RangeTimelineProps & {playhead: number; disabled: boolean}) {
 const helpId=useId();
 const [zoom,setZoom]=useState<TimeRange|null>(null),[draft,setDraft]=useState<TimeRange|null>(null);
 const drag=useRef<{id: number; x: number; time: number}|null>(null);
 const viewStart=zoom?.start??0, viewEnd=zoom?.end??duration, viewLength=viewEnd-viewStart;
 const rangeLength=range.end-range.start, zoomLength=Math.min(duration,Math.max(2,rangeLength*2));
 const validBounds=range.start>=0 && rangeLength>0 && range.end<=duration;
 const cutPath=useMemo(()=>scenes.filter(s=>s.start>viewStart && s.start<viewEnd)
  .map(s=>`M${s.start-viewStart} 0v1`).join(' '),[scenes,viewStart,viewEnd]);
 const shown=draft??range, shownStart=Math.max(shown.start,viewStart),shownEnd=Math.min(shown.end,viewEnd);

 useEffect(()=>{
  if(zoom && (range.start<zoom.start || range.end>zoom.end)) setZoom(null);
 },[range.start,range.end,zoom]);
 useEffect(()=>{
  if(disabled){drag.current=null;setDraft(null);}
 },[disabled]);

 function zoomSelection() {
  if(zoom){setZoom(null);return;}
  const start=Math.max(0,Math.min(duration-zoomLength,(range.start+range.end-zoomLength)/2));
  setZoom({start,end:start+zoomLength});
 }
 function sceneAt(time: number) {
  return scenes.find(s=>s.start<=time && (time<s.end || (time===duration && time===s.end)));
 }
 function selectRange(next: TimeRange) {
  onRangeChange({start:next.start,end:next.end});onSeek?.(next.start);
 }
 function pickScene(scene: TimelineScene) {
  if(onPickScene) onPickScene(scene);
  else selectRange(scene);
 }
 function pointerTime(event: PointerEvent<HTMLDivElement>) {
  const rect=event.currentTarget.getBoundingClientRect();
  if(!rect.width || !(viewLength>0)) return null;
  const fraction=Math.max(0,Math.min(1,(event.clientX-rect.left)/rect.width));
  return viewStart+fraction*viewLength;
 }
 function pointerDown(event: PointerEvent<HTMLDivElement>) {
  if(disabled || drag.current || event.button!==0) return;
  const time=pointerTime(event);
  if(time===null) return;
  event.currentTarget.setPointerCapture(event.pointerId);
  drag.current={id:event.pointerId,x:event.clientX,time};
 }
 function pointerRange(from: number, to: number, pixels: number): TimeRange|null {
  if(from===to || (pixels<2 && sceneAt(from)===sceneAt(to))) return null;
  const start=Math.min(from,to),end=Math.max(from,to);
  const first=sceneAt(start),last=scenes.find(s=>s.start<end && s.end>=end);
  if(first && last && first!==last) return {start:first.start,end:last.end};
  return {start:Number(start.toFixed(6)),end:Number(end.toFixed(6))};
 }
 function handlePointer(event: PointerEvent<HTMLDivElement>, finish: boolean) {
  const origin=drag.current;
  if(!origin || origin.id!==event.pointerId) return;
  const time=pointerTime(event);
  if(time===null || disabled){cancelDrag(event);return;}
  const next=pointerRange(origin.time,time,Math.abs(origin.x-event.clientX));
  if(!finish){setDraft(next);return;}
  cancelDrag(event);
  if(next){selectRange(next);return;}
  const scene=sceneAt(time);
  if(scene) pickScene(scene);
  else onSeek?.(time);
 }
 function cancelDrag(event: PointerEvent<HTMLDivElement>) {
  if(drag.current?.id===event.pointerId){drag.current=null;setDraft(null);}
 }
 function moveByShot(event: KeyboardEvent<HTMLDivElement>) {
  if(disabled || !scenes.length || !['ArrowLeft','ArrowRight'].includes(event.key)) return;
  event.preventDefault();
  let scene: TimelineScene;
  if(event.key==='ArrowRight'){
   scene=scenes.find(s=>!validBounds || s.end>range.end)??scenes[scenes.length-1];
  }else{
   const index=scenes.findIndex(s=>s.start>=range.start);
   scene=scenes[index===-1?scenes.length-1:Math.max(0,index-1)];
  }
  if(event.shiftKey && validBounds) selectRange({start:Math.min(range.start,scene.start),end:Math.max(range.end,scene.end)});
  else pickScene(scene);
 }
 return <div className="selection-timeline">
  <div className="selection-scale">
   <span className="mono">{viewStart.toFixed(3)} – {viewEnd.toFixed(3)} 秒</span>
   <span id={helpId}>{scenes.length?'点击选镜头，拖动选区 · 方向键选镜头，Shift 扩选':'拖动选区'}{records.length?' · 点击结果标记回看':''}</span>
   <button type="button" className="ghost sm" disabled={!zoom && (disabled || !validBounds || zoomLength>=duration)}
    onClick={zoomSelection}>{zoom?'显示全片':'放大选区'}</button>
  </div>
  <div className="selection-range" role="group" aria-label="选区时间轴" aria-describedby={helpId}
   aria-disabled={disabled} tabIndex={!disabled && scenes.length?0:undefined}
   onKeyDown={moveByShot} onPointerDown={pointerDown} onPointerMove={e=>handlePointer(e,false)}
   onPointerUp={e=>handlePointer(e,true)} onPointerCancel={cancelDrag} onLostPointerCapture={cancelDrag}>
   {viewLength>0 && <>
    {shownEnd>shownStart && <span className="selection-highlight" style={{left:`${(shownStart-viewStart)/viewLength*100}%`,width:`${(shownEnd-shownStart)/viewLength*100}%`}}/>}
    <svg aria-hidden="true" viewBox={`0 0 ${viewLength} 1`} preserveAspectRatio="none"><path d={cutPath} vectorEffect="non-scaling-stroke"/></svg>
    {playhead>=viewStart && playhead<=viewEnd && <i className="selection-playhead" style={{left:`${(playhead-viewStart)/viewLength*100}%`}}/>}
   </>}
  </div>
  {viewLength>0 && <RecordLanes records={records} start={viewStart} end={viewEnd} onOpen={onOpenRecord}/>}
 </div>;
}
