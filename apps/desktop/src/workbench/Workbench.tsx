import { useEffect, useMemo, useRef, useState, type ReactNode, type CSSProperties } from 'react';
import { api, type BrowseScene, type VideoInfo, type Shot, type AudioAnalysis, type RhythmSummary } from '../services/api';
import { RhythmPanel } from '../components/RhythmPanel';
import { DEFAULT_LAYOUT,loadLayout,saveLayout } from './layout';
import { PreviewPanel, type PlayRange, type PreviewHandle } from './PreviewPanel';
import { SelectionControls } from '../selection/SelectionControls';
import { SelectionTimeline } from '../selection/SelectionTimeline';
import { SelectionRecords, type useSelectionRecords } from '../selection/SelectionRecords';
import { SelectionDetail } from '../selection/SelectionDetail';
import { TransitionDetails } from '../selection/TransitionDetails';
import { panelKey, PanelReview } from '../selection/PanelReview';
import { frameReviewTime } from '../selection/selection';
import type { SelectionRequest, SelectionRecord } from '../selection/selection';
import { Icon } from '../design/icons';
import { RegionTracker } from './RegionTracker';
import { ShotBrowser } from './ShotBrowser';
import './workbench.css';
const emptyIndex: BrowseScene[] = [];
export function Workbench({video,source,shots,selected,audio,summary,busy,onSelect,onAnalyze,detail,selections,ensureProject,onSelectionSubmit}:{video:VideoInfo|null;source:string;shots:Shot[];selected:Shot|null;audio?:AudioAnalysis;summary?:RhythmSummary;busy:boolean;onSelect:(shot:Shot)=>void;onAnalyze:()=>void;detail:(onSeek:(time:number)=>void)=>ReactNode;selections:ReturnType<typeof useSelectionRecords>;ensureProject:()=>Promise<number>;onSelectionSubmit:(request:SelectionRequest)=>Promise<void>}){
 const [showRecords,setShowRecords]=useState(false);
 useEffect(()=>{if(selections.selected)setShowRecords(true)},[selections.selected?.id]);
 const player=useRef<PreviewHandle>(null);const [playRange,setPlayRange]=useState<PlayRange|null>(null);
 const play=(start:number,end:number)=>setPlayRange(previous=>({start,end,sequence:(previous?.sequence??0)+1}));
 const [layout,setLayout]=useState(()=>loadLayout(localStorage));const [playhead,setPlayhead]=useState(0);const [seek,setSeek]=useState({time:0,sequence:0});
 const [range,setRange]=useState(()=>({start:0,end:Math.min(video?.duration??0,5)}));
 const [loadedIndex,setIndex]=useState<{source:string;scenes:BrowseScene[]}|null>(null),[scanError,setScanError]=useState(''),[attempt,setAttempt]=useState(0);
 const index=loadedIndex?.source===source?loadedIndex.scenes:emptyIndex;
 const [preview,setPreview]=useState<BrowseScene|null>(null);
 const [inspected,setInspected]=useState<{source:string;cut:number}|{source:string;panel:string}|null>(null);
 useEffect(()=>{if(selections.selected)setInspected(null)},[selections.selected?.id]);
 const needsIndex=Boolean(source&&video&&!shots.length);
 useEffect(()=>{
  if(!needsIndex)return;
  let current=true;
  setScanError('');
  void api.sceneIndex(source).then(result=>{
    if(current&&result.video_source_id===source)setIndex({source,scenes:result.scenes});
  }).catch(err=>{if(current)setScanError(`分镜未完成，可继续手动选段。 ${String(err)}`)});
  return ()=>{current=false};
 },[source,needsIndex,attempt]);
 const scenes=useMemo(()=>shots.length?shots.map(shot=>({shot_id:shot.shot_id,...shot.time,beat_sync:shot.rhythm?.beat_sync,
  transition_in:shot.provider_versions?.scene_transition_in,panel_events:shot.provider_versions?.panel_events})):index,[shots,index]);
 const transition=inspected?.source===source&&'cut' in inspected?scenes.find(scene=>scene.transition_in?.cut===inspected.cut)?.transition_in:undefined;
 const panel=useMemo(()=>inspected?.source===source&&'panel' in inspected
  ?scenes.flatMap(scene=>scene.panel_events??[]).find(event=>panelKey(event)===inspected.panel):undefined,[inspected,source,scenes]);
 const duration=needsIndex&&index.length?index[index.length-1].end:video?.duration??0;
 useEffect(()=>{saveLayout(localStorage,layout)},[layout]);
 useEffect(()=>{
  const time=selected?.time.start??0;
  setPlayhead(time);setPlayRange(null);setInspected(null);setSeek(s=>({time,sequence:s.sequence+1}));
 },[source,selected?.library_id,selected?.shot_id]);
 const changeRange=(value:{start:number;end:number})=>{setRange(value);setPlayRange(null)};
 const pick=(scene:BrowseScene,shot?:Shot)=>{
  setInspected(null);
  changeRange({start:scene.start,end:scene.end});selections.clear();seekPreview(scene.start);
  if(shot){setPreview(null);onSelect(shot)}else{setPreview(scene)}
 };
 const openRecord=async(id:string)=>{
  setInspected(null);
  const marker=selections.markers.find(item=>item.id===id);
  const record=await selections.choose(id);
  if(marker&&record&&record.source_available!==false){
   if(marker.kind==='clip')changeRange({start:marker.start,end:marker.end});
   seekPreview(marker.start);
  }
 };
 const retry=async(record:SelectionRecord)=>{
  await api.verifySelectionSource(record.id);const pid=await ensureProject();let request=record.request;
  if(pid!==record.project_id)throw new Error('当前项目已改变，请重新打开原记录再试');
  if(request.kind==='frame'){const position=await api.framePosition(pid,request.frame.requested_time,request.frame.pts);request={kind:'frame',frame:position.frame,preview_token:position.preview_token}}
  await onSelectionSubmit(request);
 };
 const seekPreview=(time:number)=>{setPlayRange(null);setPlayhead(time);setSeek(s=>({time,sequence:s.sequence+1}))};
 const seekRecord=async(time:number)=>{if(!selections.selected)return;await api.verifySelectionSource(selections.selected.id);seekPreview(time)};
 const playRecord=async(start:number,end:number)=>{if(!selections.selected)return;await api.verifySelectionSource(selections.selected.id);play(start,end)};
 function splitter(key:'leftWidth'|'rightWidth'|'timelineHeight',sign:number){return {onPointerDown:(e:React.PointerEvent)=>{e.currentTarget.setPointerCapture(e.pointerId);const origin=key==='timelineHeight'?e.clientY:e.clientX;const initial=layout[key];const move=(event:PointerEvent)=>setLayout(prev=>({...prev,[key]:Math.max(key==='timelineHeight'?120:key==='rightWidth'?240:160,Math.min(key==='timelineHeight'?420:key==='rightWidth'?600:480,initial+sign*((key==='timelineHeight'?event.clientY:event.clientX)-origin)))}));const up=()=>{window.removeEventListener('pointermove',move);window.removeEventListener('pointerup',up)};window.addEventListener('pointermove',move);window.addEventListener('pointerup',up)},onKeyDown:(e:React.KeyboardEvent)=>{if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();setLayout(prev=>({...prev,[key]:Math.max(key==='timelineHeight'?120:key==='rightWidth'?240:160,Math.min(key==='timelineHeight'?420:key==='rightWidth'?600:480,prev[key]+sign*(e.key==='ArrowLeft'||e.key==='ArrowUp'?-10:10)))}))}}}}
 const style={'--left-width':`${layout.leftCollapsed?34:layout.leftWidth}px`,'--right-width':`${layout.rightCollapsed?34:layout.rightWidth}px`,'--timeline-height':`${layout.timelineHeight}px`} as CSSProperties;
 return <div className="mra-workbench" style={style}><div className="workspace-options">
  <div className="segmented" role="group" aria-label="左侧面板内容"><button className={`sm ${!showRecords?'active':''}`} onClick={()=>setShowRecords(false)}><Icon name="film" size={14}/>镜头 ({scenes.length})</button><button className={`sm ${showRecords?'active':''}`} onClick={()=>setShowRecords(true)}><Icon name="frame" size={14}/>局部记录 ({selections.total})</button></div>
  <span className="toolbar-spacer"/>
  <button className={`sm ghost ${layout.leftCollapsed?'':'on'}`} title="显示/隐藏镜头面板" onClick={()=>setLayout(v=>({...v,leftCollapsed:!v.leftCollapsed}))}><Icon name="panelLeft" size={14}/>镜头面板</button>
  <button className={`sm ghost ${layout.rightCollapsed?'':'on'}`} title="显示/隐藏详情面板" onClick={()=>setLayout(v=>({...v,rightCollapsed:!v.rightCollapsed}))}><Icon name="panelRight" size={14}/>详情面板</button>
  <button className="sm ghost" onClick={()=>setLayout({...DEFAULT_LAYOUT})}><Icon name="reset" size={14}/>恢复布局</button>
 </div>
 {video&&<SelectionControls duration={duration} source={source} playhead={playhead} selected={selected??(preview?{time:preview}:null)}
   range={range} onRangeChange={changeRange} scenes={scenes}
   busy={busy} ensureProject={ensureProject} captureTime={()=>player.current?.captureTime()??Promise.resolve(playhead)} onSubmit={onSelectionSubmit} onPlay={play}/>}
 <div className="workbench-main"><aside aria-label="镜头浏览" className={`panel shot-browser ${layout.leftCollapsed?'collapsed':''}`}>
  <h2><Icon name={showRecords?'frame':'film'} size={14}/><span className="panel-title">{showRecords?'局部记录':'镜头'}</span> <small>{showRecords?selections.total:scenes.length}</small></h2>
  {!layout.leftCollapsed&&(showRecords?<div className="panel-scroll"><SelectionRecords items={selections.items} total={selections.total} selected={selections.selected?.id}
     onSelect={openRecord} onMore={()=>void selections.more()} error={selections.error}/></div>
   :<ShotBrowser source={source} scenes={scenes} shots={shots} selected={selected} preview={preview} error={scanError}
     onPick={pick} onRetry={()=>setAttempt(value=>value+1)}/>)}</aside>
 <div role="separator" aria-label="调整镜头面板宽度" tabIndex={0} className="splitter vertical" {...splitter('leftWidth',1)}/>
 <section className="panel preview-panel"><h2><Icon name="play" size={13}/><span className="panel-title">预览</span> <small>{video?.filename}</small><span className="tc playhead-tc">{playhead.toFixed(3)} 秒</span></h2><PreviewPanel ref={player} source={source} seekRequest={seek} onTimeChange={setPlayhead} playRange={playRange} onRangeExit={()=>setPlayRange(null)}/></section>
 <div role="separator" aria-label="调整详情面板宽度" tabIndex={0} className="splitter vertical" {...splitter('rightWidth',-1)}/>
 <aside className={`panel inspector ${layout.rightCollapsed?'collapsed':''}`}><h2><Icon name="layers" size={14}/><span className="panel-title">{selections.selected?'局部分析详情':panel?'换画详情':transition?'转场详情':'镜头详情'}</span></h2>
  {!layout.rightCollapsed&&<div className="panel-scroll">{selections.selected?<SelectionDetail key={selections.selected.id} record={selections.selected} onPlay={playRecord} onSeek={seekRecord} onRetry={retry} busy={busy} onClose={selections.clear}/>
   :panel?<section className="selection-detail" aria-label="换画详情"><PanelReview event={panel} onSeek={seekPreview} onPlay={play}/></section>
   :transition?<TransitionDetails transition={transition} onSeek={seekPreview} onPlay={play}/>
   :!shots.length&&preview?<section className="browse-inspector"><h3 className="mono">{preview.shot_id}</h3>
     <img alt={`${preview.shot_id} 分镜预览`} src={api.sceneThumbnailUrl(source,preview)}/>
     <p className="muted">{preview.start.toFixed(3)} — {preview.end.toFixed(3)} 秒 · 待分析</p></section>
   :<>{selected&&<RegionTracker shotId={selected.shot_id} libraryId={selected.library_id} source={source} start={selected.time.start} end={selected.time.end} playhead={playhead}/>}{detail(seekPreview)}</>}</div>}</aside></div>
 <div role="separator" aria-label="调整时间轴高度" tabIndex={0} className="splitter horizontal" {...splitter('timelineHeight',-1)}/>
 <section className="panel timeline-panel" aria-label="工作台时间轴">{video?<RhythmPanel audio={audio} summary={summary} busy={busy} onAnalyze={onAnalyze}>
   <SelectionTimeline key={source} duration={duration} fps={video.fps} audio={audio} range={range} scenes={scenes} records={selections.markers}
     selectedScene={selected?.time??preview}
     playhead={playhead} seekRequest={seek} disabled={busy||!source} onSeek={source?seekPreview:undefined}
     onRangeChange={changeRange} onOpenRecord={openRecord}
     activePanel={panel&&panelKey(panel)} onPickPanel={event=>{selections.clear();changeRange({start:event.start,end:event.end});seekPreview(frameReviewTime(event.start,event.end));setInspected({source,panel:panelKey(event)});setLayout(value=>value.rightCollapsed?{...value,rightCollapsed:false}:value)}}
     onPickTransition={event=>{selections.clear();setInspected({source,cut:event.cut});setLayout(value=>value.rightCollapsed?{...value,rightCollapsed:false}:value)}}
     onPickScene={item=>{const i=scenes.findIndex(scene=>scene===item);if(i>=0)pick(scenes[i],shots[i])}}/>
 </RhythmPanel>:<div className="empty-state"><Icon name="wave" size={26}/><p><strong>镜头与音频时间轴</strong><br/>导入视频后可浏览和选段</p></div>}</section></div>
}
