import type { AudioAnalysis, PanelReplacement, SceneTemporalEvent, Shot, TextRegion } from '../services/api';
export interface FrameIdentity {source_hash:string;stream_index:number;pts:number;time_base_num:number;time_base_den:number;video_origin:number;requested_time:number;actual_time:number}
export interface FramePosition {frame:FrameIdentity;preview_token:string;preview_url:string}
export type SelectionRequest = {kind:'frame';frame:FrameIdentity;preview_token:string}|{kind:'clip';start:number;end:number;measurement?:'opacity_blend'};
export interface SelectionResult {
 schema_version:number;kind:'frame'|'clip';source_hash:string;time:Partial<FrameIdentity>&{start?:number;end?:number;duration?:number};warnings:string[];
 frame?:{image:string;observations:Record<string,unknown>;typography:Record<string,unknown>;visual_effects:unknown[];ae_hypothesis:Record<string,unknown>;ae_recipe:Record<string,unknown>;text_regions:TextRegion[];analysis_error:string};
 shots?:Shot[];audio?:AudioAnalysis;versions?:Record<string,unknown>;scene_transitions?:SceneTemporalEvent[];panel_events?:PanelReplacement[];
 opacity_blend?:{method:string;sample_count:number;color_advice?:string;keyframes:{source_time:number;frame_end?:number;opacity_percent:number}[]};
 measurement?:'opacity_blend';measurement_message?:string;
}
export interface SelectionRecord {id:string;project_id:number;kind:'frame'|'clip';status:'preparing'|'running'|'done'|'completed_with_warnings'|'error'|'interrupted';request:SelectionRequest;result:SelectionResult;progress:{stage?:string;completed?:number;total?:number;message?:string};error:string;warnings:string[];created_at:string;source_available?:boolean}
export function rangeError(start:number,end:number,duration:number):string {
  if (![start, end, duration].every(Number.isFinite)) return '请输入有效时间';
  if (start < 0 || end > duration) return '入点和出点必须在视频范围内';
  if (start >= end) return '出点必须晚于入点';
  if (end - start > 60) return '选区不能超过 60 秒';
  return '';
}
export function frameReviewTime(sourceTime:number, frameEnd?:number):number {
 // Jump inside a known presentation interval. For older records choose the first
 // microsecond on or after the PTS so browser truncation cannot select its predecessor.
 if(frameEnd!=null&&frameEnd>sourceTime)return sourceTime+Math.min(.0001,(frameEnd-sourceTime)/2);
 const micros=sourceTime*1e6;
 return Number.isInteger(micros)?sourceTime:(Math.ceil(micros)+.125)/1e6;
}
export const activeRecord=(r:SelectionRecord)=>r.status==='preparing'||r.status==='running';
export const recordStatus={preparing:'准备中',running:'分析中',done:'已完成',completed_with_warnings:'部分完成',error:'失败',interrupted:'已中断'};
