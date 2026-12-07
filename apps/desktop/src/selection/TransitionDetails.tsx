import type { SceneTransition } from '../services/api';
import { frameReviewTime } from './selection';

export function TransitionDetails({transition,onSeek,onPlay}:{
  transition:SceneTransition;onSeek?:(time:number)=>void;onPlay?:(start:number,end:number)=>void;
}) {
  return <section className="selection-detail" aria-label="转场详情">
    <h3>转场</h3>
    <p>源区间 [{transition.start.toFixed(3)}, {transition.end.toFixed(3)}) 秒 · 时长 {(transition.end - transition.start).toFixed(3)} 秒</p>
    <div className="selection-row">
      {onSeek?<button onClick={()=>onSeek(frameReviewTime(transition.cut))} aria-label={`回看切点 ${transition.cut.toFixed(3)} 秒`}>切点 {transition.cut.toFixed(3)} 秒</button>
        :<span>切点 {transition.cut.toFixed(3)} 秒</span>}
      {onPlay&&<button onClick={()=>onPlay(transition.start,transition.end)}>播放转场选区</button>}
    </div>
  </section>;
}
