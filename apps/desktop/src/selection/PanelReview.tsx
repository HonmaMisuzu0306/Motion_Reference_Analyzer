import type { PanelReplacement } from '../services/api';
import { frameReviewTime } from './selection';

export const panelKey = (event: PanelReplacement) => [event.start, event.end, ...event.region].join('/');

export function panelPosition({region: [x, y, w, h]}: PanelReplacement) {
  const cx = x + w / 2, cy = y + h / 2;
  if (cy < 1 / 3) return cx < 1 / 3 ? '左上' : cx > 2 / 3 ? '右上' : '上方';
  if (cy > 2 / 3) return cx < 1 / 3 ? '左下' : cx > 2 / 3 ? '右下' : '下方';
  return cx < 1 / 3 ? '左侧' : cx > 2 / 3 ? '右侧' : '中央';
}

export function PanelReview({event, onSeek, onPlay}: {
  event: PanelReplacement; onSeek?: (time: number) => void; onPlay?: (start: number, end: number) => void;
}) {
  const position = panelPosition(event);
  const [x, y, w, h] = event.region.map(n => Math.round(n * 100));
  const times = `[${event.start.toFixed(3)}, ${event.end.toFixed(3)}) 秒`;
  return <div className="panel-review">
    <p><strong>{position}画框</strong> · {times}</p>
    <p className="muted">左距 {x}%，顶距 {y}%，宽 {w}%，高 {h}%</p>
    <div className="selection-row">
      <button disabled={!onSeek} aria-label={`定位${position}画框 ${times}`}
        onClick={() => onSeek?.(frameReviewTime(event.start, event.end))}>定位换画</button>
      <button disabled={!onPlay} aria-label={`播放${position}画框 ${times}`}
        onClick={() => onPlay?.(event.start, event.end)}>播放换画区间</button>
    </div>
  </div>;
}

