import type { ReactNode } from "react";
import type { AudioAnalysis, CutRhythm, RhythmSummary } from "../services/api";
import "./RhythmPanel.css";

const audioLabels: Record<AudioAnalysis["status"], string> = {
  pending: "尚未分析音频", ok: "节奏分析完成", no_audio: "视频无音轨",
  silent: "静音音轨", insufficient: "节拍不足", error: "音频分析失败",
};

export function CutRhythmView({ rhythm }: { rhythm?: CutRhythm }) {
  if (!rhythm || rhythm.status === "not_analyzed") return <p>尚未分析切镜节奏。</p>;
  if (rhythm.status === "not_cut") return <p>首镜头起点，不计为切镜。</p>;
  return <div className="cut-rhythm">
    {rhythm.message && <p className="rhythm-error">{rhythm.message}</p>}
    <p><strong>切镜时间：</strong>{rhythm.cut_time?.toFixed(3)}s</p>
    {rhythm.delta_ms == null ? <p>没有可用节拍，无法判断同步。</p> : <>
      <p><strong>最近节拍：</strong>{rhythm.nearest_beat?.toFixed(3)}s</p>
      <p><strong>切镜偏差：</strong>{rhythm.delta_ms >= 0 ? "+" : ""}{rhythm.delta_ms.toFixed(1)}ms
        <span className={`rhythm-badge ${rhythm.beat_sync ? "sync" : "off"}`}>{rhythm.beat_sync ? "同步" : "偏离节拍"}</span></p>
      <p>正值表示晚于节拍，负值表示早于节拍；容差 ±{rhythm.tolerance_ms}ms。</p>
    </>}
    {rhythm.nearest_onset != null && <p>最近瞬态：{rhythm.nearest_onset.toFixed(3)}s（{rhythm.onset_delta_ms?.toFixed(1)}ms）</p>}
  </div>;
}

export function RhythmPanel({audio, summary, busy, onAnalyze, children}: {
  audio?: AudioAnalysis; summary?: RhythmSummary; busy: boolean; onAnalyze: () => void; children: ReactNode;
}) {
  return <section className="rhythm-panel card" aria-label="音频节奏分析">
    <div className="rhythm-header">
      <div className="rhythm-title"><h2>时间轴</h2>
        <p role="status" className={`chip ${audio?.status === "ok" ? "green" : audio?.status === "error" ? "red" : ""}`}>
          {audioLabels[audio?.status ?? "pending"]}{audio?.cache_hit ? " · 已使用缓存" : ""}
        </p>
      </div>
      {(audio || summary) && <div className="rhythm-stats">
        <div><strong>{audio?.tempo_bpm?.toFixed(1) ?? "—"}</strong><span>BPM（估计）</span></div>
        <div><strong>{audio?.beat_times.length ?? 0}<i>/</i>{audio?.onset_times.length ?? 0}</strong><span>节拍 / 瞬态</span></div>
        <div className="accent"><strong>{summary?.sync_ratio == null ? "—" : `${(summary.sync_ratio * 100).toFixed(0)}%`}</strong><span>切镜同步率 · ±{summary?.tolerance_ms ?? 80}ms</span></div>
        <div><strong>{summary?.synced_cut_count ?? 0}<i>/</i>{summary?.measured_cut_count ?? 0}</strong><span>同步 / 可判断 · 共{summary?.cut_count ?? 0}次切镜</span></div>
      </div>}
      <button type="button" className="sm" disabled={busy} onClick={onAnalyze}>{audio?.status === "error" ? "重试音频分析" : !audio || audio.status === "pending" ? "分析音频" : "重新分析音频"}</button>
    </div>
    {audio?.message && <p className={audio.status === "error" ? "rhythm-error" : "rhythm-note"}>{audio.message}</p>}
    {!!summary?.excluded_shot_count && <p role="alert" className="rhythm-error">{summary.excluded_shot_count} 条旧镜头的时间原点未经确认，未参与节奏统计；请重新分析视频。</p>}
    {children}
    {audio && <p className="rhythm-legend">
      <span className="lg beat">估计节拍</span><span className="lg onset">瞬态</span><span className="lg sync">切镜同步</span>
      <span className="lg off">偏离节拍</span><span className="lg unknown">不可判断 / 首镜头</span>
    </p>}
  </section>;
}
