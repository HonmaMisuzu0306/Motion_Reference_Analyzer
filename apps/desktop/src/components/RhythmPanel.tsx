import type { ReactNode } from "react";
import type { AudioAnalysis } from "../services/api";
import "./RhythmPanel.css";

const audioLabels: Record<AudioAnalysis["status"], string> = {
  pending: "未分析音频", ok: "音频已分析", no_audio: "视频无音轨",
  silent: "静音音轨", insufficient: "节拍不足", error: "音频分析失败",
};

export function RhythmPanel({audio, busy, onAnalyze, children}: {
  audio?: AudioAnalysis; busy: boolean; onAnalyze: () => void; children: ReactNode;
}) {
  const status = audio?.status ?? "pending";
  const showBeatStats = audio && (status === "ok" || audio.tempo_bpm != null || audio.beat_times.length > 0);
  return <section className="rhythm-panel card" aria-label="时间轴与音频分析">
    <div className="rhythm-header">
      <div className="rhythm-title"><h2>时间轴</h2>
        <p role="status" className={`chip ${status === "ok" ? "green" : status === "error" ? "red" : ""}`}>
          {audioLabels[status]}{audio?.cache_hit ? " · 已使用缓存" : ""}
        </p>
      </div>
      {showBeatStats && <div className="rhythm-stats">
        <div><strong>{audio.tempo_bpm?.toFixed(1) ?? "—"}</strong><span>BPM（估计）</span></div>
        <div><strong>{audio.beat_times.length}</strong><span>节拍</span></div>
      </div>}
      <button type="button" className="sm" disabled={busy} onClick={onAnalyze}>
        {status === "error" ? "重试音频分析" : status === "pending" ? "分析音频" : "重新分析音频"}
      </button>
    </div>
    {audio?.message && <p className={audio.status === "error" ? "rhythm-error" : "rhythm-note"}>{audio.message}</p>}
    {children}
    {!!audio?.beat_times.length && <p className="rhythm-legend"><span>估计节拍</span></p>}
  </section>;
}
