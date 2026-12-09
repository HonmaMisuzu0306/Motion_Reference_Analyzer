import { useEffect, useState } from "react";
import { api } from "../services/api";
import { frameReviewTime, recordStatus, type SelectionRecord } from "./selection";
import { TransitionDetails } from "./TransitionDetails";
import { panelKey, PanelReview } from "./PanelReview";

export function SelectionDetail({
  record,
  onPlay,
  onClose,
  onSeek,
  onRetry,
  busy = false,
}: {
  record: SelectionRecord;
  onPlay: (start: number, end: number) => void | Promise<void>;
  onClose: () => void;
  onSeek?: (time: number) => void | Promise<void>;
  onRetry?: (record: SelectionRecord) => Promise<void>;
  busy?: boolean;
}) {
  const [shotIndex, setShotIndex] = useState(0);
  const [notice, setNotice] = useState("");
  const [working, setWorking] = useState(false);

  useEffect(() => {
    setShotIndex(0);
    setNotice("");
  }, [record.id]);

  async function action(operation: () => void | Promise<void>) {
    setWorking(true);
    setNotice("");
    try {
      await operation();
    } catch (err) {
      setNotice(String(err));
    } finally {
      setWorking(false);
    }
  }

  async function exportResult(format: "json" | "markdown") {
    await action(async () => {
      const value = await api.exportSelection(record.id, format);
      setNotice(`已导出：${value.path}`);
    });
  }

  const result = record.result;
  const frame = result.frame;
  const shots = result.shots ?? [];
  const shot = shots[shotIndex];
  const audio = result.audio;
  const completed = record.status === "done" || record.status === "completed_with_warnings";
  const disabled = busy || working || record.source_available === false;

  return (
    <div className="selection-detail">
      <button onClick={onClose}>返回镜头详情</button>
      <h3>
        {record.kind === "frame" ? "单帧记录" : "片段分析"} · {recordStatus[record.status]}
      </h3>

      {record.error && <p role="alert">{record.error}</p>}

      {onRetry && (
        <button disabled={disabled} onClick={() => void action(() => onRetry(record))}>
          重新分析为新记录
        </button>
      )}

      {notice && <p role="status">{notice}</p>}

      {record.source_available === false && (
        <p className="muted">
          源视频缺失或内容不匹配，截图和结果仍可查看；在项目页重新关联同一视频后可播放和重新分析。
        </p>
      )}

      {!completed && (
        <p role="status">
          {record.progress.message || "可新建分析记录重试；现有镜头结果保持保留"}
        </p>
      )}

      {completed && (
        <>
          <div className="selection-row">
            <button disabled={working} onClick={() => void exportResult("json")}>
              导出局部 JSON
            </button>
            <button disabled={working} onClick={() => void exportResult("markdown")}>
              导出局部 Markdown
            </button>
          </div>

          {frame && (
            <>
              <p>定格时间 {result.time.actual_time?.toFixed(3)} 秒</p>
              {onSeek && result.time.actual_time != null && (
                <button
                  disabled={disabled}
                  onClick={() => void action(() => onSeek(frameReviewTime(result.time.actual_time!)))}
                >
                  跳到源时间 {result.time.actual_time.toFixed(3)} 秒
                </button>
              )}
              <img
                className="selection-evidence"
                alt="已保存的精准定格帧"
                src={api.selectionAssetUrl(record.id, frame.image)}
              />
              {frame.analysis_error && <p role="alert">{frame.analysis_error}</p>}
            </>
          )}

          {shots.length > 0 && result.time.start != null && result.time.end != null && (
            <>
              <p>
                选区时间 {result.time.start.toFixed(3)} — {result.time.end.toFixed(3)} 秒 ·{" "}
                {shots.length} 个局部镜头
              </p>
              <button
                disabled={disabled}
                onClick={() => void action(() => onPlay(result.time.start!, result.time.end!))}
              >
                播放分析片段
              </button>
              {onSeek && (
                <button
                  disabled={disabled}
                  onClick={() => void action(() => onSeek(result.time.start!))}
                >
                  跳到源时间 {result.time.start.toFixed(3)} 秒
                </button>
              )}
            </>
          )}

          {result.scene_transitions
            ?.filter((event) => event.kind !== "flash")
            .map((event) => (
              <TransitionDetails
                key={`${event.kind}:${event.start}`}
                transition={event}
                onSeek={onSeek && !disabled ? (time) => void action(() => onSeek(time)) : undefined}
                onPlay={
                  !disabled
                    ? (start, end) => void action(() => onPlay(start, end))
                    : undefined
                }
              />
            ))}

          {!!result.panel_events?.length && (
            <section role="group" aria-label="局部换画区间">
              <h3>换画区间</h3>
              {result.panel_events.map((event) => (
                <PanelReview
                  key={panelKey(event)}
                  event={event}
                  onSeek={
                    onSeek && !disabled ? (time) => void action(() => onSeek(time)) : undefined
                  }
                  onPlay={
                    !disabled
                      ? (start, end) => void action(() => onPlay(start, end))
                      : undefined
                  }
                />
              ))}
            </section>
          )}

          {shots.length > 0 && (
            <>
              <label>
                局部镜头
                <select
                  aria-label="局部镜头"
                  value={shotIndex}
                  onChange={(e) => setShotIndex(Number(e.target.value))}
                >
                  {shots.map((item, idx) => (
                    <option value={idx} key={item.shot_id}>
                      {item.shot_id} · {item.time.start.toFixed(3)}–{item.time.end.toFixed(3)} 秒
                    </option>
                  ))}
                </select>
              </label>

              {shot && (
                <>
                  {shot.frames.map((name) => (
                    <img
                      key={name}
                      className="selection-evidence"
                      alt={`${shot.shot_id} 代表帧`}
                      src={api.selectionAssetUrl(record.id, `shots/${shot.shot_id}/${name}`)}
                    />
                  ))}
                  {shot.analysis_error && <p role="alert">{shot.analysis_error}</p>}
                </>
              )}

              {audio && (
                <section>
                  <h3>选区音频</h3>
                  {audio.message && <p>{audio.message}</p>}
                  {(audio.status === "ok" ||
                    audio.tempo_bpm != null ||
                    audio.beat_times.length > 0) && (
                    <p>
                      BPM（估计） {audio.tempo_bpm?.toFixed(1) ?? "不可用"} · 节拍{" "}
                      {audio.beat_times.length}
                    </p>
                  )}
                  <svg viewBox="0 0 400 60" aria-label="片段音频波形">
                    <polyline
                      fill="none"
                      stroke="#94badd"
                      points={audio.waveform
                        .map(
                          (point) =>
                            `${
                              ((point.time - result.time.start!) /
                                (result.time.end! - result.time.start!)) *
                              400
                            },${55 - point.rms * 50}`,
                        )
                        .join(" ")}
                    />
                  </svg>
                </section>
              )}
            </>
          )}

          {record.warnings.length > 0 && (
            <section>
              <h3>注意事项</h3>
              <ul>
                {record.warnings.map((warning, idx) => (
                  <li key={idx}>{warning}</li>
                ))}
              </ul>
            </section>
          )}
        </>
      )}
    </div>
  );
}
