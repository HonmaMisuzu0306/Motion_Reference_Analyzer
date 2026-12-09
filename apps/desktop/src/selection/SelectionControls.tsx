import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { Icon } from "../design/icons";
import { api } from "../services/api";
import type { CaptureTime } from "../workbench/PreviewPanel";
import { ToolbarMenu } from "../workbench/ToolbarMenu";
import { selectionModes, selectionToolbar, type SelectionMode } from "../workbench/toolbar";
import type { RangeTimelineProps } from "./SelectionTimeline";
import { clockTime } from "./TimelineTracks";
import { rangeError, type FramePosition, type SelectionRequest } from "./selection";
import "./selection.css";

type FrameAction = (typeof selectionToolbar.frame.primary)[number]["id"] | "locate";

const [setIn, setOut, playClip, saveClip] = selectionToolbar.clip.primary;
const [captureFrame, previousFrame, nextFrame, saveFrame] = selectionToolbar.frame.primary;

export function SelectionControls({
  source,
  fps,
  playhead,
  selected,
  busy,
  ensureProject,
  captureTime,
  onSubmit,
  onPlay,
  onExportClip,
  onCopyRangeSummary,
  onExportFrame,
  duration,
  range: { start, end },
  onRangeChange,
  scenes,
}: Pick<RangeTimelineProps, "duration" | "range" | "onRangeChange" | "scenes"> & {
  source: string;
  fps?: number;
  playhead: number;
  selected: { time: { start: number; end: number } } | null;
  busy: boolean;
  ensureProject: () => Promise<number>;
  captureTime: () => Promise<CaptureTime>;
  onSubmit: (request: SelectionRequest) => Promise<void>;
  onPlay: (start: number, end: number) => void;
  onExportClip?: (start: number, end: number) => Promise<void> | void;
  onCopyRangeSummary?: (start: number, end: number) => Promise<void> | void;
  onExportFrame?: (time: CaptureTime) => Promise<void> | void;
}) {
  const [mode, setMode] = useState<SelectionMode>("clip");
  const [draftTime, setDraftTime] = useState<string | null>(null);
  const [position, setPosition] = useState<FramePosition | null>(null);
  const [showFramePreview, setShowFramePreview] = useState(true);
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");
  const generation = useRef(0);
  const timeInput = useRef<HTMLInputElement>(null);

  useLayoutEffect(() => {
    setWorking(false);
    setDraftTime(null);
    setPosition(null);
    setShowFramePreview(true);
    setError("");
    return () => {
      generation.current++;
    };
  }, [source, duration]);

  const disabled = busy || working || !source;
  const invalid = rangeError(start, end, duration);
  const clipLength = end - start;
  const clipFrames =
    fps && Number.isFinite(fps) && fps > 0 && clipLength > 0
      ? Math.max(1, Math.round(clipLength * fps))
      : null;
  const covered = useMemo(
    () => scenes?.filter((scene) => scene.start < end && scene.end > start).length ?? 0,
    [scenes, start, end],
  );

  async function run(operation: (isCurrent: () => boolean) => Promise<void>) {
    if (disabled) return;
    const revision = ++generation.current;
    const isCurrent = () => revision === generation.current;
    setWorking(true);
    setError("");
    try {
      await operation(isCurrent);
    } catch (err) {
      if (isCurrent()) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (isCurrent()) {
        setWorking(false);
      }
    }
  }

  function operateFrame(action: FrameAction) {
    void run(async (isCurrent) => {
      let result = action === "capture" || action === "locate" ? null : position;
      let project: number | undefined;
      if (!result) {
        let time: CaptureTime;
        if (draftTime !== null && action !== "capture" && action !== "analyze") {
          time = Number(draftTime);
          if (!draftTime.trim() || !Number.isFinite(time) || time < 0 || time > duration) {
            throw new Error("请输入视频范围内的帧时间");
          }
        } else {
          time = await captureTime();
          if (!isCurrent()) return;
        }
        project = await ensureProject();
        if (!isCurrent()) return;
        result =
          typeof time === "number"
            ? await api.framePosition(project, time)
            : await api.framePosition(project, time.presentedTime, undefined, "presented");
        if (!isCurrent()) return;
      }
      if (action === "previous" || action === "next") {
        project ??= await ensureProject();
        if (!isCurrent()) return;
        const frame = result.frame;
        result = await api.framePosition(project, frame.actual_time, frame.pts, action);
        if (!isCurrent()) return;
      }
      setPosition(result);
      setDraftTime(null);
      if (action !== "analyze" || !position) {
        setShowFramePreview(true);
      }
      if (action === "analyze") {
        await onSubmit({
          kind: "frame",
          frame: result.frame,
          preview_token: result.preview_token,
        });
      }
    });
  }

  function exportCurrentFrame() {
    if (!onExportFrame) return;
    void run(async (isCurrent) => {
      let targetTime: CaptureTime;
      if (draftTime !== null) {
        const parsed = Number(draftTime);
        if (!draftTime.trim() || !Number.isFinite(parsed) || parsed < 0 || parsed > duration) {
          throw new Error("请输入视频范围内的帧时间");
        }
        targetTime = parsed;
      } else if (position) {
        targetTime = position.frame.actual_time;
      } else {
        targetTime = await captureTime();
        if (!isCurrent()) return;
      }
      await onExportFrame(targetTime);
    });
  }

  function commitFrameTime() {
    if (draftTime !== null) {
      operateFrame("locate");
    }
  }

  function submitClip() {
    void run(() => onSubmit({ kind: "clip", start, end }));
  }

  function exportSelectedClip() {
    if (!onExportClip) return;
    void run(async () => {
      await onExportClip(start, end);
    });
  }

  function copySelectedRangeSummary() {
    if (!onCopyRangeSummary) return;
    void run(async () => {
      await onCopyRangeSummary(start, end);
    });
  }

  return (
    <section className="selection-controls" aria-label="单帧与片段选择">
      <div
        className="selection-toolbar"
        onMouseDown={(event) => {
          if (
            draftTime !== null &&
            document.activeElement === timeInput.current &&
            event.target instanceof Element &&
            event.target.closest("button")
          ) {
            event.preventDefault();
          }
        }}
      >
        <div className="segmented selection-mode" role="group" aria-label="分析范围">
          {selectionModes.map((option) => (
            <button
              key={option}
              type="button"
              aria-pressed={mode === option}
              className={mode === option ? "active" : ""}
              disabled={working}
              onClick={() => {
                setMode(option);
                setError("");
              }}
            >
              {selectionToolbar[option].label}
            </button>
          ))}
        </div>

        {mode === "clip" ? (
          <>
            <div className="selection-range">
              <button
                type="button"
                disabled={disabled}
                title={setIn.hint}
                aria-label={setIn.hint}
                onClick={() => onRangeChange({ start: playhead, end })}
              >
                {setIn.label}
              </button>
              <input
                aria-label="入点（秒）"
                type="number"
                min={0}
                max={duration}
                step="0.001"
                value={Number.isNaN(start) ? "" : start}
                disabled={disabled}
                onChange={(event) =>
                  onRangeChange({ start: event.currentTarget.valueAsNumber, end })
                }
              />
              <span className="selection-arrow" aria-hidden="true">
                →
              </span>
              <input
                aria-label="出点（秒）"
                type="number"
                min={0}
                max={duration}
                step="0.001"
                value={Number.isNaN(end) ? "" : end}
                disabled={disabled}
                onChange={(event) =>
                  onRangeChange({ start, end: event.currentTarget.valueAsNumber })
                }
              />
              <button
                type="button"
                disabled={disabled}
                title={setOut.hint}
                aria-label={setOut.hint}
                onClick={() => onRangeChange({ start, end: playhead })}
              >
                {setOut.label}
              </button>
            </div>

            {!invalid && (
              <span className="selection-summary">
                {clipFrames != null ? `${clipFrames} 帧 · ` : ""}
                共 {clipLength.toFixed(2)} 秒{covered > 1 ? ` · 跨 ${covered} 个镜头` : ""}
              </span>
            )}
            {source && invalid && (
              <span className="selection-error" role="status">
                {invalid}
              </span>
            )}

            <div className="selection-actions">
              <button
                type="button"
                disabled={disabled || Boolean(invalid)}
                onClick={() => onPlay(start, end)}
              >
                <Icon name="play" size={13} />
                {playClip.label}
              </button>
              {onCopyRangeSummary && (
                <button
                  type="button"
                  disabled={disabled || Boolean(invalid)}
                  onClick={copySelectedRangeSummary}
                  title="复制当前选区的帧数与镜头摘要"
                >
                  <Icon name="copy" size={13} />
                  复制帧数
                </button>
              )}
              {onExportClip && (
                <button
                  type="button"
                  disabled={disabled || Boolean(invalid)}
                  onClick={exportSelectedClip}
                  title="导出当前选区为 MP4 片段"
                >
                  <Icon name="export" size={13} />
                  导出 MP4
                </button>
              )}
              <div className="selection-split">
                <button
                  type="button"
                  className="primary"
                  disabled={disabled || Boolean(invalid)}
                  onClick={submitClip}
                >
                  {saveClip.label}
                </button>
                <ToolbarMenu label="片段更多操作" className="selection-overflow" summary={<></>}>
                  {selectionToolbar.clip.overflow.map((action) => (
                    <button
                      key={action.id}
                      type="button"
                      disabled={disabled || !selected}
                      onClick={() => {
                        if (selected) {
                          onRangeChange({
                            start: selected.time.start,
                            end: selected.time.end,
                          });
                        }
                      }}
                    >
                      {action.label}
                    </button>
                  ))}
                </ToolbarMenu>
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="selection-frame-tools">
              <button
                type="button"
                disabled={disabled}
                onClick={() => operateFrame(captureFrame.id)}
              >
                {captureFrame.label}
              </button>
              <div className="selection-frame-navigation">
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => operateFrame(previousFrame.id)}
                >
                  {previousFrame.label}
                </button>
                <input
                  ref={timeInput}
                  aria-label="单帧时间（秒）"
                  title="秒，最多三位小数"
                  type="text"
                  inputMode="decimal"
                  value={draftTime ?? (position?.frame.actual_time ?? playhead).toFixed(3)}
                  disabled={busy || !source}
                  readOnly={working}
                  onChange={(event) => {
                    const time = event.currentTarget.value;
                    if (!/^\d*(?:\.\d{0,3})?$/.test(time)) return;
                    setDraftTime(time);
                    setPosition(null);
                    setError("");
                  }}
                  onBlur={commitFrameTime}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") {
                      event.preventDefault();
                      commitFrameTime();
                    }
                  }}
                />
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => operateFrame(nextFrame.id)}
                >
                  {nextFrame.label}
                </button>
              </div>
            </div>

            <div className="selection-actions">
              {onExportFrame && (
                <button
                  type="button"
                  disabled={disabled}
                  onClick={exportCurrentFrame}
                  title="导出当前单帧为高清 PNG 图片"
                >
                  <Icon name="export" size={13} />
                  导出 PNG
                </button>
              )}
              <button
                type="button"
                className="primary"
                disabled={disabled}
                onClick={() => operateFrame(saveFrame.id)}
              >
                {saveFrame.label}
              </button>
            </div>
          </>
        )}

        {!source && <span className="selection-summary">源视频缺失</span>}
      </div>

      {mode === "frame" && position && showFramePreview && (
        <div className="selection-frame">
          <img alt="锁定帧预览" src={api.previewUrl(position.preview_url)} />
          <span>
            已锁定帧 · <time>{clockTime(position.frame.actual_time)}</time> · 可保存为参考定格帧
          </span>
          <button
            type="button"
            className="ghost"
            aria-label="关闭单帧预览"
            title="关闭单帧预览"
            onClick={() => setShowFramePreview(false)}
          >
            <Icon name="x" size={14} />
          </button>
        </div>
      )}

      {error && (
        <p className="selection-error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
