import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { Icon } from "../design/icons";
import { api } from "../services/api";

export interface SeekRequest {
  time: number;
  sequence: number;
}

export interface PlayRange {
  start: number;
  end: number;
  sequence: number;
}

export type CaptureTime = number | { presentedTime: number };

export interface PreviewHandle {
  captureTime: () => Promise<CaptureTime>;
  togglePlay: () => void;
  stepFrame: (delta: number) => void;
}

export interface PreviewPanelProps {
  source: string;
  seekRequest: SeekRequest;
  onTimeChange: (time: number) => void;
  playRange?: PlayRange | null;
  onRangeExit?: () => void;
  fps?: number;
  loopRange?: { start: number; end: number } | null;
  loopPlayback?: boolean;
  onLoopPlaybackChange?: (enabled: boolean) => void;
  hidden?: boolean;
}

const SPEED_OPTIONS = [0.25, 0.5, 0.75, 1] as const;

export const PreviewPanel = forwardRef<PreviewHandle, PreviewPanelProps>(function PreviewPanel(
  {
    source,
    seekRequest,
    onTimeChange,
    playRange,
    onRangeExit,
    fps,
    loopRange,
    loopPlayback,
    onLoopPlaybackChange,
    hidden = false,
  },
  ref,
) {
  const player = useRef<HTMLVideoElement>(null);
  const presented = useRef<number | null>(null);
  const [error, setError] = useState("");
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [isPlaying, setIsPlaying] = useState(false);
  const [internalLoopPlayback, setInternalLoopPlayback] = useState(false);

  const loopEnabled = loopPlayback ?? internalLoopPlayback;
  const setLoopEnabled = (next: boolean) => {
    if (onLoopPlaybackChange) {
      onLoopPlaybackChange(next);
    } else {
      setInternalLoopPlayback(next);
    }
  };

  const range = useRef(playRange);
  const loopRangeRef = useRef(loopRange);
  const loopEnabledRef = useRef(loopEnabled);
  const playbackRateRef = useRef(playbackRate);
  const fpsRef = useRef(fps);
  const playingRef = useRef(false);
  const internalSeek = useRef<number | null>(null);
  const queuedSeek = useRef<{ from: number; to: number } | null>(null);
  const awaitingMetadataSeek = useRef(true);
  const waitingCaptures = useRef(new Set<(error?: Error) => void>());

  loopRangeRef.current = loopRange;
  loopEnabledRef.current = loopEnabled;
  playbackRateRef.current = playbackRate;
  fpsRef.current = fps;

  function finishCaptures(err?: Error) {
    for (const done of waitingCaptures.current) {
      done(err);
    }
    waitingCaptures.current.clear();
  }

  const exitCallback = useRef(onRangeExit);
  exitCallback.current = onRangeExit;

  function exitRange() {
    if (range.current) {
      range.current = null;
      exitCallback.current?.();
    }
  }

  function seekTo(video: HTMLVideoElement, time: number) {
    internalSeek.current = time;
    presented.current = null;
    video.currentTime = time;
  }

  useEffect(() => {
    range.current = playRange;
  }, [playRange]);

  const timeCallback = useRef(onTimeChange);
  timeCallback.current = onTimeChange;

  function applyPlaybackRate(rate: number) {
    setPlaybackRate(rate);
    playbackRateRef.current = rate;
    if (player.current) {
      player.current.playbackRate = rate;
    }
  }

  function stepFrameImpl(delta: number) {
    const video = player.current;
    if (!video) return;
    exitRange();
    playingRef.current = false;
    setIsPlaying(false);
    video.pause();
    const effectiveFps =
      fpsRef.current && Number.isFinite(fpsRef.current) && fpsRef.current > 0
        ? fpsRef.current
        : 24;
    const baseTime = presented.current ?? video.currentTime;
    const maxTime =
      Number.isFinite(video.duration) && video.duration > 0 ? video.duration : Infinity;
    const nextTime = Math.max(0, Math.min(maxTime, baseTime + delta / effectiveFps));
    queuedSeek.current = null;
    seekTo(video, nextTime);
    timeCallback.current(nextTime);
  }

  function togglePlayImpl() {
    const video = player.current;
    if (!video) return;
    if (!playingRef.current && video.paused) {
      const targetLoop = range.current ?? loopRangeRef.current;
      if (
        loopEnabledRef.current &&
        targetLoop &&
        targetLoop.end > targetLoop.start &&
        (video.currentTime < targetLoop.start || video.currentTime >= targetLoop.end)
      ) {
        seekTo(video, targetLoop.start);
        timeCallback.current(targetLoop.start);
      }
      video.playbackRate = playbackRateRef.current;
      playingRef.current = true;
      setIsPlaying(true);
      void video.play().catch((err) => {
        playingRef.current = false;
        setIsPlaying(false);
        setError(`无法播放：${String(err)}`);
      });
    } else {
      playingRef.current = false;
      setIsPlaying(false);
      video.pause();
    }
  }

  useImperativeHandle(
    ref,
    () => ({
      captureTime: async () => {
        const video = player.current;
        if (!video) throw new Error("尚无可读取的源视频");
        playingRef.current = false;
        setIsPlaying(false);
        video.pause();
        if (video.error) throw new Error("源视频解码失败，无法读取当前帧");
        if (video.readyState < 1 || awaitingMetadataSeek.current) {
          throw new Error("视频正在加载，请在预览就绪后重新取帧");
        }
        if (video.seeking || queuedSeek.current) {
          await new Promise<void>((resolve, reject) => {
            waitingCaptures.current.add((err) => (err ? reject(err) : resolve()));
          });
        }
        return presented.current === null
          ? video.currentTime
          : { presentedTime: presented.current };
      },
      togglePlay: () => {
        togglePlayImpl();
      },
      stepFrame: (delta: number) => {
        stepFrameImpl(delta);
      },
    }),
    [],
  );

  useEffect(() => {
    setError("");
    setIsPlaying(false);
    playingRef.current = false;
    presented.current = null;
    internalSeek.current = null;
    queuedSeek.current = null;
    return () => finishCaptures(new Error("源视频已切换，请重新取帧"));
  }, [source]);

  useEffect(() => {
    if (hidden && player.current && !player.current.paused) {
      playingRef.current = false;
      setIsPlaying(false);
      player.current.pause();
    }
  }, [hidden]);

  useEffect(() => {
    const video = player.current;
    awaitingMetadataSeek.current = !video || video.readyState < 1;
    if (!video || awaitingMetadataSeek.current) return;
    exitRange();
    playingRef.current = false;
    setIsPlaying(false);
    video.pause();
    // Let the decoder present intermediate frames while the pointer keeps moving.
    if (video.seeking) {
      queuedSeek.current = { from: video.currentTime, to: seekRequest.time };
    } else {
      queuedSeek.current = null;
      seekTo(video, seekRequest.time);
    }
    timeCallback.current(seekRequest.time);
  }, [seekRequest.sequence, seekRequest.time, source]);

  useEffect(() => {
    const video = player.current;
    if (video && playRange && video.readyState >= 1) {
      queuedSeek.current = null;
      range.current = playRange;
      video.pause();
      video.playbackRate = playbackRateRef.current;
      seekTo(video, playRange.start);
      playingRef.current = true;
      setIsPlaying(true);
      void video.play().catch((err) => {
        playingRef.current = false;
        setIsPlaying(false);
        setError(`片段无法播放：${String(err)}`);
      });
    }
  }, [playRange?.sequence, source]);

  function update(video: HTMLVideoElement, time: number, presentedFrame = false) {
    if (queuedSeek.current || video.seeking) return;
    if (presentedFrame) presented.current = time;

    if (range.current && time >= range.current.end) {
      if (loopEnabledRef.current && range.current.end > range.current.start) {
        const start = range.current.start;
        seekTo(video, start);
        timeCallback.current(start);
        video.playbackRate = playbackRateRef.current;
        playingRef.current = true;
        setIsPlaying(true);
        void video.play().catch(() => {});
        return;
      }
      const end = range.current.end;
      playingRef.current = false;
      setIsPlaying(false);
      video.pause();
      if (Math.abs(video.currentTime - end) > 0.00001) {
        seekTo(video, end);
      }
      timeCallback.current(end);
      exitRange();
      return;
    }

    const activeLoop = loopRangeRef.current;
    if (
      loopEnabledRef.current &&
      (playingRef.current || !video.paused) &&
      activeLoop &&
      activeLoop.end > activeLoop.start &&
      time >= activeLoop.end
    ) {
      seekTo(video, activeLoop.start);
      timeCallback.current(activeLoop.start);
      video.playbackRate = playbackRateRef.current;
      void video.play().catch(() => {});
      return;
    }

    timeCallback.current(time);
  }

  useEffect(() => {
    const video = player.current;
    if (!video || !video.requestVideoFrameCallback) return;
    let id: number;
    let cancelled = false;
    const frame = (_: number, metadata: VideoFrameCallbackMetadata) => {
      if (cancelled) return;
      update(video, metadata.mediaTime, true);
      id = video.requestVideoFrameCallback(frame);
    };
    id = video.requestVideoFrameCallback(frame);
    return () => {
      cancelled = true;
      video.cancelVideoFrameCallback(id);
    };
  }, [source]);

  const hasValidLoopRange = Boolean(loopRange && loopRange.end > loopRange.start);

  return (
    <div className="preview-body" style={hidden ? { display: "none" } : undefined}>
      {source ? (
        <>
          <div className="preview-stage">
            <video
              ref={player}
              key={source}
              controls
              preload="metadata"
              src={api.videoSourceUrl(source)}
              onLoadedMetadata={(e) => {
                const video = e.currentTarget;
                video.playbackRate = playbackRateRef.current;
                seekTo(video, playRange?.start ?? seekRequest.time);
                awaitingMetadataSeek.current = false;
                timeCallback.current(video.currentTime);
                if (playRange) {
                  playingRef.current = true;
                  setIsPlaying(true);
                  void video.play().catch((err) => {
                    playingRef.current = false;
                    setIsPlaying(false);
                    setError(String(err));
                  });
                }
              }}
              onSeeking={(e) => {
                presented.current = null;
                const time = e.currentTarget.currentTime;
                if (queuedSeek.current && Math.abs(time - queuedSeek.current.from) > 0.00001) {
                  queuedSeek.current = null;
                }
                if (
                  range.current &&
                  (internalSeek.current === null ||
                    Math.abs(time - internalSeek.current) > 0.00001) &&
                  (time < range.current.start || time >= range.current.end)
                ) {
                  exitRange();
                }
              }}
              onSeeked={(e) => {
                internalSeek.current = null;
                const next = queuedSeek.current?.to;
                queuedSeek.current = null;
                if (next !== undefined && Math.abs(e.currentTarget.currentTime - next) > 0.000001) {
                  seekTo(e.currentTarget, next);
                } else {
                  finishCaptures();
                }
              }}
              onPlay={(e) => {
                playingRef.current = true;
                setIsPlaying(true);
                e.currentTarget.playbackRate = playbackRateRef.current;
                if (range.current && e.currentTarget.currentTime >= range.current.end) {
                  exitRange();
                }
              }}
              onPause={() => {
                playingRef.current = false;
                setIsPlaying(false);
              }}
              onEnded={() => {
                playingRef.current = false;
                setIsPlaying(false);
              }}
              onTimeUpdate={(e) => update(e.currentTarget, e.currentTarget.currentTime)}
              onError={() => {
                queuedSeek.current = null;
                playingRef.current = false;
                setIsPlaying(false);
                finishCaptures(new Error("源视频解码失败，无法读取当前帧"));
                setError(
                  "源视频无法播放。请检查文件是否已移动、被替换，或编码是否受支持。可在项目页重新关联原视频。",
                );
              }}
            />
          </div>

          <div className="microscope-bar" role="toolbar" aria-label="拉片播放控制">
            <div className="microscope-group">
              <button
                type="button"
                className="sm"
                title="上一帧（快捷键 ,）"
                aria-label="上一帧"
                onClick={() => stepFrameImpl(-1)}
              >
                ◀ 上一帧
              </button>
              <button
                type="button"
                className="sm"
                title="播放或暂停（快捷键 Space）"
                aria-label={isPlaying ? "暂停" : "播放"}
                onClick={togglePlayImpl}
              >
                <Icon name={isPlaying ? "pause" : "play"} size={12} />
                {isPlaying ? "暂停" : "播放"}
              </button>
              <button
                type="button"
                className="sm"
                title="下一帧（快捷键 .）"
                aria-label="下一帧"
                onClick={() => stepFrameImpl(1)}
              >
                下一帧 ▶
              </button>
            </div>

            <div className="segmented speed-group" role="group" aria-label="播放倍速">
              {SPEED_OPTIONS.map((rate) => (
                <button
                  key={rate}
                  type="button"
                  className={`sm mono ${playbackRate === rate ? "active" : ""}`}
                  aria-pressed={playbackRate === rate}
                  onClick={() => applyPlaybackRate(rate)}
                >
                  {rate}x
                </button>
              ))}
            </div>

            <button
              type="button"
              className={`sm loop-btn ${loopEnabled ? "active" : ""}`}
              aria-pressed={loopEnabled}
              title={
                hasValidLoopRange
                  ? `循环播放当前选区 ${loopRange!.start.toFixed(2)}s — ${loopRange!.end.toFixed(
                      2,
                    )}s（快捷键 L）`
                  : "循环播放当前选区或镜头（快捷键 L）"
              }
              onClick={() => setLoopEnabled(!loopEnabled)}
            >
              <Icon name="repeat" size={12} />
              {loopEnabled ? "循环中" : "循环播放"}
            </button>
          </div>
        </>
      ) : (
        <div className="workbench-empty">
          <strong>参考视频预览</strong>
          <p>导入一段参考视频，逐帧拉片、自动分镜并收藏灵感切片</p>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
    </div>
  );
});
