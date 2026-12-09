import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type Dispatch,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
  type SetStateAction,
} from "react";
import {
  api,
  type AudioAnalysis,
  type BrowseScene,
  type Shot,
  type VideoInfo,
} from "../services/api";
import { RhythmPanel } from "../components/RhythmPanel";
import type { LayoutState } from "./layout";
import { PreviewPanel, type CaptureTime, type PlayRange, type PreviewHandle } from "./PreviewPanel";
import { SelectionControls } from "../selection/SelectionControls";
import { SelectionTimeline } from "../selection/SelectionTimeline";
import { extractCuts } from "../selection/cutEditing";
import { SelectionRecords, type useSelectionRecords } from "../selection/SelectionRecords";
import { SelectionDetail } from "../selection/SelectionDetail";
import { TransitionDetails } from "../selection/TransitionDetails";
import { panelKey, PanelReview } from "../selection/PanelReview";
import { frameReviewTime, type SelectionRecord, type SelectionRequest } from "../selection/selection";
import { Icon } from "../design/icons";
import { activityLabels, PurifyToolbar, usePurify } from "./PurifyToolbar";
import { ShotBrowser } from "./ShotBrowser";
import "./workbench.css";

const emptyIndex: BrowseScene[] = [];
type LayoutSize = "leftWidth" | "rightWidth" | "timelineHeight";
type PreviewMode = "video" | "storyboard";
type BrowseLibraryShot = { id: number; start: number; end: number };

function rangeKey({ start, end }: { start: number; end: number }) {
  return `${start}:${end}`;
}

function sameRange(a: { start: number; end: number }, b: { start: number; end: number }) {
  return Math.abs(a.start - b.start) <= 1e-3 && Math.abs(a.end - b.end) <= 1e-3;
}

const sizeLimits: Record<LayoutSize, [number, number]> = {
  leftWidth: [160, 480],
  rightWidth: [240, 600],
  timelineHeight: [120, 420],
};

function calcFrameCount(duration: number, fps?: number): number | null {
  if (!fps || !Number.isFinite(fps) || fps <= 0) return null;
  return Math.max(1, Math.round(duration * fps));
}

function isEditableTarget(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return (
    el.tagName === "INPUT" ||
    el.tagName === "TEXTAREA" ||
    el.tagName === "SELECT" ||
    el.isContentEditable
  );
}

interface WorkbenchProps {
  video: VideoInfo | null;
  source: string;
  shots: Shot[];
  selected: Shot | null;
  audio?: AudioAnalysis;
  busy: boolean;
  layout: LayoutState;
  setLayout: Dispatch<SetStateAction<LayoutState>>;
  onSelect: (shot: Shot) => void;
  onAnalyze: () => void;
  onShotsUpdated?: (shots: Shot[], notice?: string, warning?: string) => void;
  projectId?: number | null;
  onCurationProjectSaved?: () => void;
  onShotStarsUpdated?: (shots: Shot[]) => void;
  detail: (onSeek: (time: number) => void, onExportCurrentFrame?: () => void) => ReactNode;
  selections: ReturnType<typeof useSelectionRecords>;
  ensureProject: () => Promise<number>;
  onSelectionSubmit: (request: SelectionRequest) => Promise<void>;
  onExportClip?: (start: number, end: number, filenamePrefix?: string) => Promise<void> | void;
  onExportFrame?: (time: CaptureTime) => Promise<void> | void;
  onCopyRangeSummary?: (start: number, end: number) => Promise<void> | void;
  onScenesChange?: (scenes: BrowseScene[]) => void;
}

export function Workbench({
  video,
  source,
  shots,
  selected,
  audio,
  busy,
  layout,
  setLayout,
  onSelect,
  onAnalyze,
  onShotsUpdated,
  projectId,
  onCurationProjectSaved,
  onShotStarsUpdated,
  detail,
  selections,
  ensureProject,
  onSelectionSubmit,
  onExportClip,
  onExportFrame,
  onCopyRangeSummary,
  onScenesChange,
}: WorkbenchProps) {
  const [showRecords, setShowRecords] = useState(false);
  const [previewMode, setPreviewMode] = useState<PreviewMode>("video");
  const [loopPlayback, setLoopPlayback] = useState(false);

  useEffect(() => {
    if (selections.selected) setShowRecords(true);
  }, [selections.selected?.id]);

  const player = useRef<PreviewHandle>(null);
  const [playRange, setPlayRange] = useState<PlayRange | null>(null);
  const play = (start: number, end: number) => {
    setPreviewMode("video");
    setPlayRange((previous) => ({ start, end, sequence: (previous?.sequence ?? 0) + 1 }));
  };

  const [playhead, setPlayhead] = useState(0);
  const [seek, setSeek] = useState({ time: 0, sequence: 0 });
  const resize = useRef<{ key: LayoutSize; pointer: number; origin: number; size: number } | null>(
    null,
  );
  const [range, setRange] = useState(() => ({ start: 0, end: Math.min(video?.duration ?? 0, 5) }));
  const [loadedIndex, setIndex] = useState<{ source: string; scenes: BrowseScene[] } | null>(null);
  const [scanError, setScanError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const index = loadedIndex?.source === source ? loadedIndex.scenes : emptyIndex;
  const [preview, setPreview] = useState<BrowseScene | null>(null);
  const [inspected, setInspected] = useState<
    { source: string; cut: number } | { source: string; panel: string } | null
  >(null);
  const [cutHistory, setCutHistory] = useState<{ undo: number[][]; redo: number[][] }>({
    undo: [],
    redo: [],
  });
  const [cutBusy, setCutBusy] = useState(false);
  const [cutNotice, setCutNotice] = useState("");
  const [pickingForLibrary, setPickingForLibrary] = useState(false);
  const [purifySource, setPurifySource] = useState<string | null>(null);
  const [pickedRanges, setPickedRanges] = useState<string[]>([]);
  const [curating, setCurating] = useState(false);
  const [curationFeedback, setCurationFeedback] = useState<{ text: string; error?: boolean } | null>(null);
  const [browseLibraryShots, setBrowseLibraryShots] = useState<BrowseLibraryShot[]>([]);
  const browseStarsRevision = useRef(0);

  useEffect(() => {
    setCutHistory({ undo: [], redo: [] });
    setCutNotice("");
    setPreviewMode("video");
    setPickingForLibrary(false);
    setPurifySource(null);
    setPickedRanges([]);
    setBrowseLibraryShots([]);
    setCurationFeedback(null);
  }, [source]);

  useEffect(() => {
    if (selections.selected) setInspected(null);
  }, [selections.selected?.id]);

  const needsIndex = Boolean(source && video && !shots.length);

  useEffect(() => {
    if (!needsIndex || projectId == null) return;
    let current = true;
    const revision = browseStarsRevision.current;
    void api.getLibraryProject(projectId).then(({ shots }) => {
      if (current && revision === browseStarsRevision.current) {
        setBrowseLibraryShots(shots.filter((shot) => shot.starred).map((shot) => ({
          id: shot.id,
          start: shot.start_time,
          end: shot.end_time,
        })));
      }
    }).catch(() => {
      if (current && revision === browseStarsRevision.current) {
        setCurationFeedback({ text: "暂时无法读取镜头收录状态", error: true });
      }
    });
    return () => { current = false; };
  }, [source, needsIndex, projectId]);

  useEffect(() => {
    if (!curationFeedback || curationFeedback.error) return;
    const timer = setTimeout(() => setCurationFeedback(null), 5000);
    return () => clearTimeout(timer);
  }, [curationFeedback]);

  useEffect(() => {
    if (!needsIndex) return;
    let current = true;
    setScanError("");
    void api
      .sceneIndex(source)
      .then((result) => {
        if (current && result.video_source_id === source) {
          setIndex({ source, scenes: result.scenes });
        }
      })
      .catch((err) => {
        if (current) {
          setScanError(`分镜未完成，可继续手动选段。 ${String(err)}`);
        }
      });
    return () => {
      current = false;
    };
  }, [source, needsIndex, attempt]);

  const scenes = useMemo(
    () =>
      shots.length
        ? shots.map((shot) => ({
            shot_id: shot.shot_id,
            ...shot.time,
            transition_in: shot.provider_versions?.scene_transition_in,
            panel_events: shot.provider_versions?.panel_events,
          }))
        : index,
    [shots, index],
  );
  const purifying = purifySource !== null && purifySource === source;
  const purify = usePurify(source, scenes, purifying);
  const pickedScenes = scenes.filter((scene) => pickedRanges.includes(rangeKey(scene)));
  const browseLibraryShot = (scene: BrowseScene) =>
    browseLibraryShots.find((shot) => sameRange(shot, scene));

  function togglePicked(scene: BrowseScene) {
    const key = rangeKey(scene);
    setPickedRanges((current) =>
      current.includes(key) ? current.filter((item) => item !== key) : [...current, key],
    );
  }

  async function curateShots(ranges: BrowseScene[], starred: boolean, finishPicking = false) {
    if (busy || cutBusy || curating || !ranges.length) return;
    setCurating(true);
    setCurationFeedback(null);
    try {
      let count: number;
      if (shots.length) {
        let workingShots = shots;
        const keys = new Set(ranges.map(rangeKey));
        if (workingShots.some((shot) => keys.has(rangeKey(shot.time)) && shot.library_id == null)) {
          await api.saveProject();
          onCurationProjectSaved?.();
          const saved = await api.listShots();
          if (saved.video_source_id !== source) throw new Error("当前视频已切换，请重新选镜头");
          workingShots = saved.shots;
          onShotStarsUpdated?.(workingShots);
        }
        const ids = workingShots.flatMap((shot) =>
          keys.has(rangeKey(shot.time)) && shot.library_id != null ? [shot.library_id] : [],
        );
        if (ids.length !== keys.size) throw new Error("部分镜头尚未保存，请重试");
        const result = await api.batchStarLibraryShots(ids, starred);
        const updated = new Set(result.updated_ids);
        onShotStarsUpdated?.(workingShots
          .filter((shot) => shot.library_id != null && updated.has(shot.library_id))
          .map((shot) => ({ ...shot, starred: result.starred })),
        );
        count = updated.size;
      } else if (starred) {
        const result = await api.curateRangesToLibrary(source, ranges.map(({ start, end, shot_id }) => ({
          start, end, shot_id,
        })));
        browseStarsRevision.current++;
        setBrowseLibraryShots((current) => [
          ...current.filter((shot) => !ranges.some((scene) => sameRange(shot, scene))),
          ...ranges.map(({ start, end }, index) => ({ start, end, id: result.shot_ids[index] })),
        ]);
        onCurationProjectSaved?.();
        count = result.curated_count;
      } else {
        const ids = ranges.flatMap((scene) => {
          const shot = browseLibraryShot(scene);
          return shot ? [shot.id] : [];
        });
        const result = await api.batchStarLibraryShots(ids, false);
        const updated = new Set(result.updated_ids);
        browseStarsRevision.current++;
        setBrowseLibraryShots((current) => current.filter((shot) => !updated.has(shot.id)));
        count = updated.size;
      }
      if (count === 0) throw new Error("找不到所选镜头，请重新选择");
      setCurationFeedback({
        text: starred ? `已将 ${count} 个镜头导入参考库` : `已从参考库移出 ${count} 个镜头`,
      });
      if (finishPicking) {
        setPickingForLibrary(false);
        setPickedRanges([]);
      }
    } catch (err) {
      setCurationFeedback({ text: err instanceof Error ? err.message : String(err), error: true });
    } finally {
      setCurating(false);
    }
  }

  useEffect(() => {
    onScenesChange?.(scenes);
  }, [scenes, onScenesChange]);

  const transition =
    inspected?.source === source && "cut" in inspected
      ? scenes.find((scene) => scene.transition_in?.cut === inspected.cut)?.transition_in
      : undefined;

  const panel = useMemo(
    () =>
      inspected?.source === source && "panel" in inspected
        ? scenes
            .flatMap((scene) => scene.panel_events ?? [])
            .find((event) => panelKey(event) === inspected.panel)
        : undefined,
    [inspected, source, scenes],
  );

  const duration = needsIndex && index.length ? index[index.length - 1].end : (video?.duration ?? 0);

  useEffect(() => {
    const time = selected?.time.start ?? 0;
    setPlayhead(time);
    setPlayRange(null);
    setInspected(null);
    setSeek((s) => ({ time, sequence: s.sequence + 1 }));
  }, [source, selected?.library_id, selected?.shot_id]);

  const changeRange = (value: { start: number; end: number }) => {
    setRange(value);
    setPlayRange(null);
  };

  const seekPreview = (time: number) => {
    setPlayRange(null);
    setPlayhead(time);
    setSeek((s) => ({ time, sequence: s.sequence + 1 }));
  };

  const pick = (scene: BrowseScene, shot?: Shot) => {
    setInspected(null);
    changeRange({ start: scene.start, end: scene.end });
    selections.clear();
    seekPreview(scene.start);
    if (shot) {
      setPreview(null);
      onSelect(shot);
    } else {
      setPreview(scene);
    }
  };

  const openRecord = async (id: string) => {
    setInspected(null);
    const marker = selections.markers.find((item) => item.id === id);
    const record = await selections.choose(id);
    if (marker && record && record.source_available !== false) {
      if (marker.kind === "clip") {
        changeRange({ start: marker.start, end: marker.end });
      }
      seekPreview(marker.start);
    }
  };

  const retry = async (record: SelectionRecord) => {
    await api.verifySelectionSource(record.id);
    const pid = await ensureProject();
    let request = record.request;
    if (pid !== record.project_id) {
      throw new Error("当前项目已改变，请重新打开原记录再试");
    }
    if (request.kind === "frame") {
      const position = await api.framePosition(
        pid,
        request.frame.requested_time,
        request.frame.pts,
      );
      request = { kind: "frame", frame: position.frame, preview_token: position.preview_token };
    }
    await onSelectionSubmit(request);
  };

  const applyCutEdit = async (nextCuts: number[], mode: "push" | "undo" | "redo" = "push") => {
    if (!source || !scenes.length || busy || cutBusy) return;
    const previousCuts = extractCuts(scenes);
    setCutBusy(true);
    setCutNotice("");
    try {
      if (shots.length > 0) {
        const result = await api.editProjectCuts(source, nextCuts);
        const summary =
          result.preserved_tag_count > 0
            ? `已更新 ${result.recomputed_count} 个镜头，保留原有标签`
            : `已局部更新 ${result.recomputed_count} 个镜头`;
        onShotsUpdated?.(result.shots, summary, result.library_warning);
        setCutNotice(summary);
      } else {
        const result = await api.updateSceneIndex(source, nextCuts);
        setIndex({ source, scenes: result.scenes });
        if (preview) {
          const nextPreview =
            result.scenes.find((item) => playhead >= item.start && playhead < item.end) ??
            result.scenes[result.scenes.length - 1] ??
            null;
          setPreview(nextPreview);
        }
        setCutNotice(`已更新切点（共 ${result.scenes.length} 个镜头）`);
      }
      setInspected(null);
      setCutHistory((current) => {
        if (mode === "push") {
          return { undo: [...current.undo.slice(-29), previousCuts], redo: [] };
        }
        if (mode === "undo") {
          return {
            undo: current.undo.slice(0, -1),
            redo: [...current.redo.slice(-29), previousCuts],
          };
        }
        return {
          undo: [...current.undo.slice(-29), previousCuts],
          redo: current.redo.slice(0, -1),
        };
      });
    } catch (err) {
      setCutNotice(`切点更新失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setCutBusy(false);
    }
  };

  const undoCutEdit = () => {
    if (!cutHistory.undo.length) return;
    void applyCutEdit(cutHistory.undo[cutHistory.undo.length - 1], "undo");
  };

  const redoCutEdit = () => {
    if (!cutHistory.redo.length) return;
    void applyCutEdit(cutHistory.redo[cutHistory.redo.length - 1], "redo");
  };

  useEffect(() => {
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (isEditableTarget(event.target)) return;

      if ((event.ctrlKey || event.metaKey) && !event.altKey) {
        const key = event.key.toLowerCase();
        if (key === "z" && !event.shiftKey && cutHistory.undo.length > 0 && !busy && !cutBusy) {
          event.preventDefault();
          undoCutEdit();
        } else if (
          (key === "y" || (key === "z" && event.shiftKey)) &&
          cutHistory.redo.length > 0 &&
          !busy &&
          !cutBusy
        ) {
          event.preventDefault();
          redoCutEdit();
        }
        return;
      }

      if (event.ctrlKey || event.metaKey || event.altKey || !source) return;

      if (event.key === " " || event.code === "Space") {
        if (previewMode === "video") {
          event.preventDefault();
          player.current?.togglePlay();
        }
      } else if (event.key === ",") {
        if (previewMode === "video") {
          event.preventDefault();
          player.current?.stepFrame(-1);
        }
      } else if (event.key === ".") {
        if (previewMode === "video") {
          event.preventDefault();
          player.current?.stepFrame(1);
        }
      } else if (event.key.toLowerCase() === "l") {
        event.preventDefault();
        setLoopPlayback((current) => !current);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [cutHistory, busy, cutBusy, scenes, shots, source, playhead, previewMode]);

  const seekRecord = async (time: number) => {
    if (!selections.selected) return;
    await api.verifySelectionSource(selections.selected.id);
    setPreviewMode("video");
    seekPreview(time);
  };

  const playRecord = async (start: number, end: number) => {
    if (!selections.selected) return;
    await api.verifySelectionSource(selections.selected.id);
    play(start, end);
  };

  function splitter(key: LayoutSize, sign: number) {
    const [min, max] = sizeLimits[key];
    const coordinate = (event: PointerEvent) =>
      key === "timelineHeight" ? event.clientY : event.clientX;
    const clamp = (size: number) => Math.max(min, Math.min(max, size));
    return {
      onPointerDown: (event: PointerEvent<HTMLDivElement>) => {
        if (event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        resize.current = { key, pointer: event.pointerId, origin: coordinate(event), size: layout[key] };
      },
      onPointerMove: (event: PointerEvent<HTMLDivElement>) => {
        const drag = resize.current;
        if (!drag || drag.key !== key || drag.pointer !== event.pointerId) return;
        const size = clamp(drag.size + sign * (coordinate(event) - drag.origin));
        setLayout((current) => ({ ...current, [key]: size }));
      },
      onLostPointerCapture: (event: PointerEvent<HTMLDivElement>) => {
        if (resize.current?.pointer === event.pointerId) resize.current = null;
      },
      onKeyDown: (event: KeyboardEvent<HTMLDivElement>) => {
        const { key: arrow } = event;
        if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(arrow)) return;
        event.preventDefault();
        const step = arrow === "ArrowLeft" || arrow === "ArrowUp" ? -10 : 10;
        setLayout((current) => ({ ...current, [key]: clamp(current[key] + sign * step) }));
      },
    };
  }

  const activeLoopRange = useMemo(() => {
    if (Number.isFinite(range.start) && Number.isFinite(range.end) && range.end > range.start) {
      return range;
    }
    if (selected) {
      return { start: selected.time.start, end: selected.time.end };
    }
    if (preview) {
      return { start: preview.start, end: preview.end };
    }
    return null;
  }, [range, selected, preview]);

  const style = {
    "--left-width": `${layout.leftCollapsed ? 34 : layout.leftWidth}px`,
    "--right-width": `${layout.rightCollapsed ? 34 : layout.rightWidth}px`,
    "--timeline-height": `${layout.timelineHeight}px`,
  } as CSSProperties;

  const previewFrameCount = preview ? calcFrameCount(preview.duration, video?.fps) : null;
  const previewStarred = Boolean(preview && browseLibraryShot(preview));
  const curationBusy = busy || cutBusy || curating;

  return (
    <div className="mra-workbench" style={style}>
      {video && (
        <SelectionControls
          duration={duration}
          fps={video.fps}
          source={source}
          playhead={playhead}
          selected={selected ?? (preview ? { time: preview } : null)}
          range={range}
          onRangeChange={changeRange}
          scenes={scenes}
          busy={busy}
          ensureProject={ensureProject}
          captureTime={() => player.current?.captureTime() ?? Promise.resolve(playhead)}
          onSubmit={onSelectionSubmit}
          onPlay={play}
          onExportClip={onExportClip}
          onExportFrame={onExportFrame}
          onCopyRangeSummary={onCopyRangeSummary}
        />
      )}

      <div className="workbench-main">
        <aside
          aria-label="镜头浏览"
          className={`panel shot-browser ${layout.leftCollapsed ? "collapsed" : ""}`}
        >
          <div className="shot-browser-header">
            {layout.leftCollapsed ? (
              <button
                className="sm ghost icon-btn"
                title={showRecords ? "展开记录面板" : "展开镜头面板"}
                aria-label={showRecords ? "展开记录面板" : "展开镜头面板"}
                onClick={() => setLayout((current) => ({ ...current, leftCollapsed: false }))}
              >
                <Icon name={showRecords ? "frame" : "film"} size={14} />
              </button>
            ) : (
              <div className="segmented" role="group" aria-label="左侧面板内容">
                <button
                  className={`sm ${showRecords ? "" : "active"}`}
                  aria-pressed={!showRecords}
                  onClick={() => setShowRecords(false)}
                >
                  镜头 ({scenes.length})
                </button>
                <button
                  className={`sm ${showRecords ? "active" : ""}`}
                  aria-pressed={showRecords}
                  onClick={() => setShowRecords(true)}
                >
                  记录 ({selections.total})
                </button>
              </div>
            )}
          </div>

          {!layout.leftCollapsed &&
            (showRecords ? (
              <div className="panel-scroll">
                <SelectionRecords
                  items={selections.items}
                  total={selections.total}
                  selected={selections.selected?.id}
                  onSelect={openRecord}
                  onMore={() => void selections.more()}
                  error={selections.error}
                />
              </div>
            ) : (
              <ShotBrowser
                source={source}
                fps={video?.fps}
                scenes={scenes}
                shots={shots}
                selected={selected}
                preview={preview}
                error={scanError}
                onPick={pick}
                onRetry={() => setAttempt((value) => value + 1)}
              />
            ))}
        </aside>

        <div
          role="separator"
          aria-label="调整镜头面板宽度"
          tabIndex={0}
          className="splitter vertical"
          {...splitter("leftWidth", 1)}
        />

        <section className="panel preview-panel">
          <h2>
            <div className="segmented preview-mode-tabs" role="group" aria-label="预览视图切换">
              <button
                type="button"
                className={`sm ${previewMode === "video" ? "active" : ""}`}
                aria-pressed={previewMode === "video"}
                onClick={() => setPreviewMode("video")}
              >
                画面预览
              </button>
              <button
                type="button"
                className={`sm ${previewMode === "storyboard" ? "active" : ""}`}
                aria-pressed={previewMode === "storyboard"}
                onClick={() => setPreviewMode("storyboard")}
              >
                分镜墙
              </button>
            </div>
            <small>{video?.filename}</small>
            <span className="tc playhead-tc">{playhead.toFixed(3)} 秒</span>
          </h2>
          {curationFeedback && (
            <div
              className={`storyboard-feedback ${curationFeedback.error ? "is-error" : ""}`}
              role={curationFeedback.error ? "alert" : "status"}
            >
              {curationFeedback.text}
            </div>
          )}

          <PreviewPanel
            ref={player}
            source={source}
            fps={video?.fps}
            seekRequest={seek}
            onTimeChange={setPlayhead}
            playRange={playRange}
            onRangeExit={() => setPlayRange(null)}
            loopRange={activeLoopRange}
            loopPlayback={loopPlayback}
            onLoopPlaybackChange={setLoopPlayback}
            hidden={previewMode !== "video"}
          />

          {previewMode === "storyboard" && (
            <div className="storyboard-wall" role="region" aria-label="分镜卡片墙">
              {scenes.length > 0 ? (
                <>
                  <div className="storyboard-toolbar">
                    <button
                      type="button"
                      className={`sm ${pickingForLibrary ? "active" : ""}`}
                      aria-pressed={pickingForLibrary}
                      disabled={curationBusy}
                      onClick={() => {
                        setPurifySource(null);
                        setPickingForLibrary(!pickingForLibrary);
                        setPickedRanges([]);
                      }}
                    >
                      批量挑选入库
                    </button>
                    <button
                      type="button"
                      className={`sm ${purifying ? "active" : ""}`}
                      aria-pressed={purifying}
                      disabled={curationBusy}
                      onClick={() => {
                        setPickingForLibrary(false);
                        setPickedRanges([]);
                        setPurifySource(purifying ? null : source);
                      }}
                    >
                      素材提纯
                    </button>
                    {pickingForLibrary && (
                      <>
                        <button
                          type="button"
                          className="sm ghost"
                          disabled={curationBusy || !pickedScenes.length}
                          onClick={() => setPickedRanges([])}
                        >
                          清空已选
                        </button>
                        <button
                          type="button"
                          className="sm primary"
                          disabled={curationBusy || !pickedScenes.length}
                          onClick={() => void curateShots(pickedScenes, true, true)}
                        >
                          导入参考库（已选 {pickedScenes.length} 镜）
                        </button>
                      </>
                    )}
                  </div>
                  {purifying && (
                    <PurifyToolbar
                      purify={purify}
                      toolsBusy={curationBusy}
                      onCurate={(ranges) => void curateShots(ranges, true)}
                    />
                  )}
                  {purifying && !purify.visibleScenes.length && (
                    <p className="storyboard-feedback">没有符合当前筛选条件的镜头。</p>
                  )}
                  <div className="storyboard-grid">
                    {scenes.map((scene, index) => {
                      if (purifying && !purify.visibleIds.has(scene.shot_id)) return null;
                      const shot = shots[index];
                      const active = shot ? shot === selected : scene === preview;
                      const checked = pickedRanges.includes(rangeKey(scene));
                      const starred = shot ? Boolean(shot.starred) : Boolean(browseLibraryShot(scene));
                      const starLabel = starred ? "移出参考库" : "收入参考库";
                      const thumb = shot
                        ? shot.frames[0] &&
                          api.getFrameUrl(shot.shot_id, shot.frames[0], shot.library_id)
                        : api.sceneThumbnailUrl(source, scene);
                      const frameCount = calcFrameCount(scene.duration, video?.fps);
                      const seed = purifying ? purify.seedIds.indexOf(scene.shot_id) : -1;
                      const activity = purifying ? purify.activityById.get(scene.shot_id) : undefined;
                      const match = purifying ? purify.matchById.get(scene.shot_id) : undefined;
                      const previewCard = () => {
                        pick(scene, shot);
                        setPreviewMode("video");
                      };

                      return (
                        <div className="storyboard-tile" key={rangeKey(scene)}>
                          <button
                            type="button"
                            className={`storyboard-card ${seed >= 0 || checked ? "picked" : !purifying && !pickingForLibrary && active ? "active" : ""}`}
                            aria-pressed={purifying ? seed >= 0 : pickingForLibrary ? checked : active}
                            aria-disabled={purifying && !purify.canMatch ? true : undefined}
                            disabled={pickingForLibrary && curationBusy}
                            onClick={() => {
                              if (purifying) {
                                purify.toggleSeed(scene.shot_id);
                              } else if (pickingForLibrary) {
                                togglePicked(scene);
                              } else {
                                previewCard();
                              }
                            }}
                          >
                            <span className="storyboard-thumb">
                              {thumb ? (
                                <img src={thumb} alt={`${scene.shot_id} 缩略图`} loading="lazy" />
                              ) : (
                                <Icon name="film" size={22} />
                              )}
                              <em className="mono">
                                {frameCount != null ? `${frameCount}f` : `${scene.duration.toFixed(2)}s`}
                              </em>
                              {seed >= 0 && <span className="purify-seed">示例 {seed + 1}</span>}
                            </span>
                            <span className="storyboard-card-meta">
                              <strong className="mono">{scene.shot_id}</strong>
                              <small className="mono">
                                {scene.start.toFixed(2)} — {scene.end.toFixed(2)} 秒
                              </small>
                              {(activity || match !== undefined) && (
                                <span className="purify-badges">
                                  {activity && <span className={`purify-badge ${activity}`}>{activityLabels[activity]}</span>}
                                  {match !== undefined && <span className="purify-badge match">{match}% 匹配</span>}
                                </span>
                              )}
                            </span>
                          </button>
                          {purifying ? (
                            <button
                              type="button"
                              className="storyboard-star storyboard-preview"
                              aria-label={`预览 ${scene.shot_id}`}
                              title="预览镜头"
                              onClick={previewCard}
                            >
                              <Icon name="play" size={13} />
                            </button>
                          ) : pickingForLibrary ? (
                            <input
                              className="storyboard-check"
                              type="checkbox"
                              aria-label={`挑选 ${scene.shot_id}`}
                              checked={checked}
                              disabled={curationBusy}
                              onChange={() => togglePicked(scene)}
                            />
                          ) : (
                            <button
                              type="button"
                              className={`storyboard-star ${starred ? "is-starred" : ""}`}
                              aria-label={`${starLabel} ${scene.shot_id}`}
                              aria-pressed={starred}
                              title={starLabel}
                              disabled={curationBusy}
                              onClick={() => void curateShots([scene], !starred)}
                            >
                              {starred ? "★" : "☆"}
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </>
              ) : (
                <div className="empty-state">
                  <Icon name="film" size={28} />
                  <p>
                    {source
                      ? "暂无分镜卡片，请等待自动切分或点击顶部「分析全片」"
                      : "导入视频后可在此浏览全片分镜墙"}
                  </p>
                </div>
              )}
            </div>
          )}
        </section>

        <div
          role="separator"
          aria-label="调整详情面板宽度"
          tabIndex={0}
          className="splitter vertical"
          {...splitter("rightWidth", -1)}
        />

        <aside className={`panel inspector ${layout.rightCollapsed ? "collapsed" : ""}`}>
          <h2>
            <Icon name="layers" size={14} />
            <span className="panel-title">
              {selections.selected
                ? "局部分析详情"
                : panel
                  ? "换画详情"
                  : transition
                    ? "转场详情"
                    : "镜头笔记与收录"}
            </span>
          </h2>

          {!layout.rightCollapsed && (
            <div className="panel-scroll">
              {selections.selected ? (
                <SelectionDetail
                  key={selections.selected.id}
                  record={selections.selected}
                  onPlay={playRecord}
                  onSeek={seekRecord}
                  onRetry={retry}
                  busy={busy}
                  onClose={selections.clear}
                />
              ) : panel ? (
                <section className="selection-detail" aria-label="换画详情">
                  <PanelReview event={panel} onSeek={seekPreview} onPlay={play} />
                </section>
              ) : transition ? (
                <TransitionDetails transition={transition} onSeek={seekPreview} onPlay={play} />
              ) : !shots.length && preview ? (
                <section className="browse-inspector">
                  <header className="shot-detail-head">
                    <div>
                      <span className="eyebrow">镜头预览</span>
                      <h3 className="mono">{preview.shot_id}</h3>
                    </div>
                    <div className="shot-time">
                      <span className="tc">
                        {preview.start.toFixed(3)}s → {preview.end.toFixed(3)}s
                      </span>
                      <span className="chip accent mono">
                        {previewFrameCount != null
                          ? `${previewFrameCount} 帧 · ${preview.duration.toFixed(3)} 秒`
                          : `${preview.duration.toFixed(3)} 秒`}
                      </span>
                    </div>
                    <button
                      type="button"
                      className={`sm drawer-star-btn ${previewStarred ? "is-starred" : ""}`}
                      aria-pressed={previewStarred}
                      title={previewStarred ? "移出参考库" : "收入参考库"}
                      disabled={curationBusy}
                      onClick={() => void curateShots([preview], !previewStarred)}
                    >
                      <span aria-hidden="true">★</span>
                      <span>{previewStarred ? "已入参考库" : "收入参考库"}</span>
                    </button>
                  </header>
                  {(onCopyRangeSummary || onExportClip) && (
                    <div className="shot-quick-actions">
                      {onCopyRangeSummary && (
                        <button
                          type="button"
                          className="sm"
                          disabled={busy}
                          onClick={() => void onCopyRangeSummary(preview.start, preview.end)}
                        >
                          <Icon name="copy" size={13} />
                          复制此镜帧数摘要
                        </button>
                      )}
                      {onExportClip && (
                        <button
                          type="button"
                          className="sm"
                          disabled={busy || !source}
                          onClick={() =>
                            void onExportClip(preview.start, preview.end, preview.shot_id)
                          }
                        >
                          <Icon name="export" size={13} />
                          导出此镜 MP4
                        </button>
                      )}
                    </div>
                  )}
                  <img
                    alt={`${preview.shot_id} 分镜预览`}
                    src={api.sceneThumbnailUrl(source, preview)}
                  />
                </section>
              ) : (
                detail(
                  seekPreview,
                  onExportFrame
                    ? () => {
                        void (player.current?.captureTime() ?? Promise.resolve(playhead))
                          .then((captured) => onExportFrame(captured))
                          .catch(() => onExportFrame(playhead));
                      }
                    : undefined,
                )
              )}
            </div>
          )}
        </aside>
      </div>

      <div
        role="separator"
        aria-label="调整时间轴高度"
        tabIndex={0}
        className="splitter horizontal"
        {...splitter("timelineHeight", -1)}
      />

      <section className="panel timeline-panel" aria-label="工作台时间轴">
        {video ? (
          <RhythmPanel audio={audio} busy={busy} onAnalyze={onAnalyze}>
            <SelectionTimeline
              key={source}
              duration={duration}
              fps={video.fps}
              audio={audio}
              range={range}
              scenes={scenes}
              records={selections.markers}
              selectedScene={selected?.time ?? preview}
              playhead={playhead}
              seekRequest={seek}
              disabled={busy || cutBusy || !source}
              onSeek={source ? seekPreview : undefined}
              onRangeChange={changeRange}
              onOpenRecord={openRecord}
              onEditCuts={
                source && scenes.length ? (cuts) => void applyCutEdit(cuts, "push") : undefined
              }
              cutEditing={cutBusy}
              canUndoCut={cutHistory.undo.length > 0}
              canRedoCut={cutHistory.redo.length > 0}
              onUndoCut={undoCutEdit}
              onRedoCut={redoCutEdit}
              cutNotice={cutNotice}
              activePanel={panel && panelKey(panel)}
              onPickPanel={(event) => {
                selections.clear();
                changeRange({ start: event.start, end: event.end });
                seekPreview(frameReviewTime(event.start, event.end));
                setInspected({ source, panel: panelKey(event) });
                setLayout((value) =>
                  value.rightCollapsed ? { ...value, rightCollapsed: false } : value,
                );
              }}
              onPickTransition={(event) => {
                selections.clear();
                setInspected({ source, cut: event.cut });
                setLayout((value) =>
                  value.rightCollapsed ? { ...value, rightCollapsed: false } : value,
                );
              }}
              onPickScene={(item) => {
                const i = scenes.findIndex((scene) => scene === item);
                if (i >= 0) pick(scenes[i], shots[i]);
              }}
            />
          </RhythmPanel>
        ) : (
          <div className="empty-state">
            <Icon name="wave" size={26} />
            <p>
              <strong>镜头与音频时间轴</strong>
              <br />
              导入视频后可浏览和选段
            </p>
          </div>
        )}
      </section>
    </div>
  );
}
