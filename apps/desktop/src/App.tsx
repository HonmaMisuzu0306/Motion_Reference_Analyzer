import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { initializeRuntime, pollBackend, type BackendStatus } from "./services/runtime";
import {
  api,
  type AnalysisProgress,
  type AudioAnalysis,
  type BrowseScene,
  type ProjectStatus,
  type Shot,
  type StageProgress,
  type VideoInfo,
} from "./services/api";
import { LibraryView, QUICK_TAGS } from "./components/LibraryView";
import { Workbench } from "./workbench/Workbench";
import type { CaptureTime } from "./workbench/PreviewPanel";
import { ToolbarMenu } from "./workbench/ToolbarMenu";
import { DEFAULT_LAYOUT, loadLayout, saveLayout } from "./workbench/layout";
import { Icon, MraMark, type IconName } from "./design/icons";
import { ProjectsPage } from "./management/ProjectsPage";
import { SettingsPage } from "./management/SettingsPage";
import { useSelectionRecords } from "./selection/SelectionRecords";
import type { SelectionRequest } from "./selection/selection";
import {
  copyTextToClipboard,
  coveredSummaryScenes,
  formatFullFrameSummary,
  formatRangeFrameSummary,
  formatTimecode,
  frameCountForDuration,
} from "./selection/frameSummary";
import "./management/management.css";
import "./App.css";

type AnalysisStatus = ProjectStatus["status"];
type NavView = "projects" | "analysis" | "library" | "settings";

interface NoticeState {
  text: string;
  revealPath?: string;
}

function shotKey(shot: Shot): string {
  return shot.library_id == null ? shot.shot_id : `${shot.shot_id}:${shot.library_id}`;
}

const STATUS_LABELS: Record<string, string> = {
  idle: "空闲",
  imported: "已导入视频",
  processing: "分析中",
  preparing: "准备分析",
  scene_detect: "正在分镜",
  extract_frames: "正在提取代表帧",
  audio_analysis: "正在分析音频",
  saving: "正在保存结果",
  done: "分析完成",
  completed_with_warnings: "分析完成（含提示）",
  error: "发生错误",
};

const STAGE_ORDER = [
  "preparing",
  "scene_detect",
  "extract_frames",
  "audio_analysis",
  "saving",
];

const STAGE_LABELS: Record<string, string> = {
  preparing: "准备",
  scene_detect: "镜头检测",
  extract_frames: "代表帧提取",
  audio_analysis: "音频波形与节拍",
  saving: "保存结果",
};

function formatElapsed(seconds: number): string {
  const m = Math.floor(seconds / 60)
    .toString()
    .padStart(2, "0");
  const s = (seconds % 60).toString().padStart(2, "0");
  return `${m}:${s}`;
}

function useElapsed(progress: AnalysisProgress | null): number {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const update = () => {
      if (!progress?.started_at) {
        setElapsed(0);
        return;
      }
      const startMs = progress.started_at * 1000;
      const endMs = progress.completed_at ? progress.completed_at * 1000 : Date.now();
      setElapsed(Math.max(0, Math.floor((endMs - startMs) / 1000)));
    };

    update();
    const timer = setInterval(update, 1000);
    return () => clearInterval(timer);
  }, [progress]);

  return elapsed;
}

function StageIcon({ status }: { status: StageProgress["status"] }) {
  if (status === "completed") {
    return (
      <span className="stage-icon completed">
        <Icon name="check" size={11} />
      </span>
    );
  }
  if (status === "running") return <span className="stage-icon running" />;
  if (status === "error") return <span className="stage-icon error">!</span>;
  return <span className="stage-icon pending" />;
}

function ProgressPanel({
  progress,
  elapsed,
}: {
  progress: AnalysisProgress;
  elapsed: number;
}) {
  const isDone = progress.status === "done" || progress.status === "completed_with_warnings";
  const isError = progress.status === "error";

  return (
    <section className={`progress-panel ${isDone ? "done" : isError ? "failed" : "running"}`}>
      <div className="progress-header">
        <div className="progress-title">
          {isDone ? (
            <span className="progress-badge ok">
              <Icon name="check" size={13} />
            </span>
          ) : isError ? (
            <span className="progress-badge err">!</span>
          ) : (
            <span className="spinner" />
          )}
          <strong>{STATUS_LABELS[progress.status] || progress.status}</strong>
          {progress.message && !isDone && (
            <span className="progress-message">{progress.message}</span>
          )}
        </div>
        <div className="progress-meta">
          <span>
            <Icon name="clock" size={13} />
            已用时 <b className="mono">{formatElapsed(elapsed)}</b>
          </span>
          {!isDone && !isError && (
            <span>
              {progress.eta_seconds != null ? (
                <>
                  本阶段预计剩余 <b className="mono">{formatElapsed(Math.ceil(progress.eta_seconds))}</b>
                </>
              ) : (
                "正在估算…"
              )}
            </span>
          )}
          <span className="progress-pct mono">{Math.round(progress.overall_progress * 100)}%</span>
        </div>
      </div>

      <div className="progress-bar">
        <div
          className="progress-bar-fill"
          style={{ width: `${Math.max(0, Math.min(1, progress.overall_progress)) * 100}%` }}
        />
      </div>

      {isError && progress.error && (
        <div className="progress-error">
          <p>
            <strong>阶段：</strong> {progress.error.stage || "未知"}
          </p>
          {progress.error.shot && (
            <p>
              <strong>镜头：</strong> {progress.error.shot}
            </p>
          )}
          <p>
            <strong>错误：</strong> {progress.error.message || "未知错误"}
          </p>
        </div>
      )}

      {!isDone && !isError && (
        <ol className="stage-list">
          {STAGE_ORDER.map((key) => {
            const stage = progress.stages[key];
            if (!stage || stage.status === "skipped") return null;
            return (
              <li key={key} className={`stage-item ${stage.status}`}>
                <StageIcon status={stage.status} />
                <span className="stage-name">{STAGE_LABELS[key] || key}</span>
                {stage.status === "running" && stage.total > 0 && (
                  <span className="stage-count">
                    {stage.completed + stage.failed}/{stage.total}
                  </span>
                )}
                {stage.status === "error" && stage.failed > 0 && (
                  <span className="stage-count warn">{stage.failed} 失败</span>
                )}
              </li>
            );
          })}
        </ol>
      )}

      {isDone && (
        <div className="progress-summary">
          <p>
            分析完成 · <b>{progress.total_shots ?? 0}</b> 个镜头 · 总耗时{" "}
            <b className="mono">{formatElapsed(elapsed)}</b>
          </p>
        </div>
      )}
    </section>
  );
}

function App() {
  const restoring = useRef(true);
  const statusRevision = useRef(0);
  const [backend, setBackend] = useState<BackendStatus>({
    status: "starting",
    endpoint: null,
    owned: false,
    instance_id: "",
    message: "正在启动本地分析服务…",
  });
  const [bootAttempt, setBootAttempt] = useState(0);
  const [video, setVideo] = useState<VideoInfo | null>(null);
  const [audio, setAudio] = useState<AudioAnalysis>();
  const [videoSource, setVideoSource] = useState("");
  const [importSequence, setImportSequence] = useState(0);
  const [status, setStatus] = useState<AnalysisStatus>("idle");
  const [statusMessage, setStatusMessage] = useState("");
  const [progress, setProgress] = useState<AnalysisProgress | null>(null);
  const [shotList, setShotList] = useState<Awaited<ReturnType<typeof api.listShots>> | null>(null);
  const shots = shotList?.video_source_id === videoSource ? shotList.shots : [];
  const [selectedShotId, setSelectedShotId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [projectId, setProjectId] = useState<number | null>(null);
  const [selectionSubmitting, setSelectionSubmitting] = useState(false);
  const selections = useSelectionRecords(projectId);
  const [exportingMedia, setExportingMedia] = useState(false);
  const [copyingSummary, setCopyingSummary] = useState(false);
  const busy = loading || selectionSubmitting || selections.busy || exportingMedia || copyingSummary;
  const [error, setError] = useState<string>("");
  const [libraryWarning, setLibraryWarning] = useState("");
  const [notice, setNotice] = useState<NoticeState | null>(null);
  const [workbenchScenes, setWorkbenchScenes] = useState<BrowseScene[]>([]);
  const [view, setView] = useState<NavView>("projects");
  const [pendingSimilarShotId, setPendingSimilarShotId] = useState<number | null>(null);
  const [layout, setLayout] = useState(() => loadLayout(localStorage));

  useEffect(() => {
    saveLayout(localStorage, layout);
  }, [layout]);

  useEffect(() => {
    setWorkbenchScenes([]);
  }, [videoSource]);

  const elapsed = useElapsed(progress);

  const selectedShot = useMemo(
    () => shots.find((s) => shotKey(s) === selectedShotId) || null,
    [shots, selectedShotId],
  );

  const summaryScenes = useMemo(
    () =>
      shots.length > 0
        ? shots.map((shot) => ({
            shot_id: shot.shot_id,
            start: shot.time.start,
            end: shot.time.end,
            duration: shot.time.duration,
          }))
        : workbenchScenes,
    [shots, workbenchScenes],
  );

  const refreshStatus = useCallback(async () => {
    const revision = statusRevision.current;
    try {
      const service = await pollBackend();
      if (service?.status === "error") {
        setBackend(service);
        return;
      }
      const data = await api.projectStatus();
      if (revision !== statusRevision.current) return;
      setStatus(data.status);
      setStatusMessage(data.message || "");
      setVideo(data.video);
      setAudio(data.audio);
      setVideoSource(data.video_source_id);
      setProjectId(data.library_project_id ?? null);
      setProgress(data.progress);
      setLibraryWarning(data.library_warning || "");
      setError((previous) => (previous.startsWith("无法连接后端:") ? "" : previous));
    } catch (err: unknown) {
      if (revision !== statusRevision.current) return;
      const message = err instanceof Error ? err.message : String(err);
      setError(`无法连接后端: ${message}`);
    }
  }, []);

  useEffect(() => {
    restoring.current = true;
    let cancelled = false;
    let timer: ReturnType<typeof setInterval> | undefined;

    void (async () => {
      const state = await initializeRuntime(bootAttempt > 0);
      if (cancelled) return;
      setBackend(state);
      if (state.status !== "ready") return;
      try {
        const session = await api.getSession();
        if (cancelled) return;
        if (session.project_id) {
          await api.loadLibraryProject(session.project_id);
        }
        const data = await api.listShots();
        if (cancelled) return;
        setShotList(data);
        const selected =
          data.shots.find((shot) =>
            session.shot_library_id != null
              ? shot.library_id === session.shot_library_id
              : shot.shot_id === session.shot_id,
          ) ?? data.shots[0];
        setSelectedShotId(selected ? shotKey(selected) : null);
      } catch (err) {
        if (!cancelled) {
          setError(`上次项目未恢复：${String(err)}`);
        }
      }
      restoring.current = false;
      if (cancelled) return;
      await refreshStatus();
      timer = setInterval(refreshStatus, 1000);
    })().catch((err) => {
      if (!cancelled) {
        setBackend({
          status: "error",
          endpoint: null,
          owned: false,
          instance_id: "",
          message: String(err),
        });
      }
    });

    return () => {
      cancelled = true;
      if (timer) clearInterval(timer);
    };
  }, [refreshStatus, bootAttempt]);

  async function importVideo() {
    setError("");
    try {
      const selected = await invoke<string | null>("select_video");
      if (!selected) return;

      setLoading(true);
      const data = await api.importVideo(selected);
      if (data.status === "ok") {
        statusRevision.current++;
        const savedShots = data.shot_count > 0 ? await api.listShots() : null;
        const restored = savedShots?.video_source_id === data.video_source_id ? savedShots : null;
        setVideo(data.video as VideoInfo);
        setProjectId(data.library_project_id ?? null);
        setAudio(undefined);
        setVideoSource(data.video_source_id);
        setImportSequence((sequence) => sequence + 1);
        setShotList(restored);
        setSelectedShotId(restored?.shots[0] ? shotKey(restored.shots[0]) : null);
        setStatus(data.analysis_status ?? "imported");
        setView("analysis");
      } else {
        throw new Error(JSON.stringify(data));
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  async function analyzeVideo() {
    setView("analysis");
    setError("");
    setLoading(true);

    try {
      const data = await api.analyzeVideo();

      if (data.status === "ok") {
        const shotsResponse = await api.listShots();
        const shotsData = shotsResponse.shots;

        setShotList(shotsResponse);
        setStatus("done");

        if (shotsData.length > 0) {
          setSelectedShotId(shotKey(shotsData[0]));
        }
      } else {
        throw new Error(JSON.stringify(data));
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    } finally {
      setLoading(false);
    }
  }

  async function ensureSelectionProject() {
    if (projectId != null) return projectId;
    const saved = await api.saveProject();
    statusRevision.current++;
    setProjectId(saved.project_id);
    await api.putSession({
      project_id: saved.project_id,
      shot_library_id: selectedShot?.library_id ?? null,
      shot_id: selectedShot?.shot_id ?? null,
    });
    return saved.project_id;
  }

  async function submitSelection(request: SelectionRequest) {
    setSelectionSubmitting(true);
    try {
      const pid = await ensureSelectionProject();
      const value = await api.submitSelection(pid, request);
      await selections.created(value.record_id);
    } finally {
      setSelectionSubmitting(false);
    }
  }

  async function exportJson() {
    setError("");
    try {
      const data = await api.exportJson();
      alert(`JSON 已导出: ${data.path}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function analyzeAudio() {
    setError("");
    setLoading(true);
    try {
      await api.analyzeAudio(true);
      await refreshStatus();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  async function exportMarkdown() {
    setError("");
    try {
      const data = await api.exportMarkdown();
      alert(`Markdown 已导出: ${data.path}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function revealInExplorer(path: string) {
    setError("");
    try {
      await invoke("reveal_in_explorer", { path });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function copySummary(range?: { start: number; end: number }) {
    if (!video || !videoSource || copyingSummary || (!range && !summaryScenes.length)) return;
    const scenes = range
      ? coveredSummaryScenes(range, summaryScenes).map(({ scene }) => scene)
      : summaryScenes;
    const ranges = (range ? [range, ...scenes] : scenes)
      .map(({ start, end }): [number, number] => [start, end]);
    setCopyingSummary(true);
    setError("");
    try {
      const { frame_counts } = await api.frameCounts(videoSource, ranges);
      const text = range
        ? formatRangeFrameSummary(video, range, summaryScenes, frame_counts)
        : formatFullFrameSummary(video, summaryScenes, frame_counts);
      if (!(await copyTextToClipboard(text))) {
        throw new Error("复制失败，请检查系统剪贴板权限");
      }
      setNotice({ text: range ? "已复制帧数摘要" : "已复制全片帧数摘要" });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCopyingSummary(false);
    }
  }

  const copyRangeSummary = (start: number, end: number) => copySummary({ start, end });

  const ensureShotLibraryId = useCallback(
    async (targetShot: Shot): Promise<number> => {
      if (targetShot.library_id != null) {
        return targetShot.library_id;
      }
      const saved = await api.saveProject();
      statusRevision.current++;
      setProjectId(saved.project_id);
      const refreshed = await api.listShots();
      setShotList(refreshed);
      const matched =
        refreshed.shots.find((item) => item.shot_id === targetShot.shot_id) ??
        refreshed.shots.find((item) => Math.abs(item.time.start - targetShot.time.start) < 0.01);
      if (matched && matched.library_id != null) {
        if (selectedShotId === shotKey(targetShot)) {
          setSelectedShotId(shotKey(matched));
        }
        return matched.library_id;
      }
      throw new Error("当前镜头尚未入库，请先点击顶部「保存」再试");
    },
    [selectedShotId],
  );

  const patchLocalShot = useCallback(
    (
      targetShotId: string,
      libraryId: number,
      patch: Partial<Pick<Shot, "starred" | "note" | "manual_tags">>,
    ) => {
      setShotList((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          shots: prev.shots.map((item) => {
            const same =
              (item.library_id != null && item.library_id === libraryId) ||
              item.shot_id === targetShotId;
            if (!same) return item;
            return {
              ...item,
              library_id: item.library_id ?? libraryId,
              ...patch,
            };
          }),
        };
      });
    },
    [],
  );

  const handleUpdateShotMeta = useCallback(
    async (targetShot: Shot, body: { starred?: boolean; note?: string }) => {
      setError("");
      const libraryId = await ensureShotLibraryId(targetShot);
      const updated = await api.updateLibraryShotMeta(libraryId, body);
      const patch: Partial<Pick<Shot, "starred" | "note">> = {};
      if (body.starred !== undefined) {
        patch.starred = updated.starred ?? body.starred;
      }
      if (body.note !== undefined) {
        patch.note = updated.note ?? body.note;
      }
      patchLocalShot(targetShot.shot_id, libraryId, patch);
      if (body.starred !== undefined) {
        setNotice({
          text: (updated.starred ?? body.starred)
            ? "已将镜头收入参考库"
            : "已从参考库移出镜头",
        });
      }
    },
    [ensureShotLibraryId, patchLocalShot],
  );

  const handleUpdateShotTags = useCallback(
    async (targetShot: Shot, nextTags: string[]) => {
      setError("");
      const libraryId = await ensureShotLibraryId(targetShot);
      const deduped = Array.from(new Set(nextTags.map((t) => t.trim()).filter(Boolean)));
      const updated = await api.setLibraryShotTags(libraryId, deduped);
      patchLocalShot(targetShot.shot_id, libraryId, {
        manual_tags: updated.manual_tags ?? deduped,
      });
    },
    [ensureShotLibraryId, patchLocalShot],
  );

  const clearPendingSimilar = useCallback(() => {
    setPendingSimilarShotId(null);
  }, []);

  const handleFindSimilarShot = useCallback(
    async (targetShot: Shot) => {
      setError("");
      const libraryId = await ensureShotLibraryId(targetShot);
      setPendingSimilarShotId(libraryId);
      setView("library");
    },
    [ensureShotLibraryId],
  );

  async function exportClipRange(start: number, end: number, filenamePrefix?: string) {
    if (!videoSource || exportingMedia) return;
    setExportingMedia(true);
    setError("");
    try {
      const result = await api.exportClip({
        video_source_id: videoSource,
        start,
        end,
        filename_prefix: filenamePrefix,
      });
      setNotice({
        text: `已导出片段：${result.filename}（${result.frame_count} 帧 · ${result.path}）`,
        revealPath: result.path,
      });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingMedia(false);
    }
  }

  async function exportSingleFrame(capture: CaptureTime) {
    if (!videoSource || exportingMedia) return;
    setExportingMedia(true);
    setError("");
    try {
      const result = await api.exportFrame({
        video_source_id: videoSource,
        time: typeof capture === "number" ? capture : capture.presentedTime,
        direction: typeof capture === "number" ? "current" : "presented",
      });
      setNotice({
        text: `已导出高清帧：${result.filename}（${result.width}×${result.height} · ${result.path}）`,
        revealPath: result.path,
      });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingMedia(false);
    }
  }

  async function refreshShots() {
    statusRevision.current++;
    try {
      const shotsResponse = await api.listShots();
      setShotList(shotsResponse);
      if (shotsResponse.shots.length > 0) {
        setSelectedShotId(shotKey(shotsResponse.shots[0]));
      }
      await refreshStatus();
      setView("analysis");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  useEffect(() => {
    if (selectedShot && !busy && !restoring.current && backend.status === "ready") {
      void api
        .projectStatus()
        .then((data) => {
          if (data.library_project_id) {
            return api.putSession({
              project_id: data.library_project_id,
              shot_library_id: selectedShot.library_id ?? null,
              shot_id: selectedShot.shot_id,
            });
          }
        })
        .catch(() => {});
    }
  }, [selectedShotId, busy, selectedShot, backend.status]);

  const showProgressPanel =
    progress != null && progress.status !== "idle" && status !== "idle" && status !== "imported";

  if (backend.status !== "ready") {
    return (
      <main className="container boot-screen">
        <section className="boot-card card">
          <MraMark size={52} />
          <h1>Motion Reference Analyzer</h1>
          <p className="boot-state">
            {backend.status === "starting" ? (
              <span className="spinner" />
            ) : (
              <span className="dot" style={{ color: "var(--red)" }} />
            )}
            <strong>{backend.status === "starting" ? "正在启动" : "分析服务未启动"}</strong>
          </p>
          <p role="status">{backend.message}</p>
          {backend.status === "error" && (
            <>
              <div className="boot-actions">
                <button className="primary" onClick={() => setBootAttempt((n) => n + 1)}>
                  <Icon name="reset" />
                  重试启动
                </button>
                <button
                  onClick={() =>
                    void invoke<string>("backend_log_path").then((path) =>
                      setError(`日志位置：${path}`),
                    )
                  }
                >
                  <Icon name="doc" />
                  查看日志位置
                </button>
              </div>
              <p className="mono muted">{error}</p>
            </>
          )}
        </section>
      </main>
    );
  }

  const tabs: { key: NavView; label: string; icon: IconName }[] = [
    { key: "projects", label: "项目", icon: "project" },
    { key: "analysis", label: "分析", icon: "scan" },
    { key: "library", label: "参考库", icon: "library" },
    { key: "settings", label: "设置", icon: "settings" },
  ];

  const tone =
    status === "error"
      ? "red"
      : status === "done" || status === "completed_with_warnings"
        ? "green"
        : status === "idle"
          ? "muted"
          : "accent";

  return (
    <main className="container">
      <header className="app-bar">
        <div className="brand" title="轻量拉片显微镜与个人灵感切片库">
          <MraMark size={26} />
          <h1>MRA</h1>
        </div>

        <nav className="nav-tabs" aria-label="主导航">
          {tabs.map((tab) => (
            <button
              key={tab.key}
              onClick={() => setView(tab.key)}
              className={`nav-tab ${view === tab.key ? "active" : ""}`}
              aria-current={view === tab.key ? "page" : undefined}
            >
              <Icon name={tab.icon} />
              {tab.label}
            </button>
          ))}
        </nav>

        <div className="action-bar">
          <button onClick={importVideo} disabled={busy} className={!video ? "primary" : ""}>
            <Icon name="import" />
            导入视频
          </button>

          {view === "analysis" && (
            <>
              <button
                className={video ? "primary" : ""}
                disabled={busy || !video}
                onClick={() => void analyzeVideo()}
                title="自动分镜、提取代表帧与音频波形"
              >
                <Icon name="film" />
                分析全片
              </button>

              <ToolbarMenu
                summary={
                  <>
                    <Icon name="export" />
                    导出
                  </>
                }
              >
                <button
                  onClick={() => void copySummary()}
                  disabled={busy || !video || summaryScenes.length === 0}
                >
                  <Icon name="copy" />
                  复制全片帧数摘要
                </button>
                <button onClick={exportJson} disabled={shots.length === 0}>
                  <Icon name="json" />
                  导出 JSON
                </button>
                <button onClick={exportMarkdown} disabled={shots.length === 0}>
                  <Icon name="doc" />
                  导出 Markdown
                </button>
              </ToolbarMenu>

              <button
                disabled={busy || !video}
                onClick={async () => {
                  try {
                    await api.saveProject();
                    setNotice({ text: "项目已保存" });
                    await refreshStatus();
                  } catch (err) {
                    setError(err instanceof Error ? err.message : String(err));
                  }
                }}
              >
                <Icon name="save" />
                {libraryWarning ? "重试保存项目" : "保存项目"}
              </button>

              <div className="layout-actions" role="group" aria-label="工作台布局">
                <button
                  className="sm ghost icon-btn"
                  title="切换镜头面板"
                  aria-label="切换镜头面板"
                  aria-pressed={!layout.leftCollapsed}
                  onClick={() =>
                    setLayout((current) => ({
                      ...current,
                      leftCollapsed: !current.leftCollapsed,
                    }))
                  }
                >
                  <Icon name="panelLeft" size={16} />
                </button>
                <button
                  className="sm ghost icon-btn"
                  title="切换详情面板"
                  aria-label="切换详情面板"
                  aria-pressed={!layout.rightCollapsed}
                  onClick={() =>
                    setLayout((current) => ({
                      ...current,
                      rightCollapsed: !current.rightCollapsed,
                    }))
                  }
                >
                  <Icon name="panelRight" size={16} />
                </button>
                <button
                  className="sm ghost icon-btn"
                  title="恢复默认布局"
                  aria-label="恢复默认布局"
                  onClick={() => setLayout({ ...DEFAULT_LAYOUT })}
                >
                  <Icon name="reset" size={16} />
                </button>
              </div>
            </>
          )}
        </div>
      </header>

      <div className="app-body">
        {view === "projects" && (
          <ProjectsPage
            busy={busy}
            onProjectLoaded={refreshShots}
            onImport={() => {
              setView("analysis");
              void importVideo();
            }}
          />
        )}
        {view === "settings" && <SettingsPage busy={busy} />}
        {view === "library" && (
          <LibraryView
            onLoadProject={refreshShots}
            busy={busy}
            onLoadingChange={setLoading}
            initialSimilarShotId={pendingSimilarShotId}
            onInitialSimilarConsumed={clearPendingSimilar}
            onShotStarChanged={(id, starred) => {
              setShotList((previous) => previous && ({
                ...previous,
                shots: previous.shots.map((shot) =>
                  shot.library_id === id ? { ...shot, starred } : shot,
                ),
              }));
            }}
          />
        )}

        {view === "analysis" && (
          <>
            {(libraryWarning || notice || error || (!showProgressPanel && loading)) && (
              <div className="banner-stack">
                {libraryWarning && (
                  <div role="alert" className="alert warn">
                    <Icon name="alert" />
                    <span>{libraryWarning}</span>
                  </div>
                )}
                {notice && (
                  <div role="status" className="alert ok notice-banner">
                    <Icon name="check" />
                    <span className="notice-text">{notice.text}</span>
                    {notice.revealPath && isTauri() && (
                      <button
                        type="button"
                        className="sm"
                        onClick={() => void revealInExplorer(notice.revealPath!)}
                      >
                        <Icon name="open" size={13} />
                        打开文件夹
                      </button>
                    )}
                  </div>
                )}
                {!showProgressPanel && loading && (
                  <div className="loading alert">
                    <span className="spinner" />
                    <span>处理中… {STATUS_LABELS[status] || status}</span>
                  </div>
                )}
                {error && (
                  <div className="error-box alert">
                    <Icon name="alert" />
                    <div>
                      <strong>错误</strong>
                      <pre>{error}</pre>
                    </div>
                  </div>
                )}
              </div>
            )}

            {showProgressPanel && <ProgressPanel progress={progress} elapsed={elapsed} />}

            <Workbench
              key={JSON.stringify([videoSource, importSequence])}
              video={video}
              source={videoSource}
              shots={shots}
              selected={selectedShot}
              audio={audio}
              busy={busy}
              layout={layout}
              setLayout={setLayout}
              selections={selections}
              ensureProject={ensureSelectionProject}
              projectId={projectId}
              onCurationProjectSaved={() => void refreshStatus()}
              onShotStarsUpdated={(updatedShots) => {
                const byRange = new Map(updatedShots.map((shot) => [
                  `${shot.time.start}:${shot.time.end}`, shot,
                ]));
                setShotList((previous) => previous?.video_source_id === videoSource
                  ? {
                      ...previous,
                      shots: previous.shots.map((shot) => {
                        const updated = byRange.get(`${shot.time.start}:${shot.time.end}`);
                        return updated
                          ? { ...shot, library_id: updated.library_id, starred: updated.starred }
                          : shot;
                      }),
                    }
                  : previous,
                );
                if (selectedShot) {
                  const match = byRange.get(`${selectedShot.time.start}:${selectedShot.time.end}`);
                  if (match) {
                    setSelectedShotId((current) => current === shotKey(selectedShot) ? shotKey(match) : current);
                  }
                }
              }}
              onSelectionSubmit={submitSelection}
              onSelect={(shot) => setSelectedShotId(shotKey(shot))}
              onAnalyze={analyzeAudio}
              onExportClip={exportClipRange}
              onExportFrame={exportSingleFrame}
              onCopyRangeSummary={copyRangeSummary}
              onScenesChange={setWorkbenchScenes}
              onShotsUpdated={(nextShots, updatedNotice, warning) => {
                setShotList({ shots: nextShots, video_source_id: videoSource });
                if (updatedNotice) setNotice({ text: updatedNotice });
                setLibraryWarning(warning || "");
                const anchor = selectedShot?.time.start ?? 0;
                const nextSelected =
                  nextShots.find((item) => anchor >= item.time.start && anchor < item.time.end) ??
                  nextShots[0] ??
                  null;
                setSelectedShotId(nextSelected ? shotKey(nextSelected) : null);
              }}
              detail={(onSeek, onExportCurrentFrame) =>
                selectedShot ? (
                  <ShotDetail
                    shot={selectedShot}
                    fps={video?.fps}
                    canExport={Boolean(videoSource) && !busy}
                    onSeek={onSeek}
                    onCopySummary={() =>
                      void copyRangeSummary(selectedShot.time.start, selectedShot.time.end)
                    }
                    onExportMp4={() =>
                      void exportClipRange(
                        selectedShot.time.start,
                        selectedShot.time.end,
                        selectedShot.shot_id,
                      )
                    }
                    onExportFrame={() => {
                      if (onExportCurrentFrame) {
                        onExportCurrentFrame();
                      } else {
                        void exportSingleFrame(selectedShot.time.start);
                      }
                    }}
                    onUpdateMeta={(body) => handleUpdateShotMeta(selectedShot, body)}
                    onUpdateTags={(nextTags) => handleUpdateShotTags(selectedShot, nextTags)}
                    onFindSimilar={() => handleFindSimilarShot(selectedShot)}
                    onError={(msg) => setError(msg)}
                  />
                ) : (
                  <div className="empty-state">
                    <Icon name="film" size={28} />
                    <p>播放原片、逐帧拉片，或点「分析全片」自动切分镜头</p>
                  </div>
                )
              }
            />
          </>
        )}
      </div>

      <footer className="status-bar">
        <span className={`status-pill ${tone}`}>
          <span
            className={`dot ${
              status === "processing" || STAGE_ORDER.includes(status) ? "live" : ""
            }`}
          />
          {STATUS_LABELS[status] || status}
        </span>
        {statusMessage && statusMessage !== STATUS_LABELS[status] && (
          <span className="status-msg">{statusMessage}</span>
        )}
        <span className="toolbar-spacer" />
        {video && (
          <span className="mono">
            {video.width}×{video.height} · {video.fps.toFixed(2)} fps ·{" "}
            {formatElapsed(Math.round(video.duration))}
          </span>
        )}
        {shots.length > 0 && <span>{shots.length} 个镜头</span>}
        <span className="status-endpoint">
          <span className="dot" />
          本地服务已连接
        </span>
      </footer>
    </main>
  );
}

function ShotDetail({
  shot,
  fps,
  canExport,
  onSeek,
  onCopySummary,
  onExportMp4,
  onExportFrame,
  onUpdateMeta,
  onUpdateTags,
  onFindSimilar,
  onError,
}: {
  shot: Shot;
  fps?: number;
  canExport: boolean;
  onSeek: (time: number) => void;
  onCopySummary: () => void;
  onExportMp4: () => void;
  onExportFrame: () => void;
  onUpdateMeta: (body: { starred?: boolean; note?: string }) => Promise<void>;
  onUpdateTags: (nextTags: string[]) => Promise<void>;
  onFindSimilar: () => Promise<void>;
  onError: (msg: string) => void;
}) {
  const effectiveFps = fps && fps > 0 ? fps : 24;
  const framesCount = frameCountForDuration(shot.time.duration, effectiveFps);
  const currentTags = shot.manual_tags ?? [];

  const [noteDraft, setNoteDraft] = useState(shot.note ?? "");
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved">("idle");
  const [tagInput, setTagInput] = useState("");
  const [mutating, setMutating] = useState(false);

  const noteTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastSavedNoteRef = useRef(shot.note ?? "");
  const currentShotIdRef = useRef(shot.shot_id);

  useEffect(() => {
    if (noteTimerRef.current) {
      clearTimeout(noteTimerRef.current);
      noteTimerRef.current = null;
    }
    const nextNote = shot.note ?? "";
    setNoteDraft(nextNote);
    lastSavedNoteRef.current = nextNote;
    currentShotIdRef.current = shot.shot_id;
    setSaveState("idle");
    setTagInput("");
  }, [shot.shot_id, shot.library_id]);

  useEffect(() => {
    const incoming = shot.note ?? "";
    if (incoming !== lastSavedNoteRef.current && saveState !== "saving") {
      setNoteDraft(incoming);
      lastSavedNoteRef.current = incoming;
    }
  }, [shot.note, saveState]);

  useEffect(() => {
    return () => {
      if (noteTimerRef.current) {
        clearTimeout(noteTimerRef.current);
      }
    };
  }, []);

  const persistNote = useCallback(
    async (value: string) => {
      if (value === lastSavedNoteRef.current) return;
      const expectedShotId = currentShotIdRef.current;
      setSaveState("saving");
      try {
        await onUpdateMeta({ note: value });
        if (currentShotIdRef.current === expectedShotId) {
          lastSavedNoteRef.current = value;
          setSaveState("saved");
        }
      } catch (err) {
        onError(err instanceof Error ? err.message : String(err));
        if (currentShotIdRef.current === expectedShotId) {
          setSaveState("idle");
        }
      }
    },
    [onUpdateMeta, onError],
  );

  const handleNoteChange = (nextValue: string) => {
    setNoteDraft(nextValue);
    setSaveState("idle");
    if (noteTimerRef.current) {
      clearTimeout(noteTimerRef.current);
    }
    noteTimerRef.current = setTimeout(() => {
      noteTimerRef.current = null;
      void persistNote(nextValue);
    }, 600);
  };

  const handleToggleStar = async () => {
    if (mutating) return;
    setMutating(true);
    setSaveState("saving");
    try {
      await onUpdateMeta({ starred: !Boolean(shot.starred) });
      setSaveState("saved");
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
      setSaveState("idle");
    } finally {
      setMutating(false);
    }
  };

  const handleAddTag = async (rawName: string) => {
    const name = rawName.trim();
    if (!name || mutating) return;
    if (currentTags.includes(name)) {
      setTagInput("");
      return;
    }
    setMutating(true);
    setSaveState("saving");
    setTagInput("");
    try {
      await api.createTag(name).catch(() => {});
      await onUpdateTags([...currentTags, name]);
      setSaveState("saved");
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
      setSaveState("idle");
    } finally {
      setMutating(false);
    }
  };

  const handleRemoveTag = async (tagName: string) => {
    if (mutating) return;
    setMutating(true);
    setSaveState("saving");
    try {
      await onUpdateTags(currentTags.filter((item) => item !== tagName));
      setSaveState("saved");
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
      setSaveState("idle");
    } finally {
      setMutating(false);
    }
  };

  const frameSeekTime = (index: number, total: number): number => {
    if (total <= 1) {
      return shot.time.start + shot.time.duration * 0.5;
    }
    if (index === 0) {
      return shot.time.start;
    }
    if (index === total - 1) {
      return Math.max(shot.time.start, shot.time.end - 1 / effectiveFps);
    }
    return shot.time.start + (shot.time.duration * index) / (total - 1);
  };

  const frameRoleLabel = (index: number, total: number): string => {
    if (total === 3) {
      return index === 0 ? "首" : index === 1 ? "中" : "尾";
    }
    return `#${index + 1}`;
  };

  return (
    <div className="shot-detail">
      {/* 镜头信息与收录 */}
      <header className="drawer-rhythm-head">
        <div className="drawer-rhythm-info">
          <div className="drawer-shot-title">
            <h2 className="mono">{shot.shot_id}</h2>
            <span className={`mono drawer-frames-pill ${framesCount <= 12 ? "is-fast" : ""}`}>
              {framesCount} 帧
            </span>
          </div>
          <p className="mono drawer-time-meta">
            {formatTimecode(shot.time.start)} — {formatTimecode(shot.time.end)} ·{" "}
            {shot.time.duration.toFixed(2)}s
          </p>
        </div>
        <button
          type="button"
          className={`sm drawer-star-btn ${shot.starred ? "is-starred" : ""}`}
          aria-pressed={Boolean(shot.starred)}
          title={shot.starred ? "移出参考库" : "收入参考库"}
          disabled={mutating}
          onClick={() => void handleToggleStar()}
        >
          <span aria-hidden="true">★</span>
          <span>{shot.starred ? "已入参考库" : "收入参考库"}</span>
        </button>
      </header>

      <div className="drawer-sync-line">
        <span className={saveState === "saved" || shot.library_id != null ? "is-synced" : "muted"}>
          {saveState === "saving"
            ? "正在保存修改…"
            : saveState === "saved"
              ? "修改已保存"
              : shot.library_id != null
                ? "修改自动保存"
                : "写笔记时自动保存项目"}
        </span>
      </div>

      {shot.analysis_error && (
        <section className="detail-section warning">
          <h3>
            <Icon name="alert" />
            分析提示
          </h3>
          <p>{shot.analysis_error}</p>
        </section>
      )}

      {/* 2. 首/中/尾关键帧缩略图网格（点击定位播放头） */}
      <section className="drawer-block">
        <div className="drawer-block-head">
          <span>关键帧预览</span>
          <div className="drawer-block-meta">
            <span>首 / 中 / 尾</span>
            <a
              className="section-link"
              href={api.getFrameUrl(shot.shot_id, "contact.jpg", shot.library_id)}
              target="_blank"
              rel="noreferrer"
            >
              联系表
            </a>
          </div>
        </div>
        <div className="drawer-thumb-grid">
          {shot.frames.map((frame, index) => {
            const targetTime = frameSeekTime(index, shot.frames.length);
            const role = frameRoleLabel(index, shot.frames.length);
            return (
              <button
                key={frame}
                type="button"
                className="drawer-thumb-btn"
                title={`定位到${role}帧（${formatTimecode(targetTime)}）`}
                onClick={() => onSeek(targetTime)}
              >
                <img
                  src={api.getFrameUrl(shot.shot_id, frame, shot.library_id)}
                  alt={`${shot.shot_id} ${role}帧`}
                  loading="lazy"
                />
                <span className="drawer-thumb-tag">{role}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* 3. 个人扒片笔记 */}
      <section className="drawer-block">
        <div className="drawer-block-head">
          <label htmlFor="workbench-shot-note">扒片笔记</label>
          <span className="muted">自动保存</span>
        </div>
        <textarea
          id="workbench-shot-note"
          rows={3}
          value={noteDraft}
          onChange={(e) => handleNoteChange(e.target.value)}
          onBlur={() => {
            if (noteTimerRef.current) {
              clearTimeout(noteTimerRef.current);
              noteTimerRef.current = null;
            }
            void persistNote(noteDraft);
          }}
          placeholder="随手记两句：比如这个转场用了几帧、怎么接镜头、配色或卡点手感…"
        />
      </section>

      {/* 4. 创作标签胶囊 */}
      <section className="drawer-block">
        <div className="drawer-block-head">
          <span>创作标签</span>
          <span className="muted">点击快贴</span>
        </div>

        <div className="drawer-active-tags">
          {currentTags.length > 0 ? (
            currentTags.map((tagName) => (
              <button
                key={tagName}
                type="button"
                className="drawer-tag-chip"
                disabled={mutating}
                onClick={() => void handleRemoveTag(tagName)}
              >
                #{tagName} ×
              </button>
            ))
          ) : (
            <span className="muted drawer-empty-hint">未贴标签</span>
          )}
        </div>

        <div className="drawer-tag-input-row">
          <input
            aria-label="自定义镜头标签"
            disabled={mutating}
            value={tagInput}
            onChange={(e) => setTagInput(e.target.value)}
            placeholder="输入自定义标签回车…"
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                void handleAddTag(tagInput);
              }
            }}
          />
          <button
            type="button"
            className="sm"
            disabled={mutating || !tagInput.trim()}
            onClick={() => void handleAddTag(tagInput)}
          >
            添加
          </button>
        </div>

        <div className="drawer-quick-tags">
          {QUICK_TAGS.filter((t) => !currentTags.includes(t)).map((quickTag) => (
            <button
              key={quickTag}
              type="button"
              className="drawer-quick-tag"
              disabled={mutating}
              onClick={() => void handleAddTag(quickTag)}
            >
              + {quickTag}
            </button>
          ))}
        </div>
      </section>

      {/* 5. 底部实用动作区 */}
      <div className="drawer-footer-actions">
        <button type="button" className="primary sm" disabled={!canExport} onClick={onExportMp4}>
          <Icon name="export" size={13} />
          导出此镜 MP4
        </button>
        <button type="button" className="sm" onClick={onCopySummary}>
          <Icon name="copy" size={13} />
          复制帧数摘要
        </button>
        <button type="button" className="sm" disabled={!canExport} onClick={onExportFrame}>
          <Icon name="frame" size={13} />
          导出当前帧 PNG
        </button>
        <button
          type="button"
          className="sm"
          disabled={mutating}
          title="在分镜库中查找画面与构图相似的参考镜头"
          onClick={() => {
            if (mutating) return;
            setMutating(true);
            void onFindSimilar()
              .catch((err) => onError(err instanceof Error ? err.message : String(err)))
              .finally(() => setMutating(false));
          }}
        >
          ✦ 找相似镜头
        </button>
      </div>
    </div>
  );
}

export default App;
