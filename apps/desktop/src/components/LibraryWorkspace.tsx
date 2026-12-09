import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import {
  api,
  type LibraryProject,
  type LibraryShot,
  type LibraryShotDetail,
  type SimilarShotsResult,
  type Tag,
} from "../services/api";
import {
  copyTextToClipboard,
  formatTimecode,
  frameCountForDuration,
} from "../selection/frameSummary";
import { Icon } from "../design/icons";
import "./LibraryView.css";

const PAGE_SIZE = 48;
const SPEED_OPTIONS = [0.25, 0.5, 0.75, 1] as const;

export const QUICK_TAGS = [
  "作画高潮",
  "空间转场",
  "竖排日文",
  "静止画伪3D",
  "卡点快切",
  "光效氛围",
  "眼神特写",
] as const;

type FrameBucket = "all" | "fast" | "mid" | "long";

interface NoticeState {
  text: string;
  revealPath?: string;
}

const FRAME_BUCKETS: Array<{
  key: FrameBucket;
  label: string;
  minFrames: number | null;
  maxFrames: number | null;
}> = [
  { key: "all", label: "全部帧长", minFrames: null, maxFrames: null },
  { key: "fast", label: "快切 ≤12f", minFrames: null, maxFrames: 12 },
  { key: "mid", label: "中镜 13–36f", minFrames: 13, maxFrames: 36 },
  { key: "long", label: "长镜 >36f", minFrames: 37, maxFrames: null },
];

const formatError = (err: unknown) => (err instanceof Error ? err.message : String(err));

function isEditableElement(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return (
    el.tagName === "INPUT" ||
    el.tagName === "TEXTAREA" ||
    el.tagName === "SELECT" ||
    el.isContentEditable
  );
}

function resolveShotFps(shot: Pick<LibraryShot, "video_fps">, detail?: LibraryShotDetail | null): number {
  const candidate = detail?.source?.video_fps ?? detail?.video_fps ?? shot.video_fps;
  if (candidate && Number.isFinite(candidate) && candidate > 0) {
    return candidate;
  }
  return 24;
}

function resolveShotFrames(
  shot: Pick<LibraryShot, "duration" | "video_fps">,
  detail?: LibraryShotDetail | null,
): number {
  const fps = resolveShotFps(shot, detail);
  return Math.max(1, frameCountForDuration(shot.duration, fps));
}

function resolveShotTags(shot: Pick<LibraryShot, "manual_tags" | "tags">): string[] {
  if (Array.isArray(shot.manual_tags)) {
    return shot.manual_tags;
  }
  return Array.isArray(shot.tags) ? shot.tags : [];
}

export function LibraryView({
  onLoadProject,
  busy = false,
  onLoadingChange,
  onShotStarChanged,
  initialSimilarShotId = null,
  onInitialSimilarConsumed,
}: {
  onLoadProject?: () => Promise<void> | void;
  busy?: boolean;
  onLoadingChange?: (busy: boolean) => void;
  onShotStarChanged?: (id: number, starred: boolean) => void;
  initialSimilarShotId?: number | null;
  onInitialSimilarConsumed?: () => void;
}) {
  const [projects, setProjects] = useState<LibraryProject[]>([]);
  const [tags, setTags] = useState<Tag[]>([]);
  const [libraryShots, setLibraryShots] = useState<LibraryShot[]>([]);
  const [starredCount, setStarredCount] = useState(0);
  const [totalCount, setTotalCount] = useState<number | null>(null);

  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [includeUnstarred, setIncludeUnstarred] = useState(false);
  const pendingStars = useRef(new Set<number>());
  const [frameBucket, setFrameBucket] = useState<FrameBucket>("all");
  const [source, setSource] = useState("");
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [cardSize, setCardSize] = useState(240);
  const [offset, setOffset] = useState(0);
  const [refresh, setRefresh] = useState(0);

  const [showSources, setShowSources] = useState(false);
  const [creatingBarTag, setCreatingBarTag] = useState(false);
  const [barTagInput, setBarTagInput] = useState("");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState<NoticeState | null>(null);
  const [exportingShotId, setExportingShotId] = useState<number | null>(null);
  const [similarTarget, setSimilarTarget] = useState<LibraryShot | null>(null);
  const [similarResult, setSimilarResult] = useState<SimilarShotsResult | null>(null);
  const [loadingSimilar, setLoadingSimilar] = useState(false);
  const [buildingIndex, setBuildingIndex] = useState(false);
  const similarityRequest = useRef(0);

  // Lightbox state
  const [lightboxIndex, setLightboxIndex] = useState<number>(-1);
  const [detail, setDetail] = useState<LibraryShotDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [noteDraft, setNoteDraft] = useState("");
  const [noteStatus, setNoteStatus] = useState<"" | "saving" | "saved">("");
  const [tagInput, setTagInput] = useState("");
  const [savingTags, setSavingTags] = useState(false);

  // Lightbox video playback state (defaults: 0.5x slow-mo + loop shot)
  const [playbackRate, setPlaybackRate] = useState<number>(0.5);
  const [loopShot, setLoopShot] = useState(true);
  const [isPlaying, setIsPlaying] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [exportingMedia, setExportingMedia] = useState(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const detailRequestRef = useRef(0);
  const noteSaveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastSavedNoteRef = useRef<string>("");
  const playbackRateRef = useRef(playbackRate);
  const loopShotRef = useRef(loopShot);
  const isPlayingRef = useRef(isPlaying);

  playbackRateRef.current = playbackRate;
  loopShotRef.current = loopShot;
  isPlayingRef.current = isPlaying;

  const projectNameMap = useMemo(() => {
    const map = new Map<number, string>();
    for (const p of projects) {
      map.set(p.id, p.name || p.video_filename);
    }
    return map;
  }, [projects]);

  const shots = similarTarget ? similarResult?.items ?? [] : libraryShots;
  const reference = similarResult?.target ?? similarTarget;
  const activeLightboxShot =
    lightboxIndex >= 0 && lightboxIndex < shots.length ? shots[lightboxIndex] : null;
  const activeDetail =
    detail && activeLightboxShot && detail.id === activeLightboxShot.id ? detail : null;

  const hasActiveFilters =
    query.trim().length > 0 ||
    frameBucket !== "all" ||
    source !== "" ||
    selectedTags.length > 0;

  const refreshMetadata = useCallback(async () => {
    try {
      const [projectData, tagData] = await Promise.all([
        api.listLibraryProjects(),
        api.listTags(),
      ]);
      setProjects(projectData.projects);
      setTags(tagData.tags);
    } catch (err) {
      setError(formatError(err));
    }
  }, []);

  useEffect(() => {
    void refreshMetadata();
  }, [refreshMetadata, refresh]);

  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed === debouncedQuery) return;
    const timer = setTimeout(() => setDebouncedQuery(trimmed), 180);
    return () => clearTimeout(timer);
  }, [query, debouncedQuery]);

  useEffect(() => {
    setOffset(0);
  }, [debouncedQuery, includeUnstarred, frameBucket, source, selectedTags]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    const bucket = FRAME_BUCKETS.find((b) => b.key === frameBucket) ?? FRAME_BUCKETS[0];

    void api
      .searchLibrary({
        query: debouncedQuery,
        project_id: source ? Number(source) : null,
        starred_only: !includeUnstarred,
        min_frames: bucket.minFrames,
        max_frames: bucket.maxFrames,
        tags: selectedTags,
        limit: PAGE_SIZE,
        offset,
      })
      .then((data) => {
        if (cancelled) return;
        setLibraryShots(data.shots);
        setTotalCount(data.total_count ?? data.shots.length);
        setStarredCount(
          data.starred_count ?? data.shots.filter((item) => Boolean(item.starred)).length,
        );
        setError("");
      })
      .catch((err) => {
        if (cancelled) return;
        setError(formatError(err));
        setLibraryShots([]);
        setTotalCount(0);
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [debouncedQuery, includeUnstarred, frameBucket, source, selectedTags, offset, refresh]);

  // Keep lightboxIndex valid if shots list shrinks
  useEffect(() => {
    if (lightboxIndex >= shots.length) {
      setLightboxIndex(shots.length > 0 ? shots.length - 1 : -1);
    }
  }, [shots.length, lightboxIndex]);

  const loadShotDetail = useCallback(async (shot: LibraryShot) => {
    const requestId = ++detailRequestRef.current;
    setDetailLoading(true);
    setNoteDraft(shot.note ?? "");
    lastSavedNoteRef.current = shot.note ?? "";
    setNoteStatus("");
    setTagInput("");
    setCurrentTime(shot.start_time);

    try {
      const data = await api.getLibraryShot(shot.id);
      if (requestId !== detailRequestRef.current) return;
      setDetail(data);
      const nextNote = data.note ?? shot.note ?? "";
      setNoteDraft(nextNote);
      lastSavedNoteRef.current = nextNote;
    } catch (err) {
      if (requestId === detailRequestRef.current) {
        setError(formatError(err));
      }
    } finally {
      if (requestId === detailRequestRef.current) {
        setDetailLoading(false);
      }
    }
  }, []);

  const updateWallShot = useCallback((id: number, patch: Partial<LibraryShot>) => {
    setLibraryShots((prev) => prev.map((shot) => (shot.id === id ? { ...shot, ...patch } : shot)));
    setSimilarResult((prev) => prev && {
      ...prev,
      items: prev.items.map((shot) => (shot.id === id ? { ...shot, ...patch } : shot)),
    });
  }, []);

  const persistNote = useCallback(async (shotId: number, nextNote: string) => {
    if (nextNote === lastSavedNoteRef.current) return;
    setNoteStatus("saving");
    try {
      const updated = await api.updateLibraryShotMeta(shotId, { note: nextNote });
      lastSavedNoteRef.current = updated.note ?? nextNote;
      setDetail((prev) => (prev && prev.id === shotId ? updated : prev));
      updateWallShot(shotId, { note: updated.note ?? nextNote });
      setNoteStatus("saved");
    } catch (err) {
      setError(formatError(err));
      setNoteStatus("");
    }
  }, [updateWallShot]);

  const flushPendingNote = useCallback(() => {
    if (noteSaveTimerRef.current) {
      clearTimeout(noteSaveTimerRef.current);
      noteSaveTimerRef.current = null;
    }
    if (activeLightboxShot && noteDraft !== lastSavedNoteRef.current) {
      void persistNote(activeLightboxShot.id, noteDraft);
    }
  }, [activeLightboxShot, noteDraft, persistNote]);

  function openLightbox(index: number) {
    const shot = shots[index];
    if (!shot) return;
    setLightboxIndex(index);
    setPlaybackRate(0.5);
    setLoopShot(true);
    setIsPlaying(true);
    void loadShotDetail(shot);
  }

  const closeLightbox = useCallback(() => {
    flushPendingNote();
    detailRequestRef.current++;
    setLightboxIndex(-1);
    setDetail(null);
    setIsPlaying(false);
    if (videoRef.current) {
      videoRef.current.pause();
    }
  }, [flushPendingNote]);

  const loadSimilarById = useCallback(async (shotId: number) => {
    const request = ++similarityRequest.current;
    setLoadingSimilar(true);
    try {
      const result = await api.findSimilarLibraryShots(shotId);
      if (request === similarityRequest.current) {
        setSimilarTarget(result.target);
        setSimilarResult(result);
      }
    } catch (err) {
      if (request === similarityRequest.current) {
        setError(`无法查找相似镜头。${formatError(err)}`);
      }
    } finally {
      if (request === similarityRequest.current) setLoadingSimilar(false);
    }
  }, []);

  useEffect(() => {
    if (initialSimilarShotId == null) return;
    closeLightbox();
    setError("");
    setNotice(null);
    setSimilarTarget(null);
    setSimilarResult(null);
    onInitialSimilarConsumed?.();
    void loadSimilarById(initialSimilarShotId);
  }, [initialSimilarShotId, closeLightbox, loadSimilarById, onInitialSimilarConsumed]);

  function startSimilar(shot: LibraryShot) {
    closeLightbox();
    setError("");
    setNotice(null);
    setSimilarTarget(shot);
    setSimilarResult(null);
    void loadSimilarById(shot.id);
  }

  function leaveSimilar() {
    similarityRequest.current++;
    closeLightbox();
    setSimilarTarget(null);
    setSimilarResult(null);
    setLoadingSimilar(false);
    setError("");
    setNotice(null);
  }

  async function buildSimilarityIndex(shot: LibraryShot) {
    const request = similarityRequest.current;
    setBuildingIndex(true);
    setError("");
    try {
      const result = await api.backfillLibrarySimilarity();
      if (request === similarityRequest.current) {
        setNotice({ text: result.message });
        await loadSimilarById(shot.id);
      }
    } catch (err) {
      if (request === similarityRequest.current) {
        setError(`无法为旧镜头建索引。${formatError(err)}`);
      }
    } finally {
      setBuildingIndex(false);
    }
  }

  const stepLightboxShot = useCallback(
    (delta: number) => {
      if (!shots.length || lightboxIndex < 0) return;
      flushPendingNote();
      const nextIndex = (lightboxIndex + delta + shots.length) % shots.length;
      const nextShot = shots[nextIndex];
      setLightboxIndex(nextIndex);
      setIsPlaying(true);
      if (nextShot) {
        void loadShotDetail(nextShot);
      }
    },
    [shots, lightboxIndex, flushPendingNote, loadShotDetail],
  );

  function clearAllFilters() {
    setQuery("");
    setDebouncedQuery("");
    setFrameBucket("all");
    setSource("");
    setSelectedTags([]);
    setOffset(0);
  }

  async function revealInExplorer(path: string) {
    setError("");
    try {
      await invoke("reveal_in_explorer", { path });
    } catch (err) {
      setError(formatError(err));
    }
  }

  async function toggleStar(shot: LibraryShot) {
    if (pendingStars.current.has(shot.id)) return;
    pendingStars.current.add(shot.id);
    const nextStarred = !Boolean(shot.starred);
    // Optimistic update
    updateWallShot(shot.id, { starred: nextStarred });
    setDetail((prev) => (prev && prev.id === shot.id ? { ...prev, starred: nextStarred } : prev));
    setStarredCount((prev) => Math.max(0, prev + (nextStarred ? 1 : -1)));

    try {
      const updated = await api.updateLibraryShotMeta(shot.id, { starred: nextStarred });
      const actualStarred = Boolean(updated.starred ?? nextStarred);
      updateWallShot(shot.id, { starred: actualStarred });
      if (!includeUnstarred && !actualStarred) {
        setLibraryShots((prev) => prev.filter((item) => item.id !== shot.id));
      }
      setDetail((prev) => (prev && prev.id === shot.id ? updated : prev));
      setNotice({
        text: actualStarred ? "已将镜头收入参考库" : "已从参考库移出镜头",
      });
      onShotStarChanged?.(shot.id, actualStarred);
      if (!similarTarget && !includeUnstarred && !actualStarred && libraryShots.length === 1 && offset > 0) {
        setOffset(offset - PAGE_SIZE);
      }
      setRefresh((value) => value + 1);
    } catch (err) {
      // Rollback on failure
      updateWallShot(shot.id, { starred: !nextStarred });
      setDetail((prev) => (prev && prev.id === shot.id ? { ...prev, starred: !nextStarred } : prev));
      setStarredCount((prev) => Math.max(0, prev + (nextStarred ? -1 : 1)));
      setError(formatError(err));
    } finally {
      pendingStars.current.delete(shot.id);
    }
  }

  async function handleExportClip(id: number, shotCode: string) {
    if (exportingShotId === id || exportingMedia) return;
    setExportingShotId(id);
    setExportingMedia(true);
    setError("");
    try {
      const result = await api.exportLibraryClip(id);
      setNotice({
        text: `已导出 ${shotCode} 片段：${result.filename}（${result.frame_count} 帧）`,
        revealPath: result.path,
      });
    } catch (err) {
      setError(formatError(err));
    } finally {
      setExportingShotId(null);
      setExportingMedia(false);
    }
  }

  async function handleExportFrame(id: number, shotCode: string) {
    if (exportingMedia) return;
    setExportingMedia(true);
    setError("");
    try {
      const captureTime = videoRef.current ? videoRef.current.currentTime : currentTime;
      const result = await api.exportLibraryFrame(id, captureTime);
      setNotice({
        text: `已导出 ${shotCode} 高清帧：${result.filename}（${result.width}×${result.height}）`,
        revealPath: result.path,
      });
    } catch (err) {
      setError(formatError(err));
    } finally {
      setExportingMedia(false);
    }
  }

  async function handleCopySummary(shot: LibraryShot, fullDetail: LibraryShotDetail | null) {
    const fps = resolveShotFps(shot, fullDetail);
    const frames = resolveShotFrames(shot, fullDetail);
    const sourceLabel =
      fullDetail?.source?.display_name ||
      fullDetail?.source?.name ||
      fullDetail?.source?.video_filename ||
      shot.project_name ||
      shot.video_filename ||
      projectNameMap.get(shot.project_id) ||
      "";
    const lines = [
      `${shot.shot_id} | ${formatTimecode(shot.start_time)} - ${formatTimecode(shot.end_time)} | ${frames}f (${shot.duration.toFixed(2)}s · ${fps.toFixed(2)}fps)`,
    ];
    if (sourceLabel) {
      lines.push(`来源：${sourceLabel}`);
    }
    const noteText = (noteDraft || shot.note || "").trim();
    if (noteText) {
      lines.push(`笔记：${noteText}`);
    }
    const copied = await copyTextToClipboard(lines.join("\n"));
    if (copied) {
      setNotice({ text: `已复制 ${shot.shot_id} 帧数摘要` });
    } else {
      setError("复制失败，请检查系统剪贴板权限");
    }
  }

  async function handleLoadProject(projectId: number) {
    if (busy) return;
    flushPendingNote();
    onLoadingChange?.(true);
    try {
      await api.loadLibraryProject(projectId);
      closeLightbox();
      await onLoadProject?.();
    } catch (err) {
      setError(formatError(err));
    } finally {
      onLoadingChange?.(false);
    }
  }

  async function handleDeleteProject(projectId: number) {
    if (!confirm("删除此来源项目和分镜记录？源视频文件会保留。")) return;
    try {
      await api.deleteLibraryProject(projectId);
      if (activeLightboxShot?.project_id === projectId) {
        closeLightbox();
      }
      if (source === String(projectId)) {
        setSource("");
      }
      setRefresh((r) => r + 1);
      setNotice({ text: "已删除来源项目" });
    } catch (err) {
      setError(formatError(err));
    }
  }

  async function handleCreateBarTag() {
    const trimmed = barTagInput.trim();
    if (!trimmed) return;
    try {
      await api.createTag(trimmed);
      setBarTagInput("");
      setCreatingBarTag(false);
      await refreshMetadata();
      setNotice({ text: `已创建标签 #${trimmed}` });
    } catch (err) {
      setError(formatError(err));
    }
  }

  async function handleDeleteBarTag(tag: Tag) {
    if (!confirm(`删除标签 #${tag.name} 及其在镜头上的关联？`)) return;
    try {
      await api.deleteTag(tag.id);
      setSelectedTags((prev) => prev.filter((item) => item !== tag.name));
      setRefresh((r) => r + 1);
      if (activeLightboxShot) {
        void loadShotDetail(activeLightboxShot);
      }
    } catch (err) {
      setError(formatError(err));
    }
  }

  async function updateLightboxTags(nextTags: string[]) {
    if (!activeLightboxShot || savingTags) return;
    const targetId = activeLightboxShot.id;
    const deduped = Array.from(new Set(nextTags.map((t) => t.trim()).filter(Boolean)));
    setSavingTags(true);
    try {
      const updated = await api.setLibraryShotTags(targetId, deduped);
      setDetail((prev) => (prev && prev.id === targetId ? updated : prev));
      updateWallShot(targetId, { manual_tags: updated.manual_tags, tags: updated.tags ?? updated.manual_tags });
      await refreshMetadata();
    } catch (err) {
      setError(formatError(err));
    } finally {
      setSavingTags(false);
    }
  }

  async function addLightboxTag(rawName: string) {
    const name = rawName.trim();
    if (!name || !activeLightboxShot || savingTags) return;
    const currentManualTags = activeDetail?.manual_tags ?? resolveShotTags(activeLightboxShot);
    if (currentManualTags.includes(name)) {
      setTagInput("");
      return;
    }
    setTagInput("");
    try {
      if (!tags.some((t) => t.name === name)) {
        await api.createTag(name).catch(() => {});
      }
      await updateLightboxTags([...currentManualTags, name]);
    } catch (err) {
      setError(formatError(err));
    }
  }

  // Video control helpers in Lightbox
  const applyRate = useCallback((rate: number) => {
    setPlaybackRate(rate);
    playbackRateRef.current = rate;
    if (videoRef.current) {
      videoRef.current.playbackRate = rate;
    }
  }, []);

  const togglePlay = useCallback(() => {
    const video = videoRef.current;
    if (!video || !activeLightboxShot) return;
    const start = activeDetail?.start_time ?? activeLightboxShot.start_time;
    const end = activeDetail?.end_time ?? activeLightboxShot.end_time;
    if (video.paused) {
      if (video.currentTime < start || video.currentTime >= end) {
        video.currentTime = start;
        setCurrentTime(start);
      }
      video.playbackRate = playbackRateRef.current;
      setIsPlaying(true);
      void video.play().catch(() => {
        setIsPlaying(false);
      });
    } else {
      video.pause();
      setIsPlaying(false);
    }
  }, [activeLightboxShot, activeDetail]);

  const stepFrame = useCallback(
    (delta: number) => {
      const video = videoRef.current;
      if (!video || !activeLightboxShot) return;
      const start = activeDetail?.start_time ?? activeLightboxShot.start_time;
      const end = activeDetail?.end_time ?? activeLightboxShot.end_time;
      const fps = resolveShotFps(activeLightboxShot, activeDetail);
      video.pause();
      setIsPlaying(false);
      const next = Math.max(start, Math.min(end, video.currentTime + delta / fps));
      video.currentTime = next;
      setCurrentTime(next);
    },
    [activeLightboxShot, activeDetail],
  );

  // Lightbox keyboard shortcuts
  useEffect(() => {
    if (!activeLightboxShot) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeLightbox();
        return;
      }
      if (isEditableElement(event.target)) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;

      if (event.key === "ArrowLeft") {
        event.preventDefault();
        stepLightboxShot(-1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        stepLightboxShot(1);
      } else if (event.key === " " || event.code === "Space") {
        event.preventDefault();
        togglePlay();
      } else if (event.key === ",") {
        event.preventDefault();
        stepFrame(-1);
      } else if (event.key === ".") {
        event.preventDefault();
        stepFrame(1);
      } else if (event.key.toLowerCase() === "l") {
        event.preventDefault();
        setLoopShot((prev) => !prev);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeLightboxShot, closeLightbox, stepLightboxShot, togglePlay, stepFrame]);

  // Cleanup debounce timer on unmount
  useEffect(() => {
    return () => {
      if (noteSaveTimerRef.current) {
        clearTimeout(noteSaveTimerRef.current);
      }
    };
  }, []);

  const handleNoteChange = (nextValue: string) => {
    setNoteDraft(nextValue);
    setNoteStatus("");
    if (noteSaveTimerRef.current) {
      clearTimeout(noteSaveTimerRef.current);
    }
    if (!activeLightboxShot) return;
    const shotId = activeLightboxShot.id;
    noteSaveTimerRef.current = setTimeout(() => {
      noteSaveTimerRef.current = null;
      void persistNote(shotId, nextValue);
    }, 600);
  };

  // Compute Lightbox live frame & progress
  const lbStart = activeDetail?.start_time ?? activeLightboxShot?.start_time ?? 0;
  const lbEnd = activeDetail?.end_time ?? activeLightboxShot?.end_time ?? 0;
  const lbDuration = Math.max(0.001, lbEnd - lbStart);
  const lbFps = activeLightboxShot ? resolveShotFps(activeLightboxShot, activeDetail) : 24;
  const lbTotalFrames = activeLightboxShot
    ? resolveShotFrames(activeLightboxShot, activeDetail)
    : 1;
  const lbElapsed = Math.max(0, Math.min(lbDuration, currentTime - lbStart));
  const lbCurrentFrame = Math.min(lbTotalFrames, Math.max(1, Math.floor(lbElapsed * lbFps) + 1));
  const lbProgressPct = Math.max(0, Math.min(100, (lbElapsed / lbDuration) * 100));
  const lbTags = activeDetail?.manual_tags ?? (activeLightboxShot ? resolveShotTags(activeLightboxShot) : []);
  const lbSourceName =
    activeDetail?.source?.display_name ||
    activeDetail?.source?.name ||
    activeDetail?.source?.video_filename ||
    activeLightboxShot?.project_name ||
    activeLightboxShot?.video_filename ||
    (activeLightboxShot ? projectNameMap.get(activeLightboxShot.project_id) : "") ||
    "";

  return (
    <section className="library-view" aria-label="分镜灵感库">
      {reference && (
        <section className="library-similar-panel" aria-label="相似镜头视图">
          <div className="library-similar-reference">
            <div className="library-similar-thumbnail">
              {reference.thumbnail_path ? (
                <img src={api.libraryThumbnailUrl(reference.id)} alt="参照镜头缩略图" />
              ) : (
                <Icon name="film" size={18} />
              )}
            </div>
            <div className="library-similar-caption">
              <strong>参照镜头 · {reference.project_name || reference.video_filename || reference.shot_id}</strong>
              <span className="mono">
                {formatTimecode(reference.start_time)} — {formatTimecode(reference.end_time)}
                {` · ${resolveShotFrames(reference)} 帧`}
              </span>
            </div>
            <span className="chip" role="status">
              {loadingSimilar ? "正在找相似…" : `找到 ${similarResult?.items.length ?? 0} 个相似镜头`}
            </span>
            <button type="button" className="sm" onClick={leaveSimilar}>返回分镜库</button>
          </div>
          {similarResult && (
            <div className="library-similar-feedback">
              {similarResult.message && <span role="status">{similarResult.message}</span>}
              {similarResult.dino_available && similarResult.missing_indexed > 0 && (
                <button
                  type="button"
                  className="sm"
                  disabled={buildingIndex || loadingSimilar}
                  onClick={() => void buildSimilarityIndex(reference)}
                >
                  {buildingIndex ? "正在为旧镜头建索引…" : `为其余 ${similarResult.missing_indexed} 个旧镜头建索引`}
                </button>
              )}
            </div>
          )}
        </section>
      )}
      {/* Top 2-row minimal filter toolbar */}
      <section className="library-toolbar" hidden={Boolean(similarTarget)}>
        <div className="library-toolbar-row">
          <div className="library-search-box">
            <Icon name="search" size={14} />
            <input
              aria-label="搜索分镜"
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索个人笔记、标签、镜头号或来源片名…"
            />
          </div>

          <div className="library-collection-scope">
            <strong>已收录 {starredCount} 个镜头</strong>
            <label>
              <input
                type="checkbox"
                checked={includeUnstarred}
                onChange={(event) => setIncludeUnstarred(event.target.checked)}
              />
              包含未收录镜头
            </label>
          </div>

          <div className="frame-bucket-group" role="group" aria-label="按帧数筛选">
            {FRAME_BUCKETS.map((bucket) => (
              <button
                key={bucket.key}
                type="button"
                className={`bucket-btn ${frameBucket === bucket.key ? "active" : ""}`}
                aria-pressed={frameBucket === bucket.key}
                onClick={() => setFrameBucket(bucket.key)}
              >
                {bucket.label}
              </button>
            ))}
          </div>

          <select
            aria-label="来源影片"
            className="source-select"
            value={source}
            onChange={(e) => setSource(e.target.value)}
          >
            <option value="">全部来源影片</option>
            {projects.map((p) => (
              <option key={p.id} value={String(p.id)}>
                {p.name || p.video_filename}
              </option>
            ))}
          </select>

          <label className="size-slider-control">
            <span>视图大小</span>
            <input
              aria-label="视图大小"
              type="range"
              min={180}
              max={340}
              step={10}
              value={cardSize}
              onChange={(e) => setCardSize(Number(e.target.value))}
            />
          </label>

          <span role="status" className="chip mono result-count-pill">
            {loading ? (
              <>
                <span className="spinner" />
                搜索中…
              </>
            ) : (
              `${totalCount ?? shots.length} 镜`
            )}
          </span>

          <button
            type="button"
            className={`sm manage-sources-btn ${showSources ? "active" : ""}`}
            aria-expanded={showSources}
            onClick={() => setShowSources((prev) => !prev)}
          >
            <Icon name="film" size={13} />
            管理来源
          </button>
        </div>

        {/* Collapsible source management tray */}
        {showSources && (
          <div className="source-manager-tray" role="region" aria-label="管理来源项目">
            <div className="source-manager-head">
              <strong>已入库来源影片（{projects.length}）</strong>
              <span className="muted">点击项目筛选分镜，点击 × 删除切片记录（保留源视频）</span>
            </div>
            {projects.length > 0 ? (
              <div className="source-manager-list">
                {projects.map((p) => (
                  <div
                    key={p.id}
                    className={`source-manager-item ${source === String(p.id) ? "active" : ""}`}
                  >
                    <button
                      type="button"
                      className="source-manager-pick"
                      onClick={() => setSource(source === String(p.id) ? "" : String(p.id))}
                    >
                      <Icon name="film" size={13} />
                      <span className="source-manager-name">{p.name || p.video_filename}</span>
                      <small className="muted">{p.video_filename}</small>
                    </button>
                    <button
                      type="button"
                      className="source-manager-del"
                      aria-label={`删除来源 ${p.name || p.video_filename}`}
                      onClick={() => void handleDeleteProject(p.id)}
                    >
                      <Icon name="x" size={12} />
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <p className="muted">暂无来源影片</p>
            )}
          </div>
        )}

        {/* Row 2: Horizontal tag filter pills */}
        <div className="library-tag-row">
          <span className="tag-row-label">标签筛选</span>
          <div className="library-tag-bar">
            {tags.map((t) => {
              const active = selectedTags.includes(t.name);
              return (
                <span key={t.id} className={`tag-pill-wrap ${active ? "active" : ""}`}>
                  <button
                    type="button"
                    className="tag-pill-btn"
                    aria-pressed={active}
                    onClick={() =>
                      setSelectedTags((prev) =>
                        prev.includes(t.name)
                          ? prev.filter((item) => item !== t.name)
                          : [...prev, t.name],
                      )
                    }
                  >
                    #{t.name}
                  </button>
                  <button
                    type="button"
                    className="tag-pill-del"
                    aria-label={`删除标签 ${t.name}`}
                    onClick={() => void handleDeleteBarTag(t)}
                  >
                    ×
                  </button>
                </span>
              );
            })}

            {creatingBarTag ? (
              <span className="tag-inline-create">
                <input
                  aria-label="新建标签名"
                  autoFocus
                  value={barTagInput}
                  onChange={(e) => setBarTagInput(e.target.value)}
                  placeholder="输入标签名回车…"
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      void handleCreateBarTag();
                    } else if (e.key === "Escape") {
                      setCreatingBarTag(false);
                      setBarTagInput("");
                    }
                  }}
                />
                <button type="button" className="sm" onClick={() => void handleCreateBarTag()}>
                  创建
                </button>
                <button
                  type="button"
                  className="sm ghost"
                  onClick={() => {
                    setCreatingBarTag(false);
                    setBarTagInput("");
                  }}
                >
                  取消
                </button>
              </span>
            ) : (
              <button
                type="button"
                className="tag-new-btn"
                onClick={() => setCreatingBarTag(true)}
              >
                + 新建标签
              </button>
            )}
          </div>

          {hasActiveFilters && (
            <button type="button" className="reset-filters-btn" onClick={clearAllFilters}>
              重置筛选
            </button>
          )}
        </div>
      </section>

      {/* Feedback banners */}
      {error && (
        <div role="alert" className="alert library-banner">
          <Icon name="alert" size={15} />
          <span className="library-banner-text">{error}</span>
          <button
            type="button"
            className="sm ghost"
            aria-label="关闭错误提示"
            onClick={() => setError("")}
          >
            <Icon name="x" size={13} />
          </button>
        </div>
      )}

      {notice && (
        <div role="status" className="alert ok library-banner">
          <Icon name="check" size={15} />
          <span className="library-banner-text">{notice.text}</span>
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
          <button
            type="button"
            className="sm ghost"
            aria-label="关闭提示"
            onClick={() => setNotice(null)}
          >
            <Icon name="x" size={13} />
          </button>
        </div>
      )}

      {/* Full-width Eagle visual gallery */}
      <div className="library-gallery-scroll">
        {!similarTarget && !loadingSimilar && shots.length === 0 && !loading ? (
          <div className="library-empty">
            <Icon name="film" size={32} />
            <p>
              {!includeUnstarred && starredCount === 0 && !source
                ? "参考库还是空的，去「分析」页点击镜头星标，或在「分镜墙」批量挑选喜欢的镜头导入参考库"
                : hasActiveFilters ? "没有符合当前条件的镜头" : "暂无镜头"}
            </p>
            {hasActiveFilters && (
              <button type="button" onClick={clearAllFilters}>
                清除所有筛选
              </button>
            )}
          </div>
        ) : (
          <div
            className="library-grid"
            style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${cardSize}px, 1fr))` }}
          >
            {shots.map((shot, idx) => {
              const frames = resolveShotFrames(shot);
              const isFast = frames <= 12;
              const similarity = similarResult?.items[idx]?.similarity_percent;
              const displayTags = resolveShotTags(shot).slice(0, 4);
              const sourceLabel =
                shot.project_name ||
                shot.video_filename ||
                projectNameMap.get(shot.project_id) ||
                "";

              return (
                <article key={shot.id} className="eagle-card">
                  <div className="eagle-card-media">
                    <button
                      type="button"
                      className="eagle-card-open"
                      aria-label={`打开镜头 ${shot.shot_id}`}
                      onClick={() => openLightbox(idx)}
                    >
                      {shot.thumbnail_path ? (
                        <img
                          src={api.libraryThumbnailUrl(shot.id)}
                          alt={`${shot.shot_id} 缩略图`}
                          loading="lazy"
                        />
                      ) : (
                        <Icon name="film" size={24} />
                      )}
                    </button>

                    <button
                      type="button"
                      className={`eagle-star-btn ${shot.starred ? "is-starred" : ""}`}
                      aria-label={shot.starred ? `移出参考库 ${shot.shot_id}` : `收入参考库 ${shot.shot_id}`}
                      aria-pressed={Boolean(shot.starred)}
                      title={shot.starred ? "移出参考库" : "收入参考库"}
                      onClick={(e) => {
                        e.stopPropagation();
                        void toggleStar(shot);
                      }}
                    >
                      ★
                    </button>

                    <div className="eagle-card-hover-actions">
                      <button
                        type="button"
                        className="eagle-export-btn"
                        onClick={() => startSimilar(shot)}
                      >
                        {similarTarget ? "以它找相似" : "找相似"}
                      </button>
                      <button
                        type="button"
                        className="eagle-export-btn"
                        aria-label={`导出 ${shot.shot_id} MP4`}
                        disabled={exportingShotId === shot.id}
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleExportClip(shot.id, shot.shot_id);
                        }}
                      >
                        {exportingShotId === shot.id ? "导出中…" : "导出 MP4"}
                      </button>
                    </div>

                    <div className="eagle-card-badges">
                      {similarity != null && (
                        <span className="eagle-similarity-badge">{similarity}% 相似</span>
                      )}
                      <span className={`mono eagle-frame-badge ${isFast ? "is-fast" : ""}`}>
                        {frames}f
                      </span>
                      <span className="mono eagle-dur-badge">{shot.duration.toFixed(2)}s</span>
                    </div>
                  </div>

                  <div className="eagle-card-body" onClick={() => openLightbox(idx)}>
                    <div className="eagle-card-head">
                      <strong className="mono">{shot.shot_id}</strong>
                      <span className="eagle-card-source" title={sourceLabel}>
                        {sourceLabel}
                      </span>
                    </div>
                    <p className={`eagle-card-note ${shot.note ? "" : "is-empty"}`}>
                      {shot.note || "暂无笔记，点击添加…"}
                    </p>
                    {displayTags.length > 0 && (
                      <div className="eagle-card-tags">
                        {displayTags.map((tagName) => (
                          <span key={tagName} className="eagle-tag">
                            #{tagName}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}

        {!similarTarget && (offset > 0 || shots.length >= PAGE_SIZE) && (
          <nav aria-label="分镜库分页" className="library-pagination">
            <button
              type="button"
              className="sm"
              disabled={offset === 0 || loading}
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            >
              上一页
            </button>
            <span className="mono">第 {Math.floor(offset / PAGE_SIZE) + 1} 页</span>
            <button
              type="button"
              className="sm"
              disabled={shots.length < PAGE_SIZE || loading}
              onClick={() => setOffset(offset + PAGE_SIZE)}
            >
              下一页
            </button>
          </nav>
        )}
      </div>

      {/* Centered Slow-Mo Study Lightbox Modal */}
      {activeLightboxShot && (
        <div
          className="lightbox-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="慢放临摹灯箱"
          onClick={closeLightbox}
        >
          <div className="lightbox-modal" onClick={(e) => e.stopPropagation()}>
            {/* Left: Large slow-mo player */}
            <div className="lightbox-player-col">
              <div className="lightbox-player-head">
                <div className="lightbox-title-group">
                  <strong className="mono">{activeLightboxShot.shot_id}</strong>
                  {lbSourceName && <span className="lightbox-source">{lbSourceName}</span>}
                </div>
                <div className="lightbox-nav-actions">
                  <button
                    type="button"
                    className="sm"
                    disabled={shots.length <= 1}
                    title="上一个镜头（快捷键 ←）"
                    onClick={() => stepLightboxShot(-1)}
                  >
                    ← 上一镜
                  </button>
                  <button
                    type="button"
                    className="sm"
                    disabled={shots.length <= 1}
                    title="下一个镜头（快捷键 →）"
                    onClick={() => stepLightboxShot(1)}
                  >
                    下一镜 →
                  </button>
                  <button
                    type="button"
                    className="sm lightbox-close-btn"
                    aria-label="关闭灯箱"
                    title="关闭（快捷键 Esc）"
                    onClick={closeLightbox}
                  >
                    ✕
                  </button>
                </div>
              </div>

              <div className="lightbox-stage">
                <video
                  key={activeLightboxShot.id}
                  ref={videoRef}
                  src={api.librarySourceUrl(activeLightboxShot.id)}
                  playsInline
                  preload="metadata"
                  onLoadedMetadata={(e) => {
                    const video = e.currentTarget;
                    video.playbackRate = playbackRateRef.current;
                    video.currentTime = lbStart;
                    setCurrentTime(lbStart);
                    if (isPlayingRef.current) {
                      void video.play().catch(() => {
                        setIsPlaying(false);
                      });
                    }
                  }}
                  onTimeUpdate={(e) => {
                    const video = e.currentTarget;
                    const now = video.currentTime;
                    setCurrentTime(now);
                    if (now >= lbEnd) {
                      if (loopShotRef.current) {
                        video.currentTime = lbStart;
                        setCurrentTime(lbStart);
                        video.playbackRate = playbackRateRef.current;
                        if (!video.paused || isPlayingRef.current) {
                          void video.play().catch(() => {});
                        }
                      } else {
                        video.pause();
                        video.currentTime = lbEnd;
                        setCurrentTime(lbEnd);
                        setIsPlaying(false);
                      }
                    }
                  }}
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  onError={() =>
                    setError("源视频无法打开。请检查文件是否已移动、被替换，或编码是否受支持。")
                  }
                />
                <div className="lightbox-live-frame mono">
                  第 {String(lbCurrentFrame).padStart(2, "0")} / {lbTotalFrames} 帧
                </div>
              </div>

              <div className="lightbox-controls">
                <div
                  className="lightbox-progress-track"
                  role="slider"
                  aria-label="镜头播放进度"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(lbProgressPct)}
                  tabIndex={0}
                  onClick={(e) => {
                    const video = videoRef.current;
                    if (!video) return;
                    const rect = e.currentTarget.getBoundingClientRect();
                    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                    const nextTime = lbStart + ratio * lbDuration;
                    video.currentTime = nextTime;
                    setCurrentTime(nextTime);
                  }}
                >
                  <div
                    className="lightbox-progress-fill"
                    style={{ width: `${Math.max(2, lbProgressPct)}%` }}
                  />
                </div>

                <div className="lightbox-control-bar">
                  <div className="lightbox-transport">
                    <button
                      type="button"
                      className="sm"
                      aria-label="上一帧"
                      title="上一帧（快捷键 ,）"
                      onClick={() => stepFrame(-1)}
                    >
                      ‹ 上一帧
                    </button>
                    <button
                      type="button"
                      className="sm primary"
                      aria-label={isPlaying ? "暂停" : "播放"}
                      title="播放或暂停（快捷键 Space）"
                      onClick={togglePlay}
                    >
                      <Icon name={isPlaying ? "pause" : "play"} size={12} />
                      {isPlaying ? "暂停" : "播放"}
                    </button>
                    <button
                      type="button"
                      className="sm"
                      aria-label="下一帧"
                      title="下一帧（快捷键 .）"
                      onClick={() => stepFrame(1)}
                    >
                      下一帧 ›
                    </button>
                    <button
                      type="button"
                      className={`sm lightbox-loop-btn ${loopShot ? "active" : ""}`}
                      aria-pressed={loopShot}
                      title="循环播放此镜头（快捷键 L）"
                      onClick={() => setLoopShot((prev) => !prev)}
                    >
                      <Icon name="repeat" size={12} />
                      {loopShot ? "循环此镜" : "单次播放"}
                    </button>
                  </div>

                  <div className="lightbox-speed-group" role="group" aria-label="慢放倍率">
                    {SPEED_OPTIONS.map((rate) => (
                      <button
                        key={rate}
                        type="button"
                        className={`sm mono rate-btn ${playbackRate === rate ? "active" : ""}`}
                        aria-pressed={playbackRate === rate}
                        onClick={() => applyRate(rate)}
                      >
                        {rate === 1 ? "1.0x" : `${rate}x`}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            {/* Right: Rhythm header, star, note, manual tags & practical actions */}
            <aside className="lightbox-side-col">
              <div className="lightbox-rhythm-head">
                <div>
                  <div className="lightbox-frames-line">
                    <strong className="mono lightbox-frames-num">{lbTotalFrames} 帧</strong>
                    <span className="mono lightbox-dur-fps">
                      {activeLightboxShot.duration.toFixed(3)} 秒 · {lbFps.toFixed(0)}fps
                    </span>
                  </div>
                  <p className="mono lightbox-time-range">
                    {formatTimecode(lbStart)} — {formatTimecode(lbEnd)}
                  </p>
                </div>

                <button
                  type="button"
                  className={`sm lightbox-star-btn ${activeLightboxShot.starred ? "is-starred" : ""}`}
                  aria-pressed={Boolean(activeLightboxShot.starred)}
                  onClick={() => void toggleStar(activeLightboxShot)}
                >
                  <span aria-hidden="true">★</span>
                  <span>{activeLightboxShot.starred ? "已入参考库" : "收入参考库"}</span>
                </button>
              </div>

              <div className="lightbox-block">
                <div className="lightbox-block-head">
                  <label htmlFor="lightbox-note-input">个人扒片笔记</label>
                  <span className="lightbox-save-hint">
                    {noteStatus === "saving"
                      ? "保存中…"
                      : noteStatus === "saved"
                        ? "已自动保存"
                        : detailLoading
                          ? "读取中…"
                          : ""}
                  </span>
                </div>
                <textarea
                  id="lightbox-note-input"
                  rows={4}
                  value={noteDraft}
                  onChange={(e) => handleNoteChange(e.target.value)}
                  onBlur={() => {
                    if (noteSaveTimerRef.current) {
                      clearTimeout(noteSaveTimerRef.current);
                      noteSaveTimerRef.current = null;
                    }
                    void persistNote(activeLightboxShot.id, noteDraft);
                  }}
                  placeholder="记下这个镜头的转场思路、卡点节奏或构图亮点…"
                />
              </div>

              <div className="lightbox-block">
                <div className="lightbox-block-head">
                  <span>手动标签</span>
                  <span className="muted">点击快贴或输入添加</span>
                </div>

                <div className="lightbox-active-tags">
                  {lbTags.length > 0 ? (
                    lbTags.map((tagName) => (
                      <button
                        key={tagName}
                        type="button"
                        className="tag-chip removable"
                        disabled={savingTags}
                        onClick={() =>
                          void updateLightboxTags(lbTags.filter((item) => item !== tagName))
                        }
                      >
                        #{tagName} ×
                      </button>
                    ))
                  ) : (
                    <span className="muted">暂无标签</span>
                  )}
                </div>

                <div className="lightbox-tag-editor">
                  <input
                    aria-label="新增手动标签"
                    disabled={savingTags}
                    value={tagInput}
                    onChange={(e) => setTagInput(e.target.value)}
                    placeholder="添加标签后按回车…"
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void addLightboxTag(tagInput);
                      }
                    }}
                  />
                  <button
                    type="button"
                    className="sm"
                    disabled={savingTags || !tagInput.trim()}
                    onClick={() => void addLightboxTag(tagInput)}
                  >
                    添加
                  </button>
                </div>

                <div className="quick-tag-row">
                  {QUICK_TAGS.filter((t) => !lbTags.includes(t)).map((quickTag) => (
                    <button
                      key={quickTag}
                      type="button"
                      className="quick-tag-btn"
                      disabled={savingTags}
                      onClick={() => void addLightboxTag(quickTag)}
                    >
                      + {quickTag}
                    </button>
                  ))}
                </div>
              </div>

              <div className="lightbox-actions-footer">
                <div className="lightbox-action-grid">
                  <button
                    type="button"
                    className="primary sm"
                    disabled={exportingMedia}
                    onClick={() =>
                      void handleExportClip(activeLightboxShot.id, activeLightboxShot.shot_id)
                    }
                  >
                    <Icon name="export" size={13} />
                    导出 MP4
                  </button>
                  <button
                    type="button"
                    className="sm"
                    disabled={exportingMedia}
                    onClick={() =>
                      void handleExportFrame(activeLightboxShot.id, activeLightboxShot.shot_id)
                    }
                  >
                    <Icon name="frame" size={13} />
                    导出 PNG
                  </button>
                  <button
                    type="button"
                    className="sm"
                    onClick={() => void handleCopySummary(activeLightboxShot, activeDetail)}
                  >
                    <Icon name="copy" size={13} />
                    复制帧数摘要
                  </button>
                  <button
                    type="button"
                    className="sm"
                    disabled={busy}
                    onClick={() => void handleLoadProject(activeLightboxShot.project_id)}
                  >
                    <Icon name="open" size={13} />
                    载入工作台
                  </button>
                </div>

                <button
                  type="button"
                  className="sm lightbox-similar-btn"
                  onClick={() => startSimilar(activeLightboxShot)}
                >
                  <Icon name="search" size={13} />
                  找相似镜头
                </button>
              </div>
            </aside>
          </div>
        </div>
      )}
    </section>
  );
}
