import { invoke, isTauri } from "@tauri-apps/api/core";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type ActivityLevel,
  type BrowseScene,
  type ExportClipsBatchResult,
  type PurifyMatchResult,
  type PurifyScanRequest,
  type PurifyScanResult,
  type ShotRange,
} from "../services/api";

const MAX_SEEDS = 5;
const MAX_BATCH = 500;
const DEFAULT_THRESHOLD = 62;
const modelHint = "未检测到视觉模型，请在设置页配置 DINOv2 权重后使用角色/场景提纯";
const filters = {
  all: "全部",
  moving: "去黑场与站桩",
  high: "仅高动态",
  removed: "被过滤项",
};
type ActivityFilter = keyof typeof filters;

export const activityLabels: Record<ActivityLevel, string> = {
  flat: "黑白场过场",
  low: "站桩",
  medium: "常规动态",
  high: "高动态",
};

function shotRange({ shot_id, start, end }: BrowseScene): ShotRange {
  return { shot_id, start, end };
}

function passesFilter(level: ActivityLevel | undefined, filter: ActivityFilter) {
  if (filter === "all") return true;
  if (filter === "high") return level === "high";
  return filter === "moving"
    ? level === "medium" || level === "high"
    : level === "flat" || level === "low";
}

export function usePurify(source: string, scenes: BrowseScene[], enabled: boolean) {
  const scope = useMemo(() => enabled && source && scenes.length
    ? JSON.stringify({ video_source_id: source, scenes: scenes.map(shotRange) })
    : "", [source, scenes, enabled]);
  const [scan, setScan] = useState<{ scope: string; result: PurifyScanResult } | null>(null);
  const [scanFailed, setScanFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [filter, setFilter] = useState<ActivityFilter>("all");
  const [seedIds, setSeedIds] = useState<string[]>([]);
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  const [matchAttempt, setMatchAttempt] = useState(0);
  const [match, setMatch] = useState<PurifyMatchResult | null>(null);
  const [matchFailed, setMatchFailed] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportResult, setExportResult] = useState<ExportClipsBatchResult | null>(null);
  const [exportError, setExportError] = useState("");
  const revision = useRef(0);

  useEffect(() => {
    setScan(null);
    setScanFailed(false);
    setFilter("all");
    setSeedIds([]);
    setThreshold(DEFAULT_THRESHOLD);
    setMatchAttempt(0);
    setMatch(null);
    setMatchFailed(false);
    setExporting(false);
    setExportResult(null);
    setExportError("");
    if (!scope) return;

    const started = ++revision.current;
    void api.purifyScan(JSON.parse(scope) as PurifyScanRequest).then((result) => {
      if (revision.current === started) setScan({ scope, result });
    }).catch(() => {
      if (revision.current === started) setScanFailed(true);
    });
    return () => { revision.current++; };
  }, [scope, attempt]);

  const scanResult = scan?.scope === scope ? scan.result : null;
  const canMatch = scanResult?.dino_available === true && match?.dino_available !== false;
  useEffect(() => {
    if (!scope || !matchAttempt || !scanResult?.dino_available) return;
    let current = true;
    const timer = setTimeout(() => {
      void api.purifyMatch({
        ...JSON.parse(scope) as PurifyScanRequest,
        seed_shot_ids: seedIds,
        min_similarity: threshold / 100,
      }).then((result) => {
        if (current) setMatch(result);
      }).catch(() => {
        if (current) setMatchFailed(true);
      });
    }, 150);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [scope, scanResult, matchAttempt, seedIds, threshold]);

  function clearMatches() {
    setMatchAttempt(0);
    setMatch(null);
    setMatchFailed(false);
  }

  function toggleSeed(id: string) {
    if (!canMatch || (!seedIds.includes(id) && seedIds.length >= MAX_SEEDS)) return;
    clearMatches();
    setSeedIds((ids) => ids.includes(id) ? ids.filter((seed) => seed !== id) : [...ids, id]);
  }

  const activityById = useMemo(
    () => new Map(scanResult?.shots.map((shot) => [shot.shot_id, shot.activity_level])),
    [scanResult],
  );
  const matchById = useMemo(
    () => new Map(match?.matches.map((item) => [item.shot_id, item.similarity_percent])),
    [match],
  );
  const matched = scanResult && match?.dino_available === true;
  const candidates = useMemo(
    () => matched ? scenes.filter((scene) => matchById.has(scene.shot_id)) : scenes,
    [scenes, matched, matchById],
  );
  const visibleScenes = useMemo(
    () => scanResult ? candidates.filter((scene) => passesFilter(activityById.get(scene.shot_id), filter)) : scenes,
    [scanResult, scenes, candidates, activityById, filter],
  );
  const visibleIds = useMemo(() => new Set(visibleScenes.map((scene) => scene.shot_id)), [visibleScenes]);
  const matching = Boolean(matchAttempt && !match && !matchFailed);

  async function exportVisible() {
    setExporting(true);
    setExportResult(null);
    setExportError("");
    const started = revision.current;
    try {
      const result = await api.exportClipsBatch({
        video_source_id: source,
        clips: visibleScenes.map(shotRange),
      });
      if (revision.current === started) setExportResult(result);
    } catch {
      if (revision.current === started) setExportError("批量导出失败，请检查源视频和导出目录后重试。");
    } finally {
      if (revision.current === started) setExporting(false);
    }
  }

  async function openFolder() {
    if (!exportResult) return;
    const started = revision.current;
    setExportError("");
    try {
      await invoke("reveal_in_explorer", { path: exportResult.directory });
    } catch {
      if (revision.current === started) setExportError("无法打开素材文件夹，可复制路径手动打开。");
    }
  }

  return {
    scanResult, scanFailed, filter, setFilter, seedIds, threshold, canMatch, matching, matched,
    matchFailed, toggleSeed, activityById, matchById, candidates, visibleScenes, visibleIds,
    modelMessage: match?.message || modelHint,
    retryScan: () => setAttempt((value) => value + 1),
    clearSeeds: () => {
      setSeedIds([]);
      clearMatches();
    },
    clearMatches,
    updateThreshold: (value: number) => {
      if (value === threshold) return;
      setThreshold(value);
      setMatch(null);
      setMatchFailed(false);
    },
    findMatches: () => {
      setMatchAttempt((value) => value + 1);
      setMatch(null);
      setMatchFailed(false);
    },
    exporting, exportResult, exportError, exportVisible, openFolder,
  };
}

interface PurifyToolbarProps {
  purify: ReturnType<typeof usePurify>;
  toolsBusy: boolean;
  onCurate: (scenes: BrowseScene[]) => void;
}

export function PurifyToolbar({ purify, toolsBusy, onCurate }: PurifyToolbarProps) {
  const {
    scanResult, scanFailed, filter, setFilter, seedIds, threshold, canMatch, matching, matched,
    matchFailed, activityById, candidates, visibleScenes, modelMessage, exporting, exportResult, exportError,
  } = purify;
  if (!scanResult) {
    return scanFailed ? (
      <div className="storyboard-feedback is-error" role="alert">
        素材扫描失败，请重试。
        <button type="button" className="sm" onClick={purify.retryScan}>重试扫描</button>
      </div>
    ) : (
      <p className="storyboard-feedback" role="status">正在扫描全片镜头…</p>
    );
  }

  const counts = matched
    ? candidates.reduce((totals, { shot_id }) => {
      const level = activityById.get(shot_id);
      if (level) totals[level]++;
      return totals;
    }, { flat: 0, low: 0, medium: 0, high: 0, total: candidates.length })
    : scanResult.summary;
  const filterCounts = {
    all: counts.total, moving: counts.medium + counts.high, high: counts.high, removed: counts.flat + counts.low,
  };
  const count = visibleScenes.length;
  const thresholdLabel = threshold < 55 ? "宽松" : threshold < 75 ? "适中" : "严格";
  return (
    <div className="purify-toolbar">
      <div className="purify-controls" role="group" aria-label="动态度筛查">
        <span className="purify-label">动态度筛查</span>
        {(Object.keys(filters) as ActivityFilter[]).map((key) => (
          <button
            key={key}
            type="button"
            className={`sm ${filter === key ? "active" : ""}`}
            aria-pressed={filter === key}
            onClick={() => setFilter(key)}
          >
            {filters[key]} ({filterCounts[key]})
          </button>
        ))}
      </div>
      <div className="purify-controls" role="group" aria-label="角色与场景提纯">
        <span className="purify-label">角色 / 场景</span>
        {canMatch ? (
          <>
            <span className="purify-hint">
              {seedIds.length ? `已选 ${seedIds.length} / ${MAX_SEEDS} 个示例` : "点卡片选示例，推荐 1～3 个"}
            </span>
            <button type="button" className="sm" disabled={!seedIds.length || matching} onClick={purify.findMatches}>
              {matching ? "正在匹配…" : "捞出同角色/场景"}
            </button>
            <label className="purify-threshold">
              匹配宽松度
              <input type="range" min={10} max={99} value={threshold} aria-label="匹配宽松度"
                aria-valuetext={`${thresholdLabel} ${threshold}%`}
                onChange={(event) => purify.updateThreshold(Number(event.target.value))} />
              <output>{thresholdLabel} {threshold}%</output>
            </label>
            <button type="button" className="sm ghost" disabled={!seedIds.length} onClick={purify.clearSeeds}>
              清除示例
            </button>
            {matched && (
              <button type="button" className="sm ghost" onClick={purify.clearMatches}>清除匹配结果</button>
            )}
            {matchFailed && <span role="alert">匹配失败，请重试。</span>}
          </>
        ) : <span className="purify-hint">{modelMessage}</span>}
      </div>
      <div className="purify-controls">
        <button
          type="button" className="sm primary" disabled={toolsBusy || matching || exporting || !count || count > MAX_BATCH}
          onClick={() => void purify.exportVisible()}
        >
          {exporting ? "正在导出 MP4…" : `批量导出当前 ${count} 镜 (MP4)`}
        </button>
        <button type="button" className="sm ghost" disabled={toolsBusy || matching || !count}
          onClick={() => onCurate(visibleScenes)}>
          将当前 {count} 镜导入参考库
        </button>
        {count > MAX_BATCH && <span className="purify-hint">每次最多导出 500 镜，请先缩小筛选范围。</span>}
      </div>
      {exportResult && (
        <div className="storyboard-feedback purify-export-feedback">
          <span role="status">已导出 {exportResult.exported_count} / {exportResult.total_count} 镜
            {exportResult.failed_count > 0 && `，失败 ${exportResult.failed_count} 镜`}</span>
          {exportResult.exported_count > 0 && isTauri() && (
            <button type="button" className="sm" onClick={() => void purify.openFolder()}>
              打开素材文件夹
            </button>
          )}
          {(!isTauri() || exportError) && <span className="purify-path">{exportResult.directory}</span>}
          {exportResult.failed_count > 0 && (
            <details>
              <summary>查看失败镜头</summary>
              <ul>
                {exportResult.items.filter((item) => item.error).map((item, index) => (
                  <li key={index}>{item.shot_id} · {item.error}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
      {exportError && <div className="storyboard-feedback is-error" role="alert">{exportError}</div>}
    </div>
  );
}
