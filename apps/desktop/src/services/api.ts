import { fetch as tauriFetch } from "@tauri-apps/plugin-http";
import { isTauri } from "@tauri-apps/api/core";

import { apiEndpoint } from "./runtime";
import type { FramePosition, SelectionRecord, SelectionRequest } from "../selection/selection";

const fetch = isTauri() ? tauriFetch : window.fetch.bind(window);
const apiBase = () => `${apiEndpoint}/api/v1`;

export interface VideoInfo {
  filename: string;
  duration: number;
  width: number;
  height: number;
  fps: number;
  codec: string;
  bitrate: number;
  has_audio: boolean;
}

export interface TimeRange {
  start: number;
  end: number;
  duration: number;
}

export interface SceneTransition {
  kind:
    | "transition"
    | "dissolve"
    | "wipe"
    | "fade"
    | "unclassified"
    | "light_overlay"
    | "camera_motion";
  start: number;
  end: number;
  cut: number;
}

export type SceneTemporalEvent =
  | SceneTransition
  | { kind: "flash"; start: number; end: number; cut: null };

export interface PanelReplacement {
  type: "panel_replacement";
  start: number;
  end: number;
  region: [number, number, number, number];
}

export interface BrowseScene extends TimeRange {
  shot_id: string;
  transition_in?: SceneTransition;
  panel_events?: PanelReplacement[];
}

export interface SelectionMarker {
  id: string;
  kind: "frame" | "clip";
  start: number;
  end: number;
}

export interface MotionSample {
  source_time: number;
  segment_id: number;
  segment_start_time: number;
  translation_x_ratio: number;
  translation_y_ratio: number;
  scale_ratio: number;
  rotation_deg: number;
  translation_x_px?: number;
  translation_y_px?: number;
}

export interface MeasuredMotion {
  status?: string;
  method?: string;
  message?: string;
  frame_width?: number;
  frame_height?: number;
  translation_reference?: "legacy_top_left" | "frame_center";
  trajectory_status?: "not_measured" | "complete" | "partial";
  trajectory?: MotionSample[];
  mixed_support_pair_count?: number;
  long_baseline_check_count?: number;
  long_baseline_conflict_count?: number;
  spatially_limited_pair_count?: number;
  sampling_target_fps?: number | null;
  sample_count?: number;
  valid_pair_count?: number;
  total_pair_count?: number;
  translation_x_px?: number;
  translation_y_px?: number;
  translation_x_ratio?: number;
  translation_y_ratio?: number;
  scale_ratio?: number;
  scale_change_percent?: number;
  rotation_deg?: number;
  motion_strength?: string;
  stability?: number;
  shake_score?: number;
  confidence?: number;
  cv_analysis_ms?: number;
}

export interface MotionSummary {
  semantic_type?: string;
  semantic_confidence?: number;
  measured_type?: string;
  measured_confidence?: number;
  fused_type?: string;
  fused_confidence?: number;
  conflict?: boolean;
  measured_status?: string;
}

export interface AERecipe {
  animation_plan?: Record<string, unknown>;
  layers?: Array<{ role: string; suggestion: string }>;
  camera?: { type?: string; strength?: number; confidence?: number };
  transform?: Record<string, unknown>;
  measured_motion?: {
    status?: string;
    scale_change_percent?: number;
    translation_x_ratio?: number;
    translation_y_ratio?: number;
    rotation_deg?: number;
    motion_strength?: string;
    confidence?: number;
    notes?: string[];
  };
  effects?: string[];
  difficulty?: Record<string, string | number | boolean>;
}

export interface Shot {
  provider_versions?: Record<string, unknown> & {
    scene_transition_in?: SceneTransition;
    panel_events?: PanelReplacement[];
  };
  shot_id: string;
  library_id?: number | null;
  analysis_version?: string;
  time: TimeRange;
  frames: string[];
  measured_motion: MeasuredMotion;
  motion_summary?: MotionSummary;
  ae_recipe?: AERecipe;
  analysis_error?: string;
  starred?: boolean;
  note?: string;
  manual_tags?: string[];
}

export interface AudioAnalysis {
  status: "pending" | "ok" | "no_audio" | "silent" | "insufficient" | "error";
  message: string;
  tempo_bpm: number | null;
  beat_times: number[];
  beat_regularity: number;
  waveform: Array<{ time: number; rms: number }>;
  duration: number;
  cache_hit: boolean;
}

export interface StageProgress {
  status: "pending" | "running" | "completed" | "error" | "skipped";
  progress: number;
  completed: number;
  total: number;
  failed: number;
  message: string;
}

export interface AnalysisProgress {
  status: string;
  stage: string;
  overall_progress: number;
  message: string;
  current_shot: number | null;
  total_shots: number | null;
  started_at: number | null;
  completed_at: number | null;
  eta_seconds: number | null;
  error: { stage?: string; message?: string; shot?: string } | null;
  stages: Record<string, StageProgress>;
}

export interface ProjectStatus {
  status: string;
  message: string;
  video: VideoInfo | null;
  video_path: string | null;
  video_source_id: string;
  shot_count: number;
  progress: AnalysisProgress;
  library_warning?: string;
  library_project_id?: number | null;
  audio?: AudioAnalysis;
}

export interface LibraryProject {
  id: number;
  name: string;
  video_filename: string;
  video_duration: number;
  analysis_status: string;
  updated_at: string;
}

export interface LibraryShot {
  id: number;
  project_id: number;
  shot_id: string;
  start_time: number;
  end_time: number;
  duration: number;
  thumbnail_path: string | null;
  motion_type: string;
  has_text: boolean;
  tags: string[];
  motion_confidence: number;
  scene_type: string;
  starred?: boolean;
  note?: string;
  manual_tags?: string[];
  project_name?: string;
  video_filename?: string;
  video_fps?: number;
}

export interface LibraryShotDetail extends LibraryShot {
  starred?: boolean;
  note?: string;
  measured_motion: MeasuredMotion;
  motion_summary?: Record<string, unknown>;
  ae_recipe?: AERecipe;
  manual_tags: string[];
  automatic_tags: string[];
  analysis_version: string;
  pipeline_version: string;
  provider_versions: Record<string, unknown>;
  source: LibraryProject & {
    video_path: string;
    video_hash: string;
    name: string;
    video_fps?: number;
    display_name?: string;
  };
}

export interface SimilarLibraryShot extends LibraryShot {
  similarity: number;
  similarity_percent: number;
}

export interface SimilarShotsResult {
  target: LibraryShot;
  items: SimilarLibraryShot[];
  total_indexed: number;
  missing_indexed: number;
  dino_available: boolean;
  message: string;
}

export interface SimilarityBackfillResult {
  processed: number;
  updated: number;
  skipped: number;
  remaining: number;
  dino_available: boolean;
  message: string;
}

export interface Tag {
  id: number;
  name: string;
  color: string;
}

export interface FilterRequest {
  query?: string;
  motion_types?: string[];
  has_text?: boolean | null;
  min_duration?: number | null;
  max_duration?: number | null;
  min_frames?: number | null;
  max_frames?: number | null;
  starred_only?: boolean;
  tags?: string[];
  limit?: number;
  offset?: number;
  min_confidence?: number | null;
  max_confidence?: number | null;
  project_id?: number | null;
}

export interface UserSettings {
  schema_version: number;
  dino_model_path?: string;
}

export interface ExportClipRequest {
  video_source_id: string;
  start: number;
  end: number;
  filename_prefix?: string;
}

export interface ExportClipResult {
  status: string;
  path: string;
  filename: string;
  start: number;
  end: number;
  duration: number;
  frame_count: number;
}

export type ShotRange = Pick<BrowseScene, "shot_id" | "start" | "end">;
export type ActivityLevel = "flat" | "low" | "medium" | "high";

export interface PurifyScanRequest {
  video_source_id: string;
  scenes: ShotRange[];
}

export interface PurifyShot extends ShotRange {
  duration: number;
  activity_score: number;
  activity_level: ActivityLevel;
  is_flat: boolean;
  active_area_ratio: number;
  has_embedding: boolean;
}

export interface PurifyScanResult {
  dino_available: boolean;
  shots: PurifyShot[];
  summary: Record<ActivityLevel | "total", number>;
}

export interface PurifyMatchRequest extends PurifyScanRequest {
  seed_shot_ids: string[];
  min_similarity?: number;
}

export interface PurifyMatch {
  shot_id: string;
  similarity: number;
  similarity_percent: number;
  is_seed: boolean;
}

export interface PurifyMatchResult {
  dino_available: boolean;
  matches: PurifyMatch[];
  seed_shot_ids: string[];
  message: string;
}

export interface ExportClipsBatchRequest {
  video_source_id: string;
  clips: ShotRange[];
  folder_name?: string;
}

export interface ExportClipsBatchResult {
  directory: string;
  exported_count: number;
  failed_count: number;
  total_count: number;
  items: {
    shot_id: string;
    path: string;
    filename: string;
    frames: number;
    duration: number;
    error: string;
  }[];
}

export interface ExportFrameRequest {
  video_source_id: string;
  time: number;
  filename_prefix?: string;
  direction?: "current" | "presented";
}

export interface ExportFrameResult {
  status: string;
  path: string;
  filename: string;
  actual_time: number;
  width: number;
  height: number;
}

export type ClipExportResult = ExportClipResult;
export type FrameExportResult = ExportFrameResult;

export interface CacheCategory {
  key: string;
  label: string;
  bytes: number;
  file_count: number;
}

export interface CacheStats {
  total_bytes: number;
  file_count: number;
  categories: CacheCategory[];
}

export interface ClearCacheResult {
  cleared_bytes: number;
  cleared_files: number;
  remaining_bytes: number;
  remaining_files: number;
}

export interface DinoModelStatus {
  available: boolean;
  mode: "gpu" | "cpu" | "fallback";
  provider: string | null;
  provider_label: string;
  runtime_installed: boolean;
  configured_path: string;
  active_path: string | null;
  default_path: string;
  source: "env" | "settings" | "default" | "none";
  message: string;
  error: string | null;
}

export interface HardwareInfo {
  ram_bytes?: number | null;
  gpu_name?: string | null;
  vram_bytes?: number | null;
}

export interface ModelStatus {
  dino: DinoModelStatus;
  hardware: HardwareInfo;
}

export interface ManagedProject {
  id: number;
  name: string;
  internal_name: string;
  video_filename: string;
  updated_at: string;
  shot_count: number;
  source_available: boolean;
}

export interface SessionState {
  project_id: number | null;
  shot_library_id: number | null;
  shot_id: string | null;
}

async function mutate(path: string, method: "PUT" | "DELETE", body?: unknown) {
  const response = await fetch(`${apiBase()}${path}`, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    throw await responseError(response);
  }
  return response.json();
}

async function responseError(response: Response): Promise<Error> {
  const text = await response.text();
  try {
    const detail = JSON.parse(text)?.detail;
    if (typeof detail === "string") return new Error(detail);
  } catch {
    // Non-JSON errors still carry a useful status and response body.
  }
  return new Error(`HTTP ${response.status}: ${text}`);
}

async function post(path: string, body?: unknown) {
  const options: RequestInit = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  };
  if (body !== undefined) {
    options.body = JSON.stringify(body);
  }
  const res = await fetch(`${apiBase()}${path}`, options);
  if (!res.ok) {
    throw await responseError(res);
  }
  return res.json();
}

async function get(path: string) {
  const res = await fetch(`${apiBase()}${path}`);
  if (!res.ok) {
    throw await responseError(res);
  }
  return res.json();
}

export function getFrameUrl(
  shotId: string,
  frameName: string,
  libraryId?: number | null,
): string {
  const name = frameName.replace(/\\/g, "/").split("/").pop() || frameName;
  const query = libraryId == null ? "" : `?library_id=${libraryId}`;
  return `${apiBase()}/shots/${encodeURIComponent(shotId)}/frame/${encodeURIComponent(name)}${query}`;
}

export const api = {
  framePosition: (
    pid: number,
    time: number,
    pts?: number,
    direction: "current" | "previous" | "next" | "presented" = "current",
  ) =>
    get(
      `/projects/${pid}/frame-position?time=${time}&direction=${direction}${
        pts == null ? "" : `&pts=${pts}`
      }`,
    ) as Promise<FramePosition>,

  previewUrl: (value: string) => `${apiEndpoint}${value}`,

  submitSelection: (pid: number, request: SelectionRequest) =>
    post(`/projects/${pid}/selection-analyses`, request) as Promise<{ record_id: string }>,

  selectionRecords: (pid: number, offset = 0) =>
    get(`/projects/${pid}/selection-analyses?limit=20&offset=${offset}`) as Promise<{
      items: SelectionRecord[];
      total: number;
      markers?: SelectionMarker[];
    }>,

  selectionRecord: (id: string) =>
    get(`/selection-analyses/${encodeURIComponent(id)}`) as Promise<SelectionRecord>,

  verifySelectionSource: (id: string) =>
    get(`/selection-analyses/${encodeURIComponent(id)}/source-check`) as Promise<{
      source_available: boolean;
    }>,

  selectionAssetUrl: (id: string, name: string) =>
    `${apiBase()}/selection-analyses/${encodeURIComponent(id)}/assets/${name
      .split("/")
      .map(encodeURIComponent)
      .join("/")}`,

  exportSelection: (id: string, format: "json" | "markdown") =>
    post(`/selection-analyses/${encodeURIComponent(id)}/export`, { format }) as Promise<{
      path: string;
    }>,

  importVideo: (path: string) => post("/video/import", { path }),

  sceneIndex: (identity: string) =>
    get(`/video/scene-index?identity=${encodeURIComponent(identity)}`) as Promise<{
      video_source_id: string;
      scenes: BrowseScene[];
    }>,

  frameCounts: (source: string, ranges: Array<[number, number]>) =>
    post("/video/frame-counts", { video_source_id: source, ranges }) as Promise<{
      frame_counts: number[];
    }>,

  updateSceneIndex: (videoSourceId: string, cuts: number[]) =>
    mutate("/video/scene-index", "PUT", {
      video_source_id: videoSourceId,
      cuts,
    }) as Promise<{
      video_source_id: string;
      scenes: BrowseScene[];
      manual_edited: boolean;
    }>,

  resetSceneIndex: (identity: string) =>
    mutate(`/video/scene-index?identity=${encodeURIComponent(identity)}`, "DELETE") as Promise<{
      video_source_id: string;
      scenes: BrowseScene[];
      manual_edited: boolean;
    }>,

  editProjectCuts: (videoSourceId: string, cuts: number[]) =>
    post("/shots/edit-cuts", {
      video_source_id: videoSourceId,
      cuts,
    }) as Promise<{
      status: string;
      video_source_id: string;
      shots: Shot[];
      recomputed_count: number;
      preserved_count: number;
      preserved_tag_count: number;
      library_warning?: string;
    }>,

  sceneThumbnailUrl: (identity: string, scene: BrowseScene) =>
    `${apiBase()}/video/scene-thumbnail?identity=${encodeURIComponent(identity)}&start=${
      scene.start
    }&end=${scene.end}`,

  analyzeVideo: () => post("/video/analyze"),

  purifyScan: (request: PurifyScanRequest) =>
    post("/video/purify/scan", request) as Promise<PurifyScanResult>,

  purifyMatch: (request: PurifyMatchRequest) =>
    post("/video/purify/match", request) as Promise<PurifyMatchResult>,

  analyzeAudio: (force = false) => post("/video/analyze-audio", { force }),

  videoSourceUrl: (identity: string) =>
    `${apiBase()}/video/source?identity=${encodeURIComponent(identity)}`,

  projectStatus: () => get("/project/status") as Promise<ProjectStatus>,

  listShots: () => get("/shots") as Promise<{ shots: Shot[]; video_source_id: string }>,

  getShot: (id: string) => get(`/shots/${id}`) as Promise<Shot>,

  getFrameUrl,

  exportJson: () => post("/export/json"),

  exportMarkdown: () => post("/export/markdown"),

  exportClip: (request: ExportClipRequest) =>
    post("/export/clip", request) as Promise<ExportClipResult>,

  exportClipsBatch: (request: ExportClipsBatchRequest) =>
    post("/export/clips/batch", request) as Promise<ExportClipsBatchResult>,

  exportFrame: (request: ExportFrameRequest) =>
    post("/export/frame", request) as Promise<ExportFrameResult>,

  cacheStats: () => get("/cache/stats") as Promise<CacheStats>,

  clearCache: () => post("/cache/clear") as Promise<ClearCacheResult>,

  listLibraryProjects: () => get("/library/projects") as Promise<{ projects: LibraryProject[] }>,

  getLibraryProject: (id: number) =>
    get(`/library/projects/${id}`) as Promise<{ project: LibraryProject; shots: LibraryShot[] }>,

  loadLibraryProject: (id: number) =>
    post(`/library/projects/${id}/load`) as Promise<{ status: string; shot_count: number }>,

  deleteLibraryProject: (id: number) => mutate(`/library/projects/${id}`, "DELETE"),

  saveToLibrary: () => post("/library/save"),

  batchStarLibraryShots: (shotIds: number[], starred: boolean) =>
    post("/library/shots/batch-star", { shot_ids: shotIds, starred }) as Promise<{
      updated_ids: number[];
      starred: boolean;
      starred_count: number;
    }>,

  curateRangesToLibrary: (
    videoSourceId: string,
    ranges: { start: number; end: number; shot_id?: string }[],
  ) =>
    post("/library/curate-ranges", { video_source_id: videoSourceId, ranges }) as Promise<{
      status: "ok";
      project_id: number;
      curated_count: number;
      shot_ids: number[];
      starred_count: number;
    }>,

  getLibraryShot: (id: number) => get(`/library/shots/${id}`) as Promise<LibraryShotDetail>,

  findSimilarLibraryShots: (
    id: number,
    options?: { limit?: number; min_similarity?: number; project_id?: number; starred_only?: boolean },
  ) => {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(options ?? {})) {
      if (value != null) params.set(key, String(value));
    }
    const query = params.size ? `?${params}` : "";
    return get(`/library/shots/${id}/similar${query}`) as Promise<SimilarShotsResult>;
  },

  backfillLibrarySimilarity: (options?: { project_id?: number | null; limit?: number }) =>
    post("/library/embeddings/backfill", options) as Promise<SimilarityBackfillResult>,

  libraryThumbnailUrl: (id: number) => `${apiBase()}/library/shots/${id}/thumbnail`,

  librarySourceUrl: (id: number) => `${apiBase()}/library/shots/${id}/source`,

  setLibraryShotTags: (id: number, tags: string[]) =>
    mutate(`/library/shots/${id}/tags`, "PUT", { tags }) as Promise<LibraryShotDetail>,

  updateLibraryShotMeta: (id: number, body: { starred?: boolean; note?: string }) =>
    mutate(`/library/shots/${id}/meta`, "PUT", body) as Promise<LibraryShotDetail>,

  exportLibraryClip: (id: number) =>
    post(`/library/shots/${id}/export/clip`) as Promise<ClipExportResult>,

  exportLibraryFrame: (id: number, time?: number) =>
    post(`/library/shots/${id}/export/frame`, time == null ? {} : { time }) as Promise<FrameExportResult>,

  deleteTag: (id: number) => mutate(`/tags/${id}`, "DELETE"),

  listTags: () => get("/tags") as Promise<{ tags: Tag[] }>,

  createTag: (name: string, color: string = "#3b82f6") => post("/tags", { name, color }),

  getSettings: () => get("/settings") as Promise<UserSettings>,

  putSettings: (value: UserSettings) => mutate("/settings", "PUT", value) as Promise<UserSettings>,

  modelStatus: () => get("/models/status") as Promise<ModelStatus>,

  listProjects: () => get("/projects") as Promise<{ projects: ManagedProject[] }>,

  saveProject: () => post("/project/save") as Promise<{ project_id: number }>,

  renameProject: (id: number, name: string) => mutate(`/projects/${id}/name`, "PUT", { name }),

  relinkProject: (id: number, path: string) => post(`/projects/${id}/relink`, { path }),

  getSession: () => get("/session") as Promise<SessionState>,

  putSession: (value: SessionState) => mutate("/session", "PUT", value),

  importLegacyLibrary: (source_db: string, source_root: string) =>
    post("/projects/import-legacy", { source_db, source_root }),

  setShotTags: (shotId: string, tags: string[]) => post(`/shots/${shotId}/tags`, { tags }),

  searchLibrary: (filters: FilterRequest) =>
    post("/search", filters) as Promise<{
      shots: LibraryShot[];
      motion_types: string[];
      starred_count?: number;
      total_count?: number;
    }>,
};
