import type { VideoInfo } from "../services/api";

export interface FrameSummaryScene {
  shot_id: string;
  start: number;
  end: number;
  duration?: number;
}

export function formatTimecode(seconds: number): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
  const totalMs = Math.round(safe * 1000);
  const ms = totalMs % 1000;
  const totalSeconds = Math.floor(totalMs / 1000);
  const sec = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const min = totalMinutes % 60;
  const hours = Math.floor(totalMinutes / 60);

  const msStr = String(ms).padStart(3, "0");
  const secStr = String(sec).padStart(2, "0");
  const minStr = String(min).padStart(2, "0");

  if (hours > 0) {
    const hourStr = String(hours).padStart(2, "0");
    return `${hourStr}:${minStr}:${secStr}.${msStr}`;
  }
  return `${minStr}:${secStr}.${msStr}`;
}

export function frameCountForDuration(duration: number, fps: number): number {
  if (!Number.isFinite(duration) || duration <= 0 || !Number.isFinite(fps) || fps <= 0) {
    return 0;
  }
  return Math.max(1, Math.round(duration * fps));
}

function sceneDuration(scene: FrameSummaryScene): number {
  if (typeof scene.duration === "number" && Number.isFinite(scene.duration) && scene.duration >= 0) {
    return scene.duration;
  }
  return Math.max(0, scene.end - scene.start);
}

function formatShotLine(index: number, scene: FrameSummaryScene, frames: number): string {
  const num = String(index + 1).padStart(3, "0");
  const dur = sceneDuration(scene);
  return `${num} | ${formatTimecode(scene.start)} - ${formatTimecode(scene.end)} | ${frames}f (${dur.toFixed(2)}s)`;
}

export function formatFullFrameSummary(
  video: VideoInfo,
  scenes: readonly FrameSummaryScene[],
  counts: readonly number[],
): string {
  const header = `【片名】${video.filename} (${video.width}×${video.height} · ${video.fps.toFixed(2)} fps · 共 ${scenes.length} 镜 · ${formatTimecode(video.duration)})`;
  if (scenes.length === 0) {
    return header;
  }
  const lines = scenes.map((scene, index) => formatShotLine(index, scene, counts[index]));
  return [header, ...lines].join("\n");
}

export function coveredSummaryScenes(
  range: { start: number; end: number },
  scenes: readonly FrameSummaryScene[],
) {
  return scenes
    .map((scene, index) => ({ scene, index }))
    .filter(({ scene }) => scene.start < range.end && scene.end > range.start);
}

export function formatRangeFrameSummary(
  video: VideoInfo,
  range: { start: number; end: number },
  scenes: readonly FrameSummaryScene[],
  counts: readonly number[],
): string {
  const start = Math.max(0, Math.min(range.start, range.end));
  const end = Math.max(start, Math.max(range.start, range.end));
  const duration = Math.max(0, end - start);
  const [totalFrames, ...shotCounts] = counts;

  const lines = [
    `【选区帧数】${video.filename} (${video.width}×${video.height} · ${video.fps.toFixed(2)} fps)`,
    `选区范围：${formatTimecode(start)} - ${formatTimecode(end)} | 共 ${totalFrames}f (${duration.toFixed(2)}s)`,
  ];

  const covered = coveredSummaryScenes({ start, end }, scenes);

  if (covered.length > 0) {
    lines.push(`覆盖镜头（共 ${covered.length} 镜）：`);
    covered.forEach(({ scene, index }, row) => {
      lines.push(formatShotLine(index, scene, shotCounts[row]));
    });
  }

  return lines.join("\n");
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fallback to execCommand below.
    }
  }

  if (typeof document === "undefined" || !document.body) {
    return false;
  }

  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.left = "-9999px";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  textarea.select();

  try {
    return typeof document.execCommand === "function" ? document.execCommand("copy") : false;
  } catch {
    return false;
  } finally {
    document.body.removeChild(textarea);
  }
}
