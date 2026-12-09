export interface CutSceneRange {
  start: number;
  end: number;
}

const CUT_EPSILON = 1e-4;

export function extractCuts(scenes: readonly CutSceneRange[]): number[] {
  if (scenes.length <= 1) return [];
  return scenes.slice(0, -1).map(scene => scene.end);
}

export function findSceneIndexAt(
  scenes: readonly CutSceneRange[],
  time: number,
  selectedScene?: CutSceneRange | null,
): number {
  if (!scenes.length) return -1;
  if (selectedScene) {
    const selectedIndex = scenes.findIndex(
      scene =>
        Math.abs(scene.start - selectedScene.start) <= 1e-3 &&
        Math.abs(scene.end - selectedScene.end) <= 1e-3,
    );
    if (selectedIndex >= 0) return selectedIndex;
  }
  const index = scenes.findIndex(
    (scene, i) =>
      time >= scene.start - CUT_EPSILON &&
      (time < scene.end - CUT_EPSILON || (i === scenes.length - 1 && time <= scene.end + CUT_EPSILON)),
  );
  return index;
}

export function canSplitAt(
  scenes: readonly CutSceneRange[],
  time: number,
  minGap: number,
): { sceneIndex: number; cutTime: number } | null {
  if (!scenes.length || !Number.isFinite(time)) return null;
  const gap = Math.max(0.02, minGap);
  const sceneIndex = scenes.findIndex(
    scene => time >= scene.start + gap && time <= scene.end - gap,
  );
  if (sceneIndex < 0) return null;
  return { sceneIndex, cutTime: time };
}

export function splitCutAt(
  scenes: readonly CutSceneRange[],
  time: number,
  minGap: number,
): number[] | null {
  const split = canSplitAt(scenes, time, minGap);
  if (!split) return null;
  const cuts = extractCuts(scenes);
  return [...cuts.slice(0, split.sceneIndex), split.cutTime, ...cuts.slice(split.sceneIndex)];
}

export function canMergeScene(
  scenes: readonly CutSceneRange[],
  sceneIndex: number,
): boolean {
  return sceneIndex >= 0 && sceneIndex < scenes.length - 1;
}

export function mergeSceneWithNext(
  scenes: readonly CutSceneRange[],
  sceneIndex: number,
): number[] | null {
  if (!canMergeScene(scenes, sceneIndex)) return null;
  const cuts = extractCuts(scenes);
  return cuts.filter((_, idx) => idx !== sceneIndex);
}

export function clampCutTime(
  scenes: readonly CutSceneRange[],
  cutIndex: number,
  targetTime: number,
  duration: number,
  minGap: number,
): number | null {
  if (cutIndex < 0 || cutIndex >= scenes.length - 1) return null;
  const gap = Math.max(0.02, minGap);
  const leftBound = (cutIndex === 0 ? 0 : scenes[cutIndex].start) + gap;
  const rightBound = (cutIndex === scenes.length - 2 ? duration : scenes[cutIndex + 1].end) - gap;
  if (leftBound > rightBound) return null;
  return Math.max(leftBound, Math.min(rightBound, targetTime));
}

export function moveCut(
  scenes: readonly CutSceneRange[],
  cutIndex: number,
  targetTime: number,
  duration: number,
  minGap: number,
): number[] | null {
  const clamped = clampCutTime(scenes, cutIndex, targetTime, duration, minGap);
  if (clamped === null) return null;
  const cuts = extractCuts(scenes);
  if (Math.abs(cuts[cutIndex] - clamped) <= CUT_EPSILON) return null;
  const next = [...cuts];
  next[cutIndex] = clamped;
  return next;
}
