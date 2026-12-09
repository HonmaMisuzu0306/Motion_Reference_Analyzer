import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import {
  canMergeScene,
  canSplitAt,
  extractCuts,
  mergeSceneWithNext,
  moveCut,
  splitCutAt,
} from './cutEditing';
import { SelectionTimeline } from './SelectionTimeline';

const sampleScenes = [
  { shot_id: 'shot_001', start: 0, end: 2 },
  { shot_id: 'shot_002', start: 2, end: 5 },
  { shot_id: 'shot_003', start: 5, end: 8 },
];

describe('cutEditing helpers', () => {
  it('splits, merges, and moves internal cuts safely within bounds', () => {
    expect(extractCuts(sampleScenes)).toEqual([2, 5]);
    expect(canSplitAt(sampleScenes, 2.01, 0.04)).toBeNull();
    expect(splitCutAt(sampleScenes, 1.0, 0.04)).toEqual([1, 2, 5]);

    expect(canMergeScene(sampleScenes, 0)).toBe(true);
    expect(canMergeScene(sampleScenes, 2)).toBe(false);
    expect(mergeSceneWithNext(sampleScenes, 0)).toEqual([5]);

    expect(moveCut(sampleScenes, 0, 3.2, 8, 0.04)).toEqual([3.2, 5]);
    // Moving past neighbor clamps inside valid range instead of crossing over
    expect(moveCut(sampleScenes, 0, 7.0, 8, 0.04)).toEqual([4.96, 5]);
  });
});

describe('SelectionTimeline manual cut controls', () => {
  it('triggers split, merge, keyboard cut adjust, and undo/redo callbacks', () => {
    const onEditCuts = vi.fn();
    const onUndoCut = vi.fn();
    const onRedoCut = vi.fn();

    render(
      <SelectionTimeline
        duration={8}
        fps={25}
        range={{ start: 0, end: 2 }}
        scenes={sampleScenes}
        selectedScene={sampleScenes[0]}
        playhead={1.0}
        disabled={false}
        onRangeChange={vi.fn()}
        onEditCuts={onEditCuts}
        canUndoCut={true}
        canRedoCut={true}
        onUndoCut={onUndoCut}
        onRedoCut={onRedoCut}
        cutNotice="已更新 2 个镜头"
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: '拆分镜头' }));
    expect(onEditCuts).toHaveBeenNthCalledWith(1, [1, 2, 5]);

    fireEvent.click(screen.getByRole('button', { name: '合并下镜' }));
    expect(onEditCuts).toHaveBeenNthCalledWith(2, [5]);

    const firstHandle = screen.getByRole('slider', { name: '调整切点 1' });
    fireEvent.keyDown(firstHandle, { key: 'ArrowRight' });
    expect(onEditCuts).toHaveBeenNthCalledWith(3, [2.04, 5]);

    fireEvent.click(screen.getByRole('button', { name: '撤销' }));
    expect(onUndoCut).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole('button', { name: '重做' }));
    expect(onRedoCut).toHaveBeenCalledTimes(1);

    expect(screen.getByText('已更新 2 个镜头')).toBeTruthy();
  });
});
