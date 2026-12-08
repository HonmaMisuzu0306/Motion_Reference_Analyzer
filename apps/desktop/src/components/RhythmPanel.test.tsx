import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { AudioAnalysis } from '../services/api';
import { RhythmPanel } from './RhythmPanel';

const emptyAudio: AudioAnalysis = {
  status: 'no_audio', message: '', tempo_bpm: null, beat_times: [], beat_regularity: 0,
  waveform: [], duration: 10, cache_hit: false,
};

it('未分析和无音轨时只提示音频状态，不显示空节拍统计', () => {
  const analyze = vi.fn();
  const view = render(<RhythmPanel busy={false} onAnalyze={analyze}><div>镜头轨道</div></RhythmPanel>);
  expect(screen.getByRole('status').textContent).toBe('未分析音频');
  expect(screen.getByText('镜头轨道')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: '分析音频' }));
  expect(analyze).toHaveBeenCalledOnce();
  expect(screen.queryByText('BPM（估计）')).toBeNull();
  expect(screen.queryByText('估计节拍')).toBeNull();

  view.rerender(<RhythmPanel audio={emptyAudio} busy={false} onAnalyze={analyze}><div>镜头轨道</div></RhythmPanel>);
  expect(screen.getByRole('status').textContent).toBe('视频无音轨');
  expect(screen.queryByText('BPM（估计）')).toBeNull();
  expect(screen.queryByText('估计节拍')).toBeNull();
});

it('成功分析和仅有少量节拍的音频仍显示节拍参考', () => {
  const analyze = vi.fn();
  const view = render(<RhythmPanel audio={{ ...emptyAudio, status: 'ok', tempo_bpm: 120, beat_times: [1, 1.5] }}
    busy={false} onAnalyze={analyze}><div>音频轨道</div></RhythmPanel>);
  expect(screen.getByRole('status').textContent).toBe('音频已分析');
  expect(screen.getByText('120.0')).toBeTruthy();
  expect(screen.getByText('2')).toBeTruthy();
  expect(screen.getByText('估计节拍')).toBeTruthy();

  view.rerender(<RhythmPanel audio={{ ...emptyAudio, status: 'insufficient', beat_times: [1] }}
    busy={false} onAnalyze={analyze}><div>音频轨道</div></RhythmPanel>);
  expect(screen.getByRole('status').textContent).toBe('节拍不足');
  expect(screen.getByText('1')).toBeTruthy();
  expect(screen.getByText('估计节拍')).toBeTruthy();
});
