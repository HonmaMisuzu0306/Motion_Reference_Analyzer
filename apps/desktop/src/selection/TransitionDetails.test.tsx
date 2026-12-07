import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { TransitionDetails } from './TransitionDetails';
import { SelectionDetail } from './SelectionDetail';
import type { SelectionRecord } from './selection';

it('通用转场显示区间和时长，可回看切点并沿用选区播放', () => {
  const seek=vi.fn(),play=vi.fn();
  render(<TransitionDetails transition={{kind:'transition',start:8,end:12,cut:10}} onSeek={seek} onPlay={play}/>);
  expect(screen.getByText(/源区间 \[8.000, 12.000\) 秒 · 时长 4.000 秒/)).toBeTruthy();
  fireEvent.click(screen.getByRole('button',{name:'回看切点 10.000 秒'}));
  expect(seek).toHaveBeenCalledWith(10);
  fireEvent.click(screen.getByRole('button',{name:'播放转场选区'}));
  expect(play).toHaveBeenCalledWith(8,12);
  expect(screen.queryByRole('img')).toBeNull();
  expect(screen.queryByText(/类型推测|自动测量/)).toBeNull();
});

it('普通片段记录与旧类别共用通用详情，过滤闪光事件', async () => {
  const record:SelectionRecord={id:'clip',project_id:1,kind:'clip',status:'done',request:{kind:'clip',start:6,end:14},
    result:{schema_version:1,kind:'clip',source_hash:'hash',time:{start:6,end:14},warnings:[],
      scene_transitions:[{kind:'flash',start:6,end:7,cut:null},{kind:'wipe',start:8,end:12,cut:10}]},
    progress:{},error:'',warnings:[],created_at:'2026-11-18T00:00:00Z'};
  const seek=vi.fn();
  render(<SelectionDetail record={record} onSeek={seek} onPlay={vi.fn()} onClose={vi.fn()}/>);
  const details=screen.getByRole('region',{name:'转场详情'});
  expect(screen.getAllByRole('region',{name:'转场详情'})).toHaveLength(1);
  expect(screen.queryByText(/擦除|闪光转场|类型推测/)).toBeNull();
  await act(async()=>{fireEvent.click(within(details).getByRole('button',{name:'回看切点 10.000 秒'}))});
  expect(seek).toHaveBeenCalledWith(10);
});
