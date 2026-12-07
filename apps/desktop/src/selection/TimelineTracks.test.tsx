import { fireEvent, render, screen } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { TransitionStrip } from './TimelineTracks';

it('转场轨使用半开视窗，不显示只接触两端的事件', () => {
  const pick = vi.fn();
  render(<TransitionStrip start={15} end={25} width={500} disabled={false} onPick={pick} scenes={[
    {shot_id:'S1',start:10,end:20,transition_in:{kind:'wipe',start:5,end:15,cut:10}},
    {shot_id:'S2',start:20,end:30,transition_in:{kind:'dissolve',start:15,end:25,cut:20}},
    {shot_id:'S3',start:30,end:40,transition_in:{kind:'fade',start:25,end:35,cut:30}},
  ]}/>);
  const buttons = screen.getAllByRole('button');
  expect(buttons).toHaveLength(1);
  expect(buttons[0].getAttribute('aria-label')).toBe('选取转场 [00:15.000, 00:25.000)');
  expect(buttons[0].textContent).toBe('转场');
  fireEvent.click(buttons[0]);
  expect(pick).toHaveBeenCalledWith({kind:'dissolve',start:15,end:25,cut:20});
});
