import { it, expect } from 'vitest';
import { labelValue } from './labels';
it('运动翻译且保留未知原值和素材内容', () => {
  expect(labelValue('motion','zoom_in')).toBe('推近');
  expect(labelValue('motion','future_motion')).toBe('未识别（future_motion）');
  expect(labelValue('motion',null)).toBe('暂无');
  expect(labelValue('strength','light')).toBe('轻微');
});
