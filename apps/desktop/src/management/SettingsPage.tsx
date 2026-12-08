import { useEffect, useState, type FormEvent } from 'react';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { api, type UserSettings } from '../services/api';

const modelDirectories = [
  { key: 'detection_dir', label: '检测模型目录' },
  { key: 'recognition_dir', label: '识别模型目录' },
] as const;

export function SettingsPage({ busy }: { busy: boolean }) {
  const [settings, setSettings] = useState<UserSettings>();
  const [notice, setNotice] = useState('');
  const [saving, setSaving] = useState(false);
  const disabled = busy || saving;

  useEffect(() => {
    void api.getSettings().then(setSettings).catch(error => setNotice(String(error)));
  }, []);

  function updateOcrModel(index: number, changes: Partial<UserSettings['ocr_models'][number]>) {
    if (!settings) return;
    setSettings({
      ...settings,
      ocr_models: settings.ocr_models.map((row, rowIndex) => rowIndex === index ? { ...row, ...changes } : row),
    });
  }

  async function chooseDirectory(index: number, key: typeof modelDirectories[number]['key']) {
    const path = await invoke<string | null>('select_directory');
    if (path) updateOcrModel(index, { [key]: path });
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!settings) return;
    setSaving(true);
    try {
      setSettings(await api.putSettings(settings));
      setNotice('设置已保存，下次分析生效');
    } catch (error) {
      setNotice(String(error));
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="management-page settings-page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">Preferences</span>
          <h2>分析设置</h2>
          <p className="muted">配置本机服务和已下载模型。正在分析时设置不可更改。</p>
        </div>
      </div>
      {notice && <p role="status" className="page-notice">{notice}</p>}
      {settings && (
        <form onSubmit={save}>
          <fieldset disabled={disabled} className="management-card">
            <legend>本地视觉模型</legend>
            <label>
              Ollama 本机服务地址
              <input value={settings.ollama_url} onChange={event => setSettings({ ...settings, ollama_url: event.target.value })} />
            </label>
            <label>
              模型标识
              <input value={settings.qwen_model_id} onChange={event => setSettings({ ...settings, qwen_model_id: event.target.value })} />
            </label>
            <p className="muted">例如 qwen3-vl:4b；在模型页确认已安装且支持图像输入</p>
          </fieldset>
          <fieldset disabled={disabled} className="management-card">
            <legend>OCR 本地推理模型</legend>
            <p>已有模型可在“模型”页直接选用，或在此选择包含 inference 文件的目录，无需重复下载。需要其他模型时请查看 <a target="_blank" rel="noreferrer" href="https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html">PaddleOCR 官方模型页</a>。</p>
            {settings.ocr_models.map((row, index) => (
              <div className="ocr-model-row" key={index}>
                <label>
                  识别语言
                  <select value={row.language} onChange={event => updateOcrModel(index, { language: event.target.value })}>
                    <option value="ch">中文/英文</option>
                    <option value="japan">日语</option>
                    <option value="en">英文</option>
                  </select>
                </label>
                {modelDirectories.map(({ key, label }) => (
                  <label key={key}>
                    {label}
                    <div className="path-control">
                      <input value={row[key]} onChange={event => updateOcrModel(index, { [key]: event.target.value })} />
                      {isTauri() && <button type="button" onClick={() => chooseDirectory(index, key)}>选择目录</button>}
                    </div>
                  </label>
                ))}
                <button type="button" onClick={() => setSettings({
                  ...settings,
                  ocr_models: settings.ocr_models.filter((_, rowIndex) => rowIndex !== index),
                })}>移除此配置</button>
              </div>
            ))}
            <button type="button" onClick={() => setSettings({
              ...settings,
              ocr_models: [...settings.ocr_models, { language: 'ch', detection_dir: '', recognition_dir: '', orientation_dir: null }],
            })}>添加 OCR 配置</button>
            <p className="muted">未配置的方向分类等辅助模型已禁用。软件不会代为下载模型。</p>
          </fieldset>
          <div className="save-bar">
            <span className="muted">修改将在下次分析时生效</span>
            <button className="primary" disabled={disabled}>保存设置</button>
          </div>
        </form>
      )}
    </section>
  );
}
