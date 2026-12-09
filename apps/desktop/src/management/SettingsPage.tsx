import { useCallback, useEffect, useState, type FormEvent } from "react";
import { invoke, isTauri } from "@tauri-apps/api/core";
import {
  api,
  type CacheStats,
  type DinoModelStatus,
  type ModelStatus,
  type UserSettings,
} from "../services/api";
import { Icon } from "../design/icons";

function dinoStatusLabel(dino?: DinoModelStatus): string {
  if (!dino) return "模型状态暂不可用";
  if (dino.mode === "gpu") return dino.provider_label || "DirectML GPU 加速";
  if (dino.mode === "cpu") return dino.provider_label || "CPU 推理";
  return dino.provider_label || "轻量分镜回退";
}

function dinoStatusTone(dino?: DinoModelStatus): string {
  if (!dino) return "";
  if (dino.available) return "green";
  if (dino.error) return "red";
  return "orange";
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function SettingsPage({ busy }: { busy: boolean }) {
  const [settings, setSettings] = useState<UserSettings>();
  const [modelStatus, setModelStatus] = useState<ModelStatus>();
  const [cacheStats, setCacheStats] = useState<CacheStats>();
  const [checking, setChecking] = useState(false);
  const [saving, setSaving] = useState(false);
  const [clearingCache, setClearingCache] = useState(false);
  const [loadingCache, setLoadingCache] = useState(true);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  const disabled = busy || saving;

  const refreshModelStatus = useCallback(async () => {
    setChecking(true);
    try {
      const next = await api.modelStatus();
      setModelStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setChecking(false);
    }
  }, []);

  const refreshCacheStats = useCallback(async () => {
    setLoadingCache(true);
    setError("");
    try {
      const stats = await api.cacheStats();
      setCacheStats(stats);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingCache(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    void api.getSettings()
      .then((loadedSettings) => {
        if (!active) return;
        setSettings({
          schema_version: loadedSettings.schema_version,
          dino_model_path: loadedSettings.dino_model_path ?? "",
        });
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      });
    setChecking(true);
    void api.modelStatus()
      .then((status) => {
        if (active) setModelStatus(status);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setChecking(false);
      });

    void api
      .cacheStats()
      .then((stats) => {
        if (active) setCacheStats(stats);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoadingCache(false);
      });

    return () => {
      active = false;
    };
  }, []);

  async function chooseDinoModel() {
    if (!settings) return;
    try {
      const selected = await invoke<string | null>("select_onnx_model");
      if (selected) {
        setSettings({ ...settings, dino_model_path: selected });
        setNotice("");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  function resetDinoPath() {
    if (!settings) return;
    setSettings({ ...settings, dino_model_path: "" });
    setNotice("已恢复默认路径，点击保存设置后生效");
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!settings) return;
    setSaving(true);
    setNotice("");
    setError("");
    try {
      const saved = await api.putSettings({
        schema_version: settings.schema_version,
        dino_model_path: (settings.dino_model_path ?? "").trim(),
      });
      setSettings({
        schema_version: saved.schema_version,
        dino_model_path: saved.dino_model_path ?? "",
      });
      try {
        const refreshed = await api.modelStatus();
        setModelStatus(refreshed);
      } catch (err) {
        setModelStatus(undefined);
        setError(err instanceof Error ? err.message : String(err));
      }
      setNotice("设置已保存，下次分析生效");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  async function handleClearCache() {
    setClearingCache(true);
    setNotice("");
    setError("");
    try {
      const result = await api.clearCache();
      try {
        const refreshed = await api.cacheStats();
        setCacheStats(refreshed);
      } catch {
        setCacheStats({
          total_bytes: result.remaining_bytes,
          file_count: result.remaining_files,
          categories: [],
        });
      }
      const remaining = result.remaining_files > 0 ? `，仍有 ${result.remaining_files} 个文件，可稍后重试` : "";
      setNotice(
        `已清理临时缓存：释放 ${formatBytes(result.cleared_bytes)}（共 ${result.cleared_files} 个文件）${remaining}`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setClearingCache(false);
    }
  }

  const dino = modelStatus?.dino;
  const tone = dinoStatusTone(dino);

  return (
    <section className="management-page settings-page">
      <div className="page-heading">
        <div>
          <span className="eyebrow">Preferences</span>
          <h2>设置</h2>
          <p className="muted">管理自动分镜模型与本地临时缓存。正在分析时模型设置不可更改。</p>
        </div>
      </div>

      {error && (
        <p role="alert" className="page-notice">
          {error}
        </p>
      )}
      {notice && (
        <p role="status" className="page-notice ok">
          {notice}
        </p>
      )}

      {settings && (
        <form onSubmit={save}>
          <fieldset disabled={disabled} className="management-card">
            <legend>自动分镜模型（DINOv2 ONNX）</legend>

            <div className={`status-banner ${tone}`}>
              <span className="tile-icon">
                <Icon name="scan" size={18} />
              </span>
              <div className="status-banner-body">
                <div className="status-banner-title">
                  <strong>{checking ? "正在检测…" : dinoStatusLabel(dino)}</strong>
                  {dino && (
                    <span className={`chip ${tone === "green" ? "green" : ""}`}>
                      {dino.mode === "gpu"
                        ? "GPU 加速"
                        : dino.mode === "cpu"
                          ? "CPU 推理"
                          : "轻量回退"}
                    </span>
                  )}
                </div>
                {dino?.message && <p className="muted">{dino.message}</p>}
                {dino?.error && (
                  <p className="muted" role="alert">
                    {dino.error}
                  </p>
                )}
              </div>
              <button
                type="button"
                disabled={checking || saving}
                onClick={() => void refreshModelStatus()}
              >
                <Icon name="reset" size={14} />
                {checking ? "正在检测…" : "重新检测"}
              </button>
            </div>

            <div className="path-meta">
              <p className="muted mono">
                生效路径：{dino?.active_path || "未加载（当前使用轻量分镜回退）"}
              </p>
              {dino?.default_path && (
                <p className="muted mono">默认路径：{dino.default_path}</p>
              )}
            </div>

            <label>
              本地 DINOv2 权重文件（.onnx）
              <div className="path-control">
                <input
                  placeholder={dino?.default_path || "留空则自动检查默认缓存目录"}
                  value={settings.dino_model_path ?? ""}
                  onChange={(event) =>
                    setSettings({ ...settings, dino_model_path: event.target.value })
                  }
                />
                {isTauri() && (
                  <button type="button" onClick={() => void chooseDinoModel()}>
                    选择文件
                  </button>
                )}
                <button
                  type="button"
                  disabled={disabled || !settings.dino_model_path}
                  onClick={resetDinoPath}
                >
                  恢复默认
                </button>
              </div>
            </label>
            <p className="muted">
              优先使用 DirectML GPU 加速；留空且默认目录无权重时自动回退为轻量分镜。
            </p>

            <div className="card-footer-actions">
              <span className="muted">修改将在下次分析时生效</span>
              <button type="submit" className="primary" disabled={disabled}>
                {saving ? "保存中…" : "保存设置"}
              </button>
            </div>
          </fieldset>
        </form>
      )}

      <section className="management-card" aria-label="存储与临时缓存">
        <h3>
          <Icon name="save" size={16} />
          存储与临时缓存
        </h3>

        <div className="cache-summary-row">
          <div className="cache-total">
            <strong className="mono">
              {cacheStats
                ? `${formatBytes(cacheStats.total_bytes)} · ${cacheStats.file_count} 个文件`
                : "正在统计缓存占用…"}
            </strong>
            <p className="muted">仅清理缩略图与临时缓存，不会删除分镜库收藏与项目。</p>
          </div>
          <div className="cache-actions">
            <button
              type="button"
              disabled={loadingCache || clearingCache}
              onClick={() => void refreshCacheStats()}
            >
              <Icon name="reset" size={14} />
              {loadingCache ? "刷新中…" : "刷新"}
            </button>
            <button
              type="button"
              disabled={busy || loadingCache || clearingCache || !cacheStats}
              onClick={() => void handleClearCache()}
            >
              {clearingCache ? "清理中…" : "清理临时缓存"}
            </button>
          </div>
        </div>

        {cacheStats && cacheStats.categories.length > 0 && (
          <ul className="cache-category-list">
            {cacheStats.categories.map((category) => (
              <li key={category.key} className="cache-category-item">
                <span>{category.label}</span>
                <span className="mono muted">
                  {formatBytes(category.bytes)} · {category.file_count} 个文件
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </section>
  );
}
