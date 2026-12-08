import { findTypographyRecipe } from './components/typographyRecipe';
import { AnalysisFields } from './i18n/AnalysisFields';
import { initializeRuntime,pollBackend,type BackendStatus } from './services/runtime';
import { useCallback, useEffect, useMemo, useState, useRef } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
  api,
  type AudioAnalysis,
  type AnalysisProgress,
  type NormalizedBBox,
  type ProjectStatus,
  type Shot,
  type StageProgress,
  type TextTrack,
  type VideoInfo,
} from "./services/api";
import { LibraryView } from "./components/LibraryView";
import { MotionTrajectoryView } from './components/MotionTrajectoryView';
import { globalTotalsUnavailable } from './i18n/labels';
import { MotionMeasurementSummary } from './components/MotionMeasurementSummary';
import { AnimationPlanView } from './components/AnimationPlanView';
import "./App.css";
import { Workbench } from './workbench/Workbench';
import { ToolbarMenu } from './workbench/ToolbarMenu';
import { DEFAULT_LAYOUT, loadLayout, saveLayout } from './workbench/layout';
import { MraMark, Icon, type IconName } from './design/icons';
import type { ReactNode } from 'react';
import { labelValue, displayRecipeText, formatRecipeNumber, formatRecipeRange, formatSamplingRate } from './i18n/labels';
import { ProjectsPage } from './management/ProjectsPage';
import { ModelsPage } from './management/ModelsPage';
import { SettingsPage } from './management/SettingsPage';
import './management/management.css';
import { useSelectionRecords } from './selection/SelectionRecords';
import type { SelectionRequest } from './selection/selection';

type AnalysisStatus = ProjectStatus["status"];

function shotKey(shot: Shot): string {
  return shot.library_id == null ? shot.shot_id : `${shot.shot_id}:${shot.library_id}`;
}

const STATUS_LABELS: Record<string, string> = {
  idle: "空闲",
  imported: "已导入视频",
  processing: "分析中",
  preparing: "准备分析",
  scene_detect: "正在分镜",
  extract_frames: "正在提取代表帧",
  audio_analysis: "正在分析音频",
  vision_analysis: "正在 AI 视觉分析",
  cv_analysis: "正在 CV 运动测量",
  cv_motion_analysis: "正在 CV 运动测量",
  recipe_generation: "正在生成 AE 制作建议",
  generating_recipe: "正在生成 AE 制作建议",
  saving: "正在保存结果",
  done: "分析完成",
  completed_with_warnings: "分析完成（含警告）",
  error: "发生错误",
};

const STAGE_ORDER = [
  "preparing",
  "scene_detect",
  "extract_frames",
  "audio_analysis",
  "vision_analysis",
  "cv_analysis",
  "ocr_analysis",
  "typography_analysis",
  "recipe_generation",
  "saving",
];

const STAGE_LABELS: Record<string, string> = {
  preparing: "准备",
  scene_detect: "镜头检测",
  extract_frames: "代表帧提取",
  audio_analysis: "音频分析",
  vision_analysis: "AI 视觉分析",
  cv_analysis: "CV 运动分析",
  ocr_analysis: "OCR 文字识别",
  typography_analysis: "文字与排版分析",
  recipe_generation: "AE 制作建议",
  saving: "保存结果",
};

function formatElapsed(seconds: number): string {
  const m = Math.floor(seconds / 60)
    .toString()
    .padStart(2, "0");
  const s = (seconds % 60).toString().padStart(2, "0");
  return `${m}:${s}`;
}

function _positionLabel(bbox: NormalizedBBox | undefined): string {
  if (!bbox) return "unknown";
  const cx = bbox.x + bbox.width / 2;
  const cy = bbox.y + bbox.height / 2;
  const h = cx < 0.35 ? "left" : cx > 0.65 ? "right" : "center";
  const v = cy < 0.35 ? "top" : cy > 0.65 ? "bottom" : "center";
  if (v === "center") return h;
  if (h === "center") return v;
  return `${v}_${h}`;
}

function TypographyRecipeView({
  recipe,
  shot,
}: {
  recipe: TextTrack;
  shot: Shot;
}) {
  const analysis = recipe.typography_analysis;
  const aeRecipe = findTypographyRecipe(shot.ae_recipe?.typography ?? [], recipe);

  return (
    <div className="typography-recipe">
      {analysis && (
        <>
          <p>
            <strong>用途：</strong> {labelValue("value", analysis.role)}
          </p>
          <p>
            <strong>风格：</strong> {labelValue("value", analysis.style_family)} / {labelValue("value", analysis.weight)} /{" "}
            {labelValue("value", analysis.tracking)}
          </p>
          <p>
            <strong>颜色：</strong> {labelValue("value", analysis.dominant_color)} (
            {labelValue("value", analysis.contrast_level)} 对比度)
          </p>
          <p>
            <strong>画面观察：</strong>
          </p>
          <ul>
            {analysis.observations.map((note, i) => (
              <li key={i}>{note}</li>
            ))}
          </ul>
          <p>
            <strong>AE 实现推测：</strong>
          </p>
          <ul>
            {analysis.ae_hypothesis.map((note, i) => (
              <li key={i}>{note}</li>
            ))}
          </ul>
        </>
      )}
      {aeRecipe && (
        <>
          <p>
            <strong>建议动画：</strong>
          </p>
          <AnalysisFields value={aeRecipe.suggested_animation}/>
          <p className="recipe-note">{aeRecipe.notes}</p>
        </>
      )}
    </div>
  );
}
function useElapsed(progress: AnalysisProgress | null): number {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const update = () => {
      if (!progress?.started_at) {
        setElapsed(0);
        return;
      }
      const startMs = progress.started_at * 1000;
      const endMs = progress.completed_at ? progress.completed_at * 1000 : Date.now();
      setElapsed(Math.max(0, Math.floor((endMs - startMs) / 1000)));
    };

    update();
    const timer = setInterval(update, 1000);
    return () => clearInterval(timer);
  }, [progress]);

  return elapsed;
}

function StageIcon({ status }: { status: StageProgress["status"] }) {
  if (status === "completed") return <span className="stage-icon completed"><Icon name="check" size={11}/></span>;
  if (status === "running") return <span className="stage-icon running" />;
  if (status === "error") return <span className="stage-icon error">!</span>;
  return <span className="stage-icon pending" />;
}

function ProgressPanel({
  progress,
  elapsed,
}: {
  progress: AnalysisProgress;
  elapsed: number;
}) {
  const isDone = progress.status === "done" || progress.status === "completed_with_warnings";
  const isError = progress.status === "error";

  return (
    <section className={`progress-panel ${isDone ? "done" : isError ? "failed" : "running"}`}>
      <div className="progress-header">
        <div className="progress-title">
          {isDone ? <span className="progress-badge ok"><Icon name="check" size={13}/></span> : isError ? <span className="progress-badge err">!</span> : <span className="spinner" />}
          <strong>{STATUS_LABELS[progress.status] || progress.status}</strong>
          {progress.message && !isDone && (
            <span className="progress-message">{progress.message}</span>
          )}
        </div>
        <div className="progress-meta">
          <span><Icon name="clock" size={13}/>已用时 <b className="mono">{formatElapsed(elapsed)}</b></span>
          {!isDone && !isError && (
            <span>
              {progress.eta_seconds != null
                ? <>本阶段预计剩余 <b className="mono">{formatElapsed(Math.ceil(progress.eta_seconds))}</b></>
                : "正在估算…"}
            </span>
          )}
          <span className="progress-pct mono">{Math.round(progress.overall_progress * 100)}%</span>
        </div>
      </div>

      <div className="progress-bar">
        <div
          className="progress-bar-fill"
          style={{ width: `${Math.max(0, Math.min(1, progress.overall_progress)) * 100}%` }}
        />
      </div>

      {isError && progress.error && (
        <div className="progress-error">
          <p>
            <strong>阶段:</strong> {progress.error.stage || "unknown"}
          </p>
          {progress.error.shot && (
            <p>
              <strong>镜头：</strong> {progress.error.shot}
            </p>
          )}
          <p>
            <strong>错误:</strong> {progress.error.message || "未知错误"}
          </p>
        </div>
      )}

      {!isDone && !isError && (
        <ol className="stage-list">
          {STAGE_ORDER.map((key) => {
            const stage = progress.stages[key];
            if (!stage) return null;
            return (
              <li key={key} className={`stage-item ${stage.status}`}>
                <StageIcon status={stage.status} />
                <span className="stage-name">{STAGE_LABELS[key] || key}</span>
                {stage.status === "running" && stage.total > 0 && (
                  <span className="stage-count">
                    {stage.completed + stage.failed}/{stage.total}
                  </span>
                )}
                {stage.status === "error" && stage.failed > 0 && (
                  <span className="stage-count warn">{stage.failed} 失败</span>
                )}
              </li>
            );
          })}
        </ol>
      )}

      {isDone && (
        <div className="progress-summary">
          <p>
            分析完成 · <b>{progress.total_shots ?? 0}</b> 个镜头 · 总耗时 <b className="mono">{formatElapsed(elapsed)}</b>
          </p>
        </div>
      )}
    </section>
  );
}

function App() {
  const restoring=useRef(true);
  const statusRevision=useRef(0);
  const [backend,setBackend]=useState<BackendStatus>({status:'starting',endpoint:null,owned:false,instance_id:'',message:'正在启动本地分析服务…'});
  const [bootAttempt,setBootAttempt]=useState(0);
  const [video, setVideo] = useState<VideoInfo | null>(null);
  const [audio, setAudio] = useState<AudioAnalysis>();
  const [videoSource, setVideoSource] = useState("");
  const [importSequence, setImportSequence] = useState(0);
  const [status, setStatus] = useState<AnalysisStatus>("idle");
  const [statusMessage, setStatusMessage] = useState("");
  const [progress, setProgress] = useState<AnalysisProgress | null>(null);
  const [shotList, setShotList] = useState<Awaited<ReturnType<typeof api.listShots>> | null>(null);
  const shots = shotList?.video_source_id === videoSource ? shotList.shots : [];
  const [selectedShotId, setSelectedShotId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [projectId,setProjectId]=useState<number|null>(null);
  const [selectionSubmitting,setSelectionSubmitting]=useState(false);
  const selections=useSelectionRecords(projectId);
  const busy=loading||selectionSubmitting||selections.busy;
  const [error, setError] = useState<string>("");
  const [libraryWarning, setLibraryWarning] = useState("");
  const [libraryNotice, setLibraryNotice] = useState("");
  const [view, setView] = useState<"analysis" | "library" | "projects" | "models" | "settings">("projects");
  const [layout, setLayout] = useState(() => loadLayout(localStorage));

  useEffect(() => {
    saveLayout(localStorage, layout);
  }, [layout]);

  const elapsed = useElapsed(progress);

  const selectedShot = useMemo(
    () => shots.find((s) => shotKey(s) === selectedShotId) || null,
    [shots, selectedShotId],
  );

  const refreshStatus = useCallback(async () => {
    const revision=statusRevision.current;
    try {
      const service=await pollBackend();
      if(service?.status==='error'){setBackend(service);return}
      const data = await api.projectStatus();
      if(revision!==statusRevision.current)return;
      setStatus(data.status);
      setStatusMessage(data.message || "");
      setVideo(data.video);
      setAudio(data.audio);
      setVideoSource(data.video_source_id);
      setProjectId(data.library_project_id??null);
      setProgress(data.progress);
      setLibraryWarning(data.library_warning || "");
      setError(previous => previous.startsWith("无法连接后端:") ? "" : previous);
    } catch (err: unknown) {
      if(revision!==statusRevision.current)return;
      const message = err instanceof Error ? err.message : String(err);
      setError(`无法连接后端: ${message}`);
    }
  }, []);

  useEffect(() => {
    restoring.current=true;
    let cancelled=false;let timer:ReturnType<typeof setInterval>|undefined;
    void (async()=>{
      const state=await initializeRuntime(bootAttempt>0);
      if(cancelled)return;setBackend(state);if(state.status!=='ready')return;
      try{
        const session=await api.getSession();if(cancelled)return;
        if(session.project_id)await api.loadLibraryProject(session.project_id);
        const data=await api.listShots();if(cancelled)return;setShotList(data);
        const selected=data.shots.find(shot=>session.shot_library_id!=null?shot.library_id===session.shot_library_id:shot.shot_id===session.shot_id)??data.shots[0];
        setSelectedShotId(selected?shotKey(selected):null);
      }catch(err){if(!cancelled)setError(`上次项目未恢复：${String(err)}`)}
      restoring.current=false;
      if(cancelled)return;await refreshStatus();timer=setInterval(refreshStatus,1000);
    })().catch(err=>{if(!cancelled)setBackend({status:'error',endpoint:null,owned:false,instance_id:'',message:String(err)})});
    return ()=>{cancelled=true;if(timer)clearInterval(timer)};
  }, [refreshStatus,bootAttempt]);

  async function importVideo() {
    setError("");
    try {
      const selected = await invoke<string | null>("select_video");
      if (!selected) return;

      setLoading(true);
      const data = await api.importVideo(selected);
      if (data.status === "ok") {
        statusRevision.current++;
        const savedShots=data.shot_count>0?await api.listShots():null;
        const restored=savedShots?.video_source_id===data.video_source_id?savedShots:null;
        setVideo(data.video as VideoInfo);
        setProjectId(data.library_project_id??null);
        setAudio(undefined);
        setVideoSource(data.video_source_id);
        setImportSequence(sequence=>sequence+1);
        setShotList(restored);
        setSelectedShotId(restored?.shots[0]?shotKey(restored.shots[0]):null);
        setStatus(data.analysis_status??"imported");
        setView("analysis");
      } else {
        throw new Error(JSON.stringify(data));
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  async function analyzeVideo(mode:'full'|'basic'='full') {
    setView("analysis");
    setError("");
    setLoading(true);

    try {
      const data = await api.analyzeVideo(mode);

      if (data.status === "ok") {
        const shotsResponse = await api.listShots();
        const shotsData = shotsResponse.shots;

        setShotList(shotsResponse);
        setStatus("done");

        if (shotsData.length > 0) {
          setSelectedShotId(shotKey(shotsData[0]));
        }
      } else {
        throw new Error(JSON.stringify(data));
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
      setStatus("error");
    } finally {
      setLoading(false);
    }
  }

  async function ensureSelectionProject(){
    if(projectId!=null)return projectId;
    const saved=await api.saveProject();statusRevision.current++;setProjectId(saved.project_id);
    await api.putSession({project_id:saved.project_id,shot_library_id:selectedShot?.library_id??null,shot_id:selectedShot?.shot_id??null});
    return saved.project_id;
  }
  async function submitSelection(request:SelectionRequest){
    setSelectionSubmitting(true);
    try{const pid=await ensureSelectionProject();const value=await api.submitSelection(pid,request);await selections.created(value.record_id)}
    finally{setSelectionSubmitting(false)}
  }

  async function exportJson() {
    setError("");
    try {
      const data = await api.exportJson();
      alert(`JSON 已导出: ${data.path}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function analyzeAudio() {
    setError(""); setLoading(true);
    try {
      await api.analyzeAudio(true);
      await refreshStatus();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally { setLoading(false); }
  }

  async function exportMarkdown() {
    setError("");
    try {
      const data = await api.exportMarkdown();
      alert(`Markdown 已导出: ${data.path}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function refreshShots() {
    statusRevision.current++;
    try {
      const shotsResponse = await api.listShots();
      setShotList(shotsResponse);
      if (shotsResponse.shots.length > 0) setSelectedShotId(shotKey(shotsResponse.shots[0]));
      await refreshStatus();
      setView("analysis");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  useEffect(()=>{
    if(selectedShot&&!busy&&!restoring.current&&backend.status==='ready')void api.projectStatus().then(data=>{
      if(data.library_project_id)return api.putSession({project_id:data.library_project_id,shot_library_id:selectedShot.library_id??null,shot_id:selectedShot.shot_id});
    }).catch(()=>{});
  },[selectedShotId,busy]);

  const showProgressPanel = progress != null && progress.status !== "idle" && status !== "idle" && status !== "imported";

  if(backend.status!=='ready')return <main className="container boot-screen"><section className="boot-card card"><MraMark size={52}/><h1>Motion Reference Analyzer</h1><p className="boot-state">{backend.status==='starting'?<span className="spinner"/>:<span className="dot" style={{color:'var(--red)'}}/>}<strong>{backend.status==='starting'?'正在启动':'分析服务未启动'}</strong></p><p role="status">{backend.message}</p>{backend.status==='error'&&<><div className="boot-actions"><button className="primary" onClick={()=>setBootAttempt(n=>n+1)}><Icon name="reset"/>重试启动</button><button onClick={()=>void invoke<string>('backend_log_path').then(path=>setError(`日志位置：${path}`))}><Icon name="doc"/>查看日志位置</button></div><p className="mono muted">{error}</p></>}</section></main>;
  const tabs:{key:typeof view;label:string;icon:IconName}[]=[{key:'projects',label:'项目',icon:'project'},{key:'analysis',label:'分析',icon:'scan'},{key:'library',label:'参考库',icon:'library'},{key:'models',label:'模型',icon:'models'},{key:'settings',label:'设置',icon:'settings'}];
  const tone=status==='error'?'red':status==='done'||status==='completed_with_warnings'?'green':status==='idle'?'muted':'accent';
  return (
    <main className="container">
      <header className="app-bar">
        <div className="brand" title="参考视频镜头分析与 AE 拆解工具">
          <MraMark size={26}/>
          <h1>MRA</h1>
        </div>

        <nav className="nav-tabs" aria-label="主导航">
          {tabs.map(tab=><button key={tab.key} onClick={()=>setView(tab.key)} className={`nav-tab ${view===tab.key?'active':''}`} aria-current={view===tab.key?'page':undefined}><Icon name={tab.icon}/>{tab.label}</button>)}
        </nav>
        <div className="action-bar">
          <button onClick={importVideo} disabled={busy} className={!video?'primary':''}>
            <Icon name="import"/>导入视频
          </button>
          {view === 'analysis' && <>
            <ToolbarMenu summary={<><Icon name="film"/>整片分析</>}>
              <button disabled={busy || !video} onClick={() => void analyzeVideo('basic')} title="分镜、运动测量与音频波形">
                <Icon name="bolt"/>整片基础分析
              </button>
              <button
                disabled={busy || !video}
                onClick={() => void analyzeVideo('full')}
                title="同时运行视觉模型与 OCR，分析速度较慢，建议选择片段分析"
              >
                <Icon name="analyze"/>整片完整分析
              </button>
              <p className="toolbar-menu-note">完整分析速度较慢，建议选择片段分析</p>
            </ToolbarMenu>
            <ToolbarMenu summary={<><Icon name="export"/>导出</>}>
              <button onClick={exportJson} disabled={shots.length === 0}>
                <Icon name="json"/>导出 JSON
              </button>
              <button onClick={exportMarkdown} disabled={shots.length === 0}>
                <Icon name="doc"/>导出 Markdown
              </button>
            </ToolbarMenu>
            <button disabled={busy || !video} onClick={async () => {
              try {
                await api.saveProject();
                setLibraryNotice("已保存到参考库");
                await refreshStatus();
              } catch (err) {
                setError(err instanceof Error ? err.message : String(err));
              }
            }}>
              <Icon name="save"/>{libraryWarning ? "重试保存" : "保存"}
            </button>
            <div className="layout-actions" role="group" aria-label="工作台布局">
              <button className="sm ghost icon-btn" title="切换镜头面板" aria-label="切换镜头面板"
                aria-pressed={!layout.leftCollapsed}
                onClick={() => setLayout(current => ({ ...current, leftCollapsed: !current.leftCollapsed }))}>
                <Icon name="panelLeft" size={16}/>
              </button>
              <button className="sm ghost icon-btn" title="切换详情面板" aria-label="切换详情面板"
                aria-pressed={!layout.rightCollapsed}
                onClick={() => setLayout(current => ({ ...current, rightCollapsed: !current.rightCollapsed }))}>
                <Icon name="panelRight" size={16}/>
              </button>
              <button className="sm ghost icon-btn" title="恢复默认布局" aria-label="恢复默认布局"
                onClick={() => setLayout({ ...DEFAULT_LAYOUT })}>
                <Icon name="reset" size={16}/>
              </button>
            </div>
          </>}
        </div>
      </header>

      <div className="app-body">
      {view==='projects'&&<ProjectsPage busy={busy} onProjectLoaded={refreshShots} onImport={()=>{setView('analysis');void importVideo()}}/>}
      {view==='models'&&<ModelsPage busy={busy}/>}
      {view==='settings'&&<SettingsPage busy={busy}/>}
      {view === "library" && <LibraryView onLoadProject={refreshShots} busy={busy} onLoadingChange={setLoading} />}

      {view === "analysis" && <>
      {(libraryWarning||libraryNotice||error||(!showProgressPanel&&loading))&&<div className="banner-stack">
        {libraryWarning && <div role="alert" className="alert warn"><Icon name="alert"/><span>{libraryWarning}</span></div>}
        {libraryNotice && <div role="status" className="alert ok"><Icon name="check"/><span>{libraryNotice}</span></div>}
        {!showProgressPanel && loading && (
          <div className="loading alert">
            <span className="spinner" />
            <span>处理中… {STATUS_LABELS[status] || status}</span>
          </div>
        )}
        {error && (
          <div className="error-box alert">
            <Icon name="alert"/>
            <div><strong>错误</strong><pre>{error}</pre></div>
          </div>
        )}
      </div>}

      {showProgressPanel && <ProgressPanel progress={progress} elapsed={elapsed} />}

      <Workbench
        key={JSON.stringify([videoSource, importSequence])}
        video={video}
        source={videoSource}
        shots={shots}
        selected={selectedShot}
        audio={audio}
        busy={busy}
        layout={layout}
        setLayout={setLayout}
        selections={selections}
        ensureProject={ensureSelectionProject}
        onSelectionSubmit={submitSelection}
        onSelect={shot => setSelectedShotId(shotKey(shot))}
        onAnalyze={analyzeAudio}
        detail={seek => selectedShot
          ? <ShotDetail shot={selectedShot} onSeekSource={videoSource ? seek : undefined}/>
          : <div className="empty-state"><Icon name="film" size={28}/><p>播放原片，圈选想拆解的片段</p></div>}
      />
      </>}
      </div>

      <footer className="status-bar">
        <span className={`status-pill ${tone}`}><span className={`dot ${status==='processing'||STAGE_ORDER.includes(status)?'live':''}`}/>{STATUS_LABELS[status] || status}</span>
        {statusMessage && statusMessage !== STATUS_LABELS[status] && <span className="status-msg">{statusMessage}</span>}
        <span className="toolbar-spacer"/>
        {video&&<span className="mono">{video.width}×{video.height} · {video.fps.toFixed(2)} fps · {formatElapsed(Math.round(video.duration))}</span>}
        {shots.length>0&&<span>{shots.length} 个镜头</span>}
        <span className="status-endpoint"><span className="dot"/>本地服务已连接</span>
      </footer>
    </main>
  );
}

function ShotDetail({ shot, onSeekSource }: { shot: Shot; onSeekSource?: (time: number) => void }) {
  const [overlay,setOverlay]=useState(false);
  const skipped=(shot.provider_versions?.vision as {provider?:string}|undefined)?.provider==='disabled';
  const motion = shot.motion || {};
  const measured = shot.measured_motion || {};
  const samplingRate = formatSamplingRate(measured.sampling_target_fps);
  const summary = shot.motion_summary || {};
  const observations = shot.observations || {};
  const typography = shot.typography || {};
  const visualEffects = shot.visual_effects || [];
  const hypothesis = shot.ae_hypothesis || {};
  const recipe = shot.ae_recipe || {};
  const difficulty = recipe.difficulty as Record<string, string> | undefined;

  return (
    <div className="shot-detail">
      <header className="shot-detail-head">
        <div>
          <span className="eyebrow">当前镜头</span>
          <h2>{shot.shot_id}</h2>
        </div>
        <div className="shot-time">
          <span className="tc">{shot.time.start.toFixed(2)}s → {shot.time.end.toFixed(2)}s</span>
          <span className="chip">时长 {shot.time.duration.toFixed(2)}s</span>
        </div>
      </header>

      {shot.analysis_error && (
        <section className="detail-section warning">
          <h3><Icon name="alert"/>分析警告</h3>
          <p>{shot.analysis_error}</p>
        </section>
      )}


      <section className="detail-section">
        <h3><Icon name="frame"/>代表帧<a className="section-link" href={api.getFrameUrl(shot.shot_id,'contact.jpg',shot.library_id)} target='_blank' rel='noreferrer'>查看联系表</a></h3>{shot.typography_tracks.length>0&&<label className="check-row"><input type='checkbox' checked={overlay} onChange={e=>setOverlay(e.target.checked)}/>文字轨迹平均范围</label>}{overlay&&<p className='muted'>区域为文字轨迹平均范围，非当前帧精确检测</p>}
        <div className="frame-strip">
          {shot.frames.map((frame) => (
            <span className='ocr-overlay' key={frame}><img
              src={api.getFrameUrl(shot.shot_id, frame, shot.library_id)}
              alt={`${shot.shot_id} 代表帧`}
              loading="lazy"
            />{overlay&&<svg viewBox='0 0 100 100' preserveAspectRatio='none'>{shot.typography_tracks.map(track=><rect key={track.track_id} x={track.average_bbox.x*100} y={track.average_bbox.y*100} width={track.average_bbox.width*100} height={track.average_bbox.height*100} fill='none' stroke='#79d1a5' strokeWidth='.8'/>)}</svg>}</span>
          ))}
        </div>
      </section>

      <Section icon="sparkle" title="画面观察">{(shot.provider_versions?.vision as {provider?:string}|undefined)?.provider==='disabled'&&<p className='muted'>基础分析提供分镜、运动测量和音频波形</p>}
        <dl className="kv">
          <Field label="主体">{labelValue("value", observations.subject_type)}</Field>
          <Field label="主体位置">{labelValue("value", observations.subject_position)}</Field>
          <Field label="背景类型">{labelValue("value", observations.background_type)}</Field>
          {typeof observations.depth_layers === "number" && (
            <Field label="空间层数">{observations.depth_layers}</Field>
          )}
        </dl>
      </Section>

      <Section icon="move" title="AI 运动解读">
        <dl className="kv">
          <Field label="类型">{labelValue("value", motion.type)}</Field>
          {typeof motion.strength === "number" && <Field label="强度"><Meter value={motion.strength}/></Field>}
          {typeof motion.confidence === "number" && <Field label="置信度"><Meter value={motion.confidence}/></Field>}
          {motion.description && <Field label="描述">{motion.description}</Field>}
        </dl>
      </Section>

      <Section icon="scan" title="运动测量">
        {samplingRate && <p className="meta">目标采样率 {samplingRate}</p>}
        <MotionTrajectoryView measured={measured} shotStart={shot.time.start} shotEnd={shot.time.end}/>
        {measured.status === "ok" && !globalTotalsUnavailable(measured) ? (
          <div className="measurement-summary"><MotionMeasurementSummary measured={measured}/></div>
        ) : (
          <>
            <dl className="kv"><Field label="状态">{measured.status === 'ok' ? '整镜头测量不可用' : labelValue("value", measured.status)}</Field></dl>
            {measured.message && <p>{measured.message}</p>}
            {!!measured.mixed_support_pair_count && <p className="meta">多组运动不一致的帧对：{measured.mixed_support_pair_count} / {measured.total_pair_count}</p>}
            {!!measured.spatially_limited_pair_count && <p className="meta">仅局部支持的帧对：{measured.spatially_limited_pair_count} / {measured.total_pair_count}</p>}
            <p className="meta">
              {measured.status === 'incomplete_tracking' ? '存在跟踪缺口，请查看分段轨迹；不将各段拼成完整累计运动。' : skipped?'请对照原片核对运动方向':'此镜头无法提供可靠测量，AI运动解读可作为参考'}
            </p>
          </>
        )}
      </Section>

      {summary.conflict && (
        <section className="detail-section conflict">
          <h3><Icon name="alert"/>综合运动 提示</h3>
          <p>
            AI 判断为 <strong>{labelValue('motion',summary.semantic_type)}</strong>，但 CV 测量倾向于{" "}
            <strong>{labelValue('motion',summary.measured_type)}</strong>。
          </p>
          <p>存在冲突，已保留两者供后续判断。</p>
        </section>
      )}

      <Section icon="type" title="文字与排版">
        {shot.typography_tracks && shot.typography_tracks.length > 0 ? (
          <div className="typography-list">
            {shot.typography_tracks.map((track, idx) => (
              <div key={track.track_id || idx} className="typography-track">
                <h4>文字轨迹 {String(idx + 1).padStart(2, "0")}</h4>
                <p className="typography-text">
                  {track.canonical_text || "（无文字）"}
                </p>
                <dl className="kv">
                  <Field label="语言">{labelValue("value", track.language)}</Field>
                  <Field label="时间"><span className="mono">{track.start_time.toFixed(2)}s → {track.end_time.toFixed(2)}s ({track.duration.toFixed(2)}s)</span></Field>
                  <Field label="位置">{labelValue('position',_positionLabel(track.average_bbox))}</Field>
                  {track.typography_analysis && (
                    <>
                      <Field label="样式">{labelValue('style_family',track.typography_analysis.style_family)} / {labelValue('weight',track.typography_analysis.weight)}</Field>
                      <Field label="字距">{labelValue('tracking',track.typography_analysis.tracking)}</Field>
                      <Field label="对齐">{labelValue('alignment',track.typography_analysis.alignment)}</Field>
                      <Field label="运动">{labelValue("value", track.movement)}</Field>
                      <Field label="置信度"><Meter value={track.average_confidence}/></Field>
                    </>
                  )}
                </dl>
                <details className="typography-details">
                  <summary>查看 AE 制作建议</summary>
                  <TypographyRecipeView recipe={track} shot={shot} />
                </details>
              </div>
            ))}
          </div>
        ) : typography.has_text ? (
          <>
            <p>检测到文字（Vision 观察）</p>
            <p>位置: {labelValue("value", typography.position)}</p>
            <p>样式: {labelValue("value", typography.style)}</p>
          </>
        ) : (
          <p className="muted">{(shot.provider_versions?.vision as {provider?:string}|undefined)?.provider==='disabled'?'基础分析已省略视觉、OCR 和排版语义；未执行文字识别':'未检测到文字'}</p>
        )}
      </Section>

      <Section icon="sparkle" title="视觉效果">
        {visualEffects.length > 0 ? (
          <div className="chip-row">
            {visualEffects.map((effect, idx) => (
              <span key={idx} className="chip accent">
                {labelValue("value", effect.type)}
                {typeof effect.confidence === "number" && <span className="mono">{effect.confidence.toFixed(2)}</span>}
              </span>
            ))}
          </div>
        ) : (
          <p className="muted">{skipped?'基础分析未执行视觉效果识别':'未检测到明显视觉效果'}</p>
        )}
      </Section>

      <Section icon="layers" title="AE 实现推测">
        <dl className="kv">
          <Field label="可能方法">{displayRecipeText(hypothesis.possible_method)}</Field>
          <Field label="可能效果">{displayRecipeText(hypothesis.possible_effect)}</Field>
          <Field label="可能转场">{displayRecipeText(hypothesis.possible_transition)}</Field>
          {hypothesis.notes && <Field label="备注">{hypothesis.notes}</Field>}
        </dl>
      </Section>

      <section className="detail-section recipe">
        <h3><Icon name="layers"/>AE 制作建议{difficulty&&<span className="chip accent section-chip">难度 {labelValue('difficulty',difficulty.ae)}</span>}</h3>
        {recipe.layers && recipe.layers.length > 0 && (
          <>
            <h4>分层建议</h4>
            <ul>
              {recipe.layers.map((layer, idx) => (
                <li key={idx}>
                  {labelValue("value", layer.role)}: {displayRecipeText(layer.suggestion)}
                </li>
              ))}
            </ul>
          </>
        )}
        {recipe.camera?.type && !["static", "unknown"].includes(recipe.camera.type) && (
          <p>
            AI 运动判断: {labelValue("value", recipe.camera.type)}
            {typeof recipe.camera.strength === "number" && `（强度 ${recipe.camera.strength.toFixed(2)}）`}
            {typeof recipe.camera.confidence === "number" && `（置信度 ${recipe.camera.confidence.toFixed(2)}）`}
          </p>
        )}
        {recipe.transform && Object.keys(recipe.transform).length > 0 && (
          <>
            <h4>变换参考</h4>
            <ul>
              {Object.entries(recipe.transform).filter(([,value]) => value !== null && typeof value === 'object').map(([key, value]) => (
                <li key={key}>
                  {labelValue("value", key)}: {"from" in (value as Record<string, unknown>) && `从 ${formatRecipeNumber((value as Record<string, unknown>).from)} `}
                  {"to" in (value as Record<string, unknown>) && `到 ${formatRecipeNumber((value as Record<string, unknown>).to)}`}
                  {Boolean((value as Record<string, unknown>).unit) && ` ${(value as Record<string, unknown>).unit}`}
                  {formatRecipeRange(value) && ` · 范围 ${formatRecipeRange(value)}`}
                  {Boolean((value as Record<string, unknown>).basis) && `（${(value as Record<string, unknown>).basis}）`}
                </li>
              ))}
            </ul>
          </>
        )}
        <AnimationPlanView key={shotKey(shot)} plan={recipe.animation_plan} geometry={shot.measured_motion} onSeekSource={onSeekSource} onExportAe={padded => shot.library_id == null ? api.exportShotAe(shot.shot_id, padded) : api.exportLibraryAe(shot.library_id, padded)}/>
        {recipe.measured_motion && recipe.measured_motion.notes && recipe.measured_motion.notes.length > 0 && (
          <>
            <h4>测量备注</h4>
            <ul>
              {recipe.measured_motion.notes.map((note, idx) => (
                <li key={idx}>{displayRecipeText(note)}</li>
              ))}
            </ul>
          </>
        )}
        {recipe.effects && recipe.effects.length > 0 && (
          <p>可能效果: {recipe.effects.map(displayRecipeText).join("、")}</p>
        )}
      </section>
    </div>
  );
}

function Section({ icon, title, children }: { icon: IconName; title: string; children: ReactNode }) {
  return <section className="detail-section"><h3><Icon name={icon}/>{title}</h3>{children}</section>;
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return <div className="kv-row"><dt>{label}</dt><dd>{children}</dd></div>;
}

function Meter({ value, tone }: { value: number; tone?: "orange" }) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  return <span className={`meter ${tone ?? ""}`}><span className="meter-track"><span style={{ width: `${pct}%` }} /></span><span className="mono">{pct.toFixed(0)}%</span></span>;
}

export default App;
