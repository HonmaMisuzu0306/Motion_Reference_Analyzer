import { useMemo, useState } from 'react';
import { Icon } from '../design/icons';
import { api, type BrowseScene, type Shot } from '../services/api';

interface Props {
  source: string;
  scenes: BrowseScene[];
  shots: Shot[];
  selected: Shot | null;
  preview: BrowseScene | null;
  error: string;
  onRetry: () => void;
  onPick: (scene: BrowseScene, shot?: Shot) => void;
}

export function ShotBrowser({source, scenes, shots, selected, preview, error, onRetry, onPick}: Props) {
  const [query, setQuery] = useState('');
  const [limit, setLimit] = useState(60);
  const rows = useMemo(() => scenes.map((scene, index) => ({scene, index}))
    .filter(({scene}) => scene.shot_id.includes(query.trim())), [scenes, query]);
  const visible = shots.length ? rows : rows.slice(0, limit);
  return <>
    <div className="search-field"><Icon name="search" size={14}/>
      <input aria-label="搜索镜头" placeholder="搜索镜头编号" value={query}
        onChange={e => { setQuery(e.target.value); setLimit(60); }}/>
    </div>
    <div className="panel-scroll">
      {visible.map(({scene,index}) => {
        const shot = shots[index];
        const active = shot ? shot === selected : scene === preview;
        const thumb = shot ? (shot.frames[0] && api.getFrameUrl(shot.shot_id,shot.frames[0],shot.library_id))
          : api.sceneThumbnailUrl(source,scene);
        const sync = shot?.rhythm?.beat_sync;
        return <button key={shot?.library_id ?? scene.shot_id} className={`shot-row ${active?'active':''}`}
          aria-pressed={active} onClick={() => onPick(scene,shot)}>
          <span className="shot-thumb">{thumb?<img alt="镜头缩略图" loading="lazy" src={thumb}/>:<Icon name="film"/>}
            <em className="mono">{scene.duration.toFixed(1)}s</em></span>
          <span className="shot-meta"><strong className="mono">{scene.shot_id}</strong>
            <small className="mono">{scene.start.toFixed(2)} — {scene.end.toFixed(2)} 秒</small></span>
          {shot&&<span className={`shot-sync ${sync===true?'sync':sync===false?'off':''}`}
            title={sync===true?'切镜与节拍同步':sync===false?'切镜偏离节拍':'不可判断'}/>}
          <span className="shot-index mono">{String(index+1).padStart(3,'0')}</span>
        </button>;
      })}
      {visible.length<rows.length&&<button className="sm browse-more" onClick={()=>setLimit(limit+60)}>显示更多镜头</button>}
      {!scenes.length&&<div className="empty-state">
        {error?<><p role="alert">{error}</p><button onClick={onRetry}>重试分镜</button></>
          :source?<><span className="spinner"/><p role="status">正在检测切点，可先播放或框选片段</p></>
          :<><Icon name="film" size={26}/><p>导入视频后可浏览镜头</p></>}
      </div>}
      {!!scenes.length&&!rows.length&&<p className="empty-state">没有匹配的镜头</p>}
    </div>
  </>;
}
