import { useEffect, useImperativeHandle, useRef, useState } from 'react'
import type { Ref } from 'react'
import { ChevronFirst, ChevronLast, Crosshair, Grid2X2, Maximize, Minimize, Pause, Play, ScanSearch, Scissors, SkipForward, Video, ZoomIn } from 'lucide-react'
import type { Anomaly, Episode, Series } from './schema.ts'
import { hasTail } from './policy.ts'
import { ep, Lightbox, sec } from './ui.tsx'
import { Signals } from './Signals.tsx'

const views = [
  {label:'视频回放', icon:Video},
  {label:'ROI 特写', icon:ScanSearch},
  {label:'时序拼图', icon:Grid2X2},
]
export interface EvidenceControl { playEvent: (event: Anomaly) => void }
interface Props {
  ref: Ref<EvidenceControl>
  e: Episode
  series: Series
  fps: number
  videoFps: number
  start: number
}

export default function Evidence({ref, e, series, fps, videoFps, start}: Props) {
  const video = useRef<HTMLVideoElement>(null)
  const pending = useRef(start)
  const [time,setTime] = useState(start)
  const [playing,setPlaying] = useState(false)
  const [rate,setRate] = useState(1)
  const [view,setView] = useState(0)
  const [zoom,setZoom] = useState(false)
  const [group,setGroup] = useState(0)
  const [error,setError] = useState('')
  const end = (e.l1.frame_count - 1) / fps
  const trimAt = hasTail(e) ? e.l1.suggested_trim_frame! / fps : null
  const first = Math.min(...e.l1.top_anomaly_events.map(a => a.start_s))
  const image = view === 1 ? e.roi_path : e.sheet_path

  const updateTime = () => {
    if (video.current && !video.current.seeking) setTime(Math.min(end, video.current.currentTime))
  }
  useEffect(() => {
    if (!playing) return
    let id = 0
    const step = () => { updateTime(); id = requestAnimationFrame(step) }
    step()
    return () => cancelAnimationFrame(id)
  }, [playing, end])
  useEffect(() => {
    if (!zoom || view !== 0) return
    const exit = (event: KeyboardEvent) => { if (event.key === 'Escape') setZoom(false) }
    window.addEventListener('keydown',exit)
    return () => window.removeEventListener('keydown',exit)
  }, [zoom,view])

  function seek(t:number) {
    const next = Math.max(0, Math.min(end,Math.round(t * 100) / 100))
    setView(0)
    setTime(next)
    pending.current = next
    if (video.current?.readyState) video.current.currentTime = next
  }
  function play() {
    video.current?.play().catch((err:Error) => {
      if (err.name !== 'AbortError') setError('无法播放，请检查视频文件或浏览器解码支持。')
    })
  }
  function toggle() {
    if (!video.current?.paused) video.current?.pause()
    else {
      if (time >= end - .001) seek(0)
      play()
    }
  }
  useImperativeHandle(ref, () => ({
    playEvent(a) {
      setGroup(a.rule === 'TRACKING_LAG' ? 1 : a.rule === 'EFFORT_SPIKE' ? 2 : a.rule === 'GRIPPER_CHATTER' ? 3 : 0)
      seek(a.peak_s - .5)
      play()
    },
  }))
  return <main className="evidence" aria-label="多模态证据">
    <section className="panel viewer">
      <div className="viewer-head">
        <div className="ep-title"><strong>{ep(e.episode_index)}</strong>
          <span>{e.cohort === 'golden' ? 'Golden' : 'Holdout'}</span></div>
        <div className="view-tabs">
          {views.map(({label,icon:Icon},i) => <button key={label} aria-pressed={i === view} onClick={() => {
            if (i) video.current?.pause()
            setView(i)
          }}><Icon/>{label}</button>)}
        </div>
      </div>
      <div className={`player ${zoom && view === 0 ? 'expanded' : ''}`} hidden={view !== 0}>
        <div className="stage">
          <button className="video-surface" aria-label={playing ? '暂停画面' : '播放画面'} onClick={toggle}>
            <video ref={video} src={e.video_path} playsInline muted preload="auto"
              onLoadedMetadata={ev => { ev.currentTarget.playbackRate = rate; ev.currentTarget.currentTime = pending.current }}
              onPlaying={() => {setError(''); setPlaying(true)}} onPause={() => {setPlaying(false);updateTime()}}
              onSeeked={updateTime} onEnded={() => { setPlaying(false);setTime(end) }}
              onError={() => setError('当前视频加载失败，请检查静态资源。')}/>
          </button>
          <div className="cam-overlay"><i/>CAM_HIGH</div>
          <span className="video-spec">{videoFps} FPS</span>
          {error && <div role="alert" className="media-error">{error}</div>}
        </div>
        <div className="player-controls">
          <input className="scrubber" type="range" aria-label="视频时间轴" min={0} max={end} step={.01}
            value={Math.min(time,end)} onChange={ev=>seek(+ev.target.value)}
            style={{background:`linear-gradient(to right, var(--cyan) ${time/end*100}%, #354253 ${time/end*100}%)`}}/>
          <div className="play-row">
            <button className="icon-btn to-start" aria-label="回到开头" title="回到开头" onClick={()=>seek(0)}><ChevronFirst/></button>
            <button className="play-btn" aria-label={playing ? '暂停' : '播放'} onClick={toggle}>
              {playing ? <Pause fill="currentColor"/> : <Play fill="currentColor"/>}
            </button>
            <button className="icon-btn to-end" aria-label="定位末帧" title="定位末帧" onClick={()=>seek(end)}><ChevronLast/></button>
            <div className="clock-readout"><strong>{sec(time)}</strong><span>/ {sec(end)}</span></div>
            <div className="frame-readout" title={`原始轨迹 · ${fps} FPS`}>帧 <b>{Math.min(e.l1.frame_count-1,Math.round(time*fps))}</b></div>
            <div className="rates segmented ml-auto">{[.5,1,2].map(n => <button key={n} aria-pressed={rate === n}
              onClick={() => {video.current!.playbackRate = n;setRate(n)}}>{n}×</button>)}</div>
            <button className="icon-btn" title={zoom ? '退出全屏' : '全屏回放'} aria-label={zoom ? '退出全屏' : '全屏回放'} onClick={()=>setZoom(!zoom)}>
              {zoom ? <Minimize/> : <Maximize/>}
            </button>
          </div>
        </div>
      </div>
      {view !== 0 && <button className="stage preview" onClick={()=>setZoom(true)} aria-label="全屏放大图片">
        <img src={image} alt={view === 1 ? '21.98 秒双视角托盘特写' : '2×4 全局时序拼图'}/>
        <span><ZoomIn size={16}/>放大</span>
      </button>}
      {zoom && view !== 0 && <Lightbox title={`${ep(e.episode_index)} · ${view === 1 ? '21.98s 原分辨率 ROI 特写' : '2×4 全局时序拼图'}`} onClose={() => setZoom(false)}>
        <button className="zoom-image" onClick={() => setZoom(false)} aria-label="还原图片"><img src={image} alt={views[view].label}/></button>
      </Lightbox>}
      <div className="jump-row">
        <span>快速定位</span>
        <button disabled={!Number.isFinite(first)} onClick={() => seek(first)} title="按时间定位首次异常起点">
          <Crosshair/>首个异常{Number.isFinite(first) && <b>{sec(first)}</b>}</button>
        <button className="trim-jump" disabled={trimAt === null} onClick={() => trimAt !== null && seek(trimAt)}>
          <Scissors/>裁剪点{trimAt !== null && <b>{sec(trimAt)}</b>}</button>
        <button onClick={() => seek(end)}><SkipForward/>末帧<b>{sec(end)}</b></button>
      </div>
    </section>
    <Signals {...{series,episode:e,group,end,trimAt,time,setGroup,seek}}/>
  </main>
}
