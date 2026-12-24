import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { CircleCheck, X } from 'lucide-react'
import type { Bundle, Evaluation, Policy, Waves } from './schema.ts'
import { modes } from './schema.ts'
import { aiDecision, manifest, resolveEpisode, summarize } from './policy.ts'
import type { Review, Reviews } from './policy.ts'
import Header from './Header.tsx'
import Queue from './Queue.tsx'
import Inspector from './Inspector.tsx'
import Evidence from './Evidence.tsx'
import type { EvidenceControl } from './Evidence.tsx'
import { ep } from './ui.tsx'
import './styles.css'

const EvaluationView = lazy(() => import('./Evaluation.tsx'))

interface Data {bundle: Bundle; waves: Waves; data: Evaluation}
interface Session { active: number; mode: Policy; reviews: Reviews }

function initialSession(key: string, bundle: Bundle): Session {
  const base = {active:4,mode:bundle.default_policy,reviews:{}}
  try {
    const s = JSON.parse(localStorage.getItem(key) || 'null')
    if (s && modes.includes(s.mode) && bundle.episodes.some(e => e.episode_index === s.active) && s.reviews) return s
  } catch { /* Local storage may be unavailable. The UI will show a warning on write. */ }
  return base
}

function App({bundle,waves,data}:Data) {
  const cacheKey = `roboqc:hil:${bundle.dataset_id}:${bundle.standard_version}:${bundle.prompt_version}`
  const [session,setSession] = useState(() => initialSession(cacheKey,bundle))
  const {mode, active, reviews} = session
  const [evaluating,setEvaluating] = useState(false)
  const [notice,setNotice] = useState('')
  const [persisted,setPersisted] = useState(true)
  const controls = useRef<EvidenceControl>(null)
  const rows = bundle.episodes.map(e => resolveEpisode(e,mode,reviews[e.episode_index]))
  const row = rows.find(r => r.e.episode_index === active)!
  const series = waves.episodes.find(r => r.episode_index === active)!
  const stats = summarize(rows)
  useEffect(() => {
    try { localStorage.setItem(cacheKey, JSON.stringify(session)); setPersisted(true) }
    catch { setPersisted(false) }
  }, [cacheKey,session])
  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => setNotice(''), 2700)
    return () => window.clearTimeout(timer)
  }, [notice])

  function select(id:number) {
    setSession(s => ({...s,active:id}))
    setEvaluating(false)
    setNotice('')
  }

  function patch(change: Review | null) {
    setSession(prev => {
      const updated = {...prev.reviews}
      if (change) updated[active] = {...updated[active], ...change}
      else delete updated[active]
      return {...prev,reviews:updated}
    })
    if (change === null) setNotice(`${ep(active)} 已恢复 AI 判定`)
    if (change?.decision) setNotice(`${ep(active)} 已人工${change.decision === 'AUTO_PASS' ? '通过' : '驳回'}`)
  }

  function download() {
    const result = manifest(rows,mode,bundle.dataset_id,bundle.prompt_version)
    const url = URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}))
    const a = document.createElement('a')
    a.href = url
    a.download = 'train_ready_manifest.json'
    document.body.append(a)
    a.click()
    a.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 30000)
    setNotice(`已生成训练清单 · ${result.episodes.length} 条 · ${stats.accepted_frames} 帧`)
  }

  return <div className="app-shell">
    <Header {...{data,stats,mode,evaluating,setEvaluating,download}} edits={Object.keys(reviews).length}
      setMode={p => setSession(s=>({...s,mode:p}))}
      reset={() => {setSession(s => ({...s,reviews:{}}));setNotice('已清空本数据集的全部人工仲裁')}}/>
    {evaluating ? <Suspense fallback={<div className="loading">正在载入评测看板…</div>}>
      <EvaluationView {...{data, select}} episodes={bundle.episodes}/>
    </Suspense> :
      <div className="workspace">
        <Queue {...{rows,active,select}}/>
        <Evidence key={'media-'+active} ref={controls} e={row.e} series={series} fps={bundle.source_fps} videoFps={bundle.video_fps} start={active === 4 ? 10.5 : 0}/>
        <Inspector key={'inspector-'+active} row={row} play={event => controls.current?.playEvent(event)}
          patch={patch} edited={!!reviews[active]}/>
      </div>}
    {!persisted && <p role="alert" className="storage-alert">浏览器存储不可用。编辑仅在当前页面有效，请及时导出。</p>}
    {notice && <div role="status" className="toast"><CircleCheck size={16}/>{notice}
      <button onClick={()=>setNotice('')} aria-label="关闭通知"><X size={14}/></button></div>}
  </div>
}

async function get<T>(url: string):Promise<T> {
  const response = await fetch(url)
  if (!response.ok) throw Error(`${url} · HTTP ${response.status}`)
  return response.json()
}

async function load():Promise<Data> {
  const [bundle,waves,data] = await Promise.all([
    get<Bundle>('/assets/workbench_bundle.json'),
    get<Waves>('/assets/l1_timeseries.json'),
    get<Evaluation>('/assets/eval_summary.json'),
  ])
  for (const e of bundle.episodes) {
    if (modes.some(mode => aiDecision(e,mode) !== e.policy_decisions[mode])) throw Error(`${ep(e.episode_index)} 的策略与离线基线不一致`)
  }
  return {bundle,waves,data}
}

const root = createRoot(document.getElementById('root')!)
root.render(<div className="loading">正在载入 RoboQC 质检数据…</div>)
load().then(data => root.render(<App {...data}/>)).catch((e: Error) => {
  root.render(<div role="alert" className="loading">静态资源加载失败，请核对同步结果。<code>{e.message}</code></div>)
})
