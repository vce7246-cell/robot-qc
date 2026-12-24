import { useEffect, useRef, useState } from 'react'
import { ArrowUpRight, Funnel, ListVideo, Search, SlidersHorizontal, X } from 'lucide-react'
import { decisions, grades, levels } from './schema.ts'
import { hasTail } from './policy.ts'
import type { Row } from './policy.ts'
import { Badge, ep, examples, gradeLabels } from './ui.tsx'

const initial = { query: '', decision: '', level: '', grade: '', group: '', tail: false, human: false }
type Filters = typeof initial

function matches(row: Row, f: Filters) {
  const e = row.e
  const search = f.query.trim().toUpperCase().replace(/^EP[_ -]?/, '')
  return ep(e.episode_index).slice(3).includes(search) &&
    (!f.decision || row.decision === f.decision) && (!f.level || e.l1.status === f.level) &&
    (!f.grade || e.l2.cup_alignment.grade === f.grade) && (!f.group || e.cohort === f.group) &&
    (!f.tail || hasTail(e)) && (!f.human || row.human)
}

interface Props { rows: Row[]; active: number; select: (id: number) => void }

export default function Queue({rows, active, select}: Props) {
  const [filters, setFilters] = useState(initial)
  const [filtering, setFiltering] = useState(false)
  const [focusId, setFocusId] = useState(active)
  const list = useRef<HTMLDivElement>(null)
  const pop = useRef<HTMLDivElement>(null)
  const subset = rows.filter(r => matches(r, filters))
  const applied = Object.entries(filters).filter(([key, val]) => key !== 'query' && val).length
  const changed = !!(applied || filters.query)
  const update = (patch: Partial<Filters>) => {
    const next = {...filters, ...patch}
    setFilters(next)
    const visible = rows.filter(r => matches(r, next))
    if (visible.length && !visible.some(r => r.e.episode_index === active)) select(visible[0].e.episode_index)
    if (list.current) list.current.scrollTop = 0
  }
  useEffect(() => {
    if (!filtering) return
    const outside = (event: PointerEvent) => { if (!pop.current?.contains(event.target as Node)) setFiltering(false) }
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') setFiltering(false) }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('keydown', escape)
    }
  }, [filtering])
  useEffect(() => {
    const item = list.current?.querySelector<HTMLElement>('[aria-current="true"]')
    if (item && list.current) {
      const box = list.current.getBoundingClientRect()
      const rect = item.getBoundingClientRect()
      if (rect.top < box.top || rect.bottom > box.bottom) list.current.scrollTop += rect.top - box.top - (box.height - rect.height) / 2
    }
  }, [active, focusId, changed])

  return <aside className="queue panel" aria-label="样本队列">
    <div className="queue-top">
      <div className="row-title">
        <h2><ListVideo/>样本队列</h2>
        <span className="counter">{subset.length} / {rows.length}</span>
        {changed && <button className="link ml-auto" onClick={() => update(initial)}>重置筛选</button>}
      </div>
      <div className="quick-head">典型案例直达</div>
      <div className="shortcuts grid grid-cols-2 gap-1.5">{examples.map(c => <button key={c.id} title={c.title}
        className={active === c.id ? 'selected' : ''} onClick={() => {
          setFilters(initial); select(c.id); setFocusId(n => n + 1)
        }}><b>{ep(c.id)}</b><span>{c.short}</span><ArrowUpRight size={12}/></button>)}</div>
      <div className="search-line">
        <label className="search">
          <Search size={15}/><input type="search" placeholder="搜索 EP 编号" aria-label="搜索 Episode 编号"
            value={filters.query} onChange={e => update({query:e.target.value})}/>
        </label>
        <div ref={pop}>
          <button className={`filter-btn ${applied || filtering ? 'selected' : ''}`} aria-expanded={filtering}
            onClick={() => setFiltering(!filtering)}><SlidersHorizontal size={14}/>筛选{applied > 0 && <b>{applied}</b>}</button>
          {filtering && <div className="filters">
            <div className="row-title"><h3><Funnel size={15}/>组合筛选</h3>
              <button className="icon-btn ml-auto" onClick={() => setFiltering(false)} aria-label="关闭筛选"><X size={15}/></button>
            </div>
            <label>最终状态<select value={filters.decision} onChange={e => update({decision:e.target.value})}>
              <option value="">全部状态</option>{decisions.map(k => <option key={k}>{k}</option>)}</select></label>
            <label>L1 状态<select value={filters.level} onChange={e => update({level:e.target.value})}>
              <option value="">全部级别</option>{levels.map(k => <option key={k}>{k}</option>)}</select></label>
            <label>杯底对齐<select value={filters.grade} onChange={e => update({grade:e.target.value})}>
              <option value="">全部等级</option>{grades.map(k => <option key={k} value={k}>{gradeLabels[k]} · {k}</option>)}</select></label>
            <label>数据分组<select value={filters.group} onChange={e => update({group:e.target.value})}>
              <option value="">全部分组</option><option value="golden">Golden Set</option><option value="holdout">Holdout</option>
            </select></label>
            <div className="filter-checks">
              <label><input type="checkbox" checked={filters.tail} onChange={e=>update({tail:e.target.checked})}/>TAIL_IDLE</label>
              <label><input type="checkbox" checked={filters.human} onChange={e=>update({human:e.target.checked})}/>已人工仲裁</label>
            </div>
            <div className="flex justify-between items-center">
              <button className="link" onClick={() => update(initial)}>清除条件</button>
              <button className="subtle" onClick={() => setFiltering(false)}>查看 {subset.length} 条结果</button>
            </div>
          </div>}
        </div>
      </div>
    </div>
    <div className="queue-list" ref={list}>
      {subset.map(({e, decision, human}) => <button key={e.episode_index} className="queue-row"
        aria-current={active === e.episode_index} onClick={() => select(e.episode_index)}>
        <div className="flex items-center gap-1.5">
          <strong>{ep(e.episode_index)}</strong>{human && <em className="human-chip">人工</em>}
          <span className="ml-auto"><Badge value={decision}/></span>
        </div>
        <div className="queue-meta">
          <span className={e.l1.status}>L1 {e.l1.status}</span><i/>
          <span title={e.l2.cup_alignment.grade}>{gradeLabels[e.l2.cup_alignment.grade]}</span>
          <span className="score-mini" title="原始质量分">{e.quality_score} <small>分</small></span>
        </div>
      </button>)}
      {!subset.length && <div className="empty"><Search size={22}/>没有匹配样本<button className="link" onClick={() => update(initial)}>清除筛选</button></div>}
    </div>
  </aside>
}
