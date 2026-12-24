import { useState } from 'react'
import { Activity, ArrowRight, BrainCircuit, ChevronDown, Check, CircleCheck, CircleX, ClipboardCheck, FilePenLine, MoveHorizontal, MoveVertical, Play, RotateCcw, Scissors, X } from 'lucide-react'
import { stages, tags } from './schema.ts'
import type { Anomaly, Tag } from './schema.ts'
import { hasTail, toggleTag } from './policy.ts'
import type { Review, Row } from './policy.ts'
import { Badge, gradeLabels, pct, sec, stageLabels, tagLabels, Tick } from './ui.tsx'

const reasonText: Record<string, string> = {
  cup_alignment_borderline:'轻微偏心', cup_alignment_not_centered:'杯底未居中',
  LOW_CONFIDENCE:'置信度偏低', HIGH_CONFIDENCE_FAILURE:'高置信失败',
  L1_FLAG:'L1 FLAG', TAIL_IDLE:'尾部冗余', HUMAN_APPROVE:'人工通过', HUMAN_REJECT:'人工驳回',
  FUNCTIONAL_OFFSET_ACCEPTED:'符合功能容差',
}

function Verdict({row}: {row: Row}) {
  const {e, decision, human, range, trimmed, reasonCodes} = row
  const [codes, setCodes] = useState(false)
  return <div className="verdict">
    <div className="verdict-top">
      <div className="verdict-left">
        <div className="flex items-center gap-2"><h2>最终分流</h2><span className="source-chip">{human ? '人工' : 'AI'} · L3</span>
          <button className="link codes-link" aria-expanded={codes} onClick={() => setCodes(!codes)}>原因码<ChevronDown size={12} className={codes ? 'rotate-180' : ''}/></button>
        </div>
        <Badge value={decision}/>
      </div>
      <div className="quality" title="原始质量分，策略和人工操作不修改模型分数">
        <svg viewBox="0 0 64 64" aria-hidden="true">
          <circle cx="32" cy="32" r="28" pathLength="100" strokeDasharray="78 100"/>
          <circle className={decision} cx="32" cy="32" r="28" pathLength="100" strokeDasharray={`${e.quality_score * .78} 100`}/>
        </svg>
        <b>{e.quality_score}</b><small>质量分</small>
      </div>
    </div>
    <div className="reason-list">
      {reasonCodes.length ? reasonCodes.map(code => <span key={code} title={code}>{codes ? code : reasonText[code] || code}</span>)
        : <span>所有分流条件通过</span>}
    </div>
    <div className="frame-summary">
      <span>有效帧区间</span><strong>{range[0]}–{range[1]} 帧</strong>
      {trimmed > 0 ? <em><Scissors size={13}/>裁剪 {trimmed} 帧</em> : <small>保留全部</small>}
    </div>
    {(human || row.ai !== e.decision) && <div className="original-ai">严格策略 {e.decision} {e.reason_codes.join(' · ')}</div>}
  </div>
}

function Semantics({row}: {row: Row}) {
  const l2 = row.e.l2
  const cup = l2.cup_alignment
  return <div className="semantics">
    <div className="confidence">
      <span>模型置信度</span><div><i style={{width:pct(l2.confidence)}}/></div><strong>{pct(l2.confidence)}</strong>
    </div>
    <div className="stage-grid">
      {stages.map((k,i) => <div className={l2.milestones[k] ? 'ok' : 'failed'} key={k} title={l2.visual_evidence[k]}>
        <i><Tick ok={l2.milestones[k]}/></i><span>M{i+1}</span>{stageLabels[i]}
      </div>)}
    </div>
    <div className="align-head"><h3>杯底对齐</h3><span className={`grade ${cup.grade}`} title={gradeLabels[cup.grade]}>{cup.grade}</span></div>
    <div className="margins">
      <p><MoveHorizontal/><span>{cup.left_right_margin}</span></p>
      <p><MoveVertical/><span>{cup.front_back_margin}</span></p>
    </div>
    <div className="badcases">{l2.badcase_tags.map(t => <span key={t} title={tagLabels[t]}>{t}</span>)}</div>
    <details className="rationale">
      <summary>视觉证据与推理详情<ChevronDown size={14}/></summary>
      {stages.map((k,i) => <p key={k}><b>M{i+1} · {stageLabels[i]}</b>{l2.visual_evidence[k]}</p>)}
      <p><b>综合判定 · {l2.overall_success ? '通过' : '未通过'}</b>{l2.reasoning}</p>
    </details>
  </div>
}

function Events({row, play}: {row: Row; play: (a: Anomaly) => void}) {
  const {l1} = row.e
  return <div className="events">
    <div className="event-gate"><span className={l1.l0.passed ? 'PASS' : 'FLAG'}>L0 {l1.l0.passed ? 'PASS' : 'FAIL'}</span>
      <span className={l1.status}>L1 {l1.status}</span>
      <small>点击从峰值前 0.5s 回放</small>
    </div>
    {l1.physical_jam_risk && <p className="FLAG">力矩与追踪偏差耦合，存在物理卡滞风险</p>}
    {l1.top_anomaly_events.map((event,i) => <button className="event" key={i} onClick={() => play(event)}>
      <span className="event-head"><b className={event.severity}>{event.severity}</b>
        <strong>{event.rule}</strong><span><Play size={11} fill="currentColor"/>{sec(event.peak_s)}</span>
      </span>
      <span className="event-signal">{event.metric} <b>{+event.value.toFixed(5)}</b><span>帧 {event.peak_frame}</span></span>
      <span className="event-channels" title={event.channels.join(' · ')}>{event.rule === 'TAIL_IDLE' ? '全部关节' : event.channels.join(' · ')}</span>
      <span className="event-range">{sec(event.start_s)}<ArrowRight size={11}/>{sec(event.end_s)}
        <span>阈值 {+event.threshold.toFixed(5)}</span></span>
    </button>)}
    {!l1.event_count && <div className="empty"><CircleCheck size={22}/>未检测到 L1 异常</div>}
  </div>
}

interface Props {
  row: Row
  play: (a: Anomaly) => void
  patch: (change: Review | null) => void
  edited: boolean
}

function Arbitration({row, patch, edited}: Pick<Props, 'row'|'patch'|'edited'>) {
  const [editing, setEditing] = useState(false)
  const changeTag = (tag: Tag) => patch({tags:toggleTag(row.tags, tag)})
  return <section className="hil">
    <div className="row-title">
      <h2><ClipboardCheck/>人工仲裁</h2>
      {edited && <span className="saved"><Check size={12}/>已保存</span>}
      <button className="restore ml-auto" onClick={() => {patch(null); setEditing(false)}} disabled={!edited} title="清除本条人工编辑，恢复当前策略">
        <RotateCcw size={13}/>恢复 AI 判定
      </button>
    </div>
    {hasTail(row.e) && <div className="trim-switch">
      <Scissors size={14}/>确认执行尾部裁剪
      <small>−{row.e.l1.frame_count - row.e.l1.suggested_trim_frame!} 帧</small>
      <button role="switch" aria-label="确认执行尾部裁剪" aria-checked={row.trim} onClick={() => patch({trim:!row.trim})}><i/></button>
    </div>}
    <button className="edit-open" onClick={() => setEditing(!editing)} aria-expanded={editing}>
      <FilePenLine size={14}/>标签与备注<span>{row.note || (row.tags.includes('NONE') ? '无异常' : row.tags.map(k=>tagLabels[k]).join(' · '))}</span>
      <ChevronDown size={14} className={editing ? 'rotate-180' : ''}/>
    </button>
    {editing && <div className="edit-panel">
      <div className="row-title"><h3>人工异常标签</h3><button className="icon-btn ml-auto" aria-label="收起编辑" onClick={()=>setEditing(false)}><X size={15}/></button></div>
      <div className="tag-grid">{tags.map(t => <button key={t} title={t} onClick={() => changeTag(t)} aria-pressed={row.tags.includes(t)}>{tagLabels[t]}</button>)}</div>
      <label>复核备注<textarea rows={3} placeholder="记录判定依据或边界情况…" value={row.note} onChange={e => patch({note:e.target.value})}/></label>
      <div className="flex items-center justify-between"><small>自动保存在本浏览器</small>
        <button className="subtle" onClick={() => setEditing(false)}>完成</button></div>
    </div>}
    <div className="ruling">
      <button className="approve" title="APPROVE" aria-pressed={row.human && row.decision==='AUTO_PASS'}
        onClick={() => patch({decision:'AUTO_PASS'})}><CircleCheck/>人工通过</button>
      <button className="reject" title="REJECT" aria-pressed={row.human && row.decision==='AUTO_REJECT'}
        onClick={() => patch({decision:'AUTO_REJECT'})}><CircleX/>人工驳回</button>
    </div>
  </section>
}

export default function Inspector({row, play, patch, edited}: Props) {
  const [l1, setL1] = useState(false)
  return <aside className="panel inspector" aria-label="诊断与人工仲裁">
    <Verdict row={row}/>
    <div className="diagnostic-tabs">
      <button aria-pressed={!l1} onClick={() => setL1(false)}><BrainCircuit/>L2 语义归因</button>
      <button aria-pressed={l1} onClick={() => setL1(true)}><Activity/>L1 异常事件 <b>{row.e.l1.event_count}</b></button>
    </div>
    <div className="diagnostic-scroll" key={String(l1)}>
      {l1 ? <Events row={row} play={play}/> : <Semantics row={row}/>}
    </div>
    <Arbitration row={row} patch={patch} edited={edited}/>
  </aside>
}
