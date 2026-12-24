import { useState } from 'react'
import { ChartNoAxesCombined, ChevronDown, Database, Download, Gauge, Layers3, PanelsTopLeft, Route, Trash2, TriangleAlert } from 'lucide-react'
import type { Evaluation, Policy } from './schema.ts'
import { decisions, modes } from './schema.ts'
import type { summarize } from './policy.ts'
import { decisionInfo, ep, Lightbox, modeLabels, num, pct } from './ui.tsx'

type Stats = ReturnType<typeof summarize>
interface Props {
  data: Evaluation
  stats: Stats
  mode: Policy
  setMode: (p: Policy) => void
  evaluating: boolean
  setEvaluating: (v: boolean) => void
  edits: number
  reset: () => void
  download: () => void
}

function KPIs({stats}: {stats: Stats}) {
  return <div className="metrics" aria-label="全量实时分流" aria-live="polite">
    {decisions.map(d => {
      const {label, icon: Icon} = decisionInfo[d]
      return <div className={`metric ${d}`} key={d}>
        <span className="metric-icon"><Icon /></span>
        <div><div className="metric-caption">{label}<span>{d}</span></div>
          <div className="metric-value">{stats.counts[d]}<small>{pct(stats.counts[d] / stats.total_episodes)}</small></div>
        </div>
      </div>
    })}
    <div className="metric cyan" title="（通过数 + 驳回数）/ 全部样本数，包含人工裁决">
      <span className="metric-icon"><Gauge /></span>
      <div><div className="metric-caption">复核压缩率</div><div className="metric-value">{pct(stats.review_reduction_rate)}</div></div>
    </div>
    <div className="metric violet" title={`全量扣除已确认尾段。当前入库 ${num(stats.accepted_frames)} 帧`}>
      <span className="metric-icon"><Layers3 /></span>
      <div><div className="metric-caption">有效总帧数</div>
        <div className="metric-value">{num(stats.effective_frames)}<small>已裁 {num(stats.trimmed_frames)}</small></div></div>
    </div>
  </div>
}

export default function Header({data, stats, mode, setMode, evaluating, setEvaluating, edits, reset, download}: Props) {
  const [details, setDetails] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const audit = data.l0_5
  return <header>
    <div className="mast">
      <h1><img src="/roboqc.svg" alt=""/><b>Robo<span>QC</span></b><span className="brand-detail">·&nbsp; 具身遥操数据质检工作台</span></h1>
      <nav className="main-nav" aria-label="视图">
        <button aria-pressed={!evaluating} onClick={() => setEvaluating(false)} title="Workbench"><PanelsTopLeft/>质检工作台</button>
        <button aria-pressed={evaluating} onClick={() => setEvaluating(true)} title="Eval & Calibration"><ChartNoAxesCombined/>评测演进看板</button>
      </nav>
      <div className="mast-actions flex items-center gap-3">
        <button className="clear-reviews" onClick={() => setConfirm(true)} disabled={!edits} title="清空本数据集的人工裁决、标签与备注"><Trash2/>清空仲裁{edits > 0 && ` (${edits})`}</button>
        <button className="primary" onClick={download} aria-label="导出 train_ready_manifest.json" title={`导出 train_ready_manifest.json · ${stats.counts.AUTO_PASS} 条`}><Download/>导出 Manifest</button>
      </div>
    </div>
    <div className="context-bar">
      <div className="dataset"><Database/><strong>{data.dataset_id}</strong><i/>
        <span>{stats.total_episodes} Episodes</span><span>·</span><span>{num(stats.total_frames)} Frames</span>
      </div>
      <div className="policy-picker"><span><Route/>分流策略</span><div className="segmented">
        {modes.map((p, i) => <button key={p} aria-pressed={mode === p} title={data.policy_rules[p]} onClick={() => setMode(p)}>
          <b>{i === 0 ? 'A' : 'B'}</b>{modeLabels[p]}
        </button>)}
      </div></div>
    </div>
    <div className="audit">
      <button className="audit-trigger" aria-expanded={details} onClick={() => setDetails(!details)}>
        <TriangleAlert/><strong>L0.5</strong><code>{audit.code}</code><i/>
        <span>官方指令含“按按钮”，22 秒实录在放杯撤回后结束，已按 4 个物理里程碑校正。</span>
        <span className="audit-more">{details ? '收起' : '查看详情'}<ChevronDown size={14} className={details ? 'rotate-180' : ''}/></span>
      </button>
      {details && <div className="audit-info">
        <strong>官方文本</strong> “{audit.instruction}” <span>·</span> <strong>核查样本</strong> {audit.audited_episodes.map(ep).join('、')}<br/>
        {audit.finding} 未按键不触发单条失败，未改动源数据。
      </div>}
    </div>
    <KPIs stats={stats}/>
    {confirm && <Lightbox title="清空人工仲裁" onClose={() => setConfirm(false)}>
      <div className="reset-content"><p>将移除本浏览器中 {edits} 条轨迹的人工判定、裁剪选择、标签和备注，恢复当前策略的 AI 结果。此操作无法撤销。</p>
        <div className="flex justify-end gap-2"><button className="subtle" onClick={() => setConfirm(false)}>取消</button>
          <button className="danger" onClick={() => { reset(); setConfirm(false) }}>确认清空</button></div>
      </div>
    </Lightbox>}
  </header>
}
