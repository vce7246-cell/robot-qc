import { ArrowRight, ChartNoAxesCombined, History, ScanSearch } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { grades, levels, modes, stages } from './schema.ts'
import type { Episode, Evaluation } from './schema.ts'
import { ep, examples, gradeLabels, pct, stageLabels } from './ui.tsx'

const cyan = '#28d7e8', purple = '#ab91ff', muted = '#637892'
const axis = {fill:'#94a6bb',fontSize:11}
const tooltip = {background:'#121e2b',border:'1px solid #34485a',fontSize:12,color:'#dee9f7',borderRadius:7}
const percent = (v:number) => v + '%'
const percentage = (v:number) => +(v*100).toFixed(2)
const score = (v:number | null) => v === null ? '—' : percentage(v) + '%'
const grid = <CartesianGrid vertical={false} stroke="#283644" strokeDasharray="3 4"/>
const chartStyle = {top:10,right:16,bottom:0,left:0}
const yAxis = <YAxis tick={axis} tickLine={false} axisLine={false} width={44} tickFormatter={percent} domain={[0,100]} ticks={[0,25,50,75,100]}/>
const xAxis = <XAxis dataKey="name" tick={axis} tickLine={false} axisLine={false} height={25} tickMargin={9}/>
const tips = <Tooltip cursor={{fill:'#698cb112'}} contentStyle={tooltip} formatter={v => v+'%'}/>

function Key({a,b,second=purple}: {a:string; b:string;second?:string}) {
  return <div className="legends"><span><i style={{background:cyan}}/>{a}</span><span><i style={{background:second}}/>{b}</span></div>
}

function Calibration({data}: {data: Evaluation}) {
  const {v1, v1_1: latest} = data.l1_calibration
  const comparison = levels.map(k => ({
    name:k, old:percentage(v1.statuses[k]/v1.episodes), current:percentage(latest.statuses[k]/latest.episodes),
  }))
  return <section className="panel eval-card">
    <div className="eval-top"><h2><b>L1</b>阈值校准</h2><span>{latest.episodes} Episodes</span></div>
    <div className="evolution-summary">
      <div><small>异常事件总数</small><strong>{v1.events} <ArrowRight/> {latest.events}</strong></div>
      <span className="good-chip">{pct((latest.events - v1.events) / v1.events)}</span>
      <div className="ml-auto"><small>FLAG 轨迹占比</small><strong>{pct(v1.statuses.FLAG/v1.episodes)} <ArrowRight/> {pct(latest.statuses.FLAG/latest.episodes)}</strong></div>
    </div>
    <Key a="V1.1" b="V1" second={muted}/>
    <div className="eval-plot" aria-label="两版 L1 状态分布">
      <ResponsiveContainer width="100%" height="100%" initialDimension={{width:450,height:180}}>
        <BarChart data={comparison} margin={chartStyle} barGap={6} barCategoryGap="22%">
          {grid}{xAxis}{yAxis}{tips}
          <Bar dataKey="old" name="V1" fill={muted} radius={[4,4,0,0]} maxBarSize={40} isAnimationActive={false}/>
          <Bar dataKey="current" name="V1.1" fill={cyan} radius={[4,4,0,0]} maxBarSize={40} isAnimationActive={false}/>
        </BarChart>
      </ResponsiveContainer>
    </div>
    <div className="l1-numbers">{levels.map(k => <span key={k}><b className={k}>{k}</b> {v1.statuses[k]} → {latest.statuses[k]} 条</span>)}</div>
  </section>
}

function Evolution({data}: {data:Evaluation}) {
  const versions = Object.entries(data.l2_evolution).map(([key,v]) => ({
    ...v, name:key.toUpperCase().replace('_','.'), overall:percentage(v.accuracy), m3:percentage(v.milestone_accuracy.m3_cup_placed)
  }))
  const last = versions.at(-1)!
  const fields = [
    ['Overall Acc',versions.map(v=>pct(v.accuracy))], ['M3 Acc',versions.map(v=>pct(v.milestone_accuracy.m3_cup_placed))],
    ['Precision',versions.map(v=>score(v.precision))],['Recall',versions.map(v=>score(v.recall))],['F1',versions.map(v=>score(v.f1))],
    ['自动误放行',versions.map(v=>v.l3.false_auto_pass)], ['自动误拒绝',versions.map(v=>v.l3.false_auto_reject)],
  ] as const
  return <section className="panel eval-card">
    <div className="eval-top"><h2><b>L2</b>Prompt 三代演进</h2><span>Golden Set · {last.evaluated}</span></div>
    <div className="evolution-summary">
      <div><small>整体准确率</small><strong>{pct(versions[0].accuracy)} <ArrowRight/> {pct(last.accuracy)}</strong></div>
      <div className="ml-auto"><small>自动误放行 / 自动误拒绝</small><strong className="PASS">{last.l3.false_auto_pass} / {last.l3.false_auto_reject}</strong></div>
    </div>
    <div className="prompt-compare">
      <div>
        <Key a="Overall Acc" b="M3 Acc"/>
        <div className="eval-plot" aria-label="三代 Prompt 整体准确率与 M3 准确率">
          <ResponsiveContainer width="100%" height="100%" initialDimension={{width:260,height:180}}>
            <LineChart data={versions} margin={{...chartStyle,right:23}}>
              {grid}{xAxis}{yAxis}{tips}
              <Line dataKey="overall" name="Overall Acc" stroke={cyan} strokeWidth={2.5} isAnimationActive={false} dot={{r:4,fill:cyan,stroke:'#0d1520'}}/>
              <Line dataKey="m3" name="M3 Acc" stroke={purple} strokeWidth={2.5} isAnimationActive={false} dot={{r:4,fill:purple,stroke:'#0d1520'}}/>
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
      <table className="eval-table"><thead><tr><th>指标</th>{versions.map(v=><th key={v.name}>{v.name}</th>)}</tr></thead>
        <tbody>{fields.map(([label,values])=><tr key={label}><th>{label}</th>{values.map((value,i)=><td key={i}>{value}</td>)}</tr>)}</tbody>
      </table>
    </div>
    <p className="eval-hint">V2 未预测通过样本，Precision 无定义。三代均以同一份人工盲标为基准。</p>
  </section>
}

function Generalization({data}: {data:Evaluation}) {
  const {golden,holdout} = data.cohorts
  const groups = [golden,holdout]
  return <section className="panel eval-card">
    <div className="eval-top"><h2><b>L2</b>Holdout 泛化</h2><span>模型预测分布</span></div>
    <div className="group-title"><span>杯底对齐</span><span>Golden · {golden.episodes}</span><span>Holdout · {holdout.episodes}</span></div>
    {grades.map(k => <div key={k} className="group-row"><span title={k}>{gradeLabels[k]}</span>
      {groups.map((g,i) => {
        const rate = g.cup_alignment[k]/g.episodes
        return <div key={i}><div><i style={{width:pct(rate),background:i ? purple : cyan}}/></div><b>{pct(rate)}</b></div>
      })}
    </div>)}
    <table className="eval-table stage-compare">
      <thead><tr><th>里程碑通过率</th>{stages.map((k,i)=><th key={k} title={stageLabels[i]}>M{i+1}</th>)}</tr></thead>
      <tbody>{groups.map((g,i)=><tr key={i}><th>{i?'Holdout':'Golden'}</th>{stages.map(k=><td key={k}>{pct(g.milestone_pass_rates[k])}</td>)}</tr>)}</tbody>
    </table>
    <p className="eval-hint">Holdout 无人工真值，表内为模型通过率，无法由此计算准确率。</p>
  </section>
}

function Policies({data}: {data:Evaluation}) {
  const {policies,episodes} = data.cohorts.all
  const a = policies.strict_geometric, b = policies.functional_pass
  const chart = [
    {name:'自动入库率',A:percentage(a.auto_pass_rate), B:percentage(b.auto_pass_rate)},
    {name:'人工复核压缩率',A:percentage(a.review_reduction_rate),B:percentage(b.review_reduction_rate)},
  ]
  return <section className="panel eval-card">
    <div className="eval-top"><h2><b>L3</b>双策略收益</h2><span>全量 · {episodes}</span></div>
    <Key a="A · Strict Geometric" b="B · Functional Pass"/>
    <div className="policy-chart">
      <div className="eval-plot" aria-label="双策略入库率和复核压缩率">
        <ResponsiveContainer width="100%" height="100%" initialDimension={{width:320,height:170}}>
          <BarChart data={chart} margin={chartStyle} barGap={6} barCategoryGap="20%">
            {grid}{xAxis}{yAxis}{tips}
            <Bar dataKey="A" fill={cyan} maxBarSize={40} radius={[4,4,0,0]} isAnimationActive={false}/>
            <Bar dataKey="B" fill={purple} maxBarSize={40} radius={[4,4,0,0]} isAnimationActive={false}/>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <table className="eval-table">
        <thead><tr><th>分流结果</th><th>模式 A</th><th>模式 B</th></tr></thead>
        <tbody>{[['自动入库',a.counts.AUTO_PASS,b.counts.AUTO_PASS],['人工复核',a.counts.NEED_REVIEW,b.counts.NEED_REVIEW],
          ['自动驳回',a.counts.AUTO_REJECT,b.counts.AUTO_REJECT],['入库率',pct(a.auto_pass_rate),pct(b.auto_pass_rate)],
          ['压缩率',pct(a.review_reduction_rate),pct(b.review_reduction_rate)]].map(([k,x,y])=><tr key={k}><th>{k}</th><td>{x}</td><td>{y}</td></tr>)}</tbody>
      </table>
    </div>
    <p className="eval-hint">模式 B {data.policy_rules[modes[1]]}</p>
  </section>
}

export default function EvaluationView({data,episodes,select}: {data:Evaluation;episodes:Episode[];select:(id:number)=>void}) {
  return <main className="dashboard">
    <div className="board-heading"><h2><ChartNoAxesCombined/>评测与校准演进</h2>
      <span><History size={14}/>离线基线 · 不受当前策略和人工改动影响</span></div>
    <div className="board-grid">
      <Calibration data={data}/><Evolution data={data}/><Generalization data={data}/><Policies data={data}/>
    </div>
    <div className="board-heading"><h2><ScanSearch/>深度案例审计</h2></div>
    <div className="case-grid">{examples.slice(0,3).map(c => {
      const e = episodes.find(r=>r.episode_index === c.id)!
      return <article key={c.id} className="panel case">
        <img src={e.roi_path} alt={ep(c.id)+' 末帧双视角'}/>
        <div>
          <h3><b>{ep(c.id)}</b> {c.title}</h3>
          <p>{c.text}</p><button className="link" onClick={()=>select(c.id)}>在工作台中查看<ArrowRight size={14}/></button>
        </div>
      </article>
    })}</div>
  </main>
}
