import { memo, useRef, useState } from 'react'
import { Activity } from 'lucide-react'
import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceDot, ResponsiveContainer, XAxis, YAxis } from 'recharts'
import type { Episode, Series, Signal } from './schema.ts'
import { sec } from './ui.tsx'

const groups = [
  {name:'动作变化 & 抖动', keys:['action_delta_l2', 'action_jerk_l2']},
  {name:'追踪偏差 ‖a-s‖₂', keys:['tracking_error_l2']},
  {name:'关节力矩 L2', keys:['effort_l2']},
  {name:'左右夹爪开度', keys:['left_gripper','right_gripper']},
] as const
const signalNames: Record<Signal,string> = {
  action_delta_l2:'动作变化 Δa', action_jerk_l2:'二阶抖动 Δ²a', tracking_error_l2:'追踪偏差',
  effort_l2:'力矩范数', left_gripper:'左夹爪', right_gripper:'右夹爪',
}
const colors = ['#29d9ec', '#a78bfa']
const axis = { fontSize: 10, fill: '#889bb1', fontFamily: 'var(--mono)' }
const margin = {left: 0, right: 23, top: 9, bottom: 0}
const axisWidth = 45, axisHeight = 22

interface GraphProps {
  series: Series
  episode: Episode
  group: number
  end: number
  trimAt: number | null
}

// Only the overlay moves during playback. Chart geometry is tied to the numeric time axis.
const Graph = memo(function Graph({series, episode, group, end, trimAt}: GraphProps) {
  const keys: readonly Signal[] = groups[group].keys
  const data = series.timestamp.map((t,i) => ({
    t, ...Object.fromEntries(keys.map(k => [k, series[k][i]])),
  }))
  const peaks = episode.l1.top_anomaly_events.flatMap(event => (event.peaks ?? [event]).flatMap(p => {
    // For single-joint spikes mark the simultaneous total effort, not a joint amplitude on the L2 axis.
    const key = p.metric === 'effort_abs' ? 'effort_l2' :
      p.metric === 'duration_s' ? 'action_delta_l2' : p.metric
    const index = series.frame_index.indexOf(p.peak_frame)
    if (!keys.includes(key) || index < 0) return []
    return [{x:p.peak_s, y:series[key][index], severity:event.severity}]
  }))
  const ticks = [0, 4, 8, 12, 16, 20, end]
  return <ResponsiveContainer width="100%" height="100%" initialDimension={{width:520,height:125}}>
    <LineChart data={data} margin={margin} accessibilityLayer={false}>
      <CartesianGrid stroke="#273344" strokeDasharray="3 4" vertical={true}/>
      <XAxis dataKey="t" type="number" domain={[0,end]} allowDataOverflow ticks={ticks}
        tickFormatter={v => v + 's'} height={axisHeight} tick={axis} tickLine={false} axisLine={false}/>
      <YAxis width={axisWidth} domain={['auto','auto']} tickCount={4} tick={axis}
        tickFormatter={n => String(+n.toFixed(3))} tickLine={false} axisLine={false}/>
      <ReferenceArea x1={0} x2={.5} fill="#bdc9dc" fillOpacity={.14}/>
      {trimAt !== null && <ReferenceArea x1={trimAt} x2={end} fill="#ffb443" fillOpacity={.16}/>}
      {keys.map((key,i) => <Line key={key} dataKey={key} stroke={colors[i]} dot={false}
        isAnimationActive={false} type="linear" strokeWidth={1.65}/>)}
      {peaks.map(({x,y,severity},i) => <ReferenceDot key={i} x={x} y={y} r={3.9}
        fill={severity === 'FLAG' ? '#ff536e' : '#ffa547'} stroke="#141b26" strokeWidth={1.3} ifOverflow="visible"/>)}
    </LineChart>
  </ResponsiveContainer>
})

export function Signals(props: GraphProps & {time: number; setGroup: (i:number)=>void; seek: (t:number)=>void}) {
  const {time,setGroup,seek,series,episode,group,trimAt,end} = props
  const [hover, setHover] = useState<number | null>(null)
  const area = useRef<HTMLDivElement>(null)
  const keys = groups[group].keys
  const position = (x:number) => {
    const box = area.current!.getBoundingClientRect()
    return Math.max(0, Math.min(end,(x - box.left) * end / box.width))
  }
  const index = hover === null ? 0 : series.timestamp.reduce((a,t,i) =>
    Math.abs(t - hover) < Math.abs(series.timestamp[a] - hover) ? i : a, 0)
  return <section className="panel signals" aria-label="时序波形">
    <div className="signal-head">
      <h2><Activity/>时序波形</h2>
      <div className="signal-buttons segmented">{groups.map(({name},i) =>
        <button key={name} onClick={() => setGroup(i)} aria-pressed={group === i}>{name}</button>)}</div>
    </div>
    <div className="legends">
      {keys.map((key,i) => <span key={key}><i style={{backgroundColor:colors[i]}}/>{signalNames[key]}</span>)}
      <span className="ml-auto"><i className="legend-peak"/>异常峰值</span><span><i className="legend-exempt"/>启动豁免</span>
      {trimAt !== null && <span title={sec(trimAt)+' – '+sec(end)}><i className="legend-tail"/>建议裁剪</span>}
    </div>
    <div className="plot" role="slider" aria-label="点击波形定位视频" aria-valuemin={0} aria-valuemax={end}
      aria-valuenow={+time.toFixed(2)} aria-valuetext={sec(time)} tabIndex={0}
      onKeyDown={e => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
          e.preventDefault()
          seek(time + (e.key === 'ArrowLeft' ? -.02 : .02))
        }
      }}
      onClick={e => seek(position(e.clientX))} onPointerMove={e=>setHover(position(e.clientX))} onPointerLeave={()=>setHover(null)}>
      <Graph {...{series, episode, group, end, trimAt}}/>
      <div ref={area} className="plot-overlay" style={{left:axisWidth,right:margin.right,top:margin.top,bottom:axisHeight}}>
        <div className="playhead" style={{left:time/end*100+'%'}}/>
        {hover !== null && <div className="crosshair" style={{left:hover/end*100+'%'}}>
          <div className={`plot-readout ${hover > end*.62 ? 'to-left' : ''}`}>
            <b>{sec(hover)}</b>
            {keys.map((key,i) => <div key={key} style={{color:colors[i]}}>{signalNames[key]} {series[key][index].toFixed(4)}</div>)}
            <small>采样 {sec(series.timestamp[index])} · 点击跳转</small>
          </div>
        </div>}
      </div>
    </div>
  </section>
}
