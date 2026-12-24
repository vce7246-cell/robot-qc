import { Check, CircleCheck, CircleX, Clock3, X } from 'lucide-react'
import { useEffect, useRef } from 'react'
import type { ReactNode } from 'react'
import type { Decision, Grade, Policy, Tag } from './schema.ts'

export const ep = (id: number) => 'EP_' + String(id).padStart(3, '0')
export const num = (n: number) => n.toLocaleString('en-US')
export const pct = (v: number | null) => v === null ? '—' : +(v * 100).toFixed(1) + '%'
export const sec = (n: number) => n.toFixed(2) + 's'
export const gradeLabels: Record<Grade, string> = {
  CENTERED: '居中', SLIGHT_OFFSET: '轻微偏心', OFF_CENTER: '明显偏心', TILTED_OR_MISSING: '倾斜或缺失',
}
export const tagLabels: Record<Tag, string> = {
  NONE: '无异常', OCCLUSION: '遮挡', GRASP_RETRY: '重复抓取', SLIP_OR_COLLISION: '滑落或碰撞',
  STAGE_INCOMPLETE: '阶段未完成', DEAD_TAIL_CONFIRMED: '尾段冗余',
}
export const modeLabels: Record<Policy, string> = {strict_geometric: 'Strict Geometric', functional_pass: 'Functional Pass'}
export const stageLabels = ['胶囊入槽', '顶盖闭合', '杯底居中', '安全撤回']
export const decisionInfo = {
  AUTO_PASS: { label: '自动通过', icon: CircleCheck },
  NEED_REVIEW: { label: '待复核', icon: Clock3 },
  AUTO_REJECT: { label: '自动驳回', icon: CircleX },
}
export const examples = [
  {id: 16, short: '跨层拦截', title: 'L1 漏检，L2 拦截', text: '运动信号通过，但杯底贴近托盘右缘，中央排水孔明显外露。视觉证据补上了运动学规则的盲区。'},
  {id: 24, short: '误放拦截', title: 'V1 误放，V2.1 送审', text: 'V1 将直立放杯判为通过。双视角下可见左右留白不均，严格模式转交人工，功能模式放行。'},
  {id: 15, short: 'ROI 纠偏', title: 'ROI 纠偏盲标', text: '俯视看似接近居中，平视特写能看到杯口右低左高，夹爪仍靠近杯沿。低清拼图遗漏了倾斜风险。'},
  {id: 4, short: '尾部裁剪', title: '尾部可裁剪', text: ''},
]

export function Badge({value}: {value: Decision}) {
  return <span className={`decision ${value}`} title={decisionInfo[value].label}><i />{value}</span>
}

export function Lightbox({title, onClose, children}: {title: string; onClose: () => void; children: ReactNode}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])
  return <dialog ref={ref} className="modal" aria-label={title} onCancel={onClose}
    onClick={e => { if (e.target === ref.current) onClose() }}>
    <div className="modal-body">
      <div className="modal-title"><strong>{title}</strong><button className="icon-btn" onClick={onClose} aria-label="关闭"><X size={18}/></button></div>
      {children}
    </div>
  </dialog>
}

export function Tick({ok}: {ok:boolean}) {
  return ok ? <Check size={13} strokeWidth={2.8} /> : <X size={13} strokeWidth={2.6} />
}
