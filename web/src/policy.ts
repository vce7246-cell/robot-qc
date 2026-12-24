import type { Decision, Episode, Policy, Tag } from './schema.ts'

export interface Review {
  decision?: Exclude<Decision, 'NEED_REVIEW'>
  trim?: boolean
  tags?: Tag[]
  note?: string
}
export type Reviews = Record<number, Review>

export const hasTail = (e: Episode) => e.l1.triggered_rules.includes('TAIL_IDLE') && e.l1.suggested_trim_frame !== null

export function aiDecision(e: Episode, mode: Policy): Decision {
  const m = e.l2.milestones
  if (mode === 'functional_pass' && e.decision === 'NEED_REVIEW' && e.l1.l0.passed &&
      e.l1.status !== 'FLAG' && !e.l1.triggered_rules.includes('TAIL_IDLE') &&
      e.l2.cup_alignment.grade === 'SLIGHT_OFFSET' && m.m1_capsule_loaded &&
      m.m2_lid_closed && m.m4_safe_retract) return 'AUTO_PASS'
  return e.decision
}

export function toggleTag(current: Tag[], tag: Tag): Tag[] {
  if (tag === 'NONE') return ['NONE']
  const rest = current.filter(t => t !== 'NONE')
  const next = rest.includes(tag) ? rest.filter(t => t !== tag) : [...rest, tag]
  return next.length ? next : ['NONE']
}

export function resolveEpisode(e: Episode, mode: Policy, review: Review = {}) {
  const ai = aiDecision(e, mode)
  const decision = review.decision ?? ai
  const trim = hasTail(e) && (review.trim ?? e.l2.dead_tail_confirmed)
  const stop = trim ? e.l1.suggested_trim_frame! : e.l1.frame_count
  const range: [number, number] = [0, stop - 1]
  const reasonCodes = review.decision
    ? [decision === 'AUTO_PASS' ? 'HUMAN_APPROVE' : 'HUMAN_REJECT']
    : ai !== e.decision ? ['FUNCTIONAL_OFFSET_ACCEPTED'] : e.reason_codes
  return {
    e, ai, decision, reasonCodes, trim, human: !!review.decision,
    range, trimmed: e.l1.frame_count - stop,
    tags: review.tags ?? e.l2.badcase_tags, note: review.note ?? '',
  }
}
export type Row = ReturnType<typeof resolveEpisode>

export function summarize(rows: Row[]) {
  const counts = {AUTO_PASS: 0, NEED_REVIEW: 0, AUTO_REJECT: 0}
  let total = 0, trimmed = 0, accepted = 0, reviewed = 0
  for (const r of rows) {
    counts[r.decision]++
    total += r.e.l1.frame_count
    trimmed += r.trimmed
    if (r.human) reviewed++
    if (r.decision === 'AUTO_PASS') accepted += r.e.l1.frame_count - r.trimmed
  }
  return {
    total_episodes: rows.length, counts, reviewed_episodes: reviewed,
    review_reduction_rate: (counts.AUTO_PASS + counts.AUTO_REJECT) / rows.length,
    total_frames: total, trimmed_frames: trimmed, effective_frames: total - trimmed,
    accepted_frames: accepted,
  }
}

export function manifest(rows: Row[], mode: Policy, dataset: string, version: string) {
  return {
    dataset_id: dataset, prompt_version: version, policy_mode: mode, summary: summarize(rows),
    episodes: rows.filter(r => r.decision === 'AUTO_PASS').map(r => ({
      episode_index: r.e.episode_index, usable_frame_range: r.range, trimmed_frames: r.trimmed,
      decision_source: r.human ? 'HUMAN' : 'AI', quality_score: r.e.quality_score,
      reviewer_note: r.note, badcase_tags: r.tags,
    })),
  }
}
