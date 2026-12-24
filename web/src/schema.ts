export const decisions = ['AUTO_PASS', 'NEED_REVIEW', 'AUTO_REJECT'] as const
export const levels = ['PASS', 'WARN', 'FLAG'] as const
export const grades = ['CENTERED', 'SLIGHT_OFFSET', 'OFF_CENTER', 'TILTED_OR_MISSING'] as const
export const stages = ['m1_capsule_loaded', 'm2_lid_closed', 'm3_cup_placed', 'm4_safe_retract'] as const
export const tags = ['NONE', 'OCCLUSION', 'GRASP_RETRY', 'SLIP_OR_COLLISION', 'STAGE_INCOMPLETE', 'DEAD_TAIL_CONFIRMED'] as const
export const modes = ['strict_geometric', 'functional_pass'] as const
export type Decision = typeof decisions[number]
export type Level = typeof levels[number]
export type Grade = typeof grades[number]
export type Stage = typeof stages[number]
export type Tag = typeof tags[number]
export type Policy = typeof modes[number]
export type Cohort = 'golden' | 'holdout'
export type Rule = 'TAIL_IDLE' | 'ACTION_JERK' | 'TRACKING_LAG' | 'EFFORT_SPIKE' | 'GRIPPER_CHATTER'
export type Signal = 'action_delta_l2' | 'action_jerk_l2' | 'tracking_error_l2' | 'effort_l2' | 'left_gripper' | 'right_gripper'
type Channel = `${'left' | 'right'}_${'waist' | 'shoulder' | 'elbow' | 'forearm_roll' | 'wrist_angle' | 'wrist_rotate' | 'gripper'}`
type Camera = 'cam_high' | 'cam_low' | 'cam_left_wrist' | 'cam_right_wrist'
type MediaPath = `/assets/${string}`
type Counts = Record<Decision, number>
type Range = [number, number]

export interface Peak {
  metric: 'action_delta_l2' | 'action_jerk_l2' | 'tracking_error_l2' | 'effort_abs' | 'effort_l2' | 'duration_s'
  value: number
  threshold: number
  peak_frame: number
  peak_s: number
  channel: Channel | null
  signed_value?: number
  start_frame?: number
  end_frame?: number
  start_s?: number
  end_s?: number
}

export interface Anomaly extends Peak {
  rule: Rule
  severity: 'FLAG' | 'WARN'
  channels: Channel[]
  start_frame: number
  end_frame: number
  start_s: number
  end_s: number
  peaks?: Peak[]
  tier?: 'Severe' | 'Candidate'
  delta_limit?: number
  burst_frames?: number[]
  l2_exceeded?: boolean
  max_simultaneous_channels?: number
  physical_jam_risk?: boolean
}

interface L1 {
  episode_index: number
  frame_count: number
  l0: { passed: boolean; violations: string[] }
  status: Level
  triggered_rules: Rule[]
  metrics: {
    TAIL_IDLE: Record<'Severe' | 'Candidate', {steps: number; duration_s: number}>
    ACTION_JERK: {max_delta_l2: number; max_jerk_l2: number; delta_frames: number; jerk_frames: number;
      overlap_frames: number; window_exceedance_frames: number; burst_hits: number}
    TRACKING_LAG: {max_error_l2: number; longest_run_frames: number; spike_frames: number; affected_frames: number}
    GRIPPER_CHATTER: Record<'left_gripper' | 'right_gripper', {max_flips: number}>
    EFFORT_SPIKE: Record<Channel | 'effort_l2', {max: number; exceedance_frames: number; runs: number}>
  }
  event_count: number
  flag_event_count: number
  physical_jam_risk: boolean
  suggested_trim_frame: number | null
  top_anomaly_events: Anomaly[]
  dataset_from_index: number
  dataset_to_index: number
  video_ranges: Record<Camera, {from_timestamp: number; to_timestamp: number}>
}

interface L2 {
  cup_alignment: { left_right_margin: string; front_back_margin: string; grade: Grade }
  milestones: Record<Stage, boolean>
  overall_success: boolean
  badcase_tags: Tag[]
  dead_tail_confirmed: boolean
  confidence: number
  visual_evidence: Record<Stage, string>
  reasoning: string
}

export interface Episode {
  episode_index: number
  sheet_path: MediaPath
  roi_path: MediaPath
  video_path: MediaPath
  l1: L1
  l2: L2
  usage: {
    completion_tokens: number; total_tokens: number; prompt_tokens: number
    prompt_tokens_details: {cached_tokens: number; cache_write_tokens: number; cached_creation_tokens: number}
    completion_tokens_details: {reasoning_tokens: number}
  }
  elapsed_s: number
  decision: Decision
  reason_codes: string[]
  quality_score: number
  usable_frame_range: Range
  cohort: Cohort
  policy_decisions: Record<Policy, Decision>
}

export interface Bundle {
  dataset_id: string
  standard_version: string
  prompt_version: string
  mock: boolean
  summary: Counts
  scope: 'all'
  timeseries_path: MediaPath
  source_fps: number
  video_fps: number
  default_policy: Policy
  episodes: Episode[]
}

export type Series = {episode_index: number} & Record<Signal | 'timestamp' | 'frame_index', number[]>
export interface Waves {
  standard_version: string
  fps: number
  sample_stride: number
  dataset_id: string
  episodes: Series[]
}

interface Calibration {
  episodes: number
  frames: number
  l0_passed: number
  statuses: Record<Level, number>
  rules: Record<Rule, {episodes: number; rate: number; events: number; flag_events: number}>
  events: number
  flag_events: number
}

interface PolicyResult {
  counts: Counts
  auto_pass_rate: number
  review_reduction_rate: number
}

interface Evolution {
  evaluated: number
  accuracy: number
  precision: number | null
  recall: number
  f1: number
  confusion_matrix: Record<'TP' | 'FP' | 'TN' | 'FN', number>
  milestone_accuracy: Record<Stage, number>
  tokens: {bills: number; input: number; output: number; paired_episodes: number;
    measured_saving_rate: number | null; pixel_estimated_saving_rate: number}
  l3: PolicyResult & { false_auto_pass: number; false_auto_reject: number }
}

interface Group {
  episodes: number
  l1_flags: number
  cup_alignment: Record<Grade, number>
  milestone_passed: Record<Stage, number>
  milestone_pass_rates: Record<Stage, number>
  tail_idle: {candidates: number; confirmed: number; trimmable_frames: number}
  policies: Record<Policy, PolicyResult>
}

export interface Evaluation {
  dataset_id: string
  prompt_version: string
  default_policy: Policy
  l0_5: {code: string; audited_episodes: number[]; instruction: string; finding: string;
    milestones: Stage[]; requires_button_press: boolean}
  l1_calibration: Record<'v1' | 'v1_1', Calibration>
  l2_evolution: Record<'v1' | 'v2' | 'v2_1', Evolution>
  cohorts: Record<'all' | Cohort, Group>
  policy_rules: Record<Policy, string>
  video: {camera: Camera; codec: string; width: number; height: number; fps: number; faststart: boolean; count: number; bytes: number}
}
