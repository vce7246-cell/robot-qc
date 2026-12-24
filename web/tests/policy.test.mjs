import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { aiDecision, manifest, resolveEpisode, summarize, toggleTag } from '../src/policy.ts'

const read = name => JSON.parse(readFileSync(new URL(`../public/assets/${name}.json`, import.meta.url), 'utf8'))
const bundle = read('workbench_bundle')
const data = read('eval_summary')
const series = read('l1_timeseries')
const rows = bundle.episodes
const get = id => rows.find(e => e.episode_index === id)

test('all 50 records, peak times and relative media paths match the real snapshot', () => {
  assert.equal(rows.length, 50)
  for (const e of rows) {
    const w = series.episodes.find(s => s.episode_index === e.episode_index)
    assert.equal(e.l1.top_anomaly_events.length, e.l1.event_count)
    assert.equal(w.timestamp.at(-1), (e.l1.frame_count - 1) / bundle.source_fps)
    for (const peak of e.l1.top_anomaly_events.flatMap(a => [a, ...(a.peaks ?? [])])) {
      assert.equal(w.timestamp[w.frame_index.indexOf(peak.peak_frame)], peak.peak_s)
    }
    for (const path of [e.roi_path, e.sheet_path, e.video_path]) assert.match(path, /^\/assets\/\w+\/ep_\d{3}\.(jpg|mp4)$/)
  }
})

for (const mode of ['strict_geometric', 'functional_pass']) {
  test(`${mode} reproduces every offline decision, count and review rate`, () => {
    const actual = rows.map(e => resolveEpisode(e, mode))
    for (const r of actual) {
      assert.equal(r.decision, r.e.policy_decisions[mode])
      assert.deepEqual(r.range, r.e.usable_frame_range)
    }
    const stats = summarize(actual)
    assert.deepEqual(stats.counts, data.cohorts.all.policies[mode].counts)
    assert.equal(stats.review_reduction_rate, data.cohorts.all.policies[mode].review_reduction_rate)
    assert.equal(stats.effective_frames, data.l1_calibration.v1_1.frames - data.cohorts.all.tail_idle.trimmable_frames)
  })
}

test('B never relaxes flags, tail candidates, gate failures or non-M3 failures', () => {
  const sample = get(24)
  const mode = 'functional_pass'
  assert.equal(aiDecision(sample, mode), 'AUTO_PASS')
  for (const patch of [{l0:{passed:false}}, {status:'FLAG'}, {triggered_rules:['TAIL_IDLE']}]) {
    assert.equal(aiDecision({...sample, l1:{...sample.l1, ...patch}}, mode), 'NEED_REVIEW')
  }
  for (const k of ['m1_capsule_loaded', 'm2_lid_closed', 'm4_safe_retract']) {
    const milestones = {...sample.l2.milestones, [k]:false}
    assert.equal(aiDecision({...sample,l2:{...sample.l2,milestones}}, mode),'NEED_REVIEW')
  }
  assert.equal(aiDecision(get(16), mode), 'AUTO_REJECT')
})

test('manifest honors human decisions before either policy, trim end is inclusive', () => {
  for (const mode of ['strict_geometric','functional_pass']) {
    const reviews = {4:{decision:'AUTO_PASS',note:'保留有效操作',trim:true,tags:['DEAD_TAIL_CONFIRMED']},
      24:{decision:'AUTO_REJECT'}}
    const resolved = rows.map(e => resolveEpisode(e, mode, reviews[e.episode_index]))
    const output = manifest(resolved, mode, bundle.dataset_id, bundle.prompt_version)
    assert.equal(output.policy_mode, mode)
    const item = output.episodes.find(e => e.episode_index === 4)
    assert.deepEqual(item.usable_frame_range, [0,1015])
    assert.equal(item.trimmed_frames,84)
    assert.equal(item.decision_source,'HUMAN')
    assert.equal(item.reviewer_note, '保留有效操作')
    assert.equal(item.quality_score,get(4).quality_score)
    assert.deepEqual(item.badcase_tags, reviews[4].tags)
    assert.equal(output.episodes.some(e => e.episode_index === 24), false)
    assert.equal(output.summary.accepted_frames,output.episodes.length * 1100 - 84)
    assert.equal(output.episodes.length,output.summary.counts.AUTO_PASS)
    assert.deepEqual(resolveEpisode(get(4),mode,{trim:false}).range, [0,1099])
    assert.equal(resolveEpisode(get(16),mode,{trim:true}).trimmed,0)
  }
})

test('tag edits are exclusive with NONE and notes alone do not freeze the AI policy', () => {
  assert.deepEqual(toggleTag(['NONE'],'GRASP_RETRY'),['GRASP_RETRY'])
  assert.deepEqual(toggleTag(['GRASP_RETRY'],'GRASP_RETRY'),['NONE'])
  assert.deepEqual(toggleTag(['OCCLUSION','GRASP_RETRY'],'NONE'),['NONE'])
  assert.equal(resolveEpisode(get(24), 'functional_pass', {note:'核对'}).human,false)
})
