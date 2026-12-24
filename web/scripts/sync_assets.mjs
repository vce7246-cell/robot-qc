import { copyFile, mkdir, readFile, writeFile, access } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'

const input = fileURLToPath(new URL('../../data/processed/web_assets/', import.meta.url))
const output = fileURLToPath(new URL('../public/assets/', import.meta.url))
// A standalone web/ checkout can build directly from the last complete public snapshot.
const source = existsSync(join(input, 'videos/ep_000.mp4')) ? input : output
const names = ['workbench_bundle.json', 'l1_timeseries.json', 'eval_summary.json']
const docs = await Promise.all(names.map(async name => {
  const text = await readFile(join(source, name), 'utf8')
  if (/[a-z]:[\\/]|file:\/\/|(?:\/Users|\/home|\/mnt)\//i.test(text)) throw Error(`本机路径泄漏 · ${name}`)
  return JSON.parse(text)
}))
const [bundle, waves, summary] = docs
const ids = new Set(bundle.episodes.map(e => e.episode_index))
const tracks = new Map(waves.episodes.map(w => [w.episode_index, w]))
if (bundle.mock || bundle.scope !== 'all' || ids.size !== 50 || bundle.episodes.length !== ids.size ||
    waves.episodes.length !== ids.size || summary.cohorts.all.episodes !== ids.size ||
    bundle.dataset_id !== waves.dataset_id || bundle.dataset_id !== summary.dataset_id ||
    bundle.source_fps !== waves.fps || bundle.prompt_version !== summary.prompt_version) {
  throw Error('诊断、波形和评测摘要必须来自同一份完整的真实数据')
}

function localPath(path, expected) {
  if (path !== expected && path !== '/assets/' + expected) throw Error(`媒体路径不匹配 · ${expected}`)
  return '/assets/' + expected
}

bundle.timeseries_path = localPath(bundle.timeseries_path, names[1])
const files = []
for (const e of bundle.episodes) {
  const id = e.episode_index
  const track = tracks.get(id)
  if (!Number.isInteger(id) || id < 0 || id >= ids.size || id !== e.l1.episode_index ||
      !track || !track.timestamp.length || track.frame_index.at(-1) !== e.l1.frame_count - 1 ||
      Object.values(track).some(a => Array.isArray(a) && a.length !== track.timestamp.length)) {
    throw Error(`轨迹与波形不匹配 · EP ${id}`)
  }
  const name = 'ep_' + String(id).padStart(3, '0')
  for (const [key, path] of Object.entries({
    video_path: `videos/${name}.mp4`, sheet_path: `vlm_sheets/${name}.jpg`, roi_path: `vlm_roi_v2/${name}.jpg`,
  })) {
    e[key] = localPath(e[key], path)
    files.push(path)
  }
}
await Promise.all(files.map(path => access(join(source, path))))
if (source !== output) {
  for (const dir of ['videos', 'vlm_sheets', 'vlm_roi_v2']) await mkdir(join(output, dir), { recursive: true })
  await Promise.all(files.map(path => copyFile(join(source, path), join(output, path))))
}
await Promise.all(names.map((name, i) => writeFile(join(output, name), JSON.stringify(docs[i]))))
console.log(`RoboQC · ${ids.size} 条轨迹，${files.length} 份媒体，3 份 JSON 已就绪 · /assets/`)
