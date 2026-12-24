"""本机人工盲标台。只读盲标图，仅在用户编辑时原子更新 Golden Set CSV。"""

import argparse
import csv
import hashlib
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data/processed/golden_set_20.csv"
MILESTONES = ("m1_capsule_loaded", "m2_lid_closed", "m3_cup_placed", "m4_safe_retract")
FIELDS = ("episode_index", "sheet_path", *MILESTONES, "overall_success", "badcase_tags", "notes")
TAGS = ("OCCLUSION", "GRASP_RETRY", "SLIP_OR_COLLISION", "STAGE_INCOMPLETE", "DEAD_TAIL_CONFIRMED")


class ConflictError(Exception):
    """其他窗口已更新此条。"""


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("CSV 表头顺序不匹配，已停止写入")
        rows = list(reader)
    ids = set()
    for row in rows:
        idx = row["episode_index"]
        if not idx.isdecimal() or idx in ids or None in row or None in row.values():
            raise ValueError("CSV 行不完整或编号重复")
        ids.add(idx)
        expected = f"data/processed/vlm_sheets_blind/ep_{int(idx):03d}.jpg"
        if row["sheet_path"].replace("\\", "/") != expected:
            raise ValueError("CSV 图片路径与盲标目录或样本编号不符")
    if not rows:
        raise ValueError("CSV 没有可标注样本")
    return rows


def public_row(row):
    # 仅把人工字段和行版本发给页面，图片由服务端根据白名单定位。
    revision = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    return {k: v for k, v in row.items() if k != "sheet_path"} | {"revision": revision}


def atomic_write(path, rows):
    with path.open("rb") as stream:
        bom = stream.read(3) == b"\xef\xbb\xbf"
    temp = tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
        encoding="utf-8-sig" if bom else "utf-8", newline="", delete=False,
    )
    try:
        with temp:
            writer = csv.DictWriter(temp, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def save_row(path, payload):
    """每次重读，按 episode_index 定位。新草稿的 overall_success 留空，显式提交后才算完成。"""
    rows = read_rows(path)
    row = next((r for r in rows if r["episode_index"] == str(payload.get("episode_index"))), None)
    if row is None:
        raise ValueError("找不到对应样本")
    if payload.get("revision") != public_row(row)["revision"]:
        raise ConflictError("此条已在其他窗口更新，请刷新核对后再保存")
    values = [str(payload.get(key)) for key in MILESTONES]
    if any(v not in ("0", "1") for v in values):
        raise ValueError("里程碑只能为 0 或 1")
    tags = payload.get("badcase_tags", [])
    if isinstance(tags, str):
        tags = tags.split(";") if tags else []
    if not isinstance(tags, list) or any(t not in (*TAGS, "NONE") for t in tags):
        raise ValueError("异常标签无效")
    if not isinstance(payload.get("notes"), str) or not isinstance(payload.get("finalize"), bool):
        raise ValueError("备注或保存方式无效")
    complete = payload["finalize"] or row["overall_success"] in ("0", "1")
    row.update(zip(MILESTONES, values))
    row["overall_success"] = str(int(all(v == "1" for v in values))) if complete else ""
    row["badcase_tags"] = ";".join(tag for tag in TAGS if tag in tags) or "NONE"
    row["notes"] = payload["notes"]
    atomic_write(path, rows)
    return public_row(row)


def make_server(path=CSV_PATH, port=8765):
    path = Path(path).resolve()
    read_rows(path)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data, content_type="application/json; charset=utf-8"):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, max-age=3600" if content_type == "image/jpeg" else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
            self.end_headers()
            self.wfile.write(data)

        def handle_request(self, update=False):
            hosts = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
            host = self.headers.get("Host")
            if host not in hosts or self.headers.get("Origin", f"http://{host}") != f"http://{host}":
                return self.reply(403, {"error": "仅限本机同源访问"})
            route = urlsplit(self.path).path
            if update and route == "/api/save":
                size = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 65536:
                    return self.reply(400, {"error": "提交内容无效或过长"})
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("需要 JSON 对象")
                with lock:
                    updated = save_row(path, data)
                return self.reply(200, updated)
            if not update:
                if route == "/":
                    return self.reply(200, HTML.encode(), "text/html; charset=utf-8")
                if route == "/favicon.ico":
                    return self.reply(204, b"")
                if route == "/api/rows" or route.startswith("/sheet/"):
                    with lock:
                        rows = read_rows(path)
                    if route == "/api/rows":
                        return self.reply(200, [public_row(r) for r in rows])
                    folder = path.parent / "vlm_sheets_blind"
                    for row in rows:
                        if route == f"/sheet/{row['episode_index']}.jpg":
                            image = (folder / Path(row["sheet_path"]).name).resolve()
                            if image.parent == folder and image.is_file():
                                return self.reply(200, image.read_bytes(), "image/jpeg")
            self.reply(404, {"error": "资源不存在"})

        def do_GET(self):
            try:
                self.handle_request(self.command == "POST")
            except ConflictError as error:
                self.reply(409, {"error": str(error)})
            except (ValueError, csv.Error) as error:
                self.reply(400, {"error": str(error)})
            except PermissionError:
                self.reply(423, {"error": "CSV 被占用。请关闭 WPS 或 Excel 中的表格，再重试保存。"})
            except OSError:
                self.reply(500, {"error": "无法读写文件，请检查本地文件及权限"})

        do_POST = do_GET

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoboQC · 人工盲标</title>
<style>
:root{color-scheme:dark;--bg:#0b0e12;--card:#14191f;--line:#29323d;--soft:#1c232c;--ink:#eaf0f6;
 --muted:#9caab9;--mint:#61e1bd;--deep:#13322e;--mono:Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 "Segoe UI","Microsoft YaHei UI",sans-serif}
button,select,textarea{font:inherit;color:inherit;background:var(--soft);border:1px solid var(--line);border-radius:8px}
button,select{cursor:pointer}button{touch-action:manipulation}
button:hover,select:hover{border-color:#556676;background-color:#25303b}
:focus-visible{outline:2px solid var(--mint);outline-offset:2px}
button:disabled,fieldset:disabled button{opacity:.45;cursor:default}
h1,h2,p,fieldset{margin:0;padding:0;border:0}
h1{font-size:19px;font-weight:650;letter-spacing:.1px}
h2{font-size:14px;font-weight:600}
svg{display:block}
.flex,header,.brand,.row,.actions,.nav,.keyline,.heading,.foot,.paneltop{display:flex;align-items:center;gap:10px}
header,.row,.heading,.foot,.paneltop{justify-content:space-between}
header{height:62px;border-bottom:1px solid var(--line);background:#101419;padding:0 clamp(16px,2vw,38px)}
.brand b{font-size:20px;letter-spacing:-.7px}.brand b span{color:var(--mint)}
.brand em{color:#c1cbd5;font-style:normal;border-left:1px solid #3a424c;margin-left:6px;padding-left:16px}
.local{color:var(--muted);font-size:12px}.local:before{content:"";display:inline-block;width:7px;height:7px;
 border-radius:50%;margin-right:8px;background:var(--mint);box-shadow:0 0 0 4px #17312c}
main{max-width:2060px;margin:auto;padding:clamp(14px,1.7vw,32px);display:grid;align-items:start;
 grid-template-columns:minmax(0,1fr) clamp(338px,27vw,396px);gap:clamp(14px,1.6vw,32px)}
.viewer{min-width:0;align-self:center}
.heading,.foot{padding:0 1px}.heading{margin-bottom:14px}.foot{margin-top:14px}
#ep{font:600 24px var(--mono)}.count{font:14px var(--mono);color:var(--muted)}
#stage{padding:3px 9px;border-radius:6px;color:#c6cfd9;background:var(--soft);font-size:12px}
#stage.done{background:var(--deep);color:var(--mint)}
#zoom{background:transparent;color:#cdd8e4;font-size:13px;padding:7px 10px;gap:6px}
#canvas{display:block;position:relative;border:0;padding:0;background:#0f151c;border-radius:10px;
 overflow:hidden;width:100%;aspect-ratio:1280/540;cursor:zoom-in;box-shadow:0 0 0 1px var(--line)}
#photo{display:block;width:100%;height:100%;user-select:none;object-fit:contain}
#canvas.large{cursor:zoom-out}#canvas.large img{transform:scale(2.25)}
#canvas.loading img{visibility:hidden}
#placeholder{position:absolute;inset:0;display:grid;place-items:center;color:var(--muted)}
#canvas:not(.loading) #placeholder{display:none}
.nav button,.actions button{display:inline-flex;align-items:center;justify-content:center;gap:9px;padding:8px 12px}
kbd{display:inline-grid;place-items:center;min-width:21px;height:21px;padding:0 4px;
 background:#10151b;border:1px solid #37414c;color:#c2cedb;border-radius:5px;font:600 12px var(--mono)}
.hint,.keyline,.sub{color:var(--muted);font-size:12px}
.keyline{margin-top:24px;border-top:1px solid #202832;padding-top:16px;flex-wrap:wrap;gap:12px 20px}
.keyline span{display:flex;align-items:center;gap:6px}
aside{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px}
#jump{font:13px var(--mono);padding:7px;max-width:140px}
#counter{font-size:15px;font-weight:600}#count{font:600 20px var(--mono);color:var(--mint)}
.progress{height:5px;background:#29333c;border-radius:5px;overflow:hidden;margin:12px 0 18px}
#bar{height:100%;background:var(--mint);transition:width .14s}
#result{font-size:12px;color:#c3cfdb}#result.ok{color:var(--mint)}
#milestones{display:grid;gap:6px;margin:9px 0 16px}
.mile{display:flex;align-items:center;gap:10px;text-align:left;padding:9px 10px;width:100%;background:#181f27}
.mile b{font-size:14px;font-weight:600}.mile small{display:block;font-size:12px;color:var(--muted);margin-top:1px}
.switch{position:relative;flex:none;width:34px;height:20px;border-radius:10px;background:#3a4553;margin-left:auto}
.switch:before{content:"";position:absolute;left:3px;top:3px;width:14px;height:14px;border-radius:50%;background:#ccd6e0;transition:transform .12s}
[aria-pressed=true]{border-color:#317964;background:#152c29;color:var(--mint)}
[aria-pressed=true]:hover{background:#193933;border-color:var(--mint)}
[aria-pressed=true] .switch{background:var(--mint)}
[aria-pressed=true] .switch:before{background:#102b26;transform:translateX(14px)}
#tags{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:8px 0 14px}
.tag{display:flex;align-items:center;font-size:13px;gap:8px;padding:7px 9px;text-align:left;background:#181f27}
.tag[aria-pressed=true]{color:var(--mint);border-color:#317964;background:var(--deep)}
.tag span{width:21px;text-align:center;font-size:15px}
textarea{display:block;width:100%;resize:vertical;min-height:46px;height:58px;background:#10151b;
 margin-top:6px;padding:8px 10px;font-size:13px}
textarea::placeholder{color:#82909f}
#status{min-height:32px;display:flex;align-items:center;color:var(--muted);font-size:12px;padding:5px 0}
#status.error{color:#ffac92}#status.saved{color:var(--mint)}
.actions{gap:8px}.actions button{flex:auto;min-height:43px;font-weight:600;white-space:nowrap}
#submit{background:var(--mint);border-color:var(--mint);color:#0c2921}
#submit:hover{background:#82ebcd}#submit kbd{color:#16392f;background:#ffffff38;border-color:#173d333b}
#all{color:var(--mint);border-color:#345f54}
fieldset{min-width:0}
@media(max-height:820px) and (min-width:921px){
 header{height:50px}main{padding:12px 18px;gap:18px}aside{padding:13px 15px}
 .progress{margin:8px 0 11px}#milestones{margin:6px 0 10px;gap:5px}.mile{padding:6px 9px}
 #tags{margin:6px 0 10px;gap:5px}.tag{padding:5px 8px}
 textarea{height:46px;margin-top:4px}#status{min-height:28px}.actions button{min-height:38px}
 .keyline{margin-top:14px;padding-top:12px}}
@media(max-width:920px){
 main{grid-template-columns:1fr;padding:14px}.viewer{align-self:start}.keyline{display:none}
 #milestones{grid-template-columns:1fr 1fr}#tags{grid-template-columns:repeat(3,1fr)}
 header{height:50px}.heading,.foot{margin:8px 0}.foot .hint{display:none}.nav{width:100%;justify-content:space-between}}
@media(max-width:600px){#milestones{grid-template-columns:1fr}#tags{grid-template-columns:1fr 1fr}
 aside{padding:13px}.brand em{font-size:12px;padding-left:10px}.local{display:none}.actions button{padding:8px 6px}}
</style>
</head>
<body>
<header>
 <div class="brand">
  <svg width="29" height="29" viewBox="0 0 32 32" fill="none" stroke="#61e1bd" stroke-width="2.5" stroke-linecap="round">
   <path d="M11 4H6Q4 4 4 6V11M21 4H26Q28 4 28 6V11M28 21V26Q28 28 26 28H21M11 28H6Q4 28 4 26V21"/>
   <path d="m10 16 4 4 8-9"/></svg>
  <b>Robo<span>QC</span></b><em>人工盲标</em>
 </div>
 <span class="local">本地工作台</span>
</header>
<main>
 <section class="viewer">
  <div class="heading"><div class="flex"><h1 id="ep">EP_—</h1><span id="stage">载入中</span></div>
   <button class="flex" id="zoom" aria-label="放大或还原拼图">
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
     <circle cx="10" cy="10" r="7"/><path d="m15 15 6 6M7 10h6M10 7v6"/></svg><span>放大查看</span></button></div>
  <button type="button" id="canvas" class="loading" aria-label="点击图片放大或还原">
   <img id="photo" draggable="false" alt="双机位八格关键帧"><span id="placeholder">正在载入拼图…</span>
  </button>
  <div class="foot"><span class="hint" id="zoomHint">点击画面放大，移动鼠标查看细节</span>
   <div class="nav"><button id="prev"><kbd>←</kbd> 上一条</button>
    <span id="position" class="count"></span><button id="next">下一条 <kbd>→</kbd></button></div></div>
  <div class="keyline">
   <span><kbd>1–4</kbd> 里程碑</span><span><kbd>Q–T</kbd> 异常标签</span>
   <span><kbd>A</kbd> 全通过并保存</span><span><kbd>Enter</kbd> 保存并继续</span><span><kbd>Esc</kbd> 退出备注或放大</span>
  </div>
 </section>
 <aside>
  <div class="paneltop"><div id="counter">已完成 <span id="count">0</span> / <span id="total">—</span></div>
   <select id="jump" disabled aria-label="跳转到样本"></select></div>
  <div class="progress"><div id="bar" style="width:0%"></div></div>
  <fieldset id="form" disabled>
   <div class="row"><h2>物理里程碑</h2><span id="result" aria-live="polite"></span></div>
   <div id="milestones"></div>
   <div class="row"><h2>异常标签</h2><span class="sub">可多选</span></div>
   <div id="tags"></div>
   <div class="row"><label for="notes"><strong>备注</strong></label><span class="sub">选填</span></div>
   <textarea id="notes" maxlength="4000" placeholder="记录遮挡、看不清或难以判断的细节"></textarea>
   <p id="status" role="status" aria-live="polite"></p>
   <div class="actions"><button id="all">全通过 <kbd>A</kbd></button>
    <button id="submit">保存并下一条 <kbd>↵</kbd></button></div>
  </fieldset>
 </aside>
</main>
<script>
const $ = id => document.getElementById(id);
const steps = [
 ["m1_capsule_loaded","胶囊入槽","翻正胶囊，开盖后放入槽内"],
 ["m2_lid_closed","顶盖闭合","机盖完全落下，没有明显缝隙"],
 ["m3_cup_placed","杯子就位","透明杯直立，底部在托盘中央"],
 ["m4_safe_retract","安全撤回","双臂撤离，未碰撞或带倒杯子"]
];
const tags = [["NONE","无异常"],["OCCLUSION","遮挡"],["GRASP_RETRY","重复抓取"],
 ["SLIP_OR_COLLISION","滑落或碰撞"],["STAGE_INCOMPLETE","步骤未完成"],["DEAD_TAIL_CONFIRMED","尾部冗余"]];
const keys = "qwert";
let rows=[], at=0, flags=[false,false,false,false], chosen=new Set(), locked=false, ready=false;
let timer, pending=Promise.resolve(), dirty=false, version=0;
const ep = r => "EP_"+r.episode_index.padStart(3,"0");
const done = r => r.overall_success!=="" && steps.every(([key])=>r[key]!=="");
const draft = r => !done(r) && (r.badcase_tags || r.notes || steps.some(([key])=>r[key]!==""));
function message(text,style=""){ $("status").textContent=text; $("status").className=style; }
async function request(url,options){
 const res=await fetch(url,options);
 const data=await res.json();
 if(!res.ok) throw new Error(data.error || "操作失败");
 return data;
}
steps.forEach(([key,name,hint],i)=>{
 const b=document.createElement("button"); b.className="mile"; b.title=key; b.id=key;
 b.innerHTML="<kbd>"+(i+1)+"</kbd><div><b>"+name+"</b><small>"+hint+"</small></div><span class='switch'></span>";
 b.onclick=()=>{flags[i]=!flags[i]; changed();};
 $("milestones").append(b);
});
tags.forEach(([tag,name],i)=>{
 const b=document.createElement("button"); b.className="tag"; b.title=tag; b.id=tag;
 b.innerHTML=(i?"<kbd>"+keys[i-1].toUpperCase()+"</kbd>":"<span>✓</span>")+name;
 b.onclick=()=>{
  if(!i) chosen.clear(); else if(chosen.has(tag)) chosen.delete(tag); else chosen.add(tag);
  changed();
 };
 $("tags").append(b);
});
function renderForm(){
 steps.forEach(([key],i)=>$(key).setAttribute("aria-pressed",flags[i]));
 tags.forEach(([tag],i)=>$(tag).setAttribute("aria-pressed",i?chosen.has(tag):!chosen.size));
 const n=flags.filter(Boolean).length;
 const fresh=!dirty&&!done(rows[at])&&!draft(rows[at]);
 $("result").textContent=n+"/4 · "+(fresh?"待判断":n===4?"整体通过":"整体未通过");
 $("result").className=n===4?"ok":"";
}
function progress(){
 const completed=rows.filter(done).length, row=rows[at];
 $("total").textContent=rows.length; $("count").textContent=completed;
 $("bar").style.width=100*completed/rows.length+"%";
 $("stage").textContent=done(row)?"已完成":draft(row)?"草稿":"待标注";
 $("stage").className=done(row)?"done":"";
 rows.forEach((r,i)=>$("jump").options[i].text=ep(r)+(done(r)?"  ✓":draft(r)?"  · 草稿":""));
 $("jump").value=at;
}
function controls(){
 $("form").disabled=locked||!ready;
 $("jump").disabled=locked||!rows.length;
 $("prev").disabled=locked||at===0;
 $("next").disabled=locked||at>=rows.length-1;
 $("zoom").disabled=!ready;
}
function zoom(on){
 $("canvas").classList.toggle("large",on);
 $("zoom").lastElementChild.textContent=on?"还原画面":"放大查看";
 $("zoomHint").textContent=on?"移动鼠标平移，点击或按 Esc 还原":"点击画面放大，移动鼠标查看细节";
}
function origin(e){
 const box=$("canvas").getBoundingClientRect();
 $("photo").style.transformOrigin=100*(e.clientX-box.x)/box.width+"% "+100*(e.clientY-box.y)/box.height+"%";
}
$("canvas").onpointermove=e=>{if($("canvas").classList.contains("large"))origin(e);};
$("canvas").onclick=e=>{if(ready){origin(e);zoom(!$("canvas").classList.contains("large"));}};
$("zoom").onclick=()=>{$("photo").style.transformOrigin="center";zoom(!$("canvas").classList.contains("large"));};
function show(index,notice=""){
 at=index; ready=false; dirty=false; zoom(false);
 const r=rows[at];
 $("ep").textContent=ep(r); $("position").textContent=(at+1)+" / "+rows.length;
 flags=steps.map(([key])=>r[key]==="1");
 chosen=new Set(r.badcase_tags.split(";").filter(t=>t && t!=="NONE"));
 $("notes").value=r.notes;
 renderForm(); progress(); controls();
 $("placeholder").textContent="正在载入拼图…"; $("canvas").classList.add("loading");
 const photo=$("photo");
 photo.onload=()=>{
  ready=true; $("canvas").classList.remove("loading"); controls();
  const next=rows[at+1];
  if(next) new Image().src="/sheet/"+next.episode_index+".jpg";
 };
 photo.onerror=()=>{ $("placeholder").textContent="图片加载失败，请检查文件后刷新"; };
 photo.src="/sheet/"+r.episode_index+".jpg";
 message(notice || (rows.every(done)?"全部标注已完成":done(r)?"已完成 · 修改将自动保存":
  draft(r)?"已恢复草稿 · 按 Enter 确认":"自动保存草稿 · 未勾选项按 0 记"),notice?"saved":"");
}
function changed(){
 dirty=true; renderForm(); version++; clearTimeout(timer);
 message("正在保存…");
 timer=setTimeout(()=>write(false),180);
}
function write(finalize){
 clearTimeout(timer);
 const r=rows[at], ticket=version;
 const payload={episode_index:r.episode_index,notes:$("notes").value,badcase_tags:[...chosen],finalize};
 steps.forEach(([key],i)=>payload[key]=flags[i]?"1":"0");
 pending=pending.then(async()=>{
  try{
   payload.revision=r.revision;
   const fresh=await request("/api/save",{method:"POST",headers:{"Content-Type":"application/json"},
     body:JSON.stringify(payload),keepalive:true});
   Object.assign(r,fresh); progress();
   if(ticket===version){
    dirty=false;
    message(done(r)?"已保存到 CSV":"草稿已保存 · 按 Enter 确认","saved");
   }
   return true;
  }catch(error){
   message("未保存 · "+error.message,"error");
   return false;
  }
 });
 return pending;
}
async function move(index,finalize=false,all=false){
 if(locked||!rows.length||(finalize&&!ready))return;
 if(all){flags.fill(true); chosen.clear();}
 if(finalize){dirty=true;version++;renderForm();}
 locked=true; controls();
 const name=ep(rows[at]);
 if(dirty && !await write(finalize)){
  locked=false; controls(); $("jump").value=at; return;
 }
 locked=false;
 if(finalize && rows.every(done)){
  progress(); controls(); message("全部标注已完成 · 已保存到 CSV","saved"); return;
 }
 if(index>=rows.length && finalize)index=rows.findIndex(r=>!done(r));
 if(index<0||index>=rows.length){controls();return;}
 show(index,finalize?name+" 已保存":"");
}
$("notes").oninput=changed;
$("jump").onchange=e=>{ const to=Number(e.target.value); e.target.blur(); move(to); };
$("prev").onclick=()=>move(at-1);
$("next").onclick=()=>move(at+1);
$("all").onclick=()=>move(at+1,true,true);
$("submit").onclick=()=>move(at+1,true);
document.addEventListener("keydown",e=>{
 if(e.isComposing||e.ctrlKey||e.metaKey||e.altKey||locked||!rows.length)return;
 if(e.key==="Escape"){e.target.blur();zoom(false);return;}
 if(e.target===$("notes")||e.target===$("jump"))return;
 const k=e.key.toLowerCase();
 let b;
 if(/^[1-4]$/.test(k))b=$(steps[Number(k)-1][0]);
 if(k.length===1 && keys.includes(k))b=$(tags[keys.indexOf(k)+1][0]);
 if(k==="a")b=$("all");
 if(k==="enter")b=$("submit");
 if(k==="arrowleft")b=$("prev");
 if(k==="arrowright")b=$("next");
 if(b){e.preventDefault(); if(!e.repeat)b.click();}
});
window.addEventListener("pagehide",()=>{ if(dirty&&!locked)write(false); });
window.addEventListener("beforeunload",e=>{if(dirty){e.preventDefault();e.returnValue="";}});
controls();
request("/api/rows").then(data=>{
 rows=data;rows.forEach((r,i)=>$("jump").add(new Option(ep(r),i)));
 show(Math.max(0,rows.findIndex(r=>!done(r))));
}).catch(err=>{message(err.message,"error");$("placeholder").textContent="无法读取标注表";});
</script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with make_server(port=args.port) as server:
        print(f"RoboQC · http://127.0.0.1:{server.server_port}/  (Ctrl+C 退出)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
