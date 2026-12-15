"""Build a self-contained offline listening sheet. No transcripts or system IDs are shown."""

import base64
import json
from pathlib import Path
import sys


def build(folder):
    rows = [json.loads(line) for line in (folder / "pending.jsonl").read_text(encoding="utf8").splitlines()]
    audio = {
        r[key]: base64.b64encode((folder / r[key]).read_bytes()).decode("ascii")
        for r in rows
        for key in ("clip", "context")
    }
    source = PAGE.replace("/*DATA*/", json.dumps(rows, ensure_ascii=True).replace("<", "\\u003c"))
    source = source.replace("/*AUDIO*/", json.dumps(audio))
    with (folder / "review.html").open("x", encoding="utf8") as f:
        f.write(source)


PAGE = r"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>普通话读音听评</title>
<style>
body{margin:8vh auto;padding:0 6%;max-width:690px;color:#153632;background:#f3f5ee;font:17px/1.65 system-ui}
header,footer,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:space-between}
h1{font-size:28px} h2{font-size:16px;margin:20px 0 6px}
progress,audio{width:100%;accent-color:#146e61}section{padding:5%;margin:24px 0;background:white;border:1px solid #cbd7cf}
button,input{font:inherit;border:1px solid #79938c;border-radius:6px;color:inherit;background:white;padding:8px 15px;cursor:pointer}
button:hover,button[aria-pressed=true],#save{background:#146e61;color:white}
button:disabled{opacity:.4}input{width:130px}#options{display:flex;flex-wrap:wrap;gap:10px;margin:24px 0}
</style>
<header><h1>普通话读音听评</h1><label>听评人 <input id="who" placeholder="姓名或编号"></label></header>
<p>先听目标片段，再听上下文。按实际听到的读音选择。切分不清、读音不在选项内或无法确定时，选“无法判断”。</p>
<nav><strong id="counter"></strong><span id="completed"></span></nav><progress id="bar"></progress>
<section><h2>目标片段</h2><audio controls id="clip"></audio><h2>带上下文</h2><audio controls id="context"></audio>
<div id="options"></div><nav><button id="back">上一条</button><button id="next">下一条</button></nav></section>
<footer><span>关闭页面前请导出，结果只保留在本页。</span><button id="save">导出已听评记录</button></footer>
<script>
const rows=/*DATA*/,files=/*AUDIO*/,el=id=>document.getElementById(id)
let i=0
function show(){
 const row=rows[i]
 el("counter").textContent="第 "+(i+1)+" / "+rows.length+" 条"
 for(const key of ["clip","context"])el(key).src="data:audio/wav;base64,"+files[row[key]]
 el("options").replaceChildren()
 for(const choice of [...row.candidates,"unknown"]){
 const b=document.createElement("button")
 b.textContent=choice==="unknown"?"无法判断":choice
 b.setAttribute("aria-pressed",row.actual===choice)
 b.onclick=()=>{row.actual=choice;show()}
 el("options").append(b)}
 const n=rows.filter(r=>r.actual).length
 el("completed").textContent="已听评 "+n+" 条"
 el("bar").max=rows.length;el("bar").value=n
 el("back").disabled=i===0;el("next").disabled=i+1===rows.length
}
el("back").onclick=()=>{i--;show()}
el("next").onclick=()=>{i++;show()}
el("save").onclick=()=>{
 const reviewer=el("who").value.trim(),labels=rows.filter(r=>r.actual)
 if(!reviewer||!labels.length)return alert("请填写听评人并至少完成一条。")
 const a=document.createElement("a")
 a.download="reviewed.jsonl"
 a.href=URL.createObjectURL(new Blob([labels.map(r=>JSON.stringify({...r,reviewer})).join("\n")+"\n"],{type:"application/x-ndjson"}))
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}
show()
</script></html>"""

if __name__ == "__main__":
    build(Path(sys.argv[1]))
