from pathlib import Path
import base64,json
html=Path('index.html').read_text(encoding='utf8')
report=Path('report.html').read_text(encoding='utf8')
html=html.replace('<a href="report.html">架构分析 ↗</a>','<button onclick="document.getElementById(\'analysis\').showModal()">架构分析 ↗</button>')
html=html.replace('<main>',"""<dialog id="analysis" style="width:min(900px,95vw);border:0;padding:0"><form method="dialog"><button style="width:100%">关闭分析，返回试听</button></form><iframe title="架构分析" style="width:100%;height:78vh;border:0"></iframe></dialog><main>""",1)
data={f.stem:base64.b64encode(f.read_bytes()).decode() for f in Path('audio').glob('*') if f.suffix in ('.mp3','.wav')}
assert len(data)==75
html=html.replace("player.src='audio/'+key+(/^(issue|full)/.test(key)?'.mp3':'.wav')","player.src=source(key)")
inject="""const tracks64=JSON_AUDIO,urls={};
function source(k){
 if(!urls[k]){const s=atob(tracks64[k]),raw=new Uint8Array(s.length);for(let i=0;i<s.length;i++)raw[i]=s.charCodeAt(i);urls[k]=URL.createObjectURL(new Blob([raw],{type:/^(issue|full)/.test(k)?'audio/mpeg':'audio/wav'}))}
 return urls[k]
}
document.querySelector('iframe').srcdoc=REPORT;
""".replace('REPORT',json.dumps(report.replace('<a href="index.html">← 返回试听</a>',''),ensure_ascii=False)).replace('JSON_AUDIO',json.dumps(data))
Path('HSK4-Ming.html').write_text(html.replace('<script>','<script>'+inject,1),encoding='utf8')
