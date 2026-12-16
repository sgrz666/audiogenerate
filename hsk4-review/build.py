import json,re,html
from pathlib import Path
read=lambda f:Path(f).read_text(encoding='utf8')
load=lambda f:json.loads(read(f+'.json'))
cases=load('cases')
groups=['电流声','尾音','电流声','发音稳定','发音稳定 情绪与节奏','问句语气','问句语气','断句','发音稳定','断句','发音稳定','发音稳定','问句语气','电流声 情绪与节奏']
for i,c in enumerate(cases):
 c.update(n=f'{i+1:02}',groups=groups[i].split())
notes=read('notes-review.txt').strip().splitlines()
assert len(notes)==14
m,asr=load('metrics'),load('asr')
assert len(m)==74 and set(m)==set(asr)
data=json.dumps([cases,m,load('align'),asr,notes],ensure_ascii=False).replace('<',r'\u003c')
Path('index.html').write_text(read('template.html').replace('DATA_HERE',data),encoding='utf8')

