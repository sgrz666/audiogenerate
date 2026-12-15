from pathlib import Path
import json,numpy as np,soundfile as sf
from scipy.signal import correlate
def read(f):
 x,s=sf.read(f,always_2d=True)
 assert s==24000
 return x.mean(1)
y=read('audio/full_exam.mp3')
results={}
for n,(t,_,_) in json.load(open('align.json')).items():
 x=read('audio/issue_'+n+'.mp3')
 p=round(t*24000)-10
 j=p+correlate(y[p:p+len(x)+20],x,'valid').argmax()
 z=y[j:j+len(x)]
 g=x@z/(x@x)
 rms=lambda a:np.sqrt(np.mean(a**2))
 db=lambda v:float(20*np.log10(max(1e-10,v)))
 frames=lambda a:a[:len(a)//480*480].reshape(-1,480)
 quiet=np.sqrt((frames(x)**2).mean(1))<10**(-50/20)
 a,b=frames(x)[quiet],frames(z)[quiet]/g
 results[n]=[round(i,2) for i in (db(rms(z-g*x)/rms(z)),db(rms(a)),db(rms(b)),quiet.sum()*.02)]
print(results)
Path('residual.json').write_text(json.dumps(results))
