from pathlib import Path
import json, numpy as np, soundfile as sf, parselmouth as pm
def stats(f):
 x,s=sf.read(f,always_2d=True)
 x=x.mean(1)
 n=s//100
 rms=np.sqrt(np.mean(x[:len(x)//n*n].reshape(-1,n)**2,axis=1))
 mask=rms>np.max(rms)*10**(-35/20)
 active=np.where(mask)[0]
 gaps=[[float(i+1)/100,float(j)/100] for i,j in zip(active,active[1:]) if j-i>=21]
 pitch=pm.Sound(x,s).to_pitch(time_step=.01,pitch_floor=70,pitch_ceiling=450)
 t=pitch.xs()
 h=pitch.selected_array['frequency']
 voiced=h>0
 last=t[voiced][-1]
 def med(start,end):
  v=h[voiced&(t>last-start)&(t<=last-end)]
  return round(float(np.median(v))) if len(v) else None
 return dict(duration=round(len(x)/s,3),peak=round(float(abs(x).max()),3),tail=round((len(x)/s-(active[-1]+1)/100)*1000),gaps=gaps,f0=[med(.4,.25),med(.25,.12),med(.12,0)],span=round(float(12*np.log2(np.percentile(h[voiced],90)/np.percentile(h[voiced],10))),1),wave=[int(100*np.sqrt(a.max()/rms.max())) for a in np.array_split(rms,120)])
data={}
for f in sorted(Path('audio').glob('*')):
 if f.stem=='full_exam':continue
 m=data[f.stem]=stats(f)
 print(f.stem,*list(m.values())[:-1])
Path('metrics.json').write_text(json.dumps(data))
