import soundfile as sf,numpy as np,json,glob
from scipy.signal import correlate,resample_poly
def read(f):
 x,s=sf.read(f,dtype='float32',always_2d=True)
 assert s==24000
 return x.mean(1)
y=read('audio/full_exam.mp3')
small=resample_poly(y,1,12)
result={}
for f in sorted(glob.glob('audio/issue*')):
 x=read(f)
 pos=int(correlate(small,resample_poly(x,1,12),'valid').argmax())*12
 a=max(0,pos-24)
 j=a+int(correlate(y[a:pos+len(x)+24],x,'valid').argmax())
 z=y[j:j+len(x)]
 gain=float(x@z/(x@x))
 corr=float(x@z/np.linalg.norm(x)/np.linalg.norm(z))
 result[f[-6:-4]]=[round(j/24000,4),round(corr,5),round(float(20*np.log10(abs(gain))),2)]
print(result)
json.dump(result,open('align.json','w'))
