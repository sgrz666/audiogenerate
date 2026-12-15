from pathlib import Path
import os,json,math,numpy as np,soundfile as sf
from scipy.signal import resample_poly
from sft.rl.rewards import SenseVoiceCTC,ASR_DIR_NAME
p=Path(os.environ['ROOT'])/'model/evaluation-model/CER'/ASR_DIR_NAME
a=SenseVoiceCTC(p/'model.int8.onnx',p/'tokens.txt')
d=Path(__file__).resolve().parent
file=d/'asr.json'
res=json.loads(file.read_text()) if file.exists() else {}
for f in sorted((d/'audio').glob('*')):
 if f.stem=='full_exam' or f.stem in res:continue
 x,s=sf.read(f,dtype='float32',always_2d=True)
 g=math.gcd(16000,s)
 y=resample_poly(x.mean(1),16000//g,s//g)
 t,ts=a.transcribe(y)
 res[f.stem]=t
 print(f.stem,t,flush=True)
 file.write_text(json.dumps(res,ensure_ascii=False,indent=2))
