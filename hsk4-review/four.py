import json,sys,os,torch,soundfile as sf
from pathlib import Path
from sft.model import load_network,configure_training
from sft.rl.policy import apply_sft_checkpoint
from sft.checkpoint import restore_parameters
from sft.rl.rollout import PromptCache,synthesize_segmented_utterance
out=Path(__file__).resolve().parent
job=out.parent
mode=sys.argv[1]
torch.set_num_threads(5)
run=job/'runs/rl_v4/sparse_on'
cfg=json.loads((run/'resolved_config.json').read_text())
net,d=load_network(cfg['model_path'],'cpu')
apply_sft_checkpoint(net,cfg['init_adapter_path'])
if mode=='v4':
 s=torch.load(run/'checkpoints/step_00000016.pt',map_location='cpu',weights_only=False)
 configure_training(net,s['config'])
 restore_parameters(net,s['trainable'])
net.eval()
pc=PromptCache(net,d,prompt_seed=17)
ref=json.loads((job/'datasets/hsk_a/pilot_eval.jsonl').read_text().splitlines()[0])
cases=json.loads((out/'cases.json').read_text())
cases.append(dict(unit_id="decl",text="你昨天睡得很晚。"))
for k in json.loads(sys.argv[2]):
 c=cases[k]
 uid=c['unit_id']
 f=out/'audio'/f'{mode}_{uid}.wav'
 if f.exists() and not os.environ.get('OVERWRITE'):continue
 row=dict(id=uid,text=c['text'],prompt_text=ref['prompt_text'],prompt_wav=ref['prompt_wav'])
 a=synthesize_segmented_utterance(net,pc,row,71,flow_steps=10,max_decode_steps=256,max_length=24,raw_text=False,pause_mode='hsk')
 sf.write(f,a.waveform,a.sample_rate,subtype='FLOAT')
 print(uid,len(a.fragments),len(a.waveform)/a.sample_rate,a.stopped,a.failure_reason,a.elapsed_s,flush=True)

