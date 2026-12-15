import json,numpy as np
def read(path):
 a=[json.loads(row) for row in open(path,encoding='utf8')]
 return {(r['sample_id'],r['seed']):r for r in a}
a,b=map(read,['eval_on.jsonl','eval_off.jsonl'])
assert a.keys()==b.keys() and len(a)==20
ids=sorted(set(i for i,s in a))
print(len(ids))
for k in ['pause','prosody_v2','mos','cer','speaker']:
 delta=np.array([np.mean([a[i,s][k]-b[i,s][k] for s in (71,101)]) for i in ids])
 print(k,np.mean([r[k] for r in a.values()]),np.mean([r[k] for r in b.values()]),sum(delta>1e-6),sum(delta< -1e-6),np.quantile(np.random.default_rng(71).choice(delta,(20000,len(delta))).mean(1),[.025,.975]))
