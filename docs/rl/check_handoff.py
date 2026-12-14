"""Read-only verification of the two single-step CUDA runs on sg."""
import json
from pathlib import Path
import os
import torch

base = Path(os.environ['JOB'])
runs = [base/'runs'/name for name in ('original','regression')]
records = [json.loads((p/'train.jsonl').read_text()) for p in runs]
assert records[0] == records[1] and records[0]['step'] == 1
assert records[0]['gradient_norm'] > 0
a,b = [torch.load(p/'checkpoints/step_00000001.pt', map_location='cpu', weights_only=False)
       for p in runs]  # only for these two locally produced trusted files
assert a['dataset_fingerprint'] == b['dataset_fingerprint']
assert a['trainable'].keys() == b['trainable'].keys()
assert all(torch.equal(x, b['trainable'][k]) for k,x in a['trainable'].items())
assert any(x.count_nonzero() for k,x in a['trainable'].items() if 'lora_B' in k)
print(json.dumps(dict(metrics=records[0], identical_tensors=len(a['trainable']),
                      trainable=sum(x.numel() for x in a['trainable'].values()))))
