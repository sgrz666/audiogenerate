# Copyright (c) Ant Group. All rights reserved.
"""Export a full, LoRA, or RL training checkpoint for the existing infer.py API."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from sft.checkpoint import FORMAT_VERSION, restore_parameters
from sft.model import configure_training, load_network


def export_network(network, model_dir, output, *, dtype=torch.bfloat16):
    output = Path(output)
    if output.resolve() == Path(model_dir).resolve():
        raise ValueError('Export directory must differ from the base model directory')
    if hasattr(network.model, 'merge_and_unload'):
        network.model = network.model.merge_and_unload()
    if hasattr(network.flowloss.cfm.model, 'merge_and_unload'):
        network.flowloss.cfm.model = network.flowloss.cfm.model.merge_and_unload()
    for training_head in ("duration_head", "boundary_head"):
        if hasattr(network, training_head):
            delattr(network, training_head)
    network.eval().to(dtype=dtype)
    network.model.config.use_cache = True
    network.save_pretrained(output, safe_serialization=True, max_shard_size='4GB')
    network.tokenizer.save_pretrained(output)
    for name in ('campplus.onnx', 'configuration.json'):
        source = Path(model_dir) / name
        if source.is_file():
            shutil.copy2(source, output / name)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model_path', help='override the base checkpoint location')
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if saved.get('format_version') != FORMAT_VERSION:
        raise ValueError('Unsupported SFT/RL checkpoint format')
    cfg = saved['config']
    network, directory = load_network(args.model_path or cfg['model_path'], 'cpu')
    if cfg.get('init_adapter_path'):
        from sft.rl.policy import apply_sft_checkpoint
        apply_sft_checkpoint(network, cfg['init_adapter_path'])
    if cfg.get("pronunciation_adapter"):
        from sft.rl.policy import apply_sft_checkpoint
        apply_sft_checkpoint(network, cfg["pronunciation_adapter"])
    if cfg.get("quality_adapter"):
        from sft.rl.policy import apply_sft_checkpoint
        apply_sft_checkpoint(network, cfg["quality_adapter"])
    configure_training(network, cfg)
    restore_parameters(network, saved['trainable'])
    output = export_network(network, directory, args.output)
    mode = cfg.get('trainable', {}).get('mode') if cfg.get('training_mode') == 'rl' else cfg.get('mode')
    (output / 'sft_provenance.json').write_text(json.dumps(
        {'base_model': cfg['model_path'], 'init_adapter_path': cfg.get('init_adapter_path'),
         'training_mode': cfg.get('training_mode', 'sft'),
         'rl_algorithm': cfg.get('rl_algorithm'),
         'mode': mode, 'step': saved['progress']['step']}, indent=2, ensure_ascii=False))
    print(f'Exported inference model to {output}')


if __name__ == '__main__':
    main()
