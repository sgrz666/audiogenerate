"""Select live Ming submodules before constructing the RL optimizer."""
import torch.nn as nn


def configure_policy(network, config):
    options = config['trainable']
    mode = options['mode']
    if mode not in {'head_only', 'dit_lora', 'ar_lora', 'ar_dit_lora', 'dit_full', 'full'}:
        raise ValueError(f'Invalid RL scope {mode}')
    network.requires_grad_(False)
    dit = network.flowloss.cfm.model
    if mode == 'full':
        network.requires_grad_(True)
        network.audio.requires_grad_(False)
    elif mode == 'head_only':
        dit.final_layer.linear.requires_grad_(True)
    elif mode == 'dit_full':
        dit.requires_grad_(True)
    else:
        from peft import LoraConfig, get_peft_model
        kwargs = dict(r=options.get('lora_rank', 8), lora_alpha=options.get('lora_alpha', 16),
                      lora_dropout=0., bias='none')
        if mode in {'ar_lora', 'ar_dit_lora'}:
            network.model = get_peft_model(network.model, LoraConfig(
                task_type='CAUSAL_LM', target_modules=['q_proj','k_proj','v_proj','o_proj'], **kwargs))
        if mode in {'dit_lora', 'ar_dit_lora'}:
            targets = [name for name, layer in dit.named_modules()
                       if isinstance(layer, nn.Linear) and '.attn.' in name]
            if not targets:
                raise ValueError('No DiT attention projections found')
            network.flowloss.cfm.model = get_peft_model(dit, LoraConfig(target_modules=targets, **kwargs))
    # Preserve the fully conditioned velocity field. eval() does not disable gradients.
    network.eval()
    return mode
