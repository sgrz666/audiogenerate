from types import SimpleNamespace

import pytest
import torch
from torch import nn

from exam_rl import policy


MAX_CACHE_LEN = 64


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        attention = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(attention, name, nn.Linear(4, 4))
        layer = nn.Module()
        layer.self_attn = attention
        self.layers = nn.ModuleList([layer])

    def forward(self, inputs_embeds, position_ids, past_key_values=None, **kwargs):
        x = inputs_embeds + position_ids.unsqueeze(-1) / 20
        projections = self.layers[0].self_attn
        x = projections.o_proj(projections.q_proj(x) + projections.k_proj(x) + projections.v_proj(x))
        hidden = x.cumsum(dim=1)
        if past_key_values is not None:
            hidden = hidden + past_key_values
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=hidden[:, -1:])


class TinyCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyBackbone()
        self.config = SimpleNamespace(max_position_embeddings=64)

    def forward(self, **kwargs):
        return self.model(**kwargs)


class TinyFlowModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = nn.Linear(4, 2)

    def forward(self, x, t, c, latent_history, mask=None):
        return x + self.condition(c) + latent_history[:, -2:] / 2 + t[:, None, None]


class TinyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfm = nn.Module()
        self.cfm.model = TinyFlowModel()
        self.nfes = []

    def sample(self, z, latent_history, cfg, patch_size, sigma, temperature, steps=10):
        self.nfes.append(steps)
        return self.cfm.model(
            torch.randn(1, patch_size, 2), torch.zeros(1), z, latent_history,
        )


class TinyVae(nn.Module):
    def decode(self, latent, **kwargs):
        return latent.flatten(1), None, None

    def encode_latent(self, waveform, length):
        return waveform.reshape(1, -1, 2), length // 2


class TinyNet(nn.Module):
    model_type = "dense"
    patch_size = 2
    history_patch_size = 4
    latent_dim = 2

    def __init__(self):
        super().__init__()
        self.model = TinyCausalLM()
        self.audio = TinyVae()
        self.flowloss = TinyFlow()
        self.linear_proj_audio = nn.Sequential(nn.Flatten(-2), nn.Linear(4, 4), nn.Unflatten(-1, (1, 4)))
        self.stop_head = nn.Linear(4, 2)
        self.spk_head = nn.Linear(2, 4)

    def prepare_input_embed(self, **kwargs):
        base = torch.tensor([[[1.0, 2.0, -1.0, 0.0], [0.4, -1.0, 2.0, -0.5]]])
        return torch.tensor([[1, 2]]), base

    def sample(self, max_decode_steps, cfg, sigma, temperature, **kwargs):
        _, embeds = self.prepare_input_embed(**kwargs)
        pos = torch.arange(embeds.shape[1])[None, :]
        history = torch.zeros(1, self.history_patch_size, self.latent_dim)
        past = None
        for step in range(max_decode_steps):
            out = self.model(inputs_embeds=embeds, position_ids=pos, past_key_values=past)
            past = out.past_key_values
            latent = self.flowloss.sample(
                out.last_hidden_state[:, -1:], history, cfg, self.patch_size, sigma, temperature,
            )
            stopped = step == 4
            yield latent, stopped
            if stopped:
                return
            embeds = self.linear_proj_audio(latent)
            pos = pos[:, -1:] + 1
            history[:, :-self.patch_size] = history[:, self.patch_size:].clone()
            history[:, -self.patch_size:] = latent


@pytest.fixture
def tiny_policy(monkeypatch):
    def create(adapters=None):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(45)
            tts = SimpleNamespace(
                model=TinyNet(), sample_rate=16_000, spkemb_extractor=None,
            )

        def tts_request(task, **kwargs):
            return dict(kwargs, prompt="Chinese", cfg=2.0, sigma=0.25, temperature=0.0,
                        use_zero_spk_emb=False)

        monkeypatch.setattr(policy, "_load_native", lambda *args: (tts, tts_request, None))
        return policy.Policy("mock_base", "mock_source", adapters, {}, device="cpu", patch_batch=2)
    return create


CASE = {"role": "A", "text": "请听。"}


def test_native_rollout_seed_patch_count_and_stop(tiny_policy):
    instance = tiny_policy()
    before = torch.random.get_rng_state()
    first = instance.rollout(CASE, 27)
    second = instance.rollout(CASE, 27)
    assert first.stopped and first.patch_count == 5
    assert first.sample_rate == 16_000 and first.audio.shape == (20,)
    assert (first.audio == second.audio).all()
    assert not (first.audio == instance.rollout(CASE, 28).audio).all()
    assert instance.net.flowloss.nfes == [10] * 15
    assert torch.equal(before, torch.random.get_rng_state())

    instance.max_patches = 3
    truncated = instance.rollout(CASE, 27)
    assert not truncated.stopped and truncated.patch_count == 3


def test_replay_matches_cache_and_only_lora_updates(tiny_policy):
    instance = tiny_policy()
    with torch.inference_mode():
        batch = instance.prepare(instance.rollout(CASE, 27), seed=500)
    current, target = instance.velocities(batch)
    old, old_target = instance.velocities(batch, variant="old")
    reference, reference_target = instance.velocities(batch, variant="reference")
    torch.testing.assert_close(current, old)
    torch.testing.assert_close(current, reference)
    assert torch.equal(target, old_target) and torch.equal(target, reference_target)
    assert current.shape == (5, 2, 2)
    assert current.requires_grad and not old.requires_grad and not reference.requires_grad

    state = instance.state_dict()
    optimizer = torch.optim.SGD(instance.parameters(), lr=0.05)
    (current - target).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in instance.parameters())
    assert all(p.grad is None for p in instance.net.parameters() if not p.requires_grad)
    assert {id(p) for p in instance.parameters()} == {
        id(p) for p in instance.net.parameters() if p.requires_grad
    }
    optimizer.step()
    reference_after, _ = instance.velocities(batch, variant="reference")
    current_after, _ = instance.velocities(batch)
    assert not torch.equal(current_after, current)
    assert torch.equal(reference_after, reference)
    instance.load_state_dict(state)
    torch.testing.assert_close(instance.velocities(batch)[0], current)


def test_domain_start_remains_in_reference_when_rl_is_off(tiny_policy, tmp_path):
    adapters = {}
    for role, gain in (("A", 0.4), ("B", -0.5)):
        stem = "model.base_model.model.model.layers.0.self_attn.q_proj"
        adapters[role] = tmp_path / f"{role}.pt"
        torch.save({
            "config": {"lora": {"r": 1, "lora_alpha": 2}},
            "trainable": {
                f"{stem}.lora_A.default.weight": torch.ones(1, 4),
                f"{stem}.lora_B.default.weight": torch.full((4, 1), gain),
                "flowloss.cfm.model.condition.bias": torch.full((2,), gain),
            },
        }, adapters[role])
    base = tiny_policy()
    adapted = tiny_policy(adapters)

    def reference(instance, case):
        batch = instance.prepare(instance.rollout(case, seed=27), seed=500)
        old, _ = instance.velocities(batch, variant="old")
        ref, _ = instance.velocities(batch, variant="reference")
        torch.testing.assert_close(ref, old)
        return ref

    a = reference(adapted, CASE)
    b = reference(adapted, CASE | {"role": "B"})
    assert not torch.equal(a, b)
    assert not torch.equal(reference(base, CASE), a)
    assert torch.equal(reference(adapted, CASE), a)


def test_waveform_teacher_forcing_backpropagates_through_frozen_head(tiny_policy):
    instance = tiny_policy()
    sample = instance.rollout(CASE, 27)
    flow, stop = instance.supervised(CASE, sample.audio, sample.sample_rate, seed=500)
    assert torch.isfinite(flow) and torch.isfinite(stop)
    (flow + 0.01 * stop).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in instance.parameters())
    assert instance.net.stop_head.weight.grad is None
