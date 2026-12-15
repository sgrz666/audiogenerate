"""Offline HanziFlow scoring, no remote Python imports or automatic RL activation."""

from pathlib import Path
import json
import torch
from torch.nn import functional as F
from pronunciation_adapter import split_syllable
from sft.rl.pronunciation import digest


class ToneCTC:
    """Three independent CTC heads. Scores are composite margins, not calibrated probabilities."""

    def __init__(self, folder, device="cpu"):
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        from safetensors.torch import load_file

        folder = Path(folder)
        weights = folder / "model.safetensors"
        sha = digest(weights)
        if sha != "889281f1c22101fd93c1362e1788e7fca22c6d13e1067b5b0250b9962fb4c10d":
            raise ValueError("Unrecognized HanziFlow V2.1 file")
        self.device = device
        cfg = json.loads((folder / "config.json").read_text())
        self.vocabs = [
            json.loads((folder / f"v2_1_{head}_vocabulary.json").read_text())
            for head in ("initial", "final", "tone")
        ]
        self.identity = {"sha256": sha, "revision": "93c4b3f185f67b2f82135b34ca0397ddf8254de1"}
        state = load_file(weights)
        encoder = Wav2Vec2Model(Wav2Vec2Config.from_dict(cfg["wav2vec2_config"]))
        encoder.load_state_dict(
            {k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")}, strict=True
        )
        self.encoder = encoder.to(device).eval().requires_grad_(False)
        self.heads = [
            tuple(state[f"{name}_head.{part}"].to(device) for part in ("weight", "bias"))
            for name in ("initial", "final", "tone")
        ]

    @torch.inference_mode()
    def evidence(self, samples, candidates):
        if len(samples) < 800 or len(candidates) < 2:
            return None
        x = torch.as_tensor(samples, dtype=torch.float32, device=self.device)
        if not torch.isfinite(x).all() or x.std() < 1e-6:
            return None
        x = (x - x.mean()) / (x.var(unbiased=False) + 1e-7).sqrt()
        states = self.encoder(
            input_values=x[None], attention_mask=torch.ones_like(x[None], dtype=torch.long)
        ).last_hidden_state[0]
        labels = [[split_syllable(s) for s in choice.split()] for choice in candidates]
        if len({tuple(row) for row in labels}) != len(labels) or any(not row for row in labels):
            raise ValueError("Distinct, nonempty competitors are required")
        scores = []
        for idx, (vocab, head) in enumerate(zip(self.vocabs, self.heads)):
            ids = [vocab[t[idx]] for row in labels for t in row]
            lp = F.linear(states, *head).float().log_softmax(-1).cpu()
            values = -F.ctc_loss(
                lp[:, None].expand(-1, len(labels), -1),
                torch.tensor(ids),
                [len(lp)] * len(labels),
                [len(row) for row in labels],
                reduction="none",
            )
            if not torch.isfinite(values).all():
                return None
            scores.append(values)
        joint = torch.stack(scores).sum(0)
        return dict(
            margin=float(joint[0] - joint[1:].max()),
            predicted=candidates[int(joint.argmax())],
            component_scores=torch.stack(scores).tolist(),
            choices=candidates,
        )

    def predict(self, samples, candidates):
        r = self.evidence(samples, candidates)
        return None if r is None else (r["margin"], r["predicted"])
