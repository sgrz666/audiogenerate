import torch
import torchaudio


def embedding(model, x):
    t = torch.from_numpy(x).reshape(1, -1)
    return model(t).detach().cpu()


def independent(session, x):
    feat = torchaudio.compliance.kaldi.fbank(
        torch.from_numpy(x)[None], num_mel_bins=80, dither=0, sample_frequency=16000
    )
    feat -= feat.mean(dim=0, keepdim=True)
    return session.run(None, {session.get_inputs()[0].name: feat[None].numpy()})[
        0
    ].flatten()
