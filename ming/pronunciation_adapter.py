"""Mandarin text-side pronunciation residuals. No tokenizer or prompt vocabulary changes."""

import math
import re
from collections import defaultdict

import torch
from torch import nn

INITIALS = "ZERO b p m f d t n l g k h j q x zh ch sh r z c s".split()
FINALS = "a o e ai ei ao ou an en ang eng er i ia ie iao iou ian in iang ing iong u ua uo uai uei uan uen uang ueng ong v ve van vn ii iii io m n ng".split()
VOCAB = dict(initial=INITIALS, final=FINALS, tone=["T1", "T2", "T3", "T4", "T5"])
Y = {
    "yi": "i",
    "yin": "in",
    "ying": "ing",
    "you": "iou",
    "yong": "iong",
    "yu": "v",
    "yue": "ve",
    "yuan": "van",
    "yun": "vn",
}
W = {"wu": "u", "wei": "uei", "wen": "uen", "weng": "ueng"}


def split_syllable(label):
    label = label.lower().replace("ü", "v").replace("u:", "v")
    if not re.fullmatch("[a-z]+[1-5]", label):
        raise ValueError(f"Expected numbered Mandarin syllable, got {label!r}")
    s = label[:-1]
    initial = "ZERO"
    if s.startswith("y"):
        final = Y.get(s, "i" + s[1:])
    elif s.startswith("w"):
        final = W.get(s, "u" + s[1:])
    elif s in ("m", "n", "ng"):
        final = s
    else:
        initial = next((x for x in sorted(INITIALS[1:], key=len, reverse=True) if s.startswith(x)), "ZERO")
        final = s if initial == "ZERO" else s[len(initial) :]
        if initial in ("j", "q", "x") and final.startswith("u"):
            final = "v" + final[1:]
        if initial in ("zh", "ch", "sh", "r") and final == "i":
            final = "ii"
        if initial in ("z", "c", "s") and final == "i":
            final = "iii"
        final = {"iu": "iou", "ui": "uei", "un": "uen", "ue": "ve"}.get(final, final)
    if final not in FINALS:
        raise ValueError(f"Unsupported pinyin final for {label}")
    return initial, final, "T" + label[-1]


def schema(options):
    if options.get("version", 1) != 1 or options.get("vocab", VOCAB) != VOCAB:
        raise ValueError("Incompatible MPA schema")
    p = float(options.get("dropout", 0.0))
    if not 0 <= p < 1:
        raise ValueError("Invalid MPA condition dropout")
    return dict(version=1, vocab=VOCAB, dropout=p, data_version=options.get("data_version", "unspecified"))


def surface_sequence(word, syllables):
    """Opt-in, within a caller-segmented word. Explicit surface tones take precedence."""
    if len(word) != len(syllables):
        raise ValueError("Word and syllables disagree")
    result = list(syllables)
    for i, (char, base, nxt) in enumerate(zip(word, syllables, syllables[1:])):
        if base.endswith("3") and nxt.endswith("3"):
            result[i] = base[:-1] + "2"
        elif char == "不" and base == "bu4" and nxt.endswith("4"):
            result[i] = "bu2"
        elif char == "一" and base == "yi1" and (not i or word[i - 1] != "第"):
            if nxt.endswith("4"):
                result[i] = "yi2"
            elif nxt[-1] in "123":
                result[i] = "yi4"
    return result


def align_controls(text, tokenizer, ids, start, controls):
    """Project normalized offsets onto original target characters in BPE order."""
    from unicodedata import normalize

    chars = [(i, c) for i, ch in enumerate(text) for c in normalize("NFKC", ch).casefold() if c.isalnum()]
    norm = "".join(c for i, c in chars)
    if norm != "".join(c for c in normalize("NFKC", text).casefold() if c.isalnum()):
        raise ValueError("MPA ambiguous Unicode normalization")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != list(ids) or len(enc["offset_mapping"]) != len(ids):
        raise ValueError("MPA tokenizer mismatch")
    mapped = {}
    for item in controls:
        a, b = item["start"], item["end"]
        labels = item["pinyin"].split()
        if not 0 <= a < b <= len(chars) or norm[a:b] != item["text"] or len(labels) != b - a:
            raise ValueError("Stale MPA offset, text or syllable count")
        if item.get("lexical_tones", False):
            labels = surface_sequence(item["text"], labels)
        gain = float(item.get("strength", 1.0))
        conf = float(item.get("confidence", 1.0))
        if not math.isfinite(gain) or gain < 0 or not 0 <= conf <= 1:
            raise ValueError("Invalid MPA strength/confidence")
        priority = int(item.get("source", "manual") == "manual")
        for i, label in enumerate(labels, a):
            pos = chars[i][0]
            if not "\u3400" <= chars[i][1] <= "\u9fff":
                raise ValueError("MPA target must be a Han character")
            hits = [
                (k, pos - left)
                for k, (left, right) in enumerate(enc["offset_mapping"])
                if left <= pos < right
            ]
            if len(hits) != 1 or hits[0][1] >= 16:
                raise ValueError(f"MPA ambiguous or fragmented BPE at character {i}")
            if i in mapped:
                if priority == mapped[i][0]:
                    raise ValueError(f"Conflicting MPA controls at {i}")
                if priority < mapped[i][0]:
                    continue
            k, slot = hits[0]
            features = tuple(v.index(x) for v, x in zip(VOCAB.values(), split_syllable(label)))
            mapped[i] = (priority, (start + k, slot, features, gain * conf))
    return [mapped[i][1] for i in sorted(mapped)]


class PronunciationAdapter(nn.Module):
    def __init__(self, width, options):
        super().__init__()
        self.options = schema(options)
        self.initial = nn.Embedding(len(INITIALS), 64)
        self.final = nn.Embedding(len(FINALS), 128)
        self.tone = nn.Embedding(5, 32)
        self.position = nn.Embedding(16, 224)
        self.down = nn.Linear(224, 128)
        self.up = nn.Linear(128, width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate = nn.Parameter(torch.ones(()))

    def forward(self, embedding, alignment):
        if not alignment:
            return embedding
        indices, slots, syllables, gains = zip(*alignment)
        device = embedding.device
        ids = torch.tensor(syllables, device=device)
        feat = torch.cat([self.initial(ids[:, 0]), self.final(ids[:, 1]), self.tone(ids[:, 2])], -1)
        feat = feat + self.position(torch.tensor(slots, device=device))
        values = self.up(torch.nn.functional.gelu(self.down(feat)))
        gains = values.new_tensor(gains)
        if self.training and self.options["dropout"]:
            gains = gains * (torch.rand(gains.shape, device=device) >= self.options["dropout"])
        values = (self.gate * gains[:, None] * values).to(embedding.dtype)
        # Fuse per-token in character order. Avoid duplicate CUDA scatter writes.
        groups = defaultdict(list)
        for k, v in zip(indices, values.unbind()):
            groups[k].append(v)
        return embedding.index_add(
            0,
            torch.tensor(list(groups), device=device),
            torch.stack([torch.stack(v).sum(0) / math.sqrt(len(v)) for v in groups.values()]).to(
                embedding.dtype
            ),
        )


def attach(net, options):
    if options is None:
        return
    if not hasattr(net, "pronunciation_adapter"):
        net.pronunciation_adapter = PronunciationAdapter(net.stop_head.in_features, options).to(
            device=net.stop_head.weight.device, dtype=net.stop_head.weight.dtype
        )
    adapter = net.pronunciation_adapter
    adapter.options = schema(options)
    net.config.mpa = adapter.options
    adapter.requires_grad_(bool(options.get("train", True)))


def inject(net, embedding, layout, controls):
    if not controls:
        return embedding
    if not hasattr(net, "pronunciation_adapter"):
        raise ValueError("Pronunciation conditions require a loaded MPA")
    alignment = align_controls(layout["text"], net.tokenizer, layout["ids"], layout["start"], controls)
    return net.pronunciation_adapter(embedding, alignment)


def validate_training_controls(dataset, tokenizer, config):
    """Fail early with row provenance, including for fragmented byte tokens."""
    from sft.data import request_for
    import hashlib

    attached = 0
    for row in dataset.rows:
        items = row.get("pronunciation")
        if not items:
            if config["mode"] == "mpa":
                raise ValueError("MPA-only batches require at least one condition per row")
            continue
        try:
            text = request_for(row)["text"]
            ids = tokenizer.encode(text, add_special_tokens=False)
            align_controls(text, tokenizer, ids, 0, items)
        except ValueError as error:
            raise ValueError(f"{row['_id']}: {error}") from error
        attached += len(items)
    if not attached:
        raise ValueError("No trainable pronunciation conditions")
    if not config["mpa"].get("hash_initializers", False):
        return
    for key in ("init_adapter_path", "pronunciation_adapter"):
        if config.get(key):
            with open(config[key], "rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            dataset.fingerprint = hashlib.sha256((dataset.fingerprint + sha).encode()).hexdigest()
