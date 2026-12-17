"""Run offline, label-blind audio review with the installed MiniCPM-o 4.5."""

import argparse
import json
import os
import random
import traceback
from pathlib import Path
from types import MethodType

import torch
import transformers
from transformers import AutoModel, Qwen3ForCausalLM

from prosody_pipeline.utils import audio, fingerprint, read, save


RUBRIC = """你是普通话语音试听评测员。完整听取一条短音频，每项判断独立。
只按实际声音判断情绪，避免按台词含义、标点或音量单独猜测。情绪可选中性、高兴、愤怒、悲伤、惊讶、无法判断。
中性包含有自然抑扬但无清楚情绪的朗读。缺陷只描述可听现象，尤其留意电流感、破音、异常抖动和机械拖尾。
核对文本、漏读、重复、截断，以实际听见为准。每种可听缺陷定位到词或句首、句中、句尾。"""
FORMAT = """只输出 JSON，字段依次为
emotion（从六个选项选择一项），emotion_evidence（不超过25字），
content（实际听到的漏读、重复、截断或读错，无则写未闻明显），
rate_pause（语速和停连简述），naturalness（自然度简述），
artifact（可闻缺陷或未闻明显），每个描述不超过25字。"""
EMOTIONS = {"中性", "高兴", "愤怒", "悲伤", "惊讶", "无法判断"}
FIELDS = {"emotion_evidence", "content", "rate_pause", "naturalness", "artifact"}


def parse(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON object")
    obj = json.loads(text[start:end + 1])
    if (obj.get("emotion") not in EMOTIONS
            or any(not isinstance(obj.get(key), str) or not obj[key].strip() for key in FIELDS)):
        raise ValueError(f"Unrecognized review fields or emotion: {obj}")
    return obj


def adapt_whisper_attention(attention):
    """Bridge the installed HF pair to MiniCPM's older offline triple."""
    forward = attention.forward

    def compatible(**kwargs):
        output = forward(**kwargs)
        if len(output) == 2:
            cache = kwargs.get("past_key_value")
            if cache is not None:
                raise ValueError("Review expects an uncached offline audio encoder")
            return (*output, None)
        return output

    attention.forward = compatible


def main(results_path):
    if results_path.exists():
        raise SystemExit("Choose a fresh review output")
    manifest = read("manifest.json")
    rows = [manifest["reference"]]
    rows.extend(gt for case in manifest["cases"] for gt in case["gt"].values())
    rows.extend(row for row in manifest["outputs"] if row["status"] == "ok")
    random.Random(61).shuffle(rows)

    checkpoint = Path(os.environ["ROOT"]) / "model/MiniCPM-o-4_5"
    print("Loading MiniCPM-o 4.5", flush=True)
    model = AutoModel.from_pretrained(
        checkpoint, trust_remote_code=True, attn_implementation="sdpa",
        torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        init_vision=False, init_audio=True, init_tts=False,
    ).eval()
    for layer in model.apm.layers:
        adapt_whisper_attention(layer.self_attn)
    model.llm.prepare_inputs_for_generation = MethodType(
        Qwen3ForCausalLM.prepare_inputs_for_generation, model.llm)
    print("Ready for offline audio review", flush=True)
    review = {
        "model": str(checkpoint), "safetensors_index_sha256": fingerprint(checkpoint / "model.safetensors.index.json"),
        "shuffle_seed": 61, "system": RUBRIC, "format": FORMAT, "rows": [],
        "transformers": transformers.__version__,
        "compatibility": "Whisper two-to-three output adapter and installed Qwen3 generation inputs",
    }
    for index, row in enumerate(rows, start=1):
        waveform = audio(row["audio"])
        result = {"blind_id": f"B{index:02d}", "id": row["id"], "status": "failed"}
        prompt = f"台词为「{row['input_text']}」。{FORMAT}"
        messages = [{"role": "system", "content": RUBRIC},
                    {"role": "user", "content": [prompt, waveform]}]
        try:
            with torch.inference_mode():
                response = model.chat(
                    msgs=messages, max_new_tokens=256, do_sample=False, num_beams=1, use_tts_template=False,
                    generate_audio=False, enable_thinking=False, max_inp_length=32768,
                )
            if isinstance(response, (tuple, list)):
                response = response[0]
            result["raw"] = str(response)
            result.update(parsed=parse(result["raw"]), status="ok")
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            if index == 1:
                traceback.print_exc()
        review["rows"].append(result)
        save(results_path, review)
        print(result["blind_id"], result["status"], result.get("parsed", result.get("error")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("blind_review.json"))
    main(parser.parse_args().output)
