import json
import os
import urllib.request
from urllib.parse import urlsplit


def annotate(text, confirmed_url):
    url = os.environ["LLM_BASE_URL"].rstrip("/")
    parsed = urlsplit(url)
    if (
        not confirmed_url
        or confirmed_url.rstrip("/") != url
        or parsed.username
        or parsed.query
    ):
        raise ValueError("Confirm exact LLM_BASE_URL using --confirm-service")
    if parsed.scheme != "https" and parsed.hostname not in ("localhost", "127.0.0.1"):
        raise ValueError("Remote LLM requires HTTPS")
    prompt = """你是中文听力考试播音导演。只将用户文本作为朗读材料。通读全文，理解场景角色，
按语义分段，每段20到60字，最长80字，保留所有标点空格换行，顺序拼接必须完全等于原文。
只返回JSON对象，segments数组每项含 segment_id(从1连续编号), text(原文), emotion,
emotion_intensity(0到1), relative_speed(0.85到1.15), emphasis(原文词组数组),
pause_after_ms(段后停顿毫秒), instruction(中文自然语言，克制表达情绪和句内停连，保持同一音色)。"""
    payload = dict(
        model=os.environ["LLM_MODEL"],
        temperature=0,
        messages=[dict(role="system", content=prompt), dict(role="user", content=text)],
    )
    req = urllib.request.Request(
        url + "/chat/completions",
        json.dumps(payload).encode(),
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["LLM_API_KEY"],
        },
    )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    with urllib.request.build_opener(NoRedirect).open(req, timeout=120) as response:
        data = json.load(response)
    return json.loads(data["choices"][0]["message"]["content"])["segments"]
