#!/usr/bin/env python3
"""Cold speed probe against an OpenAI-compat server on borg (luce_server / nefon-serve).
usage: inkling_borg_probe.py <port> <tag> <out.json>
House cold rule: unique random-word fillers defeat prefix cache; first request
(warmup) is measured and discarded."""
import json, sys, time, random, string, urllib.request as ur

port = int(sys.argv[1]); tag = sys.argv[2]; outp = sys.argv[3]
BASE = f"http://127.0.0.1:{port}"

def uniq(words):
    w = ["".join(random.choices(string.ascii_lowercase, k=random.randint(4, 9))) for _ in range(words)]
    return f"[probe {tag}] Summarize the following text in one sentence.\n\n" + " ".join(w)

def call(model, prompt, n):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": n, "temperature": 0.3, "stream": False}
    req = ur.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.loads(ur.urlopen(req, timeout=1800).read())
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "prompt_tokens": 0,
                "decode_tokens": 0, "prefill_tps": None, "decode_tps": None}
    wall = round(time.time() - t0, 2)
    u = d.get("usage", {}); t = u.get("timings") or d.get("timings") or {}
    pn = t.get("prompt_n") or u.get("prompt_tokens", 0)
    dn = t.get("predicted_n") or u.get("completion_tokens", 0)
    pms = t.get("prompt_ms") or t.get("prefill_ms", 0)
    dms = t.get("predicted_ms") or t.get("decode_ms", 0)
    pp = round(pn / pms * 1000, 1) if pms else (t.get("prompt_per_second") or None)
    if pp is None and u.get("prompt_tokens"):
        pp = None  # no engine timing split; prefill unknown for this request
    dp = round(dn / dms * 1000, 1) if dms else (t.get("decode_tokens_per_second")
          or t.get("predicted_per_second") or (round(dn / wall, 1) if dn else None))
    return {"prompt_tokens": pn, "decode_tokens": dn, "prefill_tps": pp,
            "decode_tps": dp, "spec_ran": t.get("spec_decode_ran"),
            "accept_rate": t.get("accept_rate"), "wall_s": wall, "timings_raw": t}

def stream_ttft(model, prompt, n=32):
    """Fallback if engine reports no prefill timing: time to first token on a
    fresh cold prompt ~ measures prefill+first-token latency."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": n, "temperature": 0.3, "stream": True}
    req = ur.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; ntok = 0
    for line in ur.urlopen(req, timeout=1800):
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data:") or "[DONE]" in s:
            continue
        try:
            c = json.loads(s[5:])
            delta = (c.get("choices") or [{}])[0].get("delta") or {}
            if ttft is None and (delta.get("content") or delta.get("reasoning_content")):
                ttft = round(time.time() - t0, 3)
            if delta.get("content"):
                ntok += 1
        except Exception:
            pass
    return {"ttft_s": ttft, "sse_chunks_content": ntok}

out = {"port": port, "tag": tag, "ts_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
mid_raw = (json.loads(ur.urlopen(BASE + "/v1/models", timeout=10).read().decode("utf-8","replace")).get("data") or [{}])
mid = (mid_raw[0] or {}).get("id") or "x"
out["model_id"] = mid
p512 = uniq(400); p16 = uniq(4450)   # random words tokenize ~3.6:1 -> ~1.4K and ~16K tokens
out["warmup"] = call(mid, uniq(520), 8)
out["pp512_cold"] = call(mid, p512, 1)
out["pp16k_cold"] = call(mid, p16, 1)
out["decode_at_16k"] = call(mid, p16, 128)          # same prompt: warm prefill, depth decode
shorts = [call(mid, "Write a haiku about GPUs. Be concise.", 512) for _ in range(2)]
out["decode_short"] = max(shorts, key=lambda r: r["decode_tps"] or 0)
out["decode_short_runs"] = shorts
if out["pp512_cold"]["prefill_tps"] is None:
    out["pp512_ttft_fallback"] = stream_ttft(mid, uniq(520), 8)
    out["pp16k_ttft_fallback"] = stream_ttft(mid, uniq(12000), 8)
out["ts_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k.endswith(("_cold", "_short", "_at_16k"))},
                 default=lambda o: {kk: o.get(kk) for kk in ("prefill_tps", "decode_tps", "prompt_tokens", "decode_tokens")} or str(o)))
print("PROBE_OK", outp)
