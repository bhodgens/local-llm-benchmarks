#!/usr/bin/env python3
"""Hy4-flash depth-ladder cold probe vs an OpenAI-compat llama-server (house protocol).
- client-side streamed timing ONLY (engine usage/timings logged but not authoritative)
- cold prefill via UNIQUE random-word filler (defeats prefix cache)
- prefill rate = prompt_tokens / time-to-first-NON-EMPTY-token
- decode = tokens over post-first-token wall time
usage: hy4_depth_probe.py <port> <tag> <ladder e.g. 2048,16384,131072> <out.json> [--reps N]
"""
import json, sys, time, random, string, urllib.request as ur

port = int(sys.argv[1]); tag = sys.argv[2]
ladder = [int(x) for x in sys.argv[3].split(",")]
outp = sys.argv[4]
reps = 2
if "--reps" in sys.argv:
    reps = int(sys.argv[sys.argv.index("--reps") + 1])
BASE = f"http://127.0.0.1:{port}"
NOUT = 128

def cold_prompt(ntok):
    # calibrated: /tokenize loop so prompt lands within +/-3% of ntok
    target = max(16, ntok)
    w = max(16, int(target / 3.8))
    for _ in range(6):
        words = []
        seen = set()
        while len(words) < w:
            x = "".join(random.choices(string.ascii_lowercase, k=random.randint(5, 9)))
            if x not in seen:
                seen.add(x); words.append(x)
        text = "Summarize this unique list in one sentence:\n" + " ".join(words)
        body = json.dumps({"content": text}).encode()
        req = ur.Request(BASE + "/tokenize", body, {"Content-Type": "application/json"})
        try:
            n = len(json.loads(ur.urlopen(req, timeout=60).read()).get("tokens", []))
        except Exception:
            return text
        if abs(n - target) / target <= 0.03:
            return text
        w = max(8, int(w * target / max(1, n)))
    return text

def mid():
    d = json.loads(ur.urlopen(BASE + "/v1/models", timeout=10).read())
    return (d.get("data") or [{}])[0]["id"]

def stream_run(model, prompt, n_out):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": n_out, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    req = ur.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                     {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; ntok = 0; usage = None; first_txt = ""
    WALL_DEADLINE = 3600          # hard cap on one stream_run (v3 fix, 1032 lesson)
    SOCKET_GAP = 300              # no bytes for 300s = wedged server, abort
    last_byte = time.time()
    for line in ur.urlopen(req, timeout=SOCKET_GAP):
        now = time.time()
        if now - last_byte > SOCKET_GAP:
            raise TimeoutError(f"socket gap >{SOCKET_GAP}s at tok {ntok} — server wedged")
        last_byte = now
        if now - t0 > WALL_DEADLINE:
            raise TimeoutError(f"wall deadline {WALL_DEADLINE}s exceeded at tok {ntok}")
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data:"):
            continue
        if "[DONE]" in s:
            break
        try:
            c = json.loads(s[5:])
        except Exception:
            continue
        if c.get("usage"):
            usage = c["usage"]
        for ch in c.get("choices") or []:
            d = ch.get("delta") or {}
            txt = (d.get("content") or "") + (d.get("reasoning_content") or "")
            if txt:
                now = time.time()
                if ttft is None:
                    ttft = now - t0
                    first_txt = txt[:40]
                else:
                    ntok += len(txt)
    t_end = time.time()
    decode_wall = t_end - (t0 + ttft) if ttft else None
    return {"ttft_s": round(ttft, 3) if ttft else None,
            "decode_wall_s": round(decode_wall, 3) if decode_wall else None,
            "decode_chars": ntok, "usage": usage, "first_txt": first_txt,
            "total_s": round(t_end - t0, 2)}

out = {"port": port, "tag": tag, "ladder": ladder, "reps": reps,
       "ts_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": []}
m = mid()
out["model_id"] = m
# warmup (discarded)
out["warmup"] = stream_run(m, cold_prompt(300), 4)
for ctx in ladder:
    for r in range(reps):
        pn = ctx - 256  # leave room for NOUT + template
        rec = {"ctx": ctx, "rep": r}
        try:
            pr = stream_run(m, cold_prompt(pn), NOUT)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            try:
                rec["error_body"] = e.read().decode('utf-8', 'replace')[:400]
            except Exception:
                pass
            out["runs"].append(rec); json.dump(out, open(outp, "w"), indent=1)
            continue
        u = pr.get("usage") or {}
        pt = u.get("prompt_tokens") or pn
        ct = u.get("completion_tokens") or 0
        # chars->tokens proxy only if usage missing
        dts = pr["decode_wall_s"] or 0
        rec.update({"prompt_tokens": pt, "completion_tokens": ct,
                    "prefill_tps": round(pt / pr["ttft_s"], 1) if pr["ttft_s"] else None,
                    "decode_tps": round(ct / dts, 1) if (ct and dts) else None,
                    "decode_chars_per_s": round(pr["decode_chars"] / dts, 1) if dts else None,
                    "ttft_s": pr["ttft_s"], "decode_wall_s": dts,
                    "first_txt": pr["first_txt"]})
        out["runs"].append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(out, open(outp, "w"), indent=1)
out["ts_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(out, open(outp, "w"), indent=1)
print("PROBE_OK", outp)
