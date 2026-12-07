#!/usr/bin/env python3
"""WS4b: length-matched control. Class (d) = long NON-reasoning prompt whose prompt
token count matches the LCB prompt (~586 tok), so we can separate 'reasoning class'
from 'prompt length / position count'. Also repeats class (c) at T=1..3 for comparison.
"""
import json, os, signal, subprocess, sys, time, urllib.request

REPO = "/home/caimlas/git/bhodgens-llama.cpp"
BIN = REPO + "/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/bonsai-looped-f32.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PORT = 8198

CODE = '''
import os, sys, json, hashlib, tempfile, shutil
from dataclasses import dataclass, field
from typing import Iterable, Optional

@dataclass
class Entry:
    path: str
    size: int
    digest: str
    tags: list = field(default_factory=list)

def walk(root, skip=(".git", "__pycache__")):
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        for name in sorted(files):
            yield os.path.join(base, name)

def digest_of(path, chunk=1 << 16):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()

def collect(root, min_size=0):
    out = []
    for path in walk(root):
        st = os.stat(path)
        if st.st_size < min_size:
            continue
        out.append(Entry(path=path, size=st.st_size, digest=digest_of(path)))
    return out

def dedupe(entries):
    seen, kept = {}, []
    for e in entries:
        if e.digest in seen:
            seen[e.digest].append(e.path)
            continue
        seen[e.digest] = [e.path]
        kept.append(e)
    return kept, seen

def stage(entries, dest):
    os.makedirs(dest, exist_ok=True)
    manifest = []
    for e in entries:
        target = os.path.join(dest, os.path.basename(e.path))
        shutil.copy2(e.path, target)
        manifest.append({"src": e.path, "dst": target, "sha256": e.digest})
    with open(os.path.join(dest, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest

def main(argv):
    if len(argv) < 2:
        print("usage: collect.py ROOT [DEST]", file=sys.stderr)
        return 2
    root = argv[1]
    dest = argv[2] if len(argv) > 2 else tempfile.mkdtemp(prefix="collected-")
    entries = collect(root)
    kept, dupes = dedupe(entries)
    manifest = stage(kept, dest)
    print(json.dumps({"root": root, "files": len(entries), "unique": len(kept),
                      "duplicate_groups": len(dupes), "dest": dest}, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''

MOD = '''
def normalize(row, key, default=0.0):
    value = row.get(key)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

def aggregate(rows, key, weight=None):
    total_w = 0.0
    total = 0.0
    for row in rows:
        w = normalize(row, weight) if weight else 1.0
        total += normalize(row, key) * w
        total_w += w
    if total_w == 0.0:
        return 0.0
    return total / total_w

def bucketed(rows, key, edges):
    out = {}
    for row in rows:
        v = normalize(row, key)
        for lo, hi in zip(edges, edges[1:]):
            if lo <= v < hi:
                out.setdefault((lo, hi), []).append(row)
                break
    return out

def report(rows, key, weight=None, edges=(0, 10, 100, 1000)):
    groups = bucketed(rows, key, edges)
    lines = []
    for bounds, group in sorted(groups.items()):
        lines.append("%s..%s n=%d avg=%s" % (bounds[0], bounds[1], len(group),
                                             aggregate(group, key, weight)))
    return "\\n".join(lines)
'''

MSGS_D = [{"role": "user", "content":
           "Read this Python file and reply with exactly one sentence describing what it does.\n\n"
           "```python\n" + CODE + "\n```\n\n```python\n" + MOD + "\n```\n\nOne sentence only."}]

def lcb_prompt():
    cwd = os.getcwd()
    os.chdir("/home/caimlas/git/LiveCodeBench")
    sys.path.insert(0, "/home/caimlas/git/LiveCodeBench")
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.prompts.code_generation import format_prompt_generation
    from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
    probs = load_code_generation_dataset(release_version="release_latest")
    out = format_prompt_generation(probs[0], LMStyle.OpenAIChat)
    os.chdir(cwd)
    return out

MSGS = {"d": MSGS_D, "c": lcb_prompt()}

def start(T):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LLAMA_LOOPED_PASSES=str(T))
    log = open(f"{RES}/ws4b-server-T{T}.log", "w")
    p = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "4096",
                          "--port", str(PORT), "--parallel", "1"],
                         cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        time.sleep(2)
        if p.poll() is not None:
            raise RuntimeError(f"server T={T} died rc={p.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3).read()
            return p
        except Exception:
            pass
    raise RuntimeError("no health")

def probe(tag, T, nmax, pclass):
    body = json.dumps({"model": "x", "messages": MSGS[pclass], "temperature": 0.0,
                       "top_k": 1, "max_tokens": nmax, "stream": False,
                       "logprobs": True, "top_logprobs": 1,
                       "chat_template_kwargs": {"enable_thinking": True}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.loads(r.read())
    ch = resp["choices"][0]; msg = ch["message"]; lp = ch.get("logprobs") or {}
    out = {"tag": tag, "T": T, "prompt_class": pclass, "nmax": nmax,
           "finish_reason": ch.get("finish_reason"), "usage": resp.get("usage"),
           "content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
           "reasoning_tokens": lp.get("reasoning_content") or [],
           "content_tokens": lp.get("content") or []}
    out["content_len"] = len(out["content"]); out["reasoning_len"] = len(out["reasoning"])
    with open(f"{RES}/ws4b-{tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"{tag:20s} T={T} finish={str(ch.get('finish_reason')):8s} "
          f"content_len={out['content_len']:5d} reason_len={out['reasoning_len']:5d} "
          f"prompt_toks={resp.get('usage',{}).get('prompt_tokens')}", flush=True)

cur_T, cur = None, None
try:
    for T in (1, 2, 3):
        print(f"--- server T={T} ---", flush=True)
        cur = start(T); cur_T = T
        probe(f"long-d-T{T}-n64", T, 64, "d")
        probe(f"lcb-c-T{T}-n64", T, 64, "c")
        cur.send_signal(signal.SIGINT)
        try: cur.wait(timeout=30)
        except Exception: cur.kill()
        cur = None; time.sleep(3)
finally:
    if cur:
        cur.send_signal(signal.SIGINT)
        try: cur.wait(timeout=30)
        except Exception: cur.kill()
print("WS4B DONE", flush=True)
