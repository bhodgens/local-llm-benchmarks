#!/usr/bin/env python3
"""Shino Engine (PHOTON Rebuilt) tok/s probe.

Speaks the worker's serve-internal JSON protocol directly (mirrors
Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/photon.py chat()). Times prefill
(request -> first streamed piece) and decode (pieces thereafter) for
escalating prompt sizes; bundle unpack happens under --cache-dir (use SSD!).

Run with: ~/git/photon-rebuilt/.venv/bin/python shino_probe.py BUNDLE ...
"""
import argparse, codecs, json, os, random, subprocess, sys, time
from pathlib import Path

ROOT = Path.home() / "git" / "photon-rebuilt"
sys.path.insert(0, str(ROOT))
from bundle import resolve                    # noqa: E402
from converter import DEFAULT_WORKER          # noqa: E402
from photon import chat_template, render_request  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", default="8")
    ap.add_argument("--gpu-layers", default=None)
    ap.add_argument("--ctxs", default="16384,140000")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--cache-dir", default="/ssd/llms/shino-cache")
    a = ap.parse_args()

    gpu_opts = []
    if a.gpu_layers:
        gpu_opts += ["--gpu-layers", a.gpu_layers]

    print(f"[probe] unpacking bundle under {a.cache_dir} ...", flush=True)
    t0 = time.time()
    cfg = resolve(Path(a.bundle), Path(a.cache_dir))
    print(f"[probe] unpack {time.time()-t0:.0f}s", flush=True)
    render = chat_template(Path(cfg["source"]["path"]))
    words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
             "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
             "xray yankee zulu").split()
    rng = random.Random(42)

    for ctx in [int(x) for x in a.ctxs.split(",")]:
        # ~1.54 tokens/word on this vocab: size in WORDS to fit ctx TOKENS
        n = max(64, int(ctx * 0.9 / 1.54))
        filler = " ".join(rng.choice(words) for _ in range(min(n, 250000)))
        while len(filler.split()) < n:
            filler += " " + filler[: len(filler) // 2]
        prompt = f"Repeat exactly: zulu yankee xray. {filler}"[: ctx * 6]
        proc = None
        try:
            proc = subprocess.Popen(
                [str(DEFAULT_WORKER.resolve()), "serve-internal", str(ctx),
                 a.threads, a.device, *gpu_opts],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                encoding="utf-8", bufsize=1)
            proc.stdin.write(json.dumps(cfg, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            ready = json.loads(proc.stdout.readline() or "{}")
            if not ready.get("ready"):
                print(f"CTX {ctx}: WORKER_NOT_READY", flush=True)
                continue
            doc = render_request(render, [{"role": "user", "content": prompt}])
            req = {**doc, "budget": a.max_new, "stream": True,
                   "temperature": 0, "top_p": 1, "seed": 42}
            t1 = time.time()
            first = None
            pieces = 0
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                r = json.loads(line)
                if "piece" in r:
                    pieces += 1
                    if first is None:
                        first = time.time() - t1
                    proc.stdin.write("continue\n")
                    proc.stdin.flush()
                elif "tokens" in r:
                    total = time.time() - t1
                    dtot = max(total - (first or 0.0), 1e-6)
                    ept = r.get("prompt_tokens") or 0
                    epf = r.get("prefill_seconds") or 0
                    print(f"CTX {ctx}: engine_prompt_tokens={ept} "
                          f"engine_prefill_s={epf} pp_tok_s={(ept/epf if epf else 0):.0f} "
                          f"decode "
                          f"{pieces/dtot:.1f} t/s ({pieces} pc in {dtot:.1f}s) "
                          f"total {total:.1f}s", flush=True)
                    break
                elif "error" in r:
                    print(f"CTX {ctx}: ERROR {r['error']}", flush=True)
                    break
            else:
                print(f"CTX {ctx}: worker exited during generation (ctx too big?)",
                      flush=True)
        except Exception as e:
            print(f"CTX {ctx}: FAILED {type(e).__name__}: {e}", flush=True)
        finally:
            if proc:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                proc.terminate()
                try:
                    proc.wait(10)
                except Exception:
                    proc.kill()
    print("SHINO_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
