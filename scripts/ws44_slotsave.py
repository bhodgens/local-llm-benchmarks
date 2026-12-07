#!/usr/bin/env python3
"""WS44 gate (f-final): exercise the shipped host-io restore scrubber directly.
1) short clean request
2) POST /slots/0?action=save   (host snapshot via llama_state_seq_get_data_ext)
3) new task wipes slot
4) POST /slots/0?action=load   (llama_state_seq_set_data_ext FLAGS_NONE ->
   llama_io_read_host destructor -> ws44 scrubber path)
5) follow-on request must be coherent (and prompt_n small => state was restored).
"""
import json, os, signal, subprocess, time, urllib.request

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PORT = 18155
SLOTDIR = "/home/caimlas/ws44-slots"
os.makedirs(SLOTDIR, exist_ok=True)

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "2"

log = open(os.path.join(RES, "ws44-slotsave-server.log"), "w")
proc = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "off", "-c", "8192",
    "--parallel", "1", "--temp", "0", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "5", "--host", "127.0.0.1", "--port", str(PORT),
    "--slot-save-path", SLOTDIR,
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
    "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"],
    stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)

def api(path, data=None):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path))
    req.add_header("Content-Type", "application/json")
    body = json.dumps(data).encode() if data is not None else None
    return json.loads(urllib.request.urlopen(req, body, timeout=300).read().decode())

try:
    t0 = time.time()
    while time.time() - t0 < 420:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
    body = {"messages": msgs["1873_A"], "max_tokens": 256, "temperature": 0,
            "cache_prompt": True, "stream": False}
    r1 = api("/v1/chat/completions", body)
    t1 = r1.get("timings", {})
    print("REQ1 prompt_n:", t1.get("prompt_n"), "len:", len(r1["choices"][0]["message"].get("content") or ""), flush=True)
    print("SAVE:", api("/slots/0", {"action":"save","filename":"ws44-slot1.bin"}), flush=True)
    # wipe slot via a different prompt, then load back
    body2 = {"messages": msgs["1873_B"], "max_tokens": 8, "temperature": 0,
             "cache_prompt": False, "stream": False}
    api("/v1/chat/completions", body2)
    print("LOAD:", api("/slots/0", {"action":"load","filename":"ws44-slot1.bin"}), flush=True)
    r3 = api("/v1/chat/completions", body)  # same as REQ1: if state restored, prompt_n should be ~0-1 suffix
    t3 = r3.get("timings", {})
    cont = (r3["choices"][0]["message"].get("content") or "")
    print("REQ3(same msgs after load) prompt_n:", t3.get("prompt_n"),
          "content_head:", cont[:60].replace("\n", " "), flush=True)
    print("SLOTSAVE DONE", flush=True)
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM); proc.wait(timeout=90)
    except Exception:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception: pass
    log.close()
import re
txt = open(os.path.join(RES, "ws44-slotsave-server.log")).read()
print("scrubbed lines:", len(re.findall(r"scrubbed", txt)), flush=True)
print("restored-slot logs:", len(re.findall(r"restored", txt)), flush=True)
