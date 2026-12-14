import json, os, re, time, hashlib, subprocess, urllib.request, urllib.error

PORT   = int(os.environ["SP_PORT"])
TARGET = int(os.environ["SP_TARGET_TOK"])
CELLS  = os.environ["SP_CELLS"].split(",")
OUT    = os.environ["SP_OUT"]
ARM    = os.environ["SP_ARM"]
BASE   = f"http://127.0.0.1:{PORT}"
LOG    = f"{OUT}/server.{ARM}.log"
TSV    = f"{OUT}/results.tsv"
NGEN   = 32

def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {ARM}: {msg}", flush=True)

def post(path, payload, timeout=1200):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0

def get(path, timeout=90):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read())

def n_tokens(text):
    d, _ = post("/tokenize", {"content": text, "add_special": False}, timeout=120)
    return len(d["tokens"])

# deterministic literal blocks (no RNG) - seed-pinned by construction
A = ("The reservoir committee met again at dawn to review the seasonal inflow tables, "
     "and each member wrote one number down before speaking. Notes on pumping schedule: ")
B = ("During the calibration of the optical bench the engineer recorded drift in microns "
     "against the granite reference plate. Log of mirror coatings: ")
C = ("Shipping manifests for the northern terminals were audited line by line after the "
     "winter backlog cleared. Cargo handling notes, week by week: ")
D = ("The water treatment plant logged turbidity and chlorine residuals hourly through "
     "the summer season. Filtration cycle notes: ")
E = ("Field trials of the new barley cultivar ran across four test plots with matched "
     "controls. Harvest weight notes: ")
F = ("The museum conservation lab catalogued each canvas by varnish condition before "
     "scheduling cleaning. Frame inspection notes: ")
G = ("Municipal bond proceeds were tracked against milestone invoices for the bridge "
     "repair contract. Payment schedule notes: ")
H = ("The observatory maintenance crew recorded seeing conditions dome by dome during "
     "the survey season. Calibration log entries: ")

def entry(base, i):
    return (f"{base}entry-{i:05d}: "
            + " ".join(f"sample-{(i*31+j)%997:03d}" for j in range(20))
            + " end-of-entry. ")

def build_prefix(name, base):
    path = f"{OUT}/{name}_{TARGET}.txt"
    if os.path.exists(path):
        return open(path).read()
    text, n = "", 0
    while True:
        chunk = "".join(entry(base, n + k) for k in range(128))
        cand = text + chunk
        if n_tokens(cand) >= TARGET:
            lo, hi = 0, len(cand)
            while lo < hi:   # binary char-trim to <= TARGET tokens
                mid = (lo + hi + 1) // 2
                if n_tokens(cand[:mid]) <= TARGET:
                    lo = mid
                else:
                    hi = mid - 1
            text = cand[:lo]
            break
        text = cand
        n += 128
    open(path, "w").write(text)
    log(f"{name}: {n_tokens(text)} tokens, {len(text)} chars")
    return text

def logsize():
    try:
        return os.path.getsize(LOG)
    except OSError:
        return 0

def newlog(off):
    with open(LOG) as f:
        f.seek(off)
        return f.read()

def row(cell, metric, value, note=""):
    ts = time.strftime("%FT%TZ", time.gmtime())
    note = note.replace("\t", " ").replace("\n", " ")[:240]
    with open(TSV, "a") as f:
        f.write(f"{ts}\t{cell}\t{metric}\t{value}\t{note}\n")

def sha(txt):
    return hashlib.sha256(txt.encode("utf-8", "replace")).hexdigest()[:16]

def n_parallel():
    try:
        with open(LOG) as f:
            for line in f:
                m = re.search(r"initializing, n_slots = (\d+)", line)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return 1

def erase_all():
    for sid in range(n_parallel()):
        try:
            post(f"/slots/{sid}?action=erase", {}, timeout=120)
        except Exception:
            pass

def chat(prompt, cache, tag, ngen=NGEN):
    off = logsize()
    payload = {"messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "seed": 42, "max_tokens": ngen,
               "cache": cache, "stream": False}
    d, wall = post("/v1/chat/completions", payload)
    delta = newlog(off)
    ch = d["choices"][0]["message"]
    # reasoning models land text in reasoning_content first; hash both
    text = (ch.get("content") or "") + "\n" + (ch.get("reasoning_content") or "")
    t = d.get("timings", {})
    u = d.get("usage", {})
    cached_tok = u.get("prompt_tokens_details", {}).get("cached_tokens", -1)
    row(tag, "result", f"wall_s={wall:.1f}",
        f"prompt_n={t.get('prompt_n','?')} prompt_ms={t.get('prompt_ms','?')} "
        f"prompt_tps={t.get('prompt_per_second','?')} cache_n={t.get('cache_n','?')} "
        f"cached_tokens={cached_tok} predicted_n={t.get('predicted_n','?')} "
        f"tg_tps={t.get('predicted_per_second','?')} id_slot={d.get('id_slot','?')} out_sha={sha(text)}")
    for mk in ("selected slot", "found better prompt", "failed to load prompt",
               "clearing prompt", "reusing chunk", "after context reuse",
               "copying shared prompt", "copying state to child"):
        for line in delta.splitlines():
            if mk in line:
                row(tag, "logmarker", "HIT", line.strip()[:220])
                break
    return text, d, wall

P1 = build_prefix("prefix1", A)
P2 = build_prefix("prefix2", B)
P3 = build_prefix("prefix3", C)
P4 = build_prefix("prefix4", D)
P5 = build_prefix("prefix5", E)
P6 = build_prefix("prefix6", F)
P7 = build_prefix("prefix7", G)
P8 = build_prefix("prefix8", H)
SUF = "\n\nGiven the records above, state in one short paragraph what was tracked. Answer:"

def c1_cold():
    for i in range(8):
        erase_all()
        time.sleep(1)
        chat(P1 + SUF, False, f"{ARM}.C1.cold{i}")

def c2_same_twice():
    erase_all()
    time.sleep(1)
    chat(P1 + SUF, True, f"{ARM}.C2.r1-first-cold")
    chat(P1 + SUF, True, f"{ARM}.C2.r2-same-again")
    chat(P1 + SUF, True, f"{ARM}.C2.r3-same-third")

def c2_diff_prefix():
    chat(P2 + SUF, True, f"{ARM}.C2.r4-diff-prefix")

def c4_session_file():
    prompt = P1 + SUF
    erase_all()
    time.sleep(1)
    ref_text, _, _ = chat(prompt, True, f"{ARM}.C4.inplace-ref")
    slots = get("/slots")
    filled = [s for s in slots if s.get("prompt")]
    if not filled:
        row(f"{ARM}.C4", "status", "NO-FILLED-SLOT", "restore cell skipped")
        return
    sid = filled[0]["id"]
    row(f"{ARM}.C4", "slot_before_save",
        f"n_prompt={filled[0].get('n_prompt_tokens', -1)}",
        f"n_processed={filled[0].get('n_prompt_tokens_processed', -1)} "
        f"n_cache={filled[0].get('n_prompt_tokens_cache', -1)}")
    try:
        d, t_save = post(f"/slots/{sid}?action=save", {"filename": f"gh74p0-{ARM}.bin"})
        row(f"{ARM}.C4", "save", f"{t_save:.2f}s", json.dumps(d)[:200])
    except urllib.error.HTTPError as e:
        row(f"{ARM}.C4", "save", f"HTTP-{e.code}", e.read().decode()[:200])
        return
    fp = f"{OUT}/slots/gh74p0-{ARM}.bin"
    row(f"{ARM}.C4", "save_bytes", os.path.getsize(fp) if os.path.exists(fp) else -1, "")
    erase_all()
    time.sleep(1)
    off = logsize()
    try:
        d, t_restore = post(f"/slots/{sid}?action=restore", {"filename": f"gh74p0-{ARM}.bin"})
        row(f"{ARM}.C4", "restore", f"{t_restore:.2f}s", json.dumps(d)[:200])
    except urllib.error.HTTPError as e:
        row(f"{ARM}.C4", "restore", f"HTTP-{e.code}", e.read().decode()[:200])
        return
    row(f"{ARM}.C4", "restore_log", newlog(off).strip()[:220].replace("\n", " | "), "")
    slots2 = get("/slots")
    for s in slots2:
        if s.get("id") == sid:
            row(f"{ARM}.C4", "slot_after_restore",
                f"n_prompt={s.get('n_prompt_tokens', -1)}",
                f"n_processed={s.get('n_prompt_tokens_processed', -1)} "
                f"has_prompt={bool(s.get('prompt'))}")
    text, _, wall = chat(prompt, True, f"{ARM}.C4.post-restore-call")
    same = sha(text) == sha(ref_text)
    row(f"{ARM}.C4", "byte_identity", "PASS" if same else "FAIL",
        f"ref={sha(ref_text)} restored={sha(text)} call_wall={wall:.1f}s")
    if not same:
        open(f"{OUT}/C4-ref.txt", "w").write(ref_text)
        open(f"{OUT}/C4-restored.txt", "w").write(text)

def c3_parallel():
    if ARM == "p2":
        # P=2 at real 16K scale: same-prefix pair vs two-distinct-prefix pair
        sets = [("p2-all-same", [P1, P1]),
                ("p2-all-diff", [P1, P2])]
    elif ARM == "p8":
        sets = [("p8-mixed-4same4diff", [P1, P1, P1, P1, P2, P3, P4, P5]),
                ("p8-all-diff",         [P1, P2, P3, P4, P5, P6, P7, P8])]
    else:
        return
    for name, prompts in sets:
        erase_all()
        time.sleep(2)
        procs, t0 = [], time.time()
        for i, p in enumerate(prompts):
            payload = json.dumps({"messages": [{"role": "user", "content": p + SUF}],
                                  "temperature": 0, "seed": 42,
                                  "max_tokens": 16, "cache": True, "stream": False})
            procs.append(subprocess.Popen(
                ["curl", "-s", "--max-time", "2400", "-H", "Content-Type: application/json",
                 "-d", payload, f"{BASE}/v1/chat/completions",
                 "-o", f"{OUT}/c3.{ARM}.{name}.{i}.json"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for pr in procs:
            pr.wait()
        wall = time.time() - t0
        ok, pns = 0, []
        for i in range(len(prompts)):
            try:
                d = json.load(open(f"{OUT}/c3.{ARM}.{name}.{i}.json"))
                if "choices" in d:
                    ok += 1
                    pns.append(d.get("timings", {}).get("prompt_n", "?"))
            except Exception:
                pass
        row(f"{ARM}.C3.{name}", "wall_s", f"{wall:.1f}", f"ok={ok}/{len(prompts)} prompt_n={','.join(map(str, pns))}")

RUNNERS = {
    "C1": c1_cold, "C2same": c2_same_twice, "C2diff": c2_diff_prefix,
    "C3": c3_parallel, "C4": c4_session_file,
}

log(f"cells: {CELLS} target_tokens={TARGET}")
for c in CELLS:
    if c not in RUNNERS:
        log(f"unknown cell {c}"); continue
    try:
        RUNNERS[c]()
    except Exception as e:
        log(f"cell {c} EXCEPTION: {type(e).__name__}: {e}")
        row(f"{ARM}.{c}", "status", f"EXC-{type(e).__name__}", str(e)[:200])
log("driver done")
