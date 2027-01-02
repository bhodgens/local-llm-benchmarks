#!/usr/bin/env python3
"""Agnes-3.1-on-Strata support watcher.
Checks: (1) Strata PR #12908 merge, (2) new Strata releases mentioning agnes,
(3) MODELS.md / sources-catalog entries, (4) pancake-strata fork activity,
(5) new HF packs (agnes+strata/gsq). Appends to results/AGNES_WATCH.log;
prints AGNES_SUPPORT_LANDED <evidence> on first positive so cron delivery alerts.
State: results/AGNES_WATCH_STATE.json"""
import json, os, re, sys, urllib.request

REPO = "Niko1221/Strata"
PR = 12908
FORK = "rocktboy1982/pancake-strata"
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_F = os.path.join(BASE, "results", "AGNES_WATCH_STATE.json")
LOG_F = os.path.join(BASE, "results", "AGNES_WATCH.log")

def get(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "hermes-agnes-watch"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode("utf-8", "replace")
    except Exception as e:
        return f"__ERR__ {e}"

def main():
    prev = {}
    if os.path.exists(STATE_F):
        try: prev = json.load(open(STATE_F))
        except Exception: prev = {}
    cur, hits = {}, []

    try:
        pr = json.loads(get(f"https://api.github.com/repos/{REPO}/pulls/{PR}"))
        cur['pr_state'] = pr.get("state"); cur['pr_merged'] = bool(pr.get("merged"))
        cur['pr_updated'] = (pr.get("updated_at") or "")[:16]
        if cur['pr_merged'] and not prev.get('pr_merged'):
            hits.append(f"PR#{PR} MERGED into {pr.get('base',{}).get('ref')} at {pr.get('merged_at')}")
    except Exception: cur['pr_state'] = prev.get('pr_state', 'unknown')

    try:
        rel = json.loads(get(f"https://api.github.com/repos/{REPO}/releases?per_page=5"))
        cur['latest_release'] = rel[0]['tag_name'] if rel else prev.get('latest_release')
        for x in rel[:5]:
            body = (x.get('body') or "").lower()
            if 'agnes' in body and prev.get('latest_release') and x['tag_name'] != prev.get('latest_release'):
                hits.append(f"release {x['tag_name']} mentions Agnes")
        # any release whose notes mention agnes AND is newer than last seen list
        seen = set(prev.get('releases_seen', []))
        for x in rel[:5]:
            if 'agnes' in (x.get('body') or '').lower() and x['tag_name'] not in seen:
                hits.append(f"release {x['tag_name']} notes mention Agnes support")
        cur['releases_seen'] = [x['tag_name'] for x in rel[:5]]
    except Exception: cur['releases_seen'] = prev.get('releases_seen', [])

    md = get(f"https://raw.githubusercontent.com/{REPO}/main/docs/MODELS.md")
    cur['models_md_has_agnes'] = bool(re.search(r'agnes', md, re.I))
    if cur['models_md_has_agnes'] and not prev.get('models_md_has_agnes'):
        m = [l.strip()[:120] for l in md.splitlines() if re.search(r'agnes', l, re.I)][:2]
        hits.append(f"MODELS.md now lists Agnes: {m}")
    cat = get(f"https://raw.githubusercontent.com/{REPO}/main/data/agnes-sources.json")
    cur['agnes_sources_json'] = cat != "__ERR__" and not cat.startswith("__ERR__") and '404' not in cat[:80] and len(cat) > 100
    if cur['agnes_sources_json'] and not prev.get('agnes_sources_json'):
        hits.append("data/agnes-sources.json published (official pack catalog)")

    try:
        fk = json.loads(get(f"https://api.github.com/repos/{FORK}"))
        cur['fork_pushed'] = (fk.get("pushed_at") or "")[:16]
    except Exception: cur['fork_pushed'] = prev.get('fork_pushed')

    hf = get("https://huggingface.co/api/models?search=agnes&limit=50")
    try:
        ids = sorted(x['id'] for x in json.loads(hf) if re.search(r'strata|gsq', x['id'], re.I))
    except Exception: ids = prev.get('hf_strata_packs', [])
    cur['hf_strata_packs'] = ids
    for i in ids:
        if i not in prev.get('hf_strata_packs', []):
            hits.append(f"new HF strata-style pack: {i}")

    if hits:
        print("AGNES_SUPPORT_LANDED " + " || ".join(hits))
    else:
        print(f"watch ok: pr={cur.get('pr_state')} merged={cur.get('pr_merged')} rel={cur.get('latest_release')} packs={len(ids)}")
    json.dump(cur, open(STATE_F, "w"), indent=1)
    with open(LOG_F, "a") as f:
        f.write(json.dumps({"ts": __import__("datetime").datetime.utcnow().isoformat(), "status": cur.get('pr_state'), "hits": hits}) + "\n")

if __name__ == "__main__":
    main()
