import json

def stream(f):
    d = json.load(open(f))
    ch = d["choices"]
    toks = []
    for c in ch:
        t = c.get("token")
        lp = c.get("probs", [{}])
        toks.append((t, lp))
    return d.get("content"), toks

for pair in [("p0.off.json","p0.on.json"), ("p1.off.json","p1.on.json")]:
    ca, ta = stream("i11-probs/"+pair[0])
    cb, tb = stream("i11-probs/"+pair[1])
    # find first divergence in token ids
    n = min(len(ta), len(tb))
    first = None
    for i in range(n):
        if ta[i][0] != tb[i][0]:
            first = i
            break
    print(f"=== {pair}: lenA={len(ta)} lenB={len(tb)} first_token_divergence={first}")
    if first is None:
        continue
    # the divergence at generated token i is decided by logits at position i-1 (or prompt end for i==0)
    # choices[0] holds probs at the LAST prompt position for the first generated token
    d = first - 1
    for name, t in (("dense", ta), ("posmask", tb)):
        ref = t[d if d >= 0 else 0]
        probs = sorted(((p.get("prob", -99), p.get("token")) for p in ref[1]), reverse=True)
        p1_, p2_ = probs[0], probs[1]
        gap = p1_[0] - p2_[0]
        print(f"  {name} @decide {d}: top1={p1_[1]} p={p1_[0]:.6f} top2={p2_[1]} p={p2_[0]:.6f} gap={gap:.2e} rel_gap={gap/max(p1_[0],1e-12):.3e}")
        # what each side chose
    print(f"  chose: dense={ta[first][0]} posmask={tb[first][0]} (prev token {ta[d if d>=0 else 0][0]})")
    # count further divergences & gaps at every flip position (while streams still comparable teacher-forced is invalid after flip; just note)
