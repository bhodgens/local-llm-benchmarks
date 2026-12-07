import json

for p in ("p0", "p1"):
    d = {s: json.load(open(f"i11-probs/{p}.{s}.json")) for s in ("off", "on")}
    for s in d:
        cp = d[s]["completion_probabilities"]
        d[s]["sel"] = [(c["tid"] if "tid" in c else c.get("token"), c["top_logprobs"]) for c in cp]
    ta, tb = d["off"]["sel"], d["on"]["sel"]
    # align on token ids (cp entries: {content,logprob,bytes,token,top_logprobs})
    ids = {s: [c["token"] for c in d[s]["completion_probabilities"]] for s in d}
    n = min(len(ids["off"]), len(ids["on"]))
    first = next((i for i in range(n) if ids["off"][i] != ids["on"][i]), None)
    print(f"=== {p}: dense_len={len(ids['off'])} posmask_len={len(ids['on'])} first_divergence_at_generated_idx={first}")
    if first is None:
        print("   NO DIVERGENCE in server run (note: server vs cli streams may differ)"); continue
    # decision for generated token i happens at cp entry i (its top_logprobs are the distribution that selected token i)
    for side in ("off", "on"):
        cp = d[side]["completion_probabilities"][first]
        tops = sorted(cp["top_logprobs"], key=lambda x: -x["logprob"])
        p1, p2 = tops[0], tops[1]
        pr1, pr2 = __import__("math").exp(p1["logprob"]), __import__("math").exp(p2["logprob"])
        print(f"   {side:7s} chose={cp['token']!r}: top1={p1['token']!r} p={pr1:.6f} top2={p2['token']!r} p={pr2:.6f} p_gap={pr1-pr2:.3e} logit_gap={p1['logprob']-p2['logprob']:.3e}")
    # count flips and gaps across all positions where the two sides disagree on argmax given identical prefix (teacher-forced only valid up to first flip)
