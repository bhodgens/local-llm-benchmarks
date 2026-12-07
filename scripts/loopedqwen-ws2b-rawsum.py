import json, glob, os
for p in sorted(glob.glob("/home/caimlas/llm-benchmarks/results/ws2b-raw-*.json")):
    tag = os.path.basename(p)[len("ws2b-raw-"):-len(".json")]
    try:
        raw = open(p).read()
        d = json.loads(raw[raw.index("{"):])
    except Exception as e:
        print(f"{tag:<10} <unreadable: {e}>")
        continue
    u = d.get("usage") or {}
    print(f"{tag:<10} finish={d.get('finish_reason'):<6} ctok={u.get('completion_tokens'):<5} "
          f"content_len={d.get('content_len'):<5} fences={d.get('content_fences')} "
          f"reason_len={d.get('reasoning_len')}")
    print("   content_head:", repr((d.get("content_head") or "")[:100]))
    print("   reasoning_tail:", repr((d.get("reasoning_tail") or "")[-100:]))
