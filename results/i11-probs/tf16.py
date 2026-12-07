import json,sys,urllib.request
port, out = sys.argv[1], sys.argv[2]
tf = json.load(open("/home/caimlas/llm-benchmarks/results/i11-probs/teacher_forced_prompt.json"))
body = {"prompt": tf, "n_predict": 1, "temperature": 0.0, "seed": 42, "n_probs": 16, "echo": True}
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
    data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
r = json.load(urllib.request.urlopen(req, timeout=900))
json.dump(r, open(out, "w"))
print(out, "ptok:", r["tokens_evaluated"], "entries:", len(r["completion_probabilities"]))
