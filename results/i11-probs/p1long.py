import json,sys,urllib.request
port, out = sys.argv[1], sys.argv[2]
body = {"prompt": "def solve(n):", "n_predict": 200, "temperature": 0.0, "seed": 42, "n_probs": 4}
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
    data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
r = json.load(urllib.request.urlopen(req, timeout=900))
json.dump(r, open(out, "w"))
print(out, "tok:", r["tokens_evaluated"], "gen:", r["tokens_predicted"])
