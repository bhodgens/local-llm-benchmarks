import json,sys,urllib.request
prompt, port, out = sys.argv[1], sys.argv[2], sys.argv[3]
body = {"prompt": prompt, "n_predict": 512, "temperature": 0.0, "seed": 42,
        "n_probs": 5}
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
    data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
r = json.load(urllib.request.urlopen(req, timeout=900))
json.dump(r, open(out, "w"))
print(out, "keys:", sorted(r.keys()))
