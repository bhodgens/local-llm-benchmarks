import json,sys,urllib.request
port, out = sys.argv[1], sys.argv[2]
# vary prefill length: word blocks of ~32 tokens each
blk = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon "
for nrep, name in ((1,"b32"),(2,"b64"),(3,"b96"),(4,"b128"),(6,"b192"),(8,"b256")):
    body = {"prompt": blk*nrep + "\nSummary:", "n_predict": 4, "temperature": 0.0, "seed": 42, "n_probs": 4}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    json.dump(r, open(f"{out}.{name}.json", "w"))
    print(name, "ptok:", r["tokens_evaluated"], repr(r["content"][:12]))
