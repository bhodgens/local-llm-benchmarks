import json,sys,urllib.request
port, out, which = sys.argv[1], sys.argv[2], sys.argv[3]
if which == "p1":
    prompt = "def solve(n):"
else:
    base = ("The history of artificial intelligence began with the dartmouth workshop in 1956. "
        "Early programs could solve algebra problems and play checkers, but the computational limits "
        "of the era meant progress was slow. The expert systems of the 1980s brought commercial value, "
        "then the AI winters followed when expectations exceeded reality. Deep learning revived the field "
        "after 2012 when convolutional networks won image recognition benchmarks. Transformers arrived in "
        "2017 with the attention mechanism replacing recurrence entirely. Attention lets each token look at "
        "every other token in the sequence, weighted by learned compatibility scores. The cost of attention "
        "grows quadratically with sequence length, which motivated sparse patterns, sliding windows, and "
        "kernel-level tricks for efficiency. Sliding window attention restricts each token to a local span, "
        "trading long range context for linear memory. Hybrid models interleave windowed and full layers so "
        "that most computation stays local while periodic full layers restore global awareness. ")
    prompt = base*3
body = {"prompt": prompt, "n_predict": 8, "temperature": 0.0, "seed": 42, "n_probs": 5}
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
    data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
r = json.load(urllib.request.urlopen(req, timeout=900))
json.dump(r, open(out, "w"))
print(out, "ptok:", r["tokens_evaluated"], repr(r["content"][:30]))
