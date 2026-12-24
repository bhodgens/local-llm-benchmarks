import json, os, re, sys, time, urllib.request
RES = "/home/caimlas/llm-benchmarks/results/loopmatrix2"
tag = sys.argv[1]
port = int(sys.argv[2])
tries = 0
while tries < 60:
    try:
        p = os.path.join(RES, "lm-%s.proof" % tag)
        if os.path.exists(p):
            blob = open(p).read()
            if "passes=" in blob and "loop lora" in blob:
                print("READY")
                sys.exit(0)
    except Exception as e:
        print("gate-err", e)
    time.sleep(10)
    tries += 1
print("TIMEOUT")
sys.exit(1)
