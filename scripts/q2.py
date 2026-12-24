#!/usr/bin/env python3
import json, sys, re, urllib.request
def q(port):
    BASE="http://127.0.0.1:%s"%port
    body={"messages":[{"role":"user","content":"Write a Python function that reverses a list"}],
          "max_tokens":128,"seed":42,"temperature":0.0,"stream":False,"cache_prompt":False}
    req=urllib.request.Request(BASE+"/v1/chat/completions",data=json.dumps(body).encode(),
                               headers={"Content-Type":"application/json"})
    j=json.loads(urllib.request.urlopen(req,timeout=900).read())
    m=j["choices"][0]["message"]
    raw=(m.get("reasoning_content") or "")+"||"+(m.get("content") or "")
    mm=re.search(r"(.)\1{40,}",raw)
    print("PORT",port,"WALL:",mm.group(1) if mm else "NONE","at",mm.start() if mm else -1)
    print(raw[:200])
q(sys.argv[1])
