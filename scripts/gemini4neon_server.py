#!/usr/bin/env python3
"""Gemini-4-Neon 5.4B (ApexLM custom arch) raw-completion server on V100.
Base model, no chat template - serves /v1/chat/completions by concatenating messages + /health."""
import torch, json, time, os
from http.server import HTTPServer, BaseHTTPRequestHandler
from transformers import AutoModelForCausalLM, AutoTokenizer

os.chdir('/home/files/llms/gemini4-neon-5b')
# Volta: flash SDPA backend lacks sm_70 kernels - force math backend.
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
tok = AutoTokenizer.from_pretrained('.', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained('.', trust_remote_code=True, dtype=torch.float16, device_map='cuda')
model.eval()
print('model loaded on cuda', flush=True)

def gen(messages, max_new=256, temp=0.0):
    text_in = "\n".join((m.get('content') or '') for m in messages if m.get('role') != 'system')
    enc = tok(text_in, add_special_tokens=True)
    # 8K ctx model: on overflow keep problem head + starter-code tail, drop the middle
    cap = 8100 - max_new
    ids_list = enc['input_ids']
    if len(ids_list) > cap:
        keep_h = int(cap * 0.7); keep_t = cap - keep_h
        enc['input_ids'] = ids_list[:keep_h] + ids_list[-keep_t:]
        if 'attention_mask' in enc:
            enc['attention_mask'] = enc['attention_mask'][:keep_h] + enc['attention_mask'][-keep_t:]
    ids = {k: torch.tensor(v).reshape(1, -1).to('cuda') for k, v in enc.items()}
    t0 = time.time()
    out = model.generate(**ids, max_new_tokens=max_new, do_sample=temp > 0, temperature=max(temp, 1e-5), pad_token_id=tok.eos_token_id)
    el = time.time() - t0
    text = tok.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=True)
    nt = out.shape[1] - ids['input_ids'].shape[1]
    return text, nt, el

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == '/health':
            b = b'{"status":"ok"}'
            self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0)); req = json.loads(self.rfile.read(n))
        msgs = req.get('messages', []); mx = req.get('max_tokens', 256); tp = req.get('temperature', 0.0)
        try:
            text, nt, el = gen(msgs, mx, tp)
            r = {'id': 'chatcmpl-%d' % int(time.time()*1000), 'object': 'chat.completion',
                 'created': int(time.time()), 'model': 'local/gemini4-neon-5b-apexlm',
                 'choices': [{'index': 0, 'message': {'role':'assistant','content':text}, 'finish_reason':'stop'}],
                 'usage': {'completion_tokens': nt}, 'gen_tps': round(nt/el, 2) if el else 0}
            code = 200
        except Exception as e:
            import traceback
            traceback.print_exc()
            r = {'error': str(e)[:300]}; code = 500
        b = json.dumps(r).encode(); self.send_response(code); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)

HTTPServer(('0.0.0.0', 18093), H).serve_forever()
