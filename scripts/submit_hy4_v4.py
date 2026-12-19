#!/usr/bin/env python3
import json, subprocess, time

S = '/home/caimlas/llm-benchmarks/scripts/job_strata_hy4_strix_v2.sh'
R = '/home/caimlas/llm-benchmarks/scripts/job_strata_hy4_r9700_v2.sh'

def submit(cmd, notes, dep=None, arch='gfx1151', vram=256, mem=98304):
    body = {
        "queue": "gpu",
        "command": cmd,
        "notes": notes,
        "requirements": {
            "gpus": 1, "vram_each_mb": vram, "mem_mb": mem, "cpus": 8,
            "tags": [], "arch": arch, "allow_foreign": False,
            "max_wait_s": 604800, "stall_timeout_s": 10800,
        },
        "priority": "high",
    }
    if dep:
        body["depends_on"] = dep
    r = subprocess.run(
        ['curl', '-s', '-X', 'POST', 'http://10.9.8.72:7677/v1/jobs',
         '-H', 'Content-Type: application/json', '-d', json.dumps(body)],
        capture_output=True, text=True, timeout=10)
    return json.loads(r.stdout).get('id', r.stdout[:120])

a = submit(['bash', S, 'headon', '18271', '1'],
           'strata-hy4 iGPU head-ON v5 (ROCR/HIP env fix)')
b = submit(['bash', S, 'headoff', '18272', '1'],
           'strata-hy4 iGPU head-OFF v5', dep=a)
c = submit(['bash', R, 'headon', '18273', '0'],
           'strata-hy4 R9700 head-ON v5 (prod trap)', dep=b,
           arch='gfx1201', vram=24000, mem=131072)
d = submit(['bash', R, 'headoff', '18274', '0'],
           'strata-hy4 R9700 head-OFF v5', dep=c,
           arch='gfx1201', vram=24000, mem=131072)
print('v5 chain:', a, b, c, d)

time.sleep(30)
j = json.loads(subprocess.run(['curl', '-s', f'http://10.9.8.72:7677/v1/jobs/{a}'],
                              capture_output=True, text=True, timeout=8).stdout)
print(a, j['state'])
x = subprocess.run(
    ['ssh', '-o', 'ConnectTimeout=8', 'borg',
     'tail -3 /home/caimlas/strata-hy4-out/serve_headon.log 2>/dev/null | cut -c1-130'],
    capture_output=True, text=True, timeout=25)
print('serve tail:', x.stdout.replace('\n', ' | ')[:400])
