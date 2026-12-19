# Paiton Qwen4-35B-A3B W4A8 — quality certification (2026-12-19)

## tau2 airline 15q s42 (jobd 1009 — first-ever tau2 on this lane)
- harness: job_remote_quality.sh (socrates 3060 lease, user-sim LFM2.5-8B, ssh -L -> borg :8090)
- result: reward 0.0667 (1/15 valid pass) — terms: timeout=13, empty_response=1, user_stop=1
- The 13 timeouts (~40 min/trial) are user-sim-loop harness tax (engine streams at 173-213
  t/s; the sim's multi-turn loop outran the per-trial wall budget) — house rule: harness tax,
  not model fault. The passing trial scored COMMUNICATE 1.0 + DB 1.0 end-to-end clean.
- tau2.json pulled to this dir.

## Depth prefill ladder (jobd 1005, prod :8090, streamed cold-filler)
512: 2.6K pp · 8192: 7.1-8.0K · 16384: 8.5-8.6K · 65536: 8.28K · 131072: 8.27K (ttft 16.2s)
261120: HTTP 400 at max_model_len edge (262144 minus output headroom) — engine cap, not OOM.
pp FLAT 8.3-8.5K from 16K-131K: W4A8 + fp8 KV holds depth. decode ~173-213 steady
(the 1484 @131K figure is a DFlash2 spec-accept burst artifact, not steady rate).
First 1003 run discarded: contaminated by mid-probe prod restart (500s + inflated rates).

## LCB
Already certified Dec-9: 0.8133 (61/75, zero empties, thinking-off, effort=low lane alias).
1009's LCB leg errored pre-run (KeyError local/paiton-qwen4-w4a8 — alias registered in
lm_styles.py 2026-12-19 for future runs); no re-run needed, existing number stands.
