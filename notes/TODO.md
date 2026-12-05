+ Re-test DFlash2 on the Flash-Next lanes when a later Strata engine can run it beside
  `--pipeline-windows` (or lifts its layer-split decode): on 0.2.10/0.1.56 DFlash2 alone was 16-18%
  slower decode here (notes/qwen3.8/Flash-Next.md 20261103), and the two cannot be combined.
+ Investigate the ~8% cold-prefill regression on llama.cpp `b12973` versus the
  b11312-era rows for both Gemma lanes (longctx 20261205, notes/bench.md:
  pp -7.6..-8.4%, tg flat to +3.5%). Candidates: the FA data-loading refactor
  (#32901), the K/V L2 read-order rotation (#32407), and the gemma4 pp graph
  changes (#31356/#32342); bisect with earlier tags if long-prompt latency
  matters.
+ `bench/run_synbad.sh` reports "all models passed" even when synbad exits 0
  after eval failures (observed with `openjev-q80-vision`, 0/13 and the 501
  decision-model error). Check synbad's exit-code semantics and make the wrapper
  detect failures.
+ Project Maya 1.1.84 DeepSeek prefill regression (accepted 20261128, still above target): pp 40 % 1,368.4 ->
  1,207.0, pp 85 % 1,260.0 -> 1,170.1 (means; interleaved same-hour 1.1.74 control reproduced the old
  numbers), tg and answers unchanged. Top suspect #1252 (AVX-512 prompt-rows reuse 4 -> 16 tokens; this lane
  computes ~71 % of prompt experts on the CPU lane), then #1164 (RDNA warp sums) and #1143 (ring band). Options:
  build 1.1.84 with 79bd6658 (the #1252 commit) reverted and re-run `ab84_point.sh b84 r1` against a stock
  b84 point, or report upstream with the numbers. Record: notes/maya.md 20261128. The 20261203 DS knob screen
  (P-only 8-thread lane = 16-thread pp at 52K; affinity/job scheduling neutral) leaves #1252 as the suspect:
  notes/deepseek/v41f1017.md 20261203.
+ Bench GLM with ablation alias? Also remove the derisked lane bench result
  + speed, tool call, reasoning, coding
+ Screen the Maya 1.2.0 same-bits knobs on the tune trees once the 1.2.0 image is up (nothing answer-affecting is
  in scope; `MAYA_GLM_SAME_ANSWERS` stays on): DS `MAYA_DS4_HC_MSN MAYA_DS4_KV_ONE MAYA_DS4_FIN_FOLD
  MAYA_DS4_ATTN_PF MAYA_DS4_LATE_POST MAYA_DS4_AR_POST DS4_ROUTE_WARP MAYA_DS4_X_EARLY DS4_PUB_FOLD
  DS4_ROUTER_ROWS=2`, GLM `MAYA_GLM_WIN_SCRATCH_16 MAYA_GLM_WIN_FETCH_BATCH(+_OVERLAP) MAYA_GLM_WIN_KDA_FUSED
  MAYA_GLM_CPU_PIN_1S MAYA_GLM_X3_OVERSUB`; 52K, 3 cold reps, adopt winners into the lane configs. Record:
  notes/maya.md 20261205.
+ Qwen4 35B A3B on maya? Model: unsloth Q8_K_XL, ngram Q8_0 and kv cache int8, 512K context with vision and MTP
+ ISTA DASLab Qwen4 120B A4B (Flash)? If so, strata or maya?
