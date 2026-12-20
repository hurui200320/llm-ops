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
  notes/deepseek/v41f1017.md 20261203. 1.2.0 adds a small further pp 85 % dip against a same-hour 1.1.92
  control (1,143.8 vs 1,176.5 t/s, -2.8 %; pp 40 % -1.3 %), notes/maya.md 20261206 - re-check with 2-3 reps
  before chasing. Re-measured 20261212 on 1.2.12 with 2 reps: pp 85 % 1,182.9 vs 1,143.8 (+3.4 %; the
  pre-regression point is 1,260.0), pp 40 % 1,298.3 vs 1,282.9 (+1.2 %), tg 26.35/25.90 inside the +-3 %
  spread. The default CPU flow (#1505/#1506) and the AVX-512 VNNI/VBMI rows (#1558) recovered part of the gap;
  ~6 % remains at 85 %. Record: notes/maya.md 20261212. Re-measured 20261216 on 1.2.19 (2 runs x 2 reps a level,
  pooled): pp 85 % 1,190.35 (+0.6 % vs 1,182.9; still ~5.5 % under the 1,260.0 point), pp 40 % 1,306.7 (+0.65 %),
  tg 27.6 / 26.9 (+4.8 % / +3.9 %; the RAM store now holds 4,179 experts in 8 size classes vs 3,512). The gap
  stays open. Record: notes/maya.md 20261216.
+ Bench GLM with ablation alias? Also remove the derisked lane bench result
  + speed, tool call, reasoning, coding
+ Qwen4 35B A3B on maya? Model: unsloth Q8_K_XL, ngram Q8_0 and kv cache f16, 512K context with vision and MTP
  + Maya 1.2.6+ clears the old blockers except KV: multi-GPU layer split (#1595), GPU pictures (#1586), an
    updated Q8_0 MTP drafter (`--mtp`, window 4) and native GSQ-RCO quants (IQ2_S/Q2_K_XL/IQ3_XXS/IQ3_S with
    the peasantsmith Q8_0 ngram table via `--ple`). The GPU 8-bit-KV default stays disqualifying
    (notes/qwen4/35B-A3B.md 20261207): the lane must pin f16 KV or verify parity first.
  + Also try https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF IQ3S with llamacpp? F16 ngram, f16 (default) kv cache with 512k context with vision and MTP, can overflow to RAM? Need test.
+ ISTA DASLab Qwen4 120B A4B (Flash)? If so, strata or maya?
  + Drop strata if it need to repack the GGUFs (like Qwen4 35B A3B)
+ ISTA DASLab dsv41f 1214 and sc117 or abiray's abliterated quant? Should be identical to 1017, just different weight
  + Or maybe build our own version if we can replicate ISTA DASLab's official setup (especially the corpus)
+ Mistral 5 Nano? Maya-L is the original MXFP4 release. No need to wait ISTA DASLab. But need to find abliterations, or testing the ablation.
  + This model has a max 1540px image size limit from the model config json. Project maya supports this. This means the model can never read native 4k images. And small text like manga conversation might not be as good as qwen3.8 fn. So this won't replace Qwen3.8 FN and Qwen4 Flash.
  + Model card said it support FP8 kv cache, but project maya use f16 as default.
+ Remove `openjev-q80-vision`?
