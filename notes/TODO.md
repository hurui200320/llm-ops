+ Re-test DFlash2 on the Flash-Next lanes when a later Strata engine can run it beside
  `--pipeline-windows` (or lifts its layer-split decode): on 0.2.10/0.1.56 DFlash2 alone was 16-18%
  slower decode here (notes/qwen3.8/Flash-Next.md 20261103), and the two cannot be combined.
+ Inkling 2 small? AA score 31, while deepseek v41f 1017 score 32, model cap ranked at 97, where the only model ranked after it is qwen3.8 fn, which is 106. Vision might be the best, better than Gemma 4 and Qwen3.8 Flash Next, good for reading comics and focus on details. Need test.
+ Upgrade llamacpp
+ Project Maya 1.1.84 DeepSeek prefill regression (accepted 20261128, still above target): pp 40 % 1,368.4 ->
  1,207.0, pp 85 % 1,260.0 -> 1,170.1 (means; interleaved same-hour 1.1.74 control reproduced the old
  numbers), tg and answers unchanged. Top suspect #1252 (AVX-512 prompt-rows reuse 4 -> 16 tokens; this lane
  computes ~71 % of prompt experts on the CPU lane), then #1164 (RDNA warp sums) and #1143 (ring band). Options:
  build 1.1.84 with 79bd6658 (the #1252 commit) reverted and re-run `ab84_point.sh b84 r1` against a stock
  b84 point, or report upstream with the numbers. Record: notes/maya.md 20261128.
+ Bench GLM with ablation alias? Also remove the derisked lane bench result
  + speed, tool call, reasoning, coding
+ Maya 1.1.92 DS knobs to screen (all opt-in, default off, on the DS tune tree; all landed in 1.1.86):
  `DS4_ROUTER_ROWS=2` (#1140): a decode window's router-gate GEMV (up to 16 tokens) on the one-token kernel, prompt
  chunks keep the rows kernel; same bits; upstream faster verify rounds on RTX 3090s - screen tg 40/85 %.
  `DS4_EG_LATE=1` (#1030): a one-chunk prompt's layers start before its Engram rows are all read; same bits -
  adopt only if short requests gain and long-prompt pp does not regress (user criterion 20261203).
  `MAYA_DS4_CPU_LANE_CPUS` (#953): ordered worker affinity for one CPU-lane part, arithmetic unchanged - try a
  P-core-only ordering on the 13700K (8P+8E) vs natural order; the lane computes ~71 % of prompt experts on the CPU
  lane, so this may also inform the 1.1.84 prefill regression above. `MAYA_DS4_LANE_JOBS` (#1336): opt-in smaller
  CPU-lane jobs - screen pp. GLM lane has nothing worth screening: the only candidate (MAYA_GLM_WARM_PROMPT's
  first-request warm-up) is not worth the bench time, and MAYA_GLM_DISK_READERS stays off (DRAM-cached 980 PRO;
  upstream's win case is a DRAM-less NV3, it measured -15 % on a DRAM-cached PM981a, and our 20261109 fresh-980-PRO
  read path was engine-bound, notes/glm/5.3-flash.md) (user decisions 20261203).
