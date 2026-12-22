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
+ Mistral 5 Nano deployed. But need to find abliterations, or testing the ablation.
  + This model has a max 1540px image size limit from the model config json. This means the model can never read native 4k images. And small text like manga conversation might not be as good as qwen3.8 fn. So this won't replace Qwen3.8 FN and Qwen4 Flash.
  + Worth testing based on reddit user feedback. Won't be a vision beast but other part should be pretty good.
  + Model card said it support FP8 kv cache, but project maya use f16 as default.
  + Has ablation support but might need heretic, see https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored then find a way to pack into maya-L format. Should first test if ablation is good enough (the `:ablation` alias is wired on the lane; the quality eval, including thinking-on refusals, is still open). Bad if: 在长思考时拒绝，或者在回答前半段“假装答应但给不出实质内容”
  + Alternative: https://huggingface.co/OBLITERATUS/NemoChonk-Nano-95B-A7B-OBLITERATED-GGUF - the MXFP4 set staged on the runner at /mnt/unenc-xfs2/models/maya/nemochonk-nano-obliteratus (not deployed; decide after the ablation test)
