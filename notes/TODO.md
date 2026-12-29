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
+ Bench GLM with ablation alias?
  + speed, tool call, reasoning, coding
+ Qwen4 35B A3B on maya? Model: unsloth Q8_K_XL, ngram Q8_0 and kv cache f16, 512K context with vision and MTP
  + Maya 1.2.6+ clears the old blockers except KV: multi-GPU layer split (#1595), GPU pictures (#1586), an
    updated Q8_0 MTP drafter (`--mtp`, window 4) and native GSQ-RCO quants (IQ2_S/Q2_K_XL/IQ3_XXS/IQ3_S with
    the peasantsmith Q8_0 ngram table via `--ple`). The GPU 8-bit-KV default stays disqualifying
    (notes/qwen4/35B-A3B.md 20261207): the lane must pin f16 KV or verify parity first.
  + Also try https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF IQ3S with llamacpp? F16 ngram, f16 (default) kv cache with 512k context with vision and MTP, can overflow to RAM? Need test.
+ ISTA DASLab Qwen4 120B A4B (Flash)? If so, strata or maya?
  + Drop strata if it need to repack the GGUFs (like Qwen4 35B A3B)
+ Mistral 5 Nano deployed. But need to find abliterations, or testing the ablation.
  + Has ablation support but might need heretic, see https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored then find a way to pack into maya-L format. Should first test if ablation is good enough (the `:ablation` alias is wired on the lane; the quality eval, including thinking-on refusals, is still open). Bad if: 在长思考时拒绝，或者在回答前半段“假装答应但给不出实质内容”
  + Alternative: https://huggingface.co/OBLITERATUS/NemoChonk-Nano-95B-A7B-OBLITERATED-GGUF - the MXFP4 set staged on the runner at /mnt/unenc-xfs2/models/maya/nemochonk-nano-obliteratus (not deployed; decide after the ablation test)
+ Synbad, speed, tool call, reasoning and coding bench for openuncensored deepseek 1214
+ DS4 1.2.44 fresh-key first-start fault (notes/maya.md 20261228): a fresh engine build key starts with no
  `vram-late.txt` figure and can die once with `Memory access fault by GPU node-2` before self-healing (seen in
  3/4 no-late starts on 1.2.44; 1.2.40 was 0/3 clean). Candidate upstream issue report to mw00/project-maya;
  repro scripts `crash1244_tune.sh` / `crash1244_tune_1240.sh` and records are on the runner's tune tree.
+ Screen `MAYA_DS4_SLOT_PREFAULT` (opt-in since Maya 1.2.45, default off): parallel first-touch
  (`MADV_POPULATE_WRITE`, 1/2/4/8 threads) of fresh >32 MiB buffers before saving DS4 slot snapshots. Our DS
  lanes write ~11 GB of slots at QUIT, so it may shorten the drain against `MAYA_ENGINE_QUIT_S=50` /
  `docker stop -t 120`; measure QUIT time and slot-file integrity on a tune tree before touching the lanes.
