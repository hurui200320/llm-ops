# 20261204 Image upgrade b12019 -> b12973

The `full-rocm` image was refreshed from llama.cpp `b12019` (commit
`1052f7e1d62611d328ccc65d38c77cd194ee59fc`, image digest
`sha256:90a29d2e4aa18281d529ea17eb37ef57a4887d1b53bec48ee6df4703809bf75a`, local
image created 2026-10-31) to `b12973` (commit
`59b716523f1ba73be12a9f0f51eb4c072b7fa523`, image digest
`sha256:e943df16c9eb174a3f8178d361c979e9a9a7435df949a17551f47a80deba9c28`, built
2026-12-04T04:19:23Z). The range is 954 commits and spans the v1.0.0 and v1.1.0
releases. No lane configuration changed: every llama.cpp lane still references
the floating `ghcr.io/ggml-org/llama.cpp:full-rocm` tag.

## Compatibility and risk review

- All flags used by the lanes still exist at `b12973` with the same names,
  defaults and semantics (verified in `common/arg.cpp` and `common/common.h`):
  `--fit off`, `--cache-ram`, `--ctx-checkpoints`, `--checkpoint-min-step`,
  `--no-cache-idle-slots`, `--no-kv-unified`, `--chat-template-file`, `--jinja`,
  `--reasoning on --reasoning-preserve`, `--image-min/max-tokens`,
  `--load-mode dio`, `--flash-attn on`, `--parallel`, `--split-mode layer`,
  `--tensor-split`, `--main-gpu`, `--mmproj`, `-b/-ub` and `-lv 3`.
  `--defrag-thold` was removed upstream; it was never used here and was already
  disabled by default.
- The new security defaults do not affect this deployment. http(s) media URLs
  that resolve to private addresses are refused unless `--media-allow-private-urls`
  is set; clients send base64/data URIs, so the flag is not set.
  `--allow-unauthenticated-tools` only gates built-in tools and MCP, which are
  not enabled. The CORS default stays `*`, the built-in UI stays enabled, and
  GET `/props` and `/health` are unchanged.
- No lossy optimization is enabled by default. FP8 KV cache is strictly opt-in
  via `-ctk/-ctv f8_e4m3`, the MoE expert cache defaults to off
  (`--moe-cache-mib 0`), and the HIP FA/MMQ paths accumulate in F32. The policy
  in `AGENTS.md` is unaffected.
- Behavior changes that matter here: context checkpoints are reference-counted
  instead of deep copies (less RAM churn at 20 checkpoints); prompt-cache
  restores retry after idle-slot cleanup and entries survive until a restore
  succeeds; the slot scheduler was rewritten; Gemma 4 prompt processing gained
  multi-sequence pruning; and `--load-mode dio` falls back to buffered I/O on
  EIO. On gfx1100, Q4_K/Q5_K/Q6_K dense decode at 2-16 tokens now uses few-row
  WMMA MMQ (affects the 31B QAT lane; the Q8_0 lanes keep their previous
  dispatch), and maskless vision flash attention moved to the MMA kernel.
- The ROCm base image is still `rocm/dev-ubuntu-24.04:7.2.1-complete`; upstream
  now requires HIP >= 6.3. The FA/mmq template instances changed, so the first
  container start after the pull recompiles comgr entries. The existing
  `llm-ops-comgr-cache` volume handles this, at the cost of a slower first load.

## Verification on 2026-12-04

- System One latency (`openjev-q80-vision`): 200/200 valid decisions, p50
  719.05 ms at 1K and 2416.52 ms at 4K, against 779.98 / 2514.65 ms on the
  20261003 baseline. Details: `openjev/note.md`.
- Synbad (`google-gemma-4-26b-a4b-q80-vision`): 12/13 in plain and 12/13 in
  stream; the only failure is the documented harmless
  `tools/octo-list-no-optional-args` default-value behavior.
- Synbad (`google-gemma-4-31b-qat-q40-vision`): the first run left the two
  long-catalog evals incomplete — non-streaming requests exceeded the 300 s
  undici response-header timeout, and streaming `tools/crush-list-files`
  (`max_tokens: 60000`) stayed in flight 5579 s at the container's 32 GiB cap
  (memory-pressure livelock: busy CPU, continuous reclaim, no OOM). A repeat on
  the 28 GiB budget passed the plain phase 12/13 (only the known
  `tools/octo-list-no-optional-args` failure) but the streaming trigger still
  pinned the cap. At the final 26 GiB budget the complete stock run passes 12/13
  in both plain and stream (only the same octo behavior); the streaming run
  touches the 32 GiB cap briefly during the 60K-token eval (~481 MiB swap, ~4k
  reclaim events) but completes without stalling. The same evals pass on the 26B
  lane; stopping the container recovers cleanly.
- `openjev-q80-vision` is out of scope for synbad: the server answers
  `501 This model is a decision model without text generation, use /v1/systemone`.
- The synbad sweep (13 unrelated conversations in rapid succession) filled the
  31B lane's 40 GiB saved-prompt budget and pinned its container at the 32 GiB
  anonymous-memory cap (about 1.4 GiB swap, continuous reclaim, no OOM kill).
  This matches the documented budget-over-cap behavior; production lanes keep
  one conversation per slot.

## Cache budget lowered to 26 GiB

Both Gemma macros (`gemma4-26b-ctx-ckpt`, `gemma4-31b-ctx-ckpt`) were lowered
from `--cache-ram 40960` (40 GiB) to `28672` MiB (28 GiB) on the same day, after
the 31B sweep above demonstrated that a 40 GiB budget inside a 32 GiB container
can thrash into an effective livelock. A repeat of the stock synbad run on the
28 GiB setting then passed the plain phase 12/13 (only the known
`tools/octo-list-no-optional-args` failure) but still pinned the container at the
32 GiB cap during the streaming trigger (1.8 GiB swap, about 270k reclaim
events, 98% CPU), so the budget was lowered again to `26624` MiB (26 GiB),
leaving about 6 GiB of the cap for checkpoints, load staging and process
overhead. A complete stock synbad run at 26 GiB then passed 12/13 in both plain
and stream (only the known octo behavior); it still touches the 32 GiB cap
briefly during the 60K-token streaming eval (peak swap 481 MiB, about 4k reclaim
events, against about 270k at 28 GiB) but completes without stalling. Tradeoff:
a full-length 256K conversation's saved state can now exceed the pool and be
rejected ("exceeds cache size limit"), so older-history edits re-prefill sooner.
`deploy/README.md` carries the current budget table; the model notes carry the
lane-specific expectations.

## Long-context check (20261205)

- Both Gemma lanes completed the longctx sweep on `b12973` with `--cache-ram
  26624`: 8/8 reps each. 26B pp 3360.29 / 2228.94 / 1642.35 / 1236.19 t/s and
  31B pp 804.89 / 567.09 / 429.04 / 332.15 t/s at 20/40/60/85%. Decode is equal
  or slightly better than the b11312-era rows; cold prefill is 7.6-8.4% lower and
  is tracked in `TODO.md`.
- Memory behaved: the 26B peaked at 24.9 GiB and the 31B at 30.5 GiB anonymous
  memory, with zero swap and zero reclaim events across both sweeps. The 26 GiB
  budget leaves enough headroom that even the 31B's full-level states do not
  reach the container cap.

# 20270101 Pin full-rocm image to b12973

The llama.cpp lanes now pin `ghcr.io/ggml-org/llama.cpp:full-rocm-b12973`
instead of the floating `full-rocm` tag. On fedora-tuf the `full-rocm` tag
resolved to `b12973` (commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`,
digest `sha256:e943df16c9eb174a3f8178d361c979e9a9a7435df949a17551f47a80deba9c28`),
matching upstream tag `full-rocm-b12973` and the digest recorded in the
20261204 upgrade. The untagged local image `sha256:377a68b0...` is `b13024`
(commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737`, built 2026-12-06), used
only by the temporary Qwen4 35B A3B test (`notes/qwen4/35B-A3B.md` 20261207).
No lane behavior changes; the pin prevents a later floating pull from moving
the serving lanes without review.
