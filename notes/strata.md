# 20261020–20261024 Initial Strata deployment, llama-swap wiring, and template override (v0.2.0-beta → v0.2.4.2)

Strata ([`Niko1221/Strata`](https://github.com/Niko1221/Strata)) serves Qwen3.8-Flash-Next (`IQ3_S` GGUF) on our
2× RX 7900 XTX pair (`gfx1100`, 24 GB each; GPU1 behind the Z790 PCH at x4; 62 GiB host RAM, Gen4 NVMe). Multi-GPU
mode uses a layer split with pinned host RAM hand-off (no RCCL); the container bundles the engine, picture reader,
RDNA3 ROCm runtime (`gfx1100`/`1101`/`1102`), and Terminal (Python 3.12 + GGUF tools).

- **Bring-up and container mechanics (`20261020`, `v0.2.0-beta` → `0.2.1`)**:
  - Reference the engine as `component:strata-engine`, never by its
    `/opt/strata/components/engine/<ver>-linux-x86_64-hip-rx7900` path.
  - Pass `kv=` inside `STRATA_SET`, never `KV=`: changing `KV=` triggers a setup rewrite of the install record
    (and pre-0.2.5 rejected `KV=fp16`).
  - Set `PARALLEL=1` explicitly for a single-request lane (unset defaults to `--batch 3` on 24 GB cards and
    disables `--pipeline-windows`).
  - Never pass `--slot-save-path`: it is a `strata serve` option (rejected by `STRATA_SET`), and the engine refuses
    session files with `--layer-split`; use `--conversation-cache-*` instead.
  - Set `STRATA_HIPBLASLT_TABLE=on` as a **container env var** (`-e`), not inside `STRATA_SET` (which forwards only
    to the engine and silently does nothing). Verify `prefill gemm: hipBLASLt tuning enabled (26 rows, gfx1100,
    version 100200)` in start logs.
  - Pass numeric host GIDs (`--group-add 39 --group-add 105` on fedora-tuf; the image has no `render` group and maps
    `video` to 44). Set no `--memory` cap (the engine plans from `/proc/meminfo`; control via
    `resident-budget-gib=28`) and `--stop-timeout 120`.
- **llama-swap wiring and SC117 lane (`20261021`, `0.2.2`)**:
  - Wired behind host llama-swap (`deploy/llama-swap.config.yaml`, macro `docker-server-strata-rocm`) on the bridge
    network using `deploy/strata/entrypoint-local.sh` (`--no-api-key` and warning suppression); the proxy sets
    `healthCheckTimeout: 600`, `concurrencyLimit: 20`, `checkEndpoint: /health`, and explicit `capabilities`
    (`disableAuto: true` because Strata omits `owned_by`).
  - Host layout under `/mnt/unenc-xfs/`: flat GGUFs + co-located `mmproj` + `.sha256` sidecars in `/models`
    (`ISTA-DASLab-Flash-Next/` 84.53 GB; `sc117-Flash-Next-uncensored/` 88.91 GB; a missing `mmproj` triggers a
    ~907 MB download into `/data`) and per-lane `/data` trees (`strata/<lane>/`, ~7.9 GB each for `packs/iq3_s` and
    `mtp/rt`). SC117 requires its own `/data` tree and pack because 144 transplanted tensors changed 95 types to
    Q8_0 and shifted 1,214/1,223 offsets; its `mmproj` (sha256 `2e788f8c…`) differs from ISTA's (`b1a82259…`) only
    in a 64-byte header.
  - Adopted initial tuned `STRATA_SET` (`kv=fp16 vram-reserve-mib=1536 vram-reserve-later-mib=768
    resident-budget-gib=28 prompt-cache-spread=on conversation-cache-mib=8192 conversation-cache-slots=4
    pipeline-windows=2 layer-split=26 trim-stage-weights=on spec-min-p=0.7 STRATA_SCORES_THREAD=1`, raised to 8
    slots on `0.2.3`; tuning record: [`notes/qwen3.8/Flash-Next.md`](qwen3.8/Flash-Next.md)).
- **Chat template override and own CI image (`20261024`, `0.2.4.2`)**:
  - Added `CHAT_TEMPLATE_PATH` handling to `entrypoint-local.sh`, which compares `/templates/...` against every
    pack's `tokenizer/chat_template.jinja` and overwrites on diff because Strata has no `--chat-template-file`.
  - Upstream stopped publishing Docker images after `0.2.3`, so `.github/workflows/strata-image.yml` was restored to
    assemble our `ghcr.io/hurui200320/llm-ops-strata` image from the signed feed.

# 20261025–20261104 DeepSeek-V4.1-Flash on strata-dsv41 (bring-up to retirement)

DeepSeek-V4.1-Flash (`IQ2_XXS`, 2.00 bpw) ran temporarily on our custom gfx110x `strata-dsv41` build
(`build-dsv41.sh`) before moving to Project Maya ([`notes/deepseek/v41f1017.md`](deepseek/v41f1017.md)):

- **`20261025`–`20261026` (`0.2.4.2`–`0.2.6`)**: Added `STRATA_DSV41_EXE` discovery to `entrypoint-local.sh`; ran
  256K context with `ssd-cache=36 reserve-mib=896` (auto layer split `[0,20]`/`[21,39]+head`, DSpark auto-unloaded)
  and enabled `STRATA_DS4_HIPK=1` in `0.2.5` (+18.7% pp). Note that llama-swap allocates `${PORT}` in sorted
  model-ID order.
- **`20261028` (`0.2.7`)**: Upstream added keyless DNS-rebinding `Host` checks returning `403` behind llama-swap,
  fixed permanently across all Strata lanes with `-e STRATA_ALLOWED_HOSTS=fedora-tuf`. Enabled in-engine DS vision
  (`DS4_VISION_TOKENS=1140` = 10,240-patch softmax cap, 1764×1008 on 4K vs 1680×966 at default 1024) and promoted DS
  to `512k` context.
- **`20261031` (`0.2.9`, `0.1.55`)**: Switched to ISTA-DASLab's republished 6-shard `deepseek41` GGUF layout (5
  backbone shards + in-place converted Engram sha256 `3dac4c54…`).
- **`20261104` (Retired from Strata)**: Project Maya (`maya-ds4`) beat `strata-dsv41` on every axis
  ([`notes/maya.md`](maya.md) 20261104). Removed `include_dsv41` and all CMake/TheRock/`build-dsv41.sh` steps from
  `.github/workflows/strata-image.yml`, stripped `STRATA_DSV41_EXE` and `DS4_VISION_TOKENS` from
  `entrypoint-local.sh` (7 → 5 fork changes), moved shards to `/mnt/unenc-xfs/models/maya/`, and deleted
  `/mnt/unenc-xfs/strata/ISTA-DASLab-dsv41f1017` (~10.4 GiB freed). Upstream removed `strata-dsv41` sources in
  `0.2.14`.

# 20261027 Qwen vision token budget (1024–8192)

Setup writes Qwen's picture-reader budget into `/data/install/strata-iq3_s.json` under `"vision"` (defaults 1024 GPU
/ 300 CPU; `#3690`) with no launch-flag override. Added `VISION_TOKENS` / `VISION_MIN_TOKENS` patching to
`entrypoint-local.sh`, forwarded to the reader as `--max-tokens` / `--min-tokens`. Both Qwen lanes set
`VISION_TOKENS=8192` and `VISION_MIN_TOKENS=1024` (patch 16 × merge 2 = 1 token per 1,024 px, 32-px aligned: 1080p ≈
2,025, 4K 3840×2160 = 8,160; reader warm-up at 2048×2048 moved to 4,096 tok) and raised `vram-reserve-later-mib`
from `768` to `1024`.

# 20261030–20261119 Qwen upgrade history (v0.2.8 → v0.2.16)

| Date | Release / Engine | Key changes affecting this host | Vanilla 262K longctx (60% / 85% pp & tg) |
| --- | --- | --- | --- |
| 20261030 | `0.2.8` / `0.1.54` | 16-row HIP verify windows (`STRATA_WINDOW_MAX_T=auto`), `tool_call_recovery` on, `#4211` split deadlock fix, `#4474`/`#4518` reserve/PLE fixes | Spot passed ([`Flash-Next.md`](qwen3.8/Flash-Next.md)) |
| 20261103 | `0.2.10` / `0.1.56` | DFlash2 Auto on gfx1100 (tested and reverted to MTP, below); serve/tool fixes `#4677`, `#4590`, `#4701`, `#4846` | MTP `1,993/65.0` & `2,119/64.3`; DFlash2 `2,101/54.8` & `2,171/52.7` |
| 20261106 | `0.2.11` / `0.1.57` | `arg_layers.py` launch precedence (flags no longer sticky in `extra`); serve/parser fixes `#3961`, `#4271` (60 s stalled-client timeout), `#2518`, `#5040` | Parity ([`Flash-Next.md`](qwen3.8/Flash-Next.md) 20261106) |
| 20261108 | `0.2.12` / `0.1.58` | Tool-parser fixes (`#5409`, `#5276`, `#5281`, `#4828`, `#4622`), `#5149` 2-AMD-GPU `--pipeline-windows 2` first-request hang fix; HF `{% generation %}` template fix | `2,080.2/66.4` & `2,161.3/64.2` (neutral) |
| 20261110 | `0.2.13` / `0.1.59` | Template-selected tool parser (`serve/toolformat.py`), engine-side hipBLASLt discovery (`src/prefill/gemm.cu`), `#5327` Linux file-cache arena credit | `2,100.9/66.9` & `2,185.9/64.9` (neutral) |
| 20261116 | `0.2.14.1`–`0.2.15` / `0.1.60` | Fused prompt expert kernels (no llama.cpp MMQ), default dense-weight split trim (`#4522`/`#4549`), equal prompt cuts (≥5,400/6,144 tok), dropped `llama.cpp` for `strata-gguf-py`; `0.2.15` added `#5979` bool tool args & `#6055` `503 server_draining` | `2,529.2/66.7` & `2,710.0/65.6` (`--out-pct 10` baseline) |
| 20261119 | `0.2.16` / `0.1.62` | Full rewrite: Strata's own engine & vision tower (`strata-vision`, no ggml/llama.cpp kernels); repo reorg (`engine/ app/ terminal/ tools/`); bundled `libatomic.so.1`; upstream `DRAFTING` env (fork down to 4 changes); `#6032` parser round; foreign-Origin check (`STRATA_ALLOWED_HOSTS`) | `2,592.9/66.9` & `2,660.7/64.2` (neutral) |

Enduring operational findings from this stretch:

- **DFlash2 vs MTP (`20261103`)**: DFlash2 refuses to run beside `--pipeline-windows 2`. Tested standalone
  (`DRAFTING=dflash2`), decode was **16–18% slower** than MTP (`54.8/52.7` vs `65.0/64.3` tg, acceptance `0.42–0.44`
  vs `0.65`). Both lanes pin `DRAFTING=mtp` with `pipeline-windows=2 spec-min-p=0.7`; re-test is tracked in
  [`notes/TODO.md`](TODO.md).
- **HF chat template `{% generation %}` incident (`20261108`)**: Upstream HF's Qwen3.8 template added
  `{% generation %}`/`{% endgeneration %}` training masks, causing Strata's plain Jinja parser to exit 1
  (`TemplateSyntaxError`). `templates/fetch-templates.sh` strips those lines into
  `templates/qwen3.8/Flash-Next-chat-template-fixed.jinja`; always point `CHAT_TEMPLATE_PATH` at `-fixed.jinja`.
- **Sticky preset `extra` for env keys (`20261030` / `20261106`)**: `0.2.11`'s `arg_layers.py` fixed flag
  persistence so `STRATA_SET` flags are explicit per launch, but uppercase `STRATA_*` env keys passed via
  `STRATA_SET` still accumulate in `<data>/config/strata/launch-presets/docker.json` → `extra` until removed
  manually (confirmed again on `0.2.22`).
- **Closed tuning TODOs (`20261116`)**: `STRATA_PF_P1A` is hard-gated on `gfx1151` and alters outputs;
  `"draft_costs": true` is Metal-only. Both were dropped.
- **Entrypoint fork scope (`20261119`)**: Reduced to four changes (`--no-api-key`, keyless warning suppression,
  `CHAT_TEMPLATE_PATH` swap, and `VISION_TOKENS`/`VISION_MIN_TOKENS` patching) after upstream `0.2.16` adopted
  `DRAFTING` forwarding.

# 20261121 Upgrade to 0.2.17 (engine 0.1.63)

- **Build and engine**: Upstream `tools/docker/build.sh` fixed `engine/third_party/strata-gguf-py` staging, retiring
  our workflow's `--ctx` pre-stage (plain upstream build). Added `#6149` (explicit `--layer-split` +
  `--trim-stage-weights` no longer frees and reloads CUDA0's dense projections), `#4866` Linux NUMA guard,
  `STRATA_POOL_DEP` default-on, and tool-parser fixes `#5883` (multi-line values containing
  `</parameter>`/`</function>` stay intact) and `#4754` (`.5`/`+10` numeric args).
- **`:npt` finding**: Verified `preserve_thinking` in `chat_template_kwargs` is **silently dropped** by Strata's
  OpenAI request path (`serve/frontend.py` forwards only `enable_thinking` and `reasoning_effort`).
- **Verification and watchdog note**: Passed 13/13 API gates on both lanes (`#5883` and `#4754` live-verified;
  vanilla `15,933` slots, SC117 `15,854`), with neutral 262K longctx speed (60% `2,574.0/66.15`, 85%
  `2,674.4/65.25`, accept `0.68`). The first calibration prefill after a fresh start hit one 60 s watchdog stall
  (`#267` lost GPU event at layer 26), which self-healed on auto-restart and did not recur across two targeted
  repros or later releases.

# 20261122 Upgrade to 0.2.19 (engine 0.1.65): RDNA3 default-on suites

- **RDNA3 speed round**: Enabled two default-on discrete RDNA3 switch suites (`gfx11_extra.hpp`: 24 exact + 11
  KL-validated matrix-core switches), `HC-Q8` default-on (`STRATA_HC_Q8=0` reverts to BF16), `PcieAuto`
  (`pcie_frac 0.15/0.19`), packed MTP draft head (`+212.9 MiB`), resident-RAM adaptive-swap CPU pool, and
  llama.cpp-style pinning of Claude Code's `x-anthropic-billing-header` for prompt-cache reuse past 16K. DFlash2
  still refuses beside `--pipeline-windows`.
- **Speed win (262K, `--out-pct 10`, vanilla)**: 60% pp **2,903.4** / tg **74.20**, 85% pp **3,010.3** / tg
  **71.35** (accept `0.689`), gaining **+12.8%/+12.6% pp and +12.2%/+9.4% tg** over `0.2.17` with zero `STRATA_SET`
  changes ([`qwen3.8/Flash-Next.md`](qwen3.8/Flash-Next.md) 20261122). Placement: vanilla `15,301` slots (23.16 GiB
  RAM copy), SC117 `15,278`.
- **Bench-infra notes**: llama-swap does not enforce GPU exclusivity between two Strata lanes (stop the other lane
  before benchmarking to avoid VRAM-starved 502s), and workstation shells exporting `http_proxy=127.0.0.1:2080`
  return 502 on LAN hostnames (run host benches on `fedora-tuf` directly against `127.0.0.1:8080`).

# 20261127 Upgrade to 0.2.22 (engine 0.1.69): strict model names and lend-reserve A/B

- **Breaking change (`#6621`, strict model names)**: `serve/server.py check_model()` now returns
  `404 model_not_found` when a catalog-like model name does not match the loaded pack (`qwen3.8-flash-next-iq3_s` on
  both vanilla and SC117). Fixed by adding `useModelName: qwen3.8-flash-next-iq3_s` to both llama-swap entries while
  keeping the public aliases (`…-iq3s`, `…-sc117-iq3s`).
- **Engine changes (skipped `0.2.20`–`0.2.21.1`)**: `#6776` Qwen prompt norm-order accuracy fix, `#7070` restored
  model-card sampling under `--mtp`, `#7060` 2 h READY wait, and `#7044` auto conversation-cache sizing (overridden
  by our explicit `8192`). The RDNA Wave32 WMMA/DP4A round has partial IQ3_S coverage only.
- **`STRATA_SPLIT_LEND_RESERVE` A/B (`#7089`)**: Tested `0` vs default on vanilla 262K (`--out-pct 10`, 2 reps):
  `2,902.5/74.55` and `3,003.4/72.50` vs default `2,923.2/74.20` and `3,017.1/72.30` (within ±0.7% noise). All 2,856
  lend slots are already RAM-backed on our 62 GiB host, so fill order does not change residency; kept default.
  Re-confirmed that removing an uppercase `STRATA_*` env key also requires deleting it from
  `launch-presets/docker.json` → `extra`.
- **Verification**: Passed 10/10 gates on both lanes (`useModelName` verified, stop 3.48 s), with neutral speed vs
  `0.2.19`; `:npt` remained silently dropped.

# 20261203 Upgrade to 0.2.24 (engine 0.1.72)

- **Changes (skipped `0.2.23`)**: Engine jump `0.1.69 → 0.1.72` adding `#7245` crash attribution, `#7075` 4-row CPU
  expert dot (`STRATA_DOT_X4=0` reverts), and a clean-room x86 CPU dot provenance rewrite.
  `tools/packaging/package_terminal.py` now prunes `serve/test_*.py` and fixtures from the image (mount the upstream
  `terminal/` tests and fixtures to run the serve suite).
- **Verification and speed**: Passed 10/10 gates on both lanes (`n_ctx 524288` after `kv=int8` + 512K cutover) and
  256/256 focused parser/tool tests. Vanilla 262K spot: 60% **2,895.9 / 74.80**, 85% **3,342.6 / 70.85** (+10.8% 85%
  pp vs `0.2.22`, decode within ±2%).

# 20261205 Upgrade to 0.2.28 (Control 0.1.75.0, Qwen engine 0.1.73), `:npt` removal, and `q4-lite` rebuild

## Active pins (`0.2.28`, current deployed image)

- **Image**: `ghcr.io/hurui200320/llm-ops-strata:0.2.28-rocm-gfx110x`
  - Final digest (with `q4-lite` staged, CI run `47516957669`):
    `sha256:b63051a9eff6c3c60ed51ef142e641f75d89fc5decc1e3b0a265789f13390b9b`
  - Pre-shape digest (CI run `47502884052`, repo commit `05f4a258`):
    `sha256:9929c6530bc720b2c0c7bae62e8edde284717f4624e2a460c849a9ad2d52130b`
- **Terminal and Control**: upstream tag `v0.2.28`, commit `e654c31512de7dce66cd767c210ffb28d8e26fb9`, Control
  `0.1.75.0`, signed feed sequence `147`.
- **Qwen engine**: `strata-engine-0.1.73-linux-x86_64-hip-rx7900.tar.gz` (from `v0.2.25` via feed, 277,724,395 B,
  sha256 `710a34c2…`, manifest `772f9afd…`, `build_id 5fc48465d8f7+rocm`, 594 files, 1,166,784,925 B installed).
- **Shape engine**: `strata-q4-lite` `0.1.74.1` (shape `q4_lite`, archs `gfx1100/1101/1102`, manifest
  `6dd2c20048877b94a07d581fabc3505683b9679670327dd9ab4b5b1e85a1fb93`), staged via `--shape-engine` and gated by
  `Q4LITE_VERSION` in the workflow.
- **hipBLASLt table**: `tuning/gfx1100-hipblaslt-100200.txt`, sha256
  `1bb8cd2e232ce1dec5dc0f303e5bd3b32abd9444330a4428a995ad4db8fb97be` (845 B, 26 rows, version `100200`, TheRock
  `7.10.0a20251120`), unchanged since `0.2.7`.
- **Entrypoint**: upstream `tools/docker/entrypoint.sh` sha256 `2ffd5b5e…` (added Qwen4 `LOOP` env and
  `DRAFTING auto` doc note); the fork carries its 4 changes on top (`deploy/strata/entrypoint-local.sh`).

## Rollout, verification, and `q4-lite` rebuild

- **Delta**: `0.2.27`–`0.2.28` are downloads/UX rounds; the Qwen engine delta is `0.1.72 → 0.1.73` (diagnostics
  only). Post-0.1.73 kernel work in source stays dormant until the next engine package cut.
- **Placement and gates**: One warm setup pass per lane (`0.1.72` → `0.1.73`, packs/MTP reused, vision `8192/1024`
  re-applied, warm starts ~50 s). Vanilla placed `7,829 + 6,994 = 14,823` slots (RAM copy 24.05 GiB, lend 2,847, MTP
  1,348 MiB + 212.9 MiB packed head, 1,762/1,124 MiB free); SC117 placed `7,776 + 6,994 = 14,770` slots (RAM copy
  24.22 GiB); the hipBLASLt table and both gfx11 default suites stayed active with zero GPU-pause or watchdog lines
  and 3.0 s / 2.6 s graceful stops. Both lanes passed 10/10 llama-swap gates and 274/274 focused parser/tool tests
  (mounted upstream `v0.2.28` suite).
- **Longctx spot (262K, `--out-pct 10`, 60/85%, 2 reps, vanilla)**: 60% pp **3,221.7** / tg **73.35**, 85% pp
  **3,299.1** / tg **71.95** (accept `0.682/0.691`), neutral against `0.2.24` (`2,895.9/74.80`, `3,342.6/70.85`).
- **`q4-lite` rebuild check**: Rebuilt with `strata-q4-lite` `0.1.74.1` for the Qwen4-35B-A3B bring-up (setup routes
  `qwen4-35b-a3b` to `component:strata-q4-lite`; deployment, placement, and three upstream workarounds are recorded
  in [`notes/qwen4/35B-A3B.md`](qwen4/35B-A3B.md) 20261205). The Flash-Next regression check on the rebuilt digest
  passed (vanilla: pp 203, tg 69, MTP 14/18).

## Drop the `:npt` alias

Removed the unused `<model-id>:npt` alias (`chat_template_kwargs: {preserve_thinking: false}`) from all four lanes:
both llama.cpp Gemma 4 lanes (where it worked via `--reasoning-preserve` override) and both Strata Flash-Next lanes
(where `preserve_thinking` was already silently dropped by Strata's OpenAI path). Removed the per-lane `filters`
blocks from `deploy/llama-swap.config.yaml` and cleaned up README references; GLM's `:ablation` alias stays.
