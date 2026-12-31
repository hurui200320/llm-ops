# 20261104 Project Maya on gfx1100: image architecture and DeepSeek switch (v1.1.52 → v1.1.53)

Project Maya ([`mw00/project-maya`](https://github.com/mw00/project-maya)) is a Strata sibling (`maya.py`
installer/dashboard plus C++ HIP engines `maya` for GLM, `maya-ds4` for DeepSeek, and later `maya-qwen4moe`) serving
our 2× RX 7900 XTX pair (`gfx1100`, 24 GB each; GPU1 behind the Z790 PCH at x4; 62 GiB RAM). Because upstream ships
no Docker image, `deploy/maya/Dockerfile` compiles the engines once and writes the `MAYA-BUILD.json` stamps
(`deploy/maya/stamps.py`) so first start skips compilation.

- **Permanent build and image invariants**:
  - **Base and pins**: `docker.io/rocm/dev-ubuntu-24.04:7.2.1-complete`
    (`sha256:3db551c4e1229aac1857ac44fcb6141bb749f41348eb572452f11279153c13c3`), `llama.cpp`
    `3cf03257f219afbe7334045ff7c6a06ac68c627d`, `gfx1100-glm-hipblaslt-100202.txt`, and session ABI `engine=0.1.27`.
    The full ROCm dev image is required because `check_hip_pc()` checks `hipcc` ≥ 7.0, ROCm clang, and `libhipblas`
    on every start.
  - **AVX2 portability fix (`-DSTRATA_PORTABLE=ON`, renamed `-DMAYA_PORTABLE=ON` in `1.1.75`)**: The first CI build
    died with exit 132 (`SIGILL`) in `ggml_cpu_init` on our AVX2-only i7-13700K because `ggml-cpu` baked in the
    GitHub Actions Xeon runner's AVX-512 ISA. Both `CMakeCache.txt` files assert `GGML_NATIVE=OFF` and
    AVX2/FMA/F16C/BMI2 enabled.
  - **`/entrypoint.sh`**: Serves the newest `/data/config/maya-*-hip.json`; supports `SETUP=1`, `PACK_BUILD=1`,
    `CONFIG_SRC` (copies repo config JSONs into `/data/config`, logging diffs), and `DS4_VISION_TOKENS=1140`
    (rewrites `vision.max_image_tokens` in `ds4.txt` to the tower's 10,240-patch softmax cap: 1764×1008 on 4K vs
    1680×966 at default 1024).
- **DeepSeek pack, Strata A/B, and `v1.1.53` bump**:
  - Packed ISTA-DASLab's 6-shard 2.00 bpw (`deepseek41`) set in place; read-only shards mount at `/data/model`
    inside writable `/data` so `tensors.txt`'s relative `../vision/vision.bin` resolves.
  - 512K A/B (`v1.1.52`, `--ssd-cache 36 --reserve-mib 900`, `--suffix-draft 0` + `DS4_INDEX_TC=1`) beat Strata
    `0.1.56` by **+13.7% pp / +27% tg at 40%** (`725.1/24.8` vs `637.5/19.5`) and **+23.9% pp / +40% tg at 85%**
    (`704.7/25.4` vs `568.9/18.2`), with 19–25 s cold load (vs ~41 s) and 0.9 s stop. Switched `dsv41f1017-iq2xxs`
    to Maya, retired `strata-dsv41` ([`notes/strata.md`](strata.md) 20261104;
    [`notes/deepseek/v41f1017.md`](deepseek/v41f1017.md) 20261104), and bumped to `v1.1.53` the same day (6/6
    gates).

# 20261105 DeepSeek tuning/slots and GLM-5.3-Flash bring-up

- **DeepSeek tuning, slots, and per-lane config folders**: Tuned `maya-ds4` (`--reserve-mib 1664`,
  `DS4_CHUNK_GFX11=16384`, `DS4_RING_MB=128`, `DS4_HC_STREAM=1 DS4_HC_MIX_SPLIT=2 DS4_ROUTE_FUSE=1`,
  `DS4_SPLIT=18,22`) to **1,323.3 pp / 26.7 tg at 40% and 1,169.2 pp / 27.1 tg at 85%** of 512K (4,559 VRAM experts;
  [`notes/deepseek/v41f1017.md`](deepseek/v41f1017.md) 20261105). Enabled RAM+disk conversation slots
  (`MAYA_DS4_SLOT_KEEP=1`, cap 8, 6 GB RAM / 16 GB disk; `docker stop -t 120` covers `MAYA_ENGINE_QUIT_S=50`) and
  isolated configs into per-lane folders (`/repo-configs-ds4`, `/repo-configs-glm`).
- **GLM-5.3-Flash bring-up (`Maya-M-Derisked`, 3 shards = 116.0 GB)**: Because `glm_model.cu` opens
  `<pack>/../<shard>.gguf` and setup needs writable `--gguf-dir`, each shard mounts read-only per file at
  `/data/<shard>.gguf` beside writable `/data/pack` (`--gpus 0,1` is mandatory at setup or the config writes
  `"gpu": [0]`). Tuned (`1200/650` reserves, `--prefill 16384`, `MAYA_GLM_PREFILL_MB=6144`,
  `MAYA_GLM_MLA_ATTN2=h64lvc`, `MAYA_GLM_DSA_SCORE2=rl2b4`, `--kv int8`, `MAYA_GLM_RAM_GB=36`, disk slots 4/16 GB)
  from `748/740` pp and `16.9/15.8` tg to **897/933 pp and 18.3/19.3 tg** ([`notes/glm/5.3-flash.md`](glm/5.3-flash.md)
  20261105/20261106).

# 20261106 Maya 1.1.55, GLM 4K picture budget (`VISION_FOOTPRINT_MB=4711`), and vanilla Maya-M lane

- **`v1.1.55`**: Enabled new DS4 defaults (`DS4_AI_RUN=1`, `MAYA_DS4_SPEC_HEAD=1`, `DS4_INDEX_TC=1`), GLM `int8` KV
  default, OpenAI Responses API (`#726`), and version-independent slot identity. Interleaved 512K A/B vs `1.1.53`:
  DS `1,333/26.8` (40%) and `1,168/27.7` (85%, **+3.6% pp**); GLM `901/19.4` (40%) and `935/20.0` (85%, parity).
- **GLM 4K picture budget and lend pin**: GLM's tower uses patch-14 × merge-2 (784 px/token), requiring **10,549
  tokens** for 3840×2160 (`vision.max_tokens=12288`; auto-fit picked 4096 and downscaled 4K). Because
  `maya-vision --measure` warms up with a fixed 2048×2048 image (5,329 tok, 3.40 GB lend), a real 4K image peaked
  ~755 MiB higher and dropped monitor free VRAM to **35 MiB**. Fixed in `deploy/maya/entrypoint.sh` via
  `VISION_FOOTPRINT_MB=4711`, which writes `/data/config/vision-memory.json` so the engine lends 4.76 GB from the
  expert pool tail during encode: at reserves `1200/650`, monitor free VRAM stays **527 MiB idle and 1,164 MiB
  during a 4K turn** (keeping all 4,569 VRAM experts).
- **Vanilla Maya-M lane (`glm-5.3-flash-iq2s`)**: Provisioned `peasantsmith/GLM-5.3-Flash-Maya-GGUF` (`Maya-M`,
  116.0 GB, sha256 `3f740d1b…` / `285951d2…` / `ebf1ce71…`) at `/mnt/unenc-xfs/maya/glm53f-iq2s` with a 1:1 copy of
  the tuned config (7/7 gates, 4K `prompt_tokens` 10,579).

# 20261107–20261121 Upgrade history (v1.1.56 → v1.1.70)

All bumps kept the ROCm `7.2.1` base, `llama.cpp` `3cf03257…`, hipBLASLt `100202`, and session ABI `0.1.27`
unchanged, and passed 7/7 functional gates on every active lane (4K `prompt_tokens` 1,146 DS / 10,579 GLM).

| Date | Version | Key changes on our lanes | Interleaved 512K A/B means (40% / 85% pp & tg) |
| --- | --- | --- | --- |
| 20261107 | `1.1.56` | `#861` GLM `exp_probs_b.bias` F32 repack (cleared stale GLM slots); `#845` random seed; `#860` split drafting restore; `#844` tool-loop guard | DS `1,346/26.5`, `1,153/27.5` (parity); GLM `903/19.0`, `936/19.1` (parity) |
| 20261110 | `1.1.57` | SIGTERM wait fix; GLM now runs `MAYA_GLM_PRESTAGE=160` (`+8%` pp); `NGRAM_DRAFT`/`LANE_ROW4` screened & rejected ([`5.3-flash.md`](glm/5.3-flash.md)) | DS `1,342/26.5`, `1,174/27.4` (parity); GLM `978/18.9`, `1,000/19.7` (parity) |
| 20261111 | `1.1.58` | `LANE_ROW4` default-on; `#921/#925` server loop guard; `glm_ablate.cu` groundwork | DS `1,313/26.5`, `1,183/27.2` (parity); GLM `978/19.1`, `997/19.3` (parity) |
| 20261112 | `1.1.59`–`1.1.60` | Per-request refusal ablation (`1.1.59`, details below); `STRATA_*` internal symbol rename; `1.1.60` per-model HIP routing-ring sizing (1 MB vs 8.4 MB for GLM) | Ablation A/B below; version A/B folded into `1.1.61` |
| 20261114 | `1.1.61` | RDNA3 DS4 prefill kernels (`DS4_IQ_TC_RM=4`, `DS4_ATTN_SHARE=4`) | DS **`1,289/25.8` (+4.4% pp), `1,255/27.1` (+8.6% pp)** vs `1.1.60` |
| 20261116 | `1.1.64`–`1.1.65` | `#956` DS4 PCIe tie rule (neutral here); `#899` 10 s GLM pool-check wait; `#827` HTTP 422 `engine_error`; `#860` stall logging | `1.1.65`: DS `1,373/26.0`, `1,254/26.7`; GLM `971/18.0`, `982/18.4` (parity) |
| 20261119 | `1.1.67` | `c38b974` GLM expert-tier weight-corruption fix (verified zero counters with `MAYA_GLM_TIER_VERIFY=1`); `#906` STOP on shared start; `#1004` fault diagnostics | DS `1,363/25.7`, `1,247/27.2`; GLM `965/17.8`, `973/17.4` (parity) |
| 20261121 | `1.1.70` | `#1007` DS picture restore points; `#1042` no-THP arena default; `#1070` lazy AMD DS vision cuBLAS; `#1006` warm-up race; `#1037` GLM 64 MiB pinned bounce buffer | DS `1,333/25.8`, `1,250/27.3`; GLM `967/18.1`, `967/17.9` (parity) |

Enduring milestones from this stretch:

- **`20261107` (`1.1.56`) `#861` GLM repack**: Rebuilt `/data/pack` on GLM so `exp_probs_b.bias` stays F32
  (`dense.bin` `943,911,040` → `943,935,232 B`, clearing stale slots). `MAYA_GLM_P2P=1` was rejected
  ([`notes/glm/5.3-flash.md`](glm/5.3-flash.md) 20261107).
- **`20261112` (`1.1.59`) Refusal ablation wiring and A/B**:
  - Direction files live under `/data/refusal-directions/`: GLM uses `GLM-5.3-Flash-refusal-direction.gguf`
    (16,928 B, sha256 `ecf89232…`, Maya-S24 layer 31), and derisked GLM was retired the same day
    ([`notes/glm/5.3-flash.md`](glm/5.3-flash.md) 20261112). DeepSeek's direction file (sha256 `09ab0ac8…`) passed
    think-off transfer eval (harmful refusals **99.0% → 3.8%**, harmless **0.96% → 0.0%**, length ratio `1.02`),
    but was removed the same day in favor of the static Abiray uncensored lane because think-off ablation fails
    under `reasoning_effort: high` ([`notes/deepseek/v41f1017.md`](deepseek/v41f1017.md) 20261112;
    [`notes/uncensored.md`](uncensored.md)).
  - Lane configs must carry both `"ablate"` metadata and `--ablate FILE --ablate-default off` in `args`;
    `deploy/llama-swap.config.yaml` maps `${MODEL_ID}:ablation` → `ablate: true`.
  - **Speed cost when enabled (512K 40% / 85%)**: **DS free** (within ±3% spread); **GLM pp free (−0.3% / +0.5%),
    tg −4.0% / −4.8%** (`18.30 → 17.57` / `18.57 → 17.67`) due to per-layer residual projection during decode.
- **`20261114`–`20261121` Operational notes**:
  - DS4 greedy outputs can vary boot-to-boot from expert admission order (`1.1.61`), while canonical hashes
    `a68ac5c2…` (DS) and `9eec69b5…` (GLM) remained stable across `1.1.64`–`1.1.70`.
  - Unload llama-swap lanes via `GET /unload` on `:8080` (`POST` returns 405). The second GPU1 PCH x4 link drop
    occurred during `b65-r2` on `20261116` (hardware, not release;
    [`notes/hardware-failure.md`](hardware-failure.md) 20261116).
  - `#1007` (`1.1.70`) picture restore points work on append turns, while edited-history recovery requires a client
    conversation key not sent by stateless OpenAI requests. Slot expirations logged as "not this model's or
    incomplete" across bumps reflect the 7-day TTL (`MAYA_DS4_SLOT_DAYS` / `MAYA_GLM_SLOT_DAYS`), not an ABI break.

# 20261123 Maya 1.1.74: `#1026` VRAM-reserve honesty and `#860` GLM stall fix

Upgraded to `v1.1.74` (`e8d4f297…`, 196 commits over `1.1.70`; `ENGINES=maya,maya-ds4` unchanged,
`maya-hy4`/`maya-ik2` not built).

- **`#1026` VRAM-reserve honesty**: Post-pool transient allocations (`late`, recorded per GPU/pack/settings in
  `<pack>/vram-late.txt`) are now kept free **beside** `--reserve-mib` rather than eating into it: DS measured
  `64/64` at load → **`416/416` MiB** after 512K serving (pool `4,548 → 4,459` experts); GLM measured `32/32` →
  **`224/224` MiB** (`4,569 → 4,513` experts). Free-with-loaded now matches reserves honestly (DS `1640/1620` beside
  `1664`; GLM `1196/646` beside `1200/650`) with **zero speed cost** in 512K A/B, so no reserve re-tuning was
  needed.
- **Reliability fixes**: `#860` fixed the GLM MTP drafting-stall regression since `1.1.53` (zero `glm stall:`
  lines); `#1086/#1027` fixed the two-AMD-GPU expert-table update hang; `#1076` kept unbuffered DS reads after
  `EFAULT`.
- **Verification and 512K A/B vs `1.1.70`**: Passed 7/7 gates on all 3 lanes with canonical hashes unchanged
  (`a68ac5c2…` / `9eec69b5…`). DS measured `1,368.4/25.5` (40%) and `1,260.0/27.1` (85%) vs `1,375.3/26.4` and
  `1,255.1/26.1`; GLM measured `956.5/17.5` (40%) and `972.5/17.7` (85%) vs `966.3/17.8` and `983.8/17.0` (both
  engines at parity).

# 20261128 Maya 1.1.84: CMake rename, RDNA kernels, and DS prefill regression (−7% to −12%)

Upgraded to `v1.1.84` (294 commits over `1.1.74`; CI run `46109192571`, `f594c58`).

- **Build and engine changes**: Migrated `deploy/maya/Dockerfile` CMake flags from `STRATA_*` to `MAYA_*` while
  preserving the AVX2 portability assert. Bit-exact default-on paths: RDNA register warp sums (`#1164`),
  Q6_K/Q8_0/IQ2_XXS GEMVs (`#1292/#1308/#1314/#1315`), GLM INT8 latent vectorized 16-value loads (`#1138/#1139`),
  `MAYA_GLM_DSA_SCORE2` across verify windows, `#1182` (~6.4 GB GLM file mappings released post-load), `#1206/#1207`
  DS think/tool fixes, and `#1220` tool-loop guard. Kept `MAYA_GLM_SAME_ANSWERS=1` (default since `1.1.75`) for
  deterministic greedy answers and A/B reproducibility.
- **DS prefill regression (accepted, tracked in [`notes/TODO.md`](TODO.md))**: Passed 7/7 gates and canonical
  hashes on all 3 lanes, and GLM stayed at exact parity (`956.1/18.6` at 40%, `984.7/18.2` at 85%), but DS 512K
  prefill dropped **−11.8% at 40% (`1,368.4 → 1,207.0`) and −7.1% at 85% (`1,260.0 → 1,170.1`)** while decode stayed
  flat (`26.0 / 27.1`). Confirmed as a real release effect against a same-hour `1.1.74` control
  (`1,372.8 / 1,264.1` vs `1,178.9 / 1,174.3`). The top suspect is **`#1252`** (CPU prompt-rows reuse 4 → 16 tokens;
  ~71% of DS prompt experts execute on CPU). Accepted because 85% pp (`1,174`) still clears the ≥ 1,000 t/s
  guideline.

# 20261203 Maya 1.1.92: GLM tier/state fixes, parity with 1.1.84

Upgraded to `v1.1.92` (`8973d957…`, 197 commits over `1.1.84`; CI run `47042532252`, `4e5a4cd`).

- **Changes**: `#1347` GLM tier scheduler waits on draining spares instead of demoting extra residents;
  `#1475`/`#1335` verify-window commit and stale-snapshot fixes; `#1466` simultaneous first-request 500 race;
  `#1407` quoted `</think>` retention; `#1272`/`#1375` DS slot continuation and startup; `70cca1d7` gcc-13 load
  crash fix; and `#1227` multi-GPU GLM prestage reverted to opt-in (our explicit `MAYA_GLM_PRESTAGE=160` stays
  honored).
- **Verification and one-shot 512K ladder**: Passed 7/7 gates and canonical hashes (`a68ac5c2…` / `9eec69b5…`). DS
  measured `1,243.6/25.7` (40%) and `1,181.2/26.4` (85%); GLM measured `968.9/17.3` (40%) and `974.5/18.0` (85%), at
  parity with `1.1.84` with the `1.1.74 → 1.1.84` DS prefill regression unchanged.

# 20261205–20261206 Maya 1.2.0 (`maya-qwen4moe` added) and content-locked knob screen

- **`v1.2.0` upgrade (`f82df99d…`, CI run `47533957983`, digest `sha256:91508b3f…`)**:
  - Added `maya-qwen4moe` to `ENGINES` (`maya,maya-ds4,maya-qwen4moe`; Attribution License 1.0 credited in READMEs;
    its default GPU 8-bit KV cache is flagged in [`notes/TODO.md`](TODO.md) as a future-lane gate).
  - Kept default-on `#1286` (GLM late close), `#1392` (DS think re-close), `#1412` (GLM tool-markup guard), fixes
    `#1382`/`#1421`/`#1334`/`#1306`, and exact GLM decode kernels `#1441`/`#1445`. Declined `MAYA_DS4_MOE_LATE_PART`
    outright because it alters summation order and answers.
  - **Verification (`20261206`)**: Passed 7/7 gates and canonical hashes. One-shot 512K ladder: GLM `964.4/16.7`
    (40%) and `979.0/17.5` (85%, parity); DS `1,259.3/26.1` (40%) and **`1,143.8/26.1` (85%, −2.8% vs same-hour
    `1.1.92` control `1,176.5`)**, tracked in [`notes/TODO.md`](TODO.md).
- **Content-locked same-bits knob screen (`20261206`)**:
  - An initial unconstrained 52K screen was confounded (3–8% swing) because thread-scheduling nondeterminism in DS's
    CPU lane flips greedy tokens at low-confidence boundaries into different experts. Locking completions to fixed
    256-token outputs (counting list and verbatim prose copy) collapsed control spread to `33.30–33.58 t/s` (sd
    `0.17–0.56`).
  - **Adopted**: **`MAYA_DS4_KV_ONE=1` + `MAYA_DS4_FIN_FOLD=1`** in both DS lane configs (**+1.2–2.1% tg** across
    five interleaved pairs, pp flat). `HC_FUSE=2` regressed −3.1%, all other DS candidates sat within ±0.9%, and GLM
    `MAYA_GLM_WIN_KDA_FUSED=1` was flat (`40.70` vs `40.48–41.23 t/s`), so all others stay off
    ([`notes/deepseek/v41f1017.md`](deepseek/v41f1017.md) and [`notes/glm/5.3-flash.md`](glm/5.3-flash.md)
    20261206).

# 20261206–20261208 Maya 1.2.1 & 1.2.7 (`maya-qwen4moe` releases) and answer-identity caveat

- **`v1.2.1` (`20261206`, `6c46c34f…`, `bf9e3d2`) & `v1.2.7` (`20261208`, `b416f306…`, `4676ea3`)**: Almost entirely
  `maya-qwen4moe` updates (multi-GPU split `#1595`, GPU vision `#1586`, Q8_0 MTP `--mtp`, ISTA GSQ-RCO quants;
  `v1.2.7` Windows+CUDA compile hotfix). `maya` (GLM) and `maya-vision` binaries stayed byte-identical across
  `1.2.0 → 1.2.7`; `maya-ds4` was untouched in `1.2.1` and off-path only in `1.2.7` (`DS4_PROF` lock,
  `MAYA_DS4_BAR1_GB`). All 3 lanes passed 7/7 gates on both releases; no speed ladders were run.
- **Answer-identity methodology (`20261208`)**: Identical thinking-on greedy requests vary run-to-run on multi-tier
  decode in **both** `1.2.1` (canonical DS `a68ac5c2…` 4/6) and `1.2.7` (1/6). With `reasoning_effort: "none"`,
  decode is deterministic and byte-identical across versions (DS `2665db3a…`, 3/3 each). Future identity probes run
  thinking-off or report the modal hash.

# 20261211 Maya 1.2.11: `qwen4moe` FITQ-4.0bpw wave and `#1545` GLM cooperative-launch fix

Current deployed version (`v1.2.11`, commit `fd5ebf62706ec736ab630bd05d00f1c1fac185e4`, four releases over `1.2.7`:
`v1.2.8`–`v1.2.11`; deployed in `deploy/llama-swap.config.yaml` at commit `c87865d`).

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.11-rocm-gfx1100`, digest
    `sha256:396101134e8a28993b06a378552a00dfe0edb970ca4336d9a4de47c3064dcb8e` (30,713,770,565 B; CI run `48739138716`
    / job `149826771412`).
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…`, hipBLASLt `100202`,
    `maya-vision` binary (`74f1d30d…`), GLM chat template mount, and session ABI `0.1.27` (no repack, slots
    survive).
- **Relevant changes**:
  - **GLM (`#1545`)**: Cooperative launch (`hipLaunchCooperativeKernel`) fixes multi-GPU hc2/hc3 grid-barrier decode
    freezes (`#1447/#1448`), wrapping barrier counters mod `gridDim.x` and probing caps per device (falling back to
    barrier-free `hc_kernel` with `glm hc: ... refused` if rejected); plus `#1530` and C++17 fixes.
  - **DS (off-path only)**: `--mmap-experts auto` partial RAM copy (`#1649`), `#1400`, `#1580`, `DS4_AR_F16=0`
    (`e88d7634`), `MAYA_DS4_READ_SLOTS`, `#1561`, IQ1_S AVX2 (`#1642`), and F32 mmproj (`#1560`). All 13 deployed DS
    knobs are unchanged.
  - **`maya-qwen4moe`**: FITQ-4.0bpw default (`FITQ_LIVE`), hot experts in VRAM, RDNA3 HIP graphs, and
    `MAYA_Q4_GPU_SCALE=auto`. Unused on current lanes; the GPU 8-bit KV gate stays in [`notes/TODO.md`](TODO.md)
    ([`notes/qwen4/35B-A3B.md`](qwen4/35B-A3B.md) 20261207). No lossy default was added for `maya`/`maya-ds4`.
- **Verification (3 production lanes through llama-swap)**:
  - Passed 7/7 functional gates (+ GLM `:ablation`; 4K `prompt_tokens` 10,579 GLM / 1,146 DS), cold starts
    `36.8 / 41.8 / 26.2 s` (DS / GLM / abiray), live configs clean.
  - Reserves and logs: DS `vram-late` `384/416` (`1,630/1,626` MiB free beside `1664`), GLM `224/224` (`1,426/838`
    MiB free beside `1200/650`), **zero `glm stall:` and zero `glm hc: ... refused`** (cooperative launch
    succeeded). Slots preserved: DS 10 / 2.37 GB, abiray 1 / 0.01 GB, GLM 1 / 0.24 GB.
  - **Answer identity**: thinking-on canonical (`a68ac5c2…` DS, `9eec69b5…` GLM); thinking-off DS `2665db3a…`
    (byte-identical to `1.2.1`/`1.2.7`) and GLM `552faef4…` (first recorded).
- **One-shot 512K ladder (tune trees, `cache_n 0`)**:
  - **DS**: 40% **1,282.9 pp / 25.7 tg**, 85% **1,143.8 pp / 27.0 tg** (85% pp matches `1.2.0` exactly; `1.1.84`
    regression unchanged; floors `683/427 MiB`, `MemAvailable` `10.8–12.0 GiB`).
  - **GLM**: 40% **943.1 pp / 16.6 tg**, 85% **926.1 pp / 16.2 tg** (accept `0.763/0.733`; `1.2.0` was
    `964.4/979.0` pp, `16.7/17.5` tg). The runner was busy with dev containers and unit tests (`MemAvailable`
    `7.2–8.5 GiB` vs `13 GiB` baseline); the drop was attributed to CPU contention with no re-run.

# 20261212 Maya 1.2.12: multi-model speed/community wave, DS CPU-lane flow, and opt-in knob screen

Current deployed version (`v1.2.12`, commit `c3aeeefda94ff1d4ec260a31fb99093417494b83`, 117 commits over `1.2.11`;
deployed in `deploy/llama-swap.config.yaml` at commit `ac2d3fc`).

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.12-rocm-gfx1100`, digest
    `sha256:3dfcc37c70e248c7b95585235ae764eca20059109f6f20d5fc1f979f78c34613` (30,716,892,389 B; CI run `48866669688`
    / job `150271757080`).
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…`, hipBLASLt `100202`,
    the vision build inputs (`glm5next_patch.py`/`tools/vision` not in the diff), the GLM chat-template mount, the
    session ABI `0.1.27` (`project VERSION` identical in both tags: no repack, slots survive) and
    `maya.py`/`setup.py` (compile flags, stamps, `PY_PACKAGES` untouched - the installer reuses the engines).
- **Diff classification (152 files, +25,903/−1,309; merge base `fd5ebf62`)**:
  - **GLM (`maya`), off-path on HIP**: the Volta work (`glm_v100` kernels, `MAYA_GLM_TP` auto/explicit tensor
    parallelism, grouped-IQ prefill, CUDA graphs under TP) is gated on `glm_v100::compiled()`/`is_sm70_device()`;
    the HIP build links the no-op stub and `tp_on()` is false on this layer split, so every new branch is inert.
    DFlash2 solo drafting under `--parallel` (#1658) does not apply (MTP here, no `--parallel`). Multi-shard v4
    `native_experts.txt` support (#1267) expands v3 packs per role, so the 3-shard Maya-M pack reads as before.
  - **DS (`maya-ds4`), serving path**: the default two-phase CPU-lane flow (#1505/#1506; `DS4_CPU_FLOW=0` restores
    the old schedule), bit-exact AVX-512 VNNI/VBMI CPU rows (#1558) and the SwiGLU-epilogue/NT-split rebalance -
    exactly the #1252 suspect path of the 1.1.84 prefill regression (~71 % of prompt experts run on the CPU lane) -
    plus the bit-for-bit indexer-chain launch fusion (b345768c; the `DS4_INDEX_TC` tensor-core path unchanged), the
    serial-split stream hand-off fix (e32c5088; latent here, it needs `--parallel`), prefill-tail batching (#1279),
    NUMA reader ordering (#1557; single socket, no-op), and the watchdog diagnostics (#1318). BF16 tensor-core
    decode is CUDA sm_80+ and opt-in (`MAYA_DS4_BF16_TC`); the MXFP4 SSSE3 fast-FMA default is guarded and off this
    quant (IQ2_XXS).
  - **`maya-qwen4moe`**: WSL2/SYCL and Pascal fixes (not compiled for HIP lanes), the thinking-budget answer
    reserve, and the `UD-Q5_K_XL` shard-1 checksum fix (#1655) - future-lane hygiene only.
  - **Lossy-default audit**: no new lossy default for `maya`/`maya-ds4` on this path; `DS4_ROUTE_PRIOR`, the
    `MAYA_DS4_DISK_SKIP_TO`/`_SKIP_KEEP_MIN`/`_SKIP_TOPP` bounds and the single-GPU-gated `MAYA_DS4_ATTN_OL`
    stay off.
- **Verification (3 production lanes through llama-swap)**:
  - 7/7 gates on all lanes + GLM `:ablation` (4K `prompt_tokens` 10,579 GLM plain/alias, 1,146 both DS lanes);
    cold starts `52.8 / 49.3 / 28.0 s` (DS / GLM / abiray; first loads of the freshly pulled image); live configs
    match the repo copies (no `differs from the repo copy` line on any lane).
  - Reserves: DS `vram-late` `416/416` (vanilla), `384/416` (abiray); GLM `224/224`, `1,434/870` MiB free beside
    `1200/650`; zero `glm stall:` / `glm hc: … refused`; int8 KV and the `rl2b4`/`h64lvc` take-two kernels on both
    cards.
  - Slots restored: DS 10 / 2.37 GB, abiray 1 / 0.01 GB, GLM 1 / 0.24 GB.
  - Answer identity: DS `a68ac5c2…` (modal; the 20261208 caveat), thinking-off `2665db3a…`; GLM `9eec69b5…`.
- **CPU-flow exactness**: `DS4_CPU_FLOW_CHECK=1` on the tune tree - **0 differed of 43,776 calls** across the 52k
  probes; the default flow is bit-for-bit the old schedule.
- **512K ladder (tune trees, `cache_n 0`)**:
  - **DS (2 reps/level)**: 40 % `1,279.9/1,316.7` pp (mean **1,298.3**), **25.9** tg; 85 % `1,177.9/1,187.9` (mean
    **1,182.9**), **26.35** tg. vs 1.2.11: 40 % +1.2 % pp, 85 % **+3.4 %** pp (that point was 1,143.8; still under
    the 1,260.0 pre-1.1.84 level); tg inside the +-3 % spread (26.35 vs 27.0 on the single-rep baseline). Floors
    `818/417 MiB` free, `MemAvailable` `5.7-8.6 GiB`, swap flat.
  - **GLM (1 rep)**: 40 % **968.5** pp / **18.6** tg, 85 % **952.2** pp / **16.2** tg (accept
    `0.7916/0.7443`) - back at the 1.2.0 level (`964.4/979.0`, `16.7/17.5`) and above the load-hit 1.2.11 run; the
    HIP GLM engine is unchanged. Floors `299/383 MiB`, `MemAvailable` `4.3-5.7 GiB`.
- **Opt-in knob screen (52K probes, same-hour control, pp mean of 3, tg52 mean of the last 4)**:
  - control `1,126.2` pp / `24.05` tg; `MAYA_DS4_HIP_PEER_AR_DECODE=1` `1,124.0` (-0.2 %) / `24.48` (+1.8 %);
    `MAYA_DS4_LANE_WAVE=1` `1,079.4` (-4.2 %, one outlier rep) / `26.38` (+9.7 %); `DS4_READAHEAD_PICKED=1`
    `1,119.4` (-0.6 %) / `23.73` (-1.3 %). The tg52 probe spreads +-20 % within one arm.
  - `MAYA_DS4_LANE_WAVE` full ladder (2 reps): pp `1,286.9/1,165.1`, tg `26.2/27.1` vs the control point
    `1,298.3/1,182.9`, `25.9/26.35` - the 52k tg signal did not survive (pp -0.9/-1.5 %, tg +1.2/+2.8 %).
  - All three knobs are bit-identical on this lane (the thinking-off `2665db3a…` hash holds in every arm); none is
    adopted, all stay off. Excluded without a run: `MAYA_DS4_ATTN_OL` (single-GPU gate), `DS4_ROUTE_PRIOR` and the
    `MAYA_DS4_DISK_SKIP_*` family (routing changes, not exact), `DS4_HELPER_DRAFT` (EXL3), `DS4_COPY_NUMA`
    (multi-socket), `DS4_INDEX_SDOT4` (gfx906), `MAYA_DS4_BF16_TC` (CUDA sm_80+).
- **Follow-ups**: the DS 85 % prefill is +3.4 % above the regression point but still ~6 % under the pre-1.1.84 level;
  the remaining gap stays in [`notes/TODO.md`](TODO.md). The 52k tg probe variance (+-20 %) means future knob screens
  need interleaved controls or counting pairs for anything below ~5 %.

# 20261216 Maya 1.2.19: RDNA3 attention defaults, DS pick calibration, and a take-two pin screen

Current deployed version (`v1.2.19`, commit `f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb`, 219 commits over `1.2.12`;
deployed in `deploy/llama-swap.config.yaml` at commit `91fc94a`).

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.19-rocm-gfx1100`, digest
    `sha256:727f4e490251a612a1500da5faabd40234d555ce9c4dd74e3661cab795ae4a98` (30,809,107,310 B; CI run `49608535781`
    / job `152771152137`).
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…`, the hipBLASLt tables
    (`gfx1100-glm-hipblaslt-100202/100401/100500.txt` all present), the vision build inputs (`tools/vision` not in the
    diff; `compile_vision`'s Linux branch now names `clang++` in `CMAKE_HIP_COMPILER`, mirrored in
    `deploy/maya/Dockerfile`), the GLM chat-template mount, the session ABI `0.1.27` (`project` identical in both
    tags) and the stamp schema (`setup.py`'s diff is Windows-only, `PY_PACKAGES` untouched; `maya.py` still reuses the
    engines). `maya-glm-helper` (new target for the mixed AMD+NVIDIA layout) is not built: it is only compiled when an
    NVIDIA card sits beside the AMD one.
- **Diff classification (237 files, +33,822/−2,284; merge base `c3aeeefd`)**:
  - **GLM (`maya`), HIP RDNA3 wave**: default-on HIP decode/prefill kernels (`MAYA_GLM_HIP_MLA`: WMMA2 + 32-head
    INT8 latent DSA attention, measured upstream 2.26× faster dsa_attn; `MAYA_GLM_HIP_KDA`: vectorized KDA
    prep/window, `kda_win` 0-ULP; 8-wave BM=128 grouped-IQ prefill kernel, 0-ULP), the #1691 pipelined-window
    residual seam fix for plain `hc=1` packs, and the event-wait change: 1.2.14 replaced the yield spin with 8 yields
    then 50 µs sleeps, 1.2.19 exits immediately on completion on every platform (Windows-only yield-back for the
    multi-GPU oversleep is gated off on Linux). New bit-exact RDNA3 "take-two" defaults: `sl1b2` DSA score
    (upstream claim 3.9-4.7× faster at 28K-130K ctx) and `h32lvc` MLA attn2 (1.58× faster at n_sel>=1024); our
    config's `MAYA_GLM_DSA_SCORE2=rl2b4` / `MAYA_GLM_MLA_ATTN2=h64lvc` pins suppress both (screened below). Off
    path: the Halo helper split and everything around it (peer mailbox, HIP graphs, RDNA GEMM fallback), because
    the auto-split needs an integrated-memory APU peer and `use_rdna_gemm()` returns false when the lane sets
    `MAYA_HIPBLASLT_TUNING`; #1683/#1688/#1696-class fixes are Windows/mixed-NVIDIA/CUDA-gated; gfx1031/gfx1200
    support is for other cards.
  - **DS (`maya-ds4`), serving path**: #1613 default-on per-prompt-size-class pick-path spread/flow calibration
    (scheduling-only; `lane-times.txt` learns the spread), the AMD restart handling (02a88eed: a restarted engine
    waits for the old one to end and its memory to come back; 97d1222f: an engine started while the server stops is
    ended at once), ExpertStore per-layer size classes (cbf1f90f; our ISTA pack is mixed-format, so the 36 GB RAM
    store now holds **4,179 experts across 8 size classes** instead of 3,512 in uniform 10.2 MB slots — +667 in-RAM
    experts at the same cap; opt-in `DS4_STORE_PIN` stays off), the RDNA WMMA prefill kernel (`ds4_rdna_pf.inc`,
    IQ3_XXS/IQ4_XS only — off-path for our IQ2_XXS pack), IQ1_S CPU VNNI path (other quant), #1507 ol race fix (needs
    `MAYA_DS4_ATTN_OL`, not deployed), `MAYA_DS4_GRAPHS` (HIP no-op stubs) and `MAYA_DS4_FLY_WINDOW` (opt-in,
    approximate — stays off). DeepSeek-V4.1-Flash-1214 and Intel Arc DeepSeek are future-lane additions (our 1017 pack
    and lanes unchanged).
  - **`maya-qwen4moe`**: gfx1100 takes the RDNA3 prompt paths (#1660), the multi-GPU peer-copy probe (#1712,
    `MAYA_Q4_GPU_PEER=0` opt-out), PLE prewarm (#1668) and verify copy-back (#1671) — future-lane hygiene only.
  - **Installer/pack**: `maya.py` (+1196 lines: 1214 model entries, `choose_hip_gpus`, the Linux rocBLAS Tensile
    check, `MAYA_NO_OPEN`, AMD restart wait, pack_gguf planning flags, `DS4_VALIDATED_CC`/Pascal gates);
    `tools/ds4/pack_gguf.py` now writes a `model_name` line into `ds4.txt`, so the pack-tools source hash changes -
    but the serve path does not call the pack step (only setup does), so existing packs stay as they are (observed:
    `ds4.txt` untouched at its Nov 4 build, no `model_name` line) and the `ds4.txt` size change does not clear the
    kept DS conversations.
  - **Lossy-default audit**: no new lossy default on the `maya`/`maya-ds4` serving paths. `MAYA_DS4_FLY_WINDOW`
    (approximate verification) is opt-in and stays off; the new `sl1b2`/`h32lvc` defaults are 0-ULP bit-exact by
    design - `sl1b2` adopted by retiring the `MAYA_GLM_DSA_SCORE2`/`MAYA_GLM_MLA_ATTN2` pins after the screen below.
- **Verification (3 production lanes through llama-swap)**:
  - 7/7 gates on all lanes + GLM `:ablation` (4K `prompt_tokens` 10,579 GLM plain/alias, 1,146 both DS lanes):
    6/6 gate.py (chat, tool call, `reasoning_effort: none`, primes, fenced code, 420x420 picture) + gate4k.py (3840x2160
    picture). Cold starts `52.0 / 33.1 / 26.8 s` (DS / GLM / abiray; 1.2.12: 52.8 / 49.3 / 28.0).
  - Live configs match the repo copies (no `differs from the repo copy` line on any lane); GLM vision footprint
    pinned 4711 MiB; both DS `ds4.txt` already carried the 1140 picture budget (no rewrite line).
  - Slots kept: DS vanilla 2 / 0.02 GB (8 aged/incomplete refused by the engine's 7-day TTL), abiray 1 / 0.01 GB,
    GLM 1 / 0.24 GB; the GLM slot was taken back at 10,578 tokens (the gate's 4K conversation). No pack rebuild.
  - Reserves: DS vanilla free-with-loaded 1,626/1,626 MiB (reserve 1,664; the new build's key had no late record, so
    first start ran with late 0) and the adaptation warnings stepped 288 → 384 → 416 MiB - the 1.2.12 pattern;
    abiray 1,636/1,622 → 288/384/416. GLM 1,202/676 MiB beside the 1,200/650 reserves (`late` 0/32 for this build's
    key), zero `glm stall:` and no `glm hc: ... refused`; int8 KV and the `rl2b4`/`h64lvc` take-two kernels active
    on both cards.
  - GLM kernel notes: `glm mv: dense GEMVs on the RDNA3 kernel` on both cards (new default path); `glm experts:
    IQ2_S gate/up on the original kernel (token path)` (the LDS-cached gate/up is helper-only); `prefill gemm:
    hipBLASLt tuning enabled (60 rows, gfx1100, version 100202)` - the tuning-table env still selects the hipBLASLt
    GEMMs (`use_rdna_gemm()` false).
  - DS warning: `--tp 2: the experts' 256-value blocks split n_ff 2304 no other way` (#1544) on both lanes, expected
    (the fall-back is kept unless `MAYA_DS4_TP_ERROR=1`).
- **512K ladder (tune trees, `cache_n` 0)**:
  - **DS (2 runs x 2 reps/level = 4 reps a level)**:
    - r1: 40 % pp `1,304.60 / 1,348.10` (mean **1,326.35**), **26.60** tg; 85 % pp `1,176.20 / 1,186.80` (mean **1,181.50**),
      **27.50** tg.
    - r2: 40 % pp `1,289.50 / 1,284.60` (mean **1,287.05**), **27.20** tg; 85 % pp `1,199.80 / 1,198.60` (mean **1,199.20**),
      **27.75** tg.
    - Pooled: 40 % pp mean **1,306.7** (+0.65 % vs 1.2.12's 1,298.3), tg mean **26.9** (vs 25.9, +3.9 %); 85 % pp mean
      **1,190.35** (+0.63 % vs 1,182.9), tg mean **27.6** (vs 26.35, +4.8 %). Answer identity: thinking-off `2665db3a…`
      (canonical, both runs), thinking-on `a68ac5c2…` (r2, the modal hash) and `50e9af4a…` (r1, run-to-run variant).
  - **GLM (1 rep, control)**: 40 % pp **1,202.30** / tg **17.60** (accept 0.7863), 85 % pp **1,181.60** / tg **18.50**
    (accept 0.7565). vs 1.2.12 r1 `968.50 / 952.20` pp, `18.60 / 16.20` tg: **pp +24 %** at both levels (the 8-wave
    BM=128 grouped-IQ prefill kernel, 0-ULP; answer hash canonical `9eec69b5…`), tg within the existing run-to-run
    spread (40 % -5 %, 85 % +14 %, acceptance 0.7565 vs 0.7443).
  - **GLM `sl1b2` arm (`glm-b1216-sc-r1`, pins dropped)**: 40 % pp **1,201.10** / tg **19.10** (accept 0.7670), 85 % pp
    **1,204.50** / tg **18.30** (accept 0.7437), answer hash canonical `9eec69b5…`; engine log `glm dsa scores …
    sl1b2`. vs the control ladder r1 (`1,202.30 / 1,181.60` pp, `17.60 / 18.50` tg): pp `-0.1 % / +1.9 %`, tg
    `+8.5 % / -1.1 %`. **Adopted**: the `MAYA_GLM_DSA_SCORE2=rl2b4` pin (and the dead `MAYA_GLM_MLA_ATTN2=h64lvc`
    pin) removed from `deploy/maya/configs/glm53f-iq2s/` - the lane runs the 1.2.19 defaults (`sl1b2` DSA score,
    `glm_hip_mla` decode attention); screen table in [`notes/glm/5.3-flash.md`](glm/5.3-flash.md) 20261216.
- **GLM take-two pin screen (52K probes + 512K ladder; full table in [`notes/glm/5.3-flash.md`](glm/5.3-flash.md)
  20261216)**:
  - The new RDNA3 defaults (`sl1b2` DSA score with `MAYA_GLM_DSA_SCORE2` unset; `h32lvc` MLA attn2 with
    `MAYA_GLM_MLA_ATTN2` unset) against the deployed pins (`rl2b4`/`h64lvc`). The `MAYA_GLM_MLA_ATTN2` pin is dead on
    1.2.19: 1.2.12 logged `glm mla split attention: … h64lvc` on both cards, 1.2.19 logs none - the new default-on
    `glm_hip_mla` WMMA2 kernel intercepts decode attention before the old take-two path. Only the DSA-score pin is a
    live knob; `sc`/`both` arms switch `glm dsa scores` to `sl1b2`.
  - Clean slot-cleared screen (slots cleared per arm, cold pp probes `cache_n=0`, interleaved controls): pp neutral
    (ctl 858.5-869.0, `sl1b2` 867.0-870.0); tg52 ctl mean 37.42 (36.67-37.83, 5 runs) vs `sl1b2` mean 39.94
    (36.78-43.38, two runs ~43, three at control - not significant, never below control); identical engine placement
    and reserves per arm; completion hash identical on every rep. The answer probe gave both `f8e30bbe…` and the
    canonical `9eec69b5…` under **both** configs (arm-independent near-tie flip in the generated `primes()` body;
    1.2.12 and earlier never flipped) - a 1.2.19 default-kernel observation to watch.
  - **Adopted**: `MAYA_GLM_DSA_SCORE2` and the dead `MAYA_GLM_MLA_ATTN2` removed from the GLM lane config after the
    `sl1b2` ladder cleared the bar (pp neutral, tg +8.5 % at 40 % / parity at 85 %, canonical hash; ladder above).

# 20261221 Maya 1.2.33: unchanged GLM, DS RDNA3 bit-exact default kernels, and parity

Current deployed version (`v1.2.33`, commit `dce6cdc8f0edbfd2caaf15b43bb9ac2ab5343f40`, 361 commits over `1.2.19`;
deployed in `deploy/llama-swap.config.yaml` at commit `4abc2bf`).

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.33-rocm-gfx1100`, digest
    `sha256:b07b2af6c02fcbe451139be3d46784ec5e0e4cb7751bad6c3ad0393f0d2d6578` (30,829,255,976 B on the runner; CI run
    `50661358400` / job `156324700680`).
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…`, the hipBLASLt tables
    (`gfx1100-glm-hipblaslt-100202.txt`, 62 rows), the vision build inputs (`tools/vision` unchanged; `maya.py`'s
    `compile_engine_hip`/`compile_vision` lines untouched), the GLM chat-template mount, the session ABI `0.1.27`
    (`project(maya VERSION 0.1.27)` unchanged in both tags) and the stamp schema (`setup.py`'s diff is Intel GPU
    enumeration only, `PY_PACKAGES` untouched). `maya-ds4 --version`: `maya-ds4 1.2.33 (build dce6cdc8…)`.
    `maya-nemochonk` (Mistral 5 Nano, new in 1.2.23) is not in `ENGINES`; `maya-qwen4moe` is built but has no lane.
- **Diff classification (372 files, +126,438/−3,278; merge base `f8cbd3e0` = the v1.2.19 tag, linear history)**:
  - **GLM (`maya`)**: engine sources effectively untouched - `src/core` changes only `glm_ablate.cu` (the ablation
    capture's `ablcap::put` writes from the TP lead only) and `ablate_capture.hpp` (2 lines). The 1.2.19 defaults
    carry over: `glm dsa scores: … sl1b2`, int8 KV, RDNA3 dense GEMVs, hipBLASLt tuning `100202`; zero `glm stall:`,
    no `glm hc: ... refused`, reserves 1,202/676 MiB beside 1,200/650 (`late` 0/32).
  - **DS (`maya-ds4`)**: the active release train. v1.2.21 `a2aa7061` default-on **bit-exact** RDNA3/HIP prompt and
    decode speedups; the RDNA WMMA prefill kernel (`ds4_rdna_pf.inc`) now covers IQ1_S/IQ2_XXS/IQ3_XXS/IQ4_XS -
    **IQ2_XXS is on-path for our ISTA pack** (header: exact same dequantized FP16 values and SwiGLU as
    `set_tc_kernel`; opt-out `DS4_IQ_RDNA_PF=0`). Two more default-on claimed-bit-exact switches: `MAYA_IQ_MV_SPLIT16`
    (matvec launch split, "the same bits", opt-out `=0`) and `MAYA_IQ_Q6_LPR8` (HIP-default-on Q6_K matvec path for
    our Q6_K n-gram tables, opt-out `=0`). Adaptive placement planner `ds4_adapt.hpp` (host helper/placement logic;
    helper mode is off-path here). #1803: a default speed-up whose self-check mismatches under a newer ROCm/LLVM now
    turns itself off with one warning instead of stopping; #1815 TP GGUF uneven-split alignment guard (dormant on our
    even `--tp 2`); #1760 ablation-capture TP deadlock fix (off-path); opt-ins `--repeatable`/`MAYA_DS4_LAST_WINDOW`
    (#1743) and `MAYA_DS4_DRAFT_MAX` (#1816/#1817) stay off. Server fixes ride along: #1749 malformed tool names ->
    HTTP 400, #1751 graceful shutdown restored, #1777/#1794 stronger default agent-loop guard, #1863 `id_slot`
    conversation pinning (opt-in). #1864 (ROCm 7.2 / clang 21 `alignas` HIP fix) is nemochonk-only.
  - **`maya-qwen4moe`**: #1718 NVIDIA FITQ prefill + matching AMD HIP FITQ fixes, #1869 FITQ drive-tier prompt-cliff
    fix (21-31x at 2K-8K, bit-exact), Monitor telemetry (#1581/#1596), #1887 native Apple Metal backend; future-lane
    hygiene (no lane). `MAYA_Q4_POOL_SPIN_US` / `spec_adapt` opt-ins default off.
  - **Installer/pack**: `maya.py` +1,538 lines (the new nemochonk engine's setup entries), `setup.py` Intel GPU
    enumeration only; `tools/vision`, `tools/hip` untouched.
  - **Lossy-default audit**: no new lossy default on the `maya`/`maya-ds4` serving paths. `DS4_PROMPT_FAST` (opt-in;
    FP16 Q/O projections, upstream only claims "same answer quality on our 50-text check") stays off;
    `MAYA_DS4_FLY_WINDOW` stays off; nemochonk's `--kv auto` (q8 past 512K) is not deployed.
- **Verification (3 production lanes through llama-swap)**:
  - 7/7 gates on all lanes + GLM `:ablation` (4K `prompt_tokens` 1,146 both DS lanes, 10,579 GLM plain/alias): 6/6
    gate.py (chat, tool call, `reasoning_effort: none`, primes, fenced code, 420x420 picture) + gate4k.py (3840x2160
    picture). Cold starts `54.0 / 45.0 / 37.1 s` (DS / abiray / GLM; 1.2.19: `52.0 / 33.1 / 26.8` DS / GLM / abiray).
  - Live configs match the repo copies (no `differs from the repo copy` line on any lane); GLM vision footprint
    pinned 4711 MiB; both DS `ds4.txt` already carry the 1140 picture budget (no rewrite line).
  - Slots kept: DS vanilla 2 / 0.02 GB, abiray 1 / 0.01 GB, GLM 1 / 0.24 GB - same as 1.2.19; no pack rebuild.
  - Reserves: DS vanilla 1,604/1,596 MiB free-with-loaded on the first start, adaptation kept 96 MiB more, then
    1,664/1,688 beside the 1,664 reserve (`late` 64/96); abiray same 1,606/1,596 first -> 1,664/1,688 (`late` 64/96,
    warnings stepped 256/288 -> 384); GLM 1,202/676 MiB beside 1,200/650 (`late` 0/32). No self-check disable, no
    `glm stall:`, no `glm hc: refused`, no adapter errors in the gate or ladder engine logs.
- **512K ladder (tune trees, `cache_n` 0)**:
  - **DS (2 runs x 2 reps/level = 4 reps a level)**:
    - r1: 40 % pp `1,316.30 / 1,326.20` (mean **1,321.25**), **26.80** tg; 85 % pp `1,216.40 / 1,211.80` (mean
      **1,214.10**), **27.00** tg.
    - r2: 40 % pp `1,307.70 / 1,325.90` (mean **1,316.80**), **27.25** tg; 85 % pp `1,205.00 / 1,219.60` (mean
      **1,212.30**), **27.40** tg.
    - Pooled: 40 % pp mean **1,319.0** (+0.9 % vs 1.2.19's 1,306.7), tg mean **27.0** (+0.5 %); 85 % pp mean
      **1,213.2** (+1.9 % vs 1,190.35), tg mean **27.2** (-1.5 %). Answer identity: thinking-off `2665db3a…` both runs
      (canonical), thinking-on `a68ac5c2…` both runs (canonical; 1.2.19 r1 had the `50e9af4a…` variant). Floors
      765/556 and 1,060/850 MiB; `MemAvailable` 11.7-13.4 / 12.2-13.2 GiB; swap range as 1.2.19.
  - **GLM (2 runs x 1 rep; r2 added because r1's 85 % tg dipped)**:
    - r1: 40 % pp **1,179.40** / tg **17.40** (accept 0.7508), 85 % pp **1,171.80** / tg **17.10** (accept 0.7521).
    - r2: 40 % pp **1,183.40** / tg **19.00** (accept 0.7763), 85 % pp **1,193.70** / tg **18.30** (accept 0.7510).
    - Pooled: 40 % pp **1,181.4** (-1.7 % vs 1.2.19's 1,202.30), tg **18.2** (+3.4 %); 85 % pp **1,182.75** (+0.1 %),
      tg **17.7** (-4.3 %); r1's dip was noise (r2 at 19.00/18.30), within the unchanged engine's run-to-run spread;
      floors 267/549 and 239/554 MiB, `MemAvailable` 10.1-11.4 / 10.3-11.7 GiB. Answer probe `f8e30bbe…` on both
      runs - the 1.2.19-recorded arm-independent near-tie variant in the generated `primes()` body (the 1.2.19 knob
      screen produced it under both configs; the engine sources are unchanged since 1.2.19) - still to watch.
- **TODO**: the DS 85 % prefill gap entry re-measured (`notes/TODO.md`, 20261221): 1,213.2 vs the 1,260.0 pre-1.1.84
  point - the gap narrows to ~3.7 % and stays open.

# 20261221 Maya image CI: qwen4moe compiled for one arch, ds4 toggle removed

- **Diagnosis (CI run `50661358400` / job `156324700680`, 90 min 46 s)**: the image build step was 84.5 min
  (18:16-19:40). Layer #14 (engines) took 75.5 min: `maya` 8.2 min, `maya-ds4` 3.6 min, `maya-qwen4moe` 63.6 min;
  layer #15 (vision) took 8.0 min. `maya-qwen4moe` was compiled for 13 HIP targets
  (`gfx906;gfx90a;gfx942;gfx950;gfx1030;gfx1031;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201`), producing
  a 442 MB fat binary. Cause: `cmake/qwen4moe.cmake` ignores `CMAKE_HIP_ARCHITECTURES` once the top-level Maya build
  has enabled HIP and falls back to its default `Q4_HIP_ARCHITECTURES` list; `maya.py` passes
  `-DQ4_HIP_ARCHITECTURES=<archs>` explicitly, `deploy/maya/Dockerfile` did not.
- **Fix**: `deploy/maya/Dockerfile` passes `-DQ4_HIP_ARCHITECTURES="${HIP_ARCH}"` (`gfx1100`) alongside
  `CMAKE_HIP_ARCHITECTURES`, matching `compile_engine_hip`. Both RX 7900 XTX cards are gfx1100, and the image is
  gfx1100-only by design, so the other 12 device targets were never used.
- **Workflow**: removed the `include_ds4` `workflow_dispatch` input; `ENGINES` is now a fixed workflow env
  (`maya,maya-ds4,maya-qwen4moe`) so `maya-ds4` is always built and smoke-tested. The `push` input remains.
- **Measurement**: pending the next workflow run; expected engine build to drop from ~75 min to the time of `maya`
  plus `maya-ds4` plus single-arch `maya-qwen4moe` (and `maya-qwen4moe` binary size to shrink from 442 MB).

# 20261221 `maya-nemochonk` added to the image engines (no lane)

- **Change**: `maya-nemochonk` (NemoChonk, Mistral 5 Nano 95B-A7B Preview, new upstream in 1.2.23) joins `ENGINES`
  (`maya,maya-ds4,maya-qwen4moe,maya-nemochonk`) so the TODO's Mistral 5 Nano models can be tested; still no lane,
  same status as `maya-qwen4moe`. No pin moves: the same `v1.2.33` tree, llama.cpp commit, ROCm 7.2.1 base and
  gfx1100 arch.
- **No engine-specific cmake flag**: in the full Maya HIP build `cmake/nemochonk.cmake` links `maya_hip_runtime`
  and compiles its `gpu/*.cu` for `CMAKE_HIP_ARCHITECTURES` (= `gfx1100` here) - unlike `cmake/qwen4moe.cmake`,
  which ignores it and needs `-DQ4_HIP_ARCHITECTURES`. `compile_engine_hip` passes no nemochonk define either, so
  the Dockerfile only adds the target to the existing build/copy/stamp loops (no fat-binary trap this time).
- **Licence**: `src/nemochonk/LICENSE` is the Project Maya Attribution License 1.0 (like qwen4moe; cmake embeds it
  and fails the build without it): the binary prints the Attribution Notice on `--version`/`--help` and the full
  text on `--licence`. The repo README's first-section credit now names both engines. The #1864 ROCm 7.2 / clang 21
  `alignas` HIP fix nemochonk needs is already in v1.2.33.
- **Vision**: in-engine (`nc_mmproj`/`nc_vision`, the model repo's BF16 mmproj) - `maya-vision` stays GLM-only, no
  vision-build change. `PY_PACKAGES` gained nothing for nemochonk (setup.py's 1.2.19→1.2.33 diff is Intel GPU
  enumeration only), so the `.venv` layer is untouched.
- **Models** (`tools/nemochonk/download.json`,
  `peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF` @ `111ec930`): Maya-L 60 GB (MXFP4 lossless, the
  notes/TODO.md Mistral entry), Maya-M 46 GB (IQ3_S), Maya-S 39 GB (IQ2), plus the 3.3 GB BF16 mmproj and the
  refusal-direction file (the ablation the TODO wants to try is built in). KV default f16; the engine's `--kv auto`
  (q8 past 512K) stays undeployed per the lossy-default audit. On 2x24 GiB (both 7900 XTX): Maya-L needs CPU expert
  offload, Maya-M is borderline, Maya-S fits with KV headroom.

# 20261222 Maya 1.2.35: Qwen4/Intel batch, DS `DS4_ATTN_W_CACHE` prefill regression, and the opt-out

Current deployed version (`v1.2.35`, tag object `b3eea77e93fa31f73d7f296b05b21f47741f208e`, commit
`48e7fc22b7821641eaef1f323f15aa414a63a418`, 23 commits over `1.2.33`; deployed in `deploy/llama-swap.config.yaml` at
commit `4a6d522`).

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.35-rocm-gfx1100`, digest
    `sha256:ec8c508adce20a3217fcbdd39abdebb8d4de452711eab04b1ae6c029c6434e8a` (30,345,319,984 B on fedora-tuf; CI
    run `50880616940` / job `157050965612`).
  - Build: CI build step 32 min 36 s (engines layer 22 min 44 s vs 75.5 min at 1.2.33; `maya-qwen4moe` 43.1 MB after
    the single-arch fix; vision layer 8 min 56 s).
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…`, the hipBLASLt table
    (`gfx1100-glm-hipblaslt-100202.txt`), `setup.py` untouched (llama.cpp pin, `PY_PACKAGES`), session ABI
    `0.1.27` (`project(maya VERSION 0.1.27)` unchanged), `src/core` (GLM engine), `tools/vision`, `tools/hip`
    untouched. `maya-ds4 --version`: `maya-ds4 1.2.35 (build 48e7fc22…)`. `maya-nemochonk` and `maya-qwen4moe`
    still have no lane.
- **Diff classification (185 files, +45,945/−3,336; 23 commits)**:
  - **`maya-ds4`**: v1.2.34's large DS4 batch and v1.2.35's DS4 fixes: EXL3 1214 quants and native Blackwell
    `sm_120a` kernels (off-path), built-in MTP / DSpark VRAM budgeting (`#1912`), loopback mixed-GPU splits and
    `MAYA_POOL_BIND` / `MAYA_POOL_PEER` (`#1968`), per-device indexer scratch (`#1970`), active ablation row check
    (`#1973`), strict CLI `num()` range checks (`#1954`), plus new default-on HIP paths (`DS4_CHUNK_ALIAS`,
    `DS4_EG_COL_OUTER`, `DS4_INDEX_SHARD`, `DS4_SKIP_HEAT`, `DS4_HAND_SHARD`, `DS4_HC_BATCH`, `DS4_ATTN_W_CACHE`,
    `DS4_ATTN_F16_OUT`). `ds4_kernels.cu` also rewrites `topk_kernel`, `route_publish_kernel` and `moe_combine`
    (`moe_combine_f4_kernel`, `finish_rope_only_kernel`, fused HC post), and `ds4_model.cu` adds attention-weight
    caching / `gemm_cached` and the dense GEMM slab plumbing.
  - **GLM (`maya`)**: engine sources untouched; `src/core` only `serve/frontend.py` GLM tool-call parser recovery
    (`#1959`). GLM kernels and tuning unchanged (sl1b2, RDNA3 dense GEMVs, hipBLASLt `100202`, int8 KV); zero
    `glm stall:`, no `glm hc: ... refused`.
  - **Qwen4 / Intel / installer**: Qwen4 asymmetric KVarN KV caches, rolling FP16 tail, opt-in CUDA KV streaming and
    DFlash2 (`#1938`), unified-memory plan fix (`#1768`), attribution notice; Intel Arc Pro B65/B70 AOT SYCL and
    XMX (`#1925`); nemochonk SMT default threads (`#1957`), Windows ARM64 (`#1933`), cross-vendor CUDA+HIP
    (`#1868`); updater hardening and README community benchmark rows. `PY_PACKAGES` unchanged.
  - **Lossy-default audit**: no new lossy default on the deployed serving paths. Precision-changing switches stay
    opt-in and off: `DS4_AR_Q8`, `DS4_EG_Q8`, `DS4_YOCO_CACHE`, `DS4_GATE_BLAS`, `DS4_MOE_SLAB_AR`, `DS4_HC_BF16`,
    `DS4_HC_INV_REUSE`, `MAYA_DS4_FLY_WINDOW`, `DS4_PROMPT_FAST`, qwen4moe KVarN / DFlash2 / CUDA KV streaming,
    nemochonk `--kv auto`. `DS4_CHUNK_ALIAS`, `DS4_INDEX_SHARD`, `DS4_HAND_SHARD` and `DS4_ATTN_W_CACHE` are
    precision-preserving; `DS4_ATTN_W_CACHE` is not lossy (same FP16 weights and FP32 accumulation, canonical answer
    hashes) but is a prefill regression on this gfx1100 pair (below), so the DS lanes pin `DS4_ATTN_W_CACHE=0`.
- **Verification (3 production lanes through llama-swap, stock 1.2.35)**:
  - 7/7 gates on all lanes + GLM `:ablation` (4K `prompt_tokens` 1,146 both DS lanes, 10,579 GLM plain/alias): 6/6
    gate.py (chat, tool call, `reasoning_effort: none`, primes, fenced code, 420x420 picture) + gate4k.py (3840x2160
    picture). Cold starts `27.8 / 26.2 / 40.1 s` (DS / abiray / GLM; 1.2.33: `54.0 / 45.0 / 37.1 s`).
  - Live configs match the repo copies (no `differs from the repo copy` line on any lane); GLM vision footprint
    pinned 4711 MiB; slots preserved: DS vanilla 4 / 24 MB, abiray 2 / 12 MB, GLM 2 / 227 MB (no pack rebuild).
  - Reserves: DS new build key (adds `mtp 0 lookup 0`; n_mtp=0, lookup=0 -> `draft_reserve` 0), first start free
    1,624/1,622 MiB with `late` 0 (1.2.33: 1,604/1,596), no reserve-short restart; 4,579 VRAM experts (2,460 + 2,119
    vs 1.2.33 2,440 + 2,108 = 4,548; `DS4_CHUNK_ALIAS` frees ~270 MB/GPU); adaptation warnings stepped 256/256 to
    384/384; clean state-probe re-recorded `late` 64/64. GLM 1,202/676 MiB beside 1,200/650 (`late` 0/32). The
    expected `--tp 2` uneven-block warning appears on both DS lanes.
- **512K ladder (tune trees, `cache_n` 0, stock 1.2.35)**:
  - **DS (2 runs x 2 reps/level = 4 reps a level)**:
    - r1: 40 % pp `979.00 / 1,048.20` (mean **1,013.60**), tg `31.50 / 33.10` (mean **32.30**); 85 % pp
      `954.50 / 958.70` (mean **956.60**), tg `33.00 / 32.60` (mean **32.80**).
    - r2: 40 % pp `991.60 / 1,072.40` (mean **1,032.00**), tg `31.90 / 34.00` (mean **32.95**); 85 % pp
      `954.70 / 955.70` (mean **955.20**), tg `33.30 / 33.20` (mean **33.25**).
    - Pooled: 40 % pp mean **1,022.8** (-22.5 % vs 1.2.33's 1,319.0), tg mean **32.6** (+20.8 %); 85 % pp mean
      **955.9** (-21.2 % vs 1,213.2), tg mean **33.0** (+21.4 %). The 85 % pp is below the 1,000 t/s guideline.
      Answer identity: thinking-off `2665db3a…` both runs (canonical), thinking-on `1eed273d…` r1 (documented
      variant) and `a68ac5c2…` r2 (canonical). Floors 636/386 MiB (r1) and 1,043/770 MiB (r2); `MemAvailable`
      10.3-11.6 / 10.6-11.9 GiB; swap free 67,207-68,696 MiB.
  - **GLM (1 run x 1 rep)**:
    - r1: 40 % pp **1,198.40** / tg **17.60** (accept 0.7845), 85 % pp **1,206.10** / tg **18.20** (accept 0.7536).
    - Pooled comparison: 40 % pp 1,198.4 vs 1.2.33 pooled 1,181.4, tg 17.6 vs 18.2; 85 % pp 1,206.1 vs 1,182.75,
      tg 18.2 vs 17.7 - parity within the unchanged engine's run-to-run spread. Answer probe `9eec69b5…` (canonical,
      returned after 1.2.33's `f8e30bbe…` variant). Floors 291/547 MiB, `MemAvailable` 9.0-10.2 GiB, swap free
      68,430-68,492 MiB.
- **DS prefill regression investigation**:
  - Same-hour 1.2.33 control (`ab1233_point.sh ctrl`, `REPS=1`, results `ds-b1233-ctrl`): 40 % pp **1,309.40** /
    tg **26.10**; 85 % pp **1,197.60** / tg **27.40**; hashes `a68ac5c2` / `2665db3a` - confirms a real 1.2.35
    release effect, not host state.
  - 52K probe: 1.2.33 `ctl1233` pp `1,154.2 / 1,082.6 / 1,135.0` (mean 1,124), tg52 25.23; 1.2.35 stock
    `927.9 / 955.2 / 956.3` (mean 946, -16 %), tg52 29.02 (+15 %). 1.2.35 knob screen (52K pp / tg52): ctl
    946/29.02, `DS4_CHUNK_ALIAS=0` 950/29.12, `DS4_EG_COL_OUTER=0` 909/33.95, `DS4_INDEX_SHARD=0` 933/29.30,
    `DS4_SKIP_HEAT=0` 979/30.98, `DS4_HAND_SHARD=0` 917/27.50, `DS4_HC_BATCH=0` 952/28.23; none restores pp.
  - Profiling one 52K prompt with `rocprofv3 --kernel-trace --stats` (temporary container with `libdw1` added; tune
    tree): dense GEMM `Cijk` kernels total **19.11 s** in 1.2.35 vs **6.84 s** in 1.2.33 (sum over both GPUs;
    1.2.35 `HSS_BH_MT64x32x8` 14.87 s / 2,921 calls, `HHS_BH_MT64x64x16` 1.69 s / 8,800, `HSS_Bias MT96x96x32`
    1.71 s / 585; 1.2.33 `HSS_Bias MT96x96x32` 5.91 s / 15,845 + 0.74 s `MT128x256x16` / 163). The wait kernels are
    the same size (`wait_flags_kernel` 40.93 s vs `xfer_get_kernel` 40.49 s; the CPU-lane expert streaming wait
    dominates).
  - Root cause: 1.2.35's new default-on `DS4_ATTN_W_CACHE` caches the reconstructed FP16 attention weights
    (`wq_b`, `wo_a`, `wo_b`, and shared-expert weights in the overlap branch) and then runs the projections through
    `gemm_cached` -> `cublasGemmEx` (HIP shim: `hipblasGemmEx` / rocBLAS) instead of the stock `gemm()` path's
    `lt::gemm` (hipBLASLt picked algorithms). On gfx1100 those rocBLAS dense kernels are much slower for these
    shapes; the cache engages on this TP2 lane whenever `attn_slabs.size() > 1` (the 16K chunk exceeds `c.A`), even
    though `slab_ar` itself is `nm > 2` only. `DS4_ATTN_W_CACHE=0` restores the hipBLASLt path: 52K quick probe pp
    **1,213.7** (wall 43.8 s) vs stock 948.4 (55.8 s), canonical hashes `a68ac5c2` / `2665db3a`.
  - 512K ladder with `DS4_ATTN_W_CACHE=0` (arm `wcache0`, one run, `REPS=1`): 40 % pp **1,219.60** / tg
    **31.70**; 85 % pp **1,112.70** / tg **34.10**; both `cache_n` 0, canonical hashes `a68ac5c2` / `2665db3a`.
    Against the stock 1.2.35 pooled ladder this is +19.2 % pp at 40 % and +16.4 % at 85 % (tg -2.8 % / +3.3 %,
    inside the stock run spread); both levels clear the 1,000 t/s pp and 25 t/s tg targets. The ~7 % gap to the
    1.2.33 control (1,309.4 / 1,197.6 at 05:50) matches host drift: the 07:20 run had load average ~12 from
    background btrfs/kcryptd writeback, which also depressed the fresh 1.2.33 52K profile from 1,154 to 988.
- **Adopted**: `DS4_ATTN_W_CACHE=0` in both DS lane configs (vanilla and abiray, identical env) and documented in
  `deploy/maya/README.md`; the GLM lane is untouched. With the pin, 1.2.35 keeps its ~20 % decode gain and returns
  DS prefill above the 1,000 t/s guideline, while GLM stays at parity. The live fedora-tuf checkout still runs the
  stock 1.2.35 config until the repo change is committed and pulled.
- **Follow-up**: upstream `DS4_ATTN_W_CACHE` (default on in 1.2.35) selects a slow rocBLAS dense GEMM path on
  gfx1100; candidate issue report to `mw00/project-maya`. Revisit the pin when upstream fixes or gates the cache
  for small TP groups.

# 20261222 NemoChonk Nano lane bring-up (Maya 1.2.35)

- **Deployment**: new lane `nemochonk-nano-mxfp4` (NemoChonk-Nano-95B-A7B-Preview Maya-L MXFP4, the lossless
  quant) on the stock 1.2.35 image. Shards and mmproj live at `/mnt/unenc-xfs2/models/maya/nemochonk-nano-maya-l/`
  (the model disk `/mnt/unenc-xfs` is 90% full; all four files sha256-verified against the image's
  `tools/nemochonk/download.json` @ `111ec930…`), lane tree `/mnt/unenc-xfs/maya/nemochonk-nano-mxfp4`
  re-provisioned clean by the 1.2.35 setup (2026-12-22; the stale 1.2.33 data tree and `maya-nc-setup` container
  removed), config `deploy/maya/configs/nemochonk-nano-mxfp4/maya-nemochonk-mxfp4-hip.json` (`--max-context 524288
  --kv f16 --gpus 0,1 --reserve-gb 3.0 --ram-gb 32 --drafting auto --mmproj … --ablate … --ablate-default off`,
  env `MAYA_NC_PROFILE`, `MAYA_NC_SLOT_*`), llama-swap entry with the `:ablation` filter. Full record:
  [notes/nemochonk/nano-95b-preview.md](nemochonk/nano-95b-preview.md).
- **Load-speed finding**: the 1.2.33 attempt never became healthy in 600 s (RAM-tier anon copies swapped into zram
  under `vm.swappiness` 60/30; with swappiness 0 the cold load still crawled through mmap page-fault reads at
  ~50-110 MB/s, 10-20 min; the `MAYA_NC_MMAP_EXPERTS=1` arm loaded warm in ~7 s but failed the 4K gate and decoded
  at a few tok/s). 1.2.35's backend replaced that path with O_DIRECT chunked uploads (`upload_h2d_chunked`/
  `tiers::DirectFile`): `[experts: 7935 VRAM, 6401 RAM (CPU 16T/1N avxvnni-i8), 0 SSD]; ready in 21.02 s`, host
  30 GB used / swap flat, VRAM 23.54 + 23.70 GB.
- **Vision**: in-engine `nc_vision` over the BF16 mmproj (no `maya-vision`, no `VISION_FOOTPRINT_MB`); the mmproj
  caps pictures at 1540 px (`max_image_size`; patch 14 x merge 2 = 28 px/token), and the engine has no flag to
  raise it - no budget knob applies (GLM `vision.max_tokens` / DeepSeek `DS4_VISION_TOKENS` are N/A). 3840x2160 ->
  1540x868, 1705 rows, 1766 prompt_tokens.
- **Verification (through llama-swap)**: 6/6 `gate.py` + `gate4k.py` pass (4K resize logged, answer correct);
  first load 25 s trigger-to-response; `/health` `max_context` 524288, `images` true, `ablate` available/default
  false; `:ablation` alias resets the conversation cache as designed; clean stop wrote `slots.ncslots` (127 MB) +
  `nc-eprof.bin` and the next start read the parked conversation back (ready 21.31 s). No speed ladder (speed is
  not a goal). Open: ablation quality eval (notes/TODO.md), OBLITERATED set staged for a possible uncensored lane.
- **Leftovers cleaned**: exited `maya-nc-setup` container, stale 1.2.33 lane-tree state (config/answers,
  token-savings, old eprof/config), temporary test scripts; the older `q4-setup-*` containers from the deferred
  Qwen4 attempt were left untouched.

# 20261225 Maya 1.2.40: v1.2.36–1.2.40 window (Hy4.1-Flash release, NemoChonk/DS4/serve fixes), parity

Current deployed version (`v1.2.40`, commit `243688c065ab1523527731a01f3d8401809177f4`, 153 commits over `1.2.35`
spanning releases v1.2.36–v1.2.40; deployed in `deploy/llama-swap.config.yaml` at commit `8fe94a7`). v1.2.40 itself
is the Hy4.1-Flash release (engine not deployed; hy4/sycl/cuda/docs/tests only) - the window's changes for our four
lanes land in v1.2.36–v1.2.39.

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.40-rocm-gfx1100`, digest
    `sha256:362d38201d93d033d13c2f0bfae06189201660415e3360ea7aac00e9dbe65fbf` (30,356,896,001 B on fedora-tuf; CI
    run `51760136305` / job `160013290371`).
  - Build: CI docker build step 37 min 58 s (09:10:45 -> 09:48:43; 1.2.35: 32 min 36 s), push 26 s; built size on
    the builder 22,590,368,537 B.
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…` (setup.py pin matches; the
    workflow gate passed), the hipBLASLt table (`gfx1100-glm-hipblaslt-100202.txt` present), `setup.py` `PY_PACKAGES`
    (venv imports OK), session ABI `0.1.27` (`project(maya VERSION 0.1.27)` unchanged). `maya-ds4 --version`:
    `maya-ds4 1.2.40 (build 243688c0…)`; `maya-nemochonk` / `maya-qwen4moe` `0.1.0-dev` + attribution notice.
    Workflow smoke tests all OK: engine `--help`/`--version`, `ldd` clean on all five binaries, stamps
    (`src=e4a9030b…` engines / `5efde8f1…` vision), venv, `maya.py --help`.
- **Diff classification (221 files, +38,099/−4,672; 153 commits, v1.2.36–v1.2.40)**:
  - **`maya-ds4`**: stability/validation/parallel fixes - multi-mark prefill reserve guards, over-context refusal
    before state mutation (`#2118`), TP prompt-ring equalization across ranks + YOCO backup THP fix (`#1999`),
    slot validation (loaded tokens vs vocab, picture marks, `.bin`/`.meta` token match, `#2142`) and
    `tensors.txt` file-index validation (`#2150`), expert-pruned DSpark packing (`#2116`, off-path), bit-exact
    MXFP4 kernels (`#1974`, `#2139`, off-path for IQ2_XXS), CPU-lane AVX2 IQ2_XXS/IQ2_S Zen 3 forms (`#2135`),
    opt-in knobs (`MAYA_DS4_ENGRAM_PIN_THREADS` `#1931`, `MAYA_DS4_INDEX_TC_MIN_N` `#2108` default 0,
    `MAYA_DS4_FAT_MXFP4` `#2137` off, `DS4_MTP_GRAPH` `#2096` off). Every deployed knob parses identically; no
    default flips in the range (`DS4_KV_ONE`/`DS4_FIN_FOLD` were already HIP-default-on at 1.2.35;
    `DS4_ATTN_W_CACHE` still default-on, pinned `=0`).
  - **GLM (`maya`)**: prefill staging ring widened NG=8 (automatic; opt-in W16 cache / CPU min-T gate / MMQ knobs),
    opt-in `MAYA_GLM_KDA_WY` (CUDA sm_80+ only), opt-in `MAYA_GLM_TP_SLICE_READ=1|2`, EXL3 RDNA3 WMMA dense
    prefill kernels (EXL3 path only), GLM link-mode fail-closed helper faults (no iGPU helper deployed), shared
    CPU AVX2 Q3_K rows (IQ2_S off-path). Engine core sources otherwise unchanged; int8 KV, 16K chunks, prestage
    160, the tuning table and the auto split all unchanged.
  - **NemoChonk (`maya-nemochonk`)**: `--parallel 2..8` concurrent drafting + `think_open` inline thinking-budget
    closing + MMI1 picture capacity 64 pics/256 MiB -> 1,024/1,024 MiB (v1.2.36); opt-in asymmetric KVarN KV +
    rolling FP16 tail (`#2149`, ROCm tested; not adopted - lane pins `--kv f16`, TODO); v1.2.39 startup (opt-in
    `MAYA_NC_UPLOAD_THREADS` TP-only, `MAYA_NC_PREFAULT`, `MAYA_NC_UNMAP_BG`, slice-by-8 CRC, mapped slot file),
    prefix share (needs `--parallel`), per-GPU `--reserve-gb` (`#2011`, single value still every GPU), TP index /
    batch / step knobs (TP-gated or CUDA-only: `KV_STAGE`/`TP_IDX0`/`IDX_POOL`/`WS_ALIAS`/`BATCH`), SSD I/O pool
    and prefetch (our lane has 0 SSD experts), on-demand vision GPU knob (we use GPU 0 default). Layer-split
    kernels/tuning unchanged.
  - **Server/frontend**: DSML quoted tool-call handling + reasoning salvage (`#2143`), per-request
    `thinking_budget`/`reasoning_budget`/`answer_reserve` (`#2148`), `MAYA_START_TIMEOUT_S` + 503 on failed
    restarts + dead-engine restart in `_sliced`, per-request Monitor bars (`#2066`), input hardening;
    `vision_footprint()` (the `vision-memory.json` cache key) and `chat_template_path()` byte-identical.
  - **Lossy-default audit**: no new lossy default on the deployed serving paths. Opt-in / off / not deployed:
    NC KVarN (opt-in), hy4 4-bit latent KV, qwen4 8-bit KV, `MAYA_NC_KV_STAGE` (CUDA-only, logits order), the DS4
    opt-ins above. `DS4_ATTN_W_CACHE` remains default-on and stays pinned `=0`; the upstream issue follow-up from
    20261222 is still open (nothing in this window addresses gfx1100 hipBLASLt).
- **Verification (4 production lanes through llama-swap, stock 1.2.40, 2026-12-25)**:
  - Gates: 6/6 `gate.py` + `gate4k.py` on all four lanes; GLM and NC `:ablation` aliases also 6/6 + 4K. 4K
    `prompt_tokens`: 1,146 both DS lanes, 10,579 GLM plain+alias, 1,766 NC plain+alias. Health: version `1.2.40`
    on every lane; GLM `videos: true`; NC `thinking_levels [low, high, max]`, `history_thinking: true`; both GLM
    and NC `ablate` available / default false; DS lanes ablate unavailable (no direction file).
  - Cold starts: `28.4 / 28.3 / 49.1 / 25.4 s` (DS 1214 / abiray / GLM / NC; 1.2.35: `27.8 / 26.2 / 40.1 s`;
    NC engine `ready in 22.03 s` vs 21.02 s).
  - Live configs: no diff line on 1214 / GLM / NC. Abiray printed the entrypoint diff line once: its stale live
    env (from before the 2026-12-22 `DS4_ATTN_W_CACHE=0` pin commit, the lane had not been restarted since) lacked
    that key; the repo copy was reinstalled (`env` only - no upstream migration, nothing ported). Slots preserved:
    DS 229 conv / 9.85 GB, abiray 1 / 0.01 GB, GLM 1 / 0.24 GB, NC slot file read 5 conversations, restored at
    23,145 ms. No pack rebuild.
  - Reserves: DS 1,622 / 1,626 MiB free beside reserve 1,664 (`late` 0), 4,544 VRAM experts (2,356 + 2,188;
    12-24: 4,560); abiray 1,620 / 1,622; adaptation warnings stepped as designed. GLM 1,210 / 678 MiB beside
    1,200 / 650 (`late` 32), split `[0,24)/[24,45)+MTP`, int8 KV, 16K chunks, prestage 160, borrow
    4,923 / 5,537 MB, vision footprint pinned 4,711 MiB (cap 12288). NC `GPU0:18L/23.7GiB GPU1:22L/29.0GiB +MTP
    [experts: 8307 VRAM, 6029 RAM (CPU 16T/1N avxvnni-i8), 0 SSD]`, kv f16 5.62 GiB, ablate default off. The
    expected `--tp 2` uneven-block warning appears on both DS lanes.
  - Answer identity: GLM `9eec69b5…` canonical; NC greedy `781ffb05…` / thinking-off `34e55308…` canonical;
    abiray `a68ac5c2…` / `2665db3a…` (matches the 1017 canonical hashes; first abiray record); DS 1214
    thinking-off `2665db3a…` canonical, thinking-on `63cc0a7d…` (new baseline - 1214 re-quant weights differ from
    1017's `a68ac5c2…`).
- **512K ladder (production lanes through llama-swap, out 1%, `cache_n` 0 on every DS rep; NC 40 % reps report
  `cache 13` = the 13-token template wrapper, as on 12-23)**:
  - **DS 1214 (2 reps)**: 40 % pp **1,290.35** / tg **32.15** (reps 1246.80 / 1333.90 pp, 31.30 / 33.00 tg);
    85 % pp **1,111.45** / tg **32.65** (1076.40 / 1146.50, 32.70 / 32.60). Against 12-24's baseline
    (1,367.1 / 31.20 and 1,199.4 / 32.75): −5.6 % / −7.3 % pp, tg flat. **Not the bump**: same-hour A/B control
    (52K pp probe, direct container, tune tree, alternating images) 1.2.35 `1138.7 / 1131.4 / 1021.6 / 1150.4`
    (median 1,135) vs 1.2.40 `984.3 / 1127.9 / 1146.8 / 1038.3` (median 1,137) - parity, both bimodal under
    host noise, and today's host sits ~6.5 % under the 12-22 probe (1,213.7). Floors during the ladder:
    1,090 / 842 MiB min free, MemAvailable min 10.9 GiB; `swap_free` dipped 67.4 -> 49.2 GiB during the 85 %
    prefills (zram; the 12-24 baseline ran flat) - an ambient host condition, worth a glance next ladder.
  - **GLM (1 rep)**: 40 % pp **1,151.10** / tg **19.30** (accept 0.8101); 85 % pp **1,212.40** / tg **16.90**
    (accept 0.7637). vs 1.2.35's 1,198.40 / 17.60 and 1,206.10 / 18.20 - pp parity at 85 %, 40 % inside host
    drift. Same-hour 52K A/B: 1.2.35 `846.4 / 863.8` (mean 855) vs 1.2.40 `876.5 / 878.1` (mean 877) = +2.6 % -
    no regression.
  - **NC (2 reps)**: 40 % pp **1,743.65** / tg **50.90** (accept 0.5504); 85 % pp **1,528.05** / tg **42.85**
    (accept 0.5406) vs 1.2.35's 1,772 / 50.9 and 1,551 / 43.9 - −1.6 % / −1.5 % pp, parity. Floors 603 / 488 MiB,
    MemAvailable min 26.0 GiB, swap free >= 67.6 GiB (flat).
- **Deferred** (opt-in knobs not screened this bump; notes/TODO.md): NC `MAYA_NC_PREFAULT`/`UNMAP_BG`, NC KVarN KV
  trial, `MAYA_DS4_ENGRAM_PIN_THREADS`, GLM `MAYA_GLM_TP_SLICE_READ` + `MAYA_GLM_PREFILL_CPU_MIN_T`.
- **Records**: `/mnt/unenc-xfs/maya/tune/gate1240/` (gates, cold starts, entry/engine logs, health),
  `/mnt/unenc-xfs/maya/tune/ladder1240/` (ladders + vram csv), `/mnt/unenc-xfs/maya/tune/ab1240/` (same-hour
  A/B 1.2.35 vs 1.2.40), tune tree `/mnt/unenc-xfs/maya/dsv41f1214-iq2xxs-tune`.

# 20261228 Maya 1.2.44: v1.2.41–v1.2.44 window (Hy4.1/Inkling releases, DS4/NemoChonk/serve fixes), parity; DS4 fresh-key first-start GPU fault found

Current deployed version (`v1.2.44`, commit `ccad28156d673d34e767ceaacef4e43f4d0fe7c8`, 155 commits over `1.2.40`
spanning releases v1.2.41–v1.2.44; deployed in `deploy/llama-swap.config.yaml` at commit `f3cb6e9`). Most of the
window is Hy4.1-Flash/Inkling 2/qwen4 (engines we do not build); the changes for our lanes are DS4 fixes,
NemoChonk fixes/controls and serve behavior. The OpenUncensored 1214 lane (replacing abiray 1017, deployed today
before this bump) was included in the verification.

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.44-rocm-gfx1100`, digest
    `sha256:ed3e21436467030682b70f000472b21c938dcf7281328dc209012c991ce25ae8` (30,370,142,953 B on fedora-tuf; CI
    run `52261300343` / job `161615565943`).
  - Build: CI docker build step ~33 min 11 s (09:02:43 -> 09:35:54; 1.2.40: 37 min 58 s), push ~25 s; built size on
    the builder 22,600,742,403 B.
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…` (setup.py pin matches; the
    workflow gate passed), the hipBLASLt table (`gfx1100-glm-hipblaslt-100202.txt`, 62 rows), `setup.py`
    `PY_PACKAGES`, `tools/nemochonk/download.json` digests, session ABI `0.1.27` (`project(maya VERSION 0.1.27)`
    unchanged), `maya-vision` sources. `maya-ds4 --version`: `maya-ds4 1.2.44 (build ccad2815…)`. Workflow smoke
    tests all OK.
- **Diff classification (149 files, +34,242/−3,597; 155 commits, v1.2.41–v1.2.44)**:
  - **`maya-ds4`**: HIP `topk_merge_kernel` dynamic-LDS sizing (#2062 - the decode regression past 154K context on
    dual RX 7900 XTX TP2, our topology), CPU-lane pool `start`/`wait` serialization against `run` (#2113, ours
    runs RAM-tier experts at 512k), first drain-fault details logged before the fail-closed latch (#2167), MXFP4
    expert-cache swap fence (#2166, off-path), `--reserve-mib` < 512 MiB cold-start HIP floor + `vram_late`
    shortfall tolerance for reserves < 512 MiB (#2162; our 1,664 MiB reserve keeps the 64 MiB tolerance, off-path),
    multi-GPU YOCO split-chunk remote KV staging fix (cone still opt-in), parallel prompt lookup hit-rate gating
    (`MAYA_DS4_PARALLEL_LOOKUP` default on, only under `--parallel`, no lane sets it), DraftPolicy convex-cost
    fix + zero-draft cooldown (shared spec, 99f3e439), HC vec8 kernels guarded to T > 16 (T <= 16 falls back,
    parity), `MAYA_EXPERT_DIRECT=0` honored in the O_DIRECT pack path and the GLM loader (default unchanged, not
    set), `DS4_STREAM_PRIO` (default keeps today's high-priority streams on the TP pair), IQ1_M VNNI self-check +
    RDNA 4 IQ1 prefetch off-path, MXFP4 `mx_down_rows2` NE=2 off-path, CUDA-only (Blackwell sm_120, DSpark
    sampled/chaining opt-ins, cross-group chunk signals, `MAYA_DS4_RHELPER_TP`). `DS4_ATTN_W_CACHE` still
    default-on, pinned `=0`; the upstream issue from 20261222 saw nothing new for gfx1100 hipBLASLt.
  - **GLM (`maya`)**: engine core unchanged except `glm_model.cu` honoring `MAYA_EXPERT_DIRECT=0` (default
    unchanged); shared `rdna_wmma.hpp` change is `__GFX12__`-only; shared `hip_compat` `__nanosleep` constant
    immediates (#2213) and the shared `sampler.cu` top-k coarse pre-filter (#2014, total-order rank reviewed).
    `chat_template_path()` still swaps GLM-5 packs for `serve/glm5_chat_template.jinja`, `vision_footprint()`
    unchanged, `/v1/models` still omits `owned_by`.
  - **NemoChonk (`maya-nemochonk`)**: streamed tool-call empty `{}` arguments fix (#2235), bounded MTP lockout
    cooldown + automatic re-probe (#1935), prefill staging ring hardening (CUDA/HIP, #2277), mixed IQ/BF16 CUDA
    prompt path (#2263, Maya quants unaffected), vision encode skip for pictures wholly inside a reused KV prefix
    + adaptive picture-embedding cache budget `MAYA_NC_VISION_CACHE_MIB` (auto 1/32 of host RAM clamped
    512..4096 MiB -> 2,002 MiB on this host; was a fixed 512 MiB / 64 entries, #2215), thinking controls
    (`MAYA_NC_THINK_OFF=1`, `preserve_thinking=false`/`clear_thinking=true`; opt-in, not adopted), `seal4`
    streaming KV dashboard option (Volta, off-path), and opt-in knobs not adopted (Q8 float activations, Q8_0
    draft head, fast/striped indexing, external-VRAM reserve accounting, `nostall` host alloc, batched parallel /
    graph replay, lookup-JSON, MTP draft vocab).
  - **Server/frontend**: HTTP/1.1 chunked keep-alive streaming (HTTP/1.0 fallback), loop guard: `MAYA_LOOP_P_MAX`
    default 4,096 (was a fixed shorter limit), temporary thinking penalties end before answer sampling
    (ba0cac29), mid-turn harness reminders no longer reset loop detection across turns (#2164), `POST
    /apply-template` (#2015), stale live decode metrics fix (#1828), UTF-8 stdout in the `model_pull` child.
  - **Lossy-default audit**: no new lossy default on deployed paths. The only default flips are Hy4.1's
    (`--kv q8` default, not built; Hy4 FP8 prompt attention made strictly opt-in `HY4_ATTN_FP8=1`). All new NC/DS
    switches are opt-in/off. `DS4_ATTN_W_CACHE` remains default-on, stays pinned `=0`.
- **DS4 fresh-key first-start GPU fault (1.2.44 finding, candidate upstream issue)**: the `vram-late.txt` key
  includes the engine build stamp (`0.1.27 Dec 28 2026 09:12:40`), so the first start of a freshly built image on
  a DS lane has no `late` figure: free VRAM drops 1,618 -> 1,596 -> 1,408 -> 1,294 MiB over the first three
  requests (late warnings step 96 -> 256 -> 384 MiB beside the 1,664 reserve) and the next small request dies
  with `Memory access fault by GPU node-2 (...): Reason: Page not present or supervisor privilege` (exit -6,
  SIGABRT). The server auto-restarts the engine and recovers, and the 384 MiB figure is saved; every later
  start (late kept: ~2,000 MiB free with load) is clean. Seen in 3/4 1.2.44 no-late starts (production DS 1214
  gate at the 4th request, production openuncensored gate at the 5th, tune-tree direct attempt 3 at the 4th)
  vs 0/3 1.2.40 no-late starts (tune tree, empty `vram-late.txt`) and 0 crashes in every settled-late start
  (restarts, 3 DS cold repro rounds, tune late384 arm, gate rerun, ladders, A/Bs). All three DS lane trees now
  carry the Dec-28 figure (vanilla 384/384, openuncensored 288/288, tune tree seeded 384); a fresh pack or a
  cleared `vram-late.txt` on a DS lane will hit it once more. Experiments: `/mnt/unenc-xfs/maya/tune/crash1244/`
  (no-late vs late384), `crash1244_1240/` (1.2.40 empty-late 3 rounds clean), `repro1244_ds.sh`.
- **Verification (4 production lanes through llama-swap, stock 1.2.44, 2026-12-28)**:
  - Lanes: `dsv41f1214-iq2xxs`, `dsv41f1214-iq2xxs-openuncensored`, `glm-5.3-flash-iq2s`,
    `nemochonk-nano-mxfp4`.
  - Gates: 6/6 `gate.py` + `gate4k.py` on all four lanes; GLM and NC `:ablation` aliases also 6/6 + 4K. 4K
    `prompt_tokens`: 1,146 both DS lanes, 10,579 GLM plain+alias, 1,766 NC plain+alias. Health JSONs identical
    to 1.2.40 except version (`1.2.44`).
  - Cold starts: 23.0 / 25.0 / 34.1 / 34.6 s (ds / ou / glm / nc; 1.2.40: 28.4 / abiray 28.3 / 49.1 / 25.4 s;
    NC engine `ready in 21.71 s`).
  - Live configs: no diff line on ds / glm / nc. ou printed the entrypoint diff line once: the 1.2.40-era live
    config's `installer` block differed from the repo copy; the repo copy reinstalled (no upstream migration, not
    ported).
  - Slots preserved: ds 234 conv / 11.19 GB, ou 5 / 1.28 GB, glm 3 / 5.83 GB, nc 3 conversations read from
    `slots.ncslots`.
  - Reserves: DS 2,002 / 2,004 MiB free with load (reserve 1,664 + 384 late kept), 4,467 VRAM experts (2,316 +
    2,151); ou settled 288 late; GLM 1,520 / 966 MiB beyond 1,200 / 650 (320 late), split [0,24)/[24,45)+MTP;
    NC `GPU0:18L/23.7GiB GPU1:22L/29.0GiB +MTP [experts: 8308 VRAM, 6028 RAM (CPU 16T/1N avxvnni-i8), 0 SSD]`,
    picture cache budget 2,002 MiB.
  - Answer identity: DS 1214 on `63cc0a7d…` / off `2665db3a…` (both 1.2.40 canonicals); ou on `f2f6256f…` /
    off `2665db3a…` (off matches the vanilla 1214 off hash); NC `781ffb05…` / `34e55308…` (both canonical).
  - **GLM greedy bits probe is bimodal, pre-existing**: the probe produces `9eec69b5…` (the recorded canonical)
    or `f8e30bbe…` (texts diverge mid-answer in the `primes(n)` code) on both images: 1.2.44 2×9eec + 2×f8e3,
    1.2.40 3×9eec + 1×f8e3 over 4 probes each on the tune tree (`/mnt/unenc-xfs/maya/tune/glm_det1244/`). Not a
    1.2.44 change; earlier bumps' single probe runs hit the canonical branch.
- **512K ladder (production lanes through llama-swap, out 1 %, `cache_n` 0 on every DS rep; NC `cache 13` =
  template wrapper as before)**:
  - **DS 1214 (2 reps)**: 40 % pp **1,317.55** / tg **33.30** (reps 1259.80 / 1375.30 pp, 33.40 / 33.20 tg);
    85 % pp **1,175.95** / tg **33.35** (1174.40 / 1177.50, 33.80 / 32.90). Against 1.2.40 (1290.35 / 32.15 and
    1111.45 / 32.65): +2.1 % / +3.6 % and **+5.8 % / +2.1 %**. Floors 1,311 / 914 MiB, MemAvailable min
    13,975 MiB, swap_free dipped 74.4 -> 58.0 GiB during the 85 % prefills (zram, ambient).
  - **GLM (1 rep)**: 40 % pp **1,153.90** / tg **19.70** (accept 0.7586); 85 % pp **1,237.50** / tg **21.60**
    (0.7884). vs 1.2.40 (1151.10 / 19.30 and 1212.40 / 16.90, accept 0.8101 / 0.7637): pp +0.2 % / +2.1 %, tg
    +2.1 % / +27.8 % (the 85 % jump tracks acceptance; the same-hour 52K probe shows pp parity and tg 9.3 -> 9.6).
    Floors 523 / 661 MiB, MemAvailable min 12,007 MiB, swap flat.
  - **NC (2 reps)**: 40 % pp **1,818.20** / tg **49.85** (accept 0.5366); 85 % pp **1,582.15** / tg **43.05**
    (accept 0.5179). vs 1.2.40 (1743.65 / 50.90 and 1528.05 / 42.85): pp +4.3 % / +3.5 %, tg −2.1 % / +0.5 %.
    Floors 822 / 525 MiB, MemAvailable min 30,362 MiB, swap flat.
- **Same-hour A/B (52K pp probe, alternating direct containers on the tune trees)**:
  - DS (1.2.40 vs 1.2.44): 1.2.40 `1058.4 / 1188.2` (median 1,123.3) vs 1.2.44 `1197.6 / 1084.5` (median
    1,141.1) = +1.6 %, both bimodal (host noise, as at the 1.2.40 bump's A/B).
  - GLM: 1.2.40 `891.3 / 896.5` (mean 893.9) vs 1.2.44 `890.6 / 895.7` (mean 893.2) = −0.1 %, tg 9.3 vs 9.65.
- **Deferred** (opt-in knobs not screened this bump; notes/TODO.md): NC thinking controls
  (`MAYA_NC_THINK_OFF`, `preserve_thinking`/`clear_thinking`), NC picture cache budget watch/tune
  (`MAYA_NC_VISION_CACHE_MIB`), CUDA-only opt-ins (Q8 float, draft vocab, fast indexing, nostall, lookup-JSON,
  batched parallel/graph replay, reserve-covers-external), DS4 items (`MAYA_DS4_DSPARK_AUTO_YIELD`,
  `DS4_STREAM_PRIO=0` contingency, `MAYA_DS4_PARALLEL_LOOKUP` inactive without `--parallel`), plus the DS4
  fresh-key first-start fault as an upstream report candidate.
- **Records**: `/mnt/unenc-xfs/maya/tune/gate1244/` (gates, cold starts, entry/engine logs, health, bits, crash
  logs), `/mnt/unenc-xfs/maya/tune/ladder1244/` (ladders + vram csv), `/mnt/unenc-xfs/maya/tune/ab1244/`
  (same-hour A/B 1.2.40 vs 1.2.44), `/mnt/unenc-xfs/maya/tune/crash1244/` + `crash1244_1240/` +
  `glm_det1244/` (crash and determinism experiments), tune tree `/mnt/unenc-xfs/maya/dsv41f1214-iq2xxs-tune`.

# 20261229 Maya 1.2.45: stability/parsing wave (DS4 light_set fence + engram check, NC tool-call/MTP dedup), parity

Current deployed version (`v1.2.45`, commit `db0d0a23bd89298e04249e95fef00c9a44aa09bc`, 42 commits over `1.2.44`;
deployed in `deploy/llama-swap.config.yaml` at commit `4876570`). Small stability/parsing release: most of the
window targets Hy4.1 (not built) and Qwen4 (no lane); our paths get DS4 stability fixes, NemoChonk parsing/dedup
fixes and an additive `/tokenize` field.

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.45-rocm-gfx1100`, digest
    `sha256:c90477b870ac7c045f855c2e1239a5c9a9659e136e15fcb4019fbb3bea11dd65` (30,377,376,691 B on fedora-tuf; CI
    run `52444353864` / job `162234911135`).
  - Build: CI docker build step ~29 min 20 s (03:59:20 -> 04:28:40; 1.2.44: ~33 min 11 s), push ~21 s; engine
    layer 20 min 43 s, vision layer 7 min 34 s.
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…` (setup.py pin matches; the
    workflow gate passed), the hipBLASLt table (`gfx1100-glm-hipblaslt-100202.txt`, 62 rows), `setup.py`
    `PY_PACKAGES`, `tools/nemochonk/download.json` digests, session ABI `0.1.27` (`project(maya VERSION 0.1.27)`
    unchanged), `src/core` (GLM engine) and `tools/vision` untouched. `maya-ds4 --version`:
    `maya-ds4 1.2.45 (build db0d0a23…)`. Workflow smoke tests all OK (stamps: engines `9fbf60bd…`, vision
    `54e7b20d…`).
- **Diff classification (82 files, +4,013/−427; 42 commits, v1.2.44→v1.2.45)**:
  - **`maya-ds4`**: `#2308`/`#2325` event-fence `light_set`'s 16-slot compact-expert host ring (a staging slot
    could be overwritten while its async H2D copy was still in flight), function-local-static teardown, allocation
    retry throttling with sticky CUDA/HIP error clearing and one warning per device (the GEMM-tile fallback when
    the light scratch allocation fails); `#2157` validates `engram.bin` header and geometry against `ds4.txt` at
    load (vocab/layers match, layer ids in range and unique, eg table present); `#2298` opt-in
    `MAYA_DS4_SLOT_PREFAULT` (1/2/4/8 threads, `MADV_POPULATE_WRITE` before saving slot snapshots, default off;
    TODO screen); `#2249` extracts the `DS4_MARKOV_Q8` default rule into a unit-tested header - docs-only, the
    default-on rule existed since 1.2.34 and stays inert on our lanes (n_mtp=0). Off-path: `#2050` remote-helper
    shm cleanup (no helper), `#2311` Windows memcpy, `#2183` CUDA 12.0 Volta, RDNA4 pf gate (maya-hy4-only;
    gfx1100 still resolves opt=4).
  - **GLM (`maya`)**: engine sources untouched (`src/core` absent from the diff) - defaults carry over (sl1b2,
    RDNA3 dense GEMVs, hipBLASLt `100202`, int8 KV); zero `glm stall:`, no `glm hc: ... refused`.
  - **NemoChonk (`maya-nemochonk`)**: `#2290` preserves valid sibling `[TOOL_CALLS]` entries when another call in
    the turn has malformed JSON args (serve/frontend.py); `#2299` MTP embedding dedup accepts 2D/4D tensor pairs
    (`same_tensor_bytes` drops the n_dims equality, compares per-dim; counts unchanged on this lane); `#2314`
    striped-conversation merged-step guard and `#2283` opt-in `MAYA_NC_BATCH_FIT_CONVS=1` are gated on knobs we
    don't deploy. CUDA VMM `CUDA_VERSION` guard is compile-time (no HIP behavior change).
  - **Server**: `/tokenize` gains an additive `count` (media expansion) and `max_model_len`; the GLM lane's
    on-demand maya-vision counts from its cache or a 28×28 patch-grid estimate capped at `max_tokens` (12,288) and
    is never started; `#2032` mixed-GPU fallback/`maya-ds4` helper guard (no mixed pair here). Qwen4 (no lane):
    Xe1 SYCL SG16, draft-calibration persistence, shard hashes. Hy4 (not built): the DFly2 shadow-KV and
    RDNA/TP tweaks are all off our build.
  - **Lossy-default audit**: no new lossy default on any deployed serving path. `DS4_MARKOV_Q8` default-on is not
    new (since 1.2.34, already in 1.2.44), docs-only here, and inert (n_mtp=0); both new knobs are opt-in and off.
- **Verification (4 production lanes through llama-swap, stock 1.2.45, 2026-12-29)**:
  - Lanes: `dsv41f1214-iq2xxs`, `dsv41f1214-iq2xxs-openuncensored`, `glm-5.3-flash-iq2s`,
    `nemochonk-nano-mxfp4`.
  - Gates: 6/6 `gate.py` + `gate4k.py` on all four lanes; GLM and NC `:ablation` aliases also 6/6 + 4K. 4K
    `prompt_tokens`: 1,146 both DS lanes, 10,579 GLM plain+alias, 1,766 NC plain+alias. Health version `1.2.45` on
    every lane.
  - Cold starts: 24.5 / 26.0 / 36.1 / 35.5 s (ds / ou / glm / nc; 1.2.44: 23.0 / 25.0 / 34.1 / 34.6 s); NC engine
    `ready in 21.82 s` (1.2.44: 21.71 s).
  - Live configs: no diff line on any lane.
  - Slots preserved: ds 242 conv / 13.22 GB, ou 5 / 1.28 GB, glm 4 / 9.57 GB, nc 3 conversations from
    `slots.ncslots`.
  - Reserves: DS fresh-key first start ran clean (no crash, 1/1 - the 1.2.44 fault did not reproduce; the tune-tree
    1.2.45 A/B arm also ran clean on a fresh key): vanilla free 1,620 / 1,608 MiB (reserve 1,664; late 0 at
    plan), adaptation warnings stepped 96→192→256→384→416 and the new build key recorded late 416/416; 4,548 VRAM
    experts (2,358 + 2,190) and 4,169 RAM-store experts. ou first start free 1,616 / 1,618; late 416/384 (03:00
    416, 09:00 384). GLM late 352/352 beside 1,200/650 (1.2.44: 320/288), split `[0,24)`/`[24,45)+MTP`, int8 KV,
    16K chunks, prestage 160, borrow 4,923 / 5,537 MB, vision footprint pinned 4,711 MiB; zero
    `glm stall:`/`refused`. NC experts 8,308 VRAM / 6,028 RAM (unchanged vs 1.2.44), picture cache 2,002 MiB;
    tool-call gate passes (the `#2290` parser path).
  - Answer identity: DS 1214 on `f2f6256f…` / off `2665db3a…` (thinking-off canonical; thinking-on hit the
    documented near-tie variant `f2f6256f…` here - 1.2.44 recorded `63cc0a7d…`); ou on `fe141478…` / off
    `2665db3a…` (new on variant: the probe body diverges on a near-tie variable name, `ps` vs `out`, as seen
    across versions); GLM `f8e30bbe…` (the bimodal probe's non-canonical branch - 1.2.44 saw 2×9eec + 2×f8e3 over
    4 probes); NC `781ffb05…` / off `34e55308…` (both canonical).
- **512K ladder (production lanes through llama-swap, out 1 %, `cache_n` 0 on every DS rep; NC `cache 13` =
  template wrapper as before)**:
  - **DS 1214 (2 reps)**: 40 % pp **1,305.05** / tg **33.75** (reps 1,289.40 / 1,320.70 pp, 33.50 / 34.00 tg);
    85 % pp **1,130.50** / tg **32.80** (1,117.30 / 1,143.70, 32.90 / 32.70). vs 1.2.44 (1,317.55 / 33.30 and
    1,175.95 / 33.35): −0.9 % / −3.9 % pp, +1.4 % / −1.6 % tg (A/B below). Floors 1,331 / 592 MiB,
    `MemAvailable` min 12.66 GiB, swap min 68.5 GiB (72.7 -> 68.5, zram, ambient).
  - **GLM (1 rep)**: 40 % pp **1,155.40** / tg **20.00** (accept 0.766); 85 % pp **1,168.90** / tg **18.40**
    (accept 0.7408). vs 1.2.44 (1,153.90 / 19.70 and 1,237.50 / 21.60, accept 0.7586 / 0.7884): 40 % parity;
    85 % inside the unchanged engine's run-to-run spread (good acceptance on 1.2.44's 85 % rep). Floors
    577 / 383 MiB, `MemAvailable` min 11.05 GiB, swap min 69.8 GiB.
  - **NC (2 reps)**: 40 % pp **1,816.60** / tg **49.70** (accept 0.5428); 85 % pp **1,580.00** / tg **45.60**
    (accept 0.5675). vs 1.2.44 (1,818.20 / 49.85 and 1,582.15 / 43.05): pp parity, tg +5.9 % at 85 % (accept
    0.5675 vs 0.5179). Floors 819 / 219 MiB (card1 dip mid-ladder at t=870 s, above the 200 target),
    `MemAvailable` min 27.71 GiB, swap flat.
- **Same-hour A/B (52K pp probe, alternating direct containers on the tune trees)**:
  - DS (1.2.44 vs 1.2.45): 1.2.44 `1046.1 / 1044.9` (mean 1,045.5) vs 1.2.45 `1047.7 / 1048.2` (mean 1,048.0) =
    +0.2 %, tg 11.2-12.8 vs 12.6 both = parity; confirms the 85 % ladder delta was host noise. The 1.2.45 arms
    ran clean on the tune tree's fresh build key (no late figure yet).
  - GLM: 1.2.44 `865.5 / 872.1` (mean 868.8) vs 1.2.45 `866.8 / 867.3` (mean 867.1) = −0.2 %, tg 9.6 vs 9.5-9.6
    = parity.
- **Records**: `/mnt/unenc-xfs/maya/tune/gate1245/` (gates, cold starts, entry/engine logs, health, bits),
  `/mnt/unenc-xfs/maya/tune/ladder1245/` (ladders + vram csv), `/mnt/unenc-xfs/maya/tune/ab1245/` (same-hour A/B
  1.2.44 vs 1.2.45); scripts `gate1245_all.sh`, `ladder1245.sh`, `ab1245.sh`, `ab1245_glm.sh`.

# 20261229 DS4 QUIT slot drain measured: `MAYA_DS4_SLOT_PREFAULT` screen unnecessary

The TODO asked to screen 1.2.45's opt-in `MAYA_DS4_SLOT_PREFAULT` (`MADV_POPULATE_WRITE`, 1/2/4/8 threads) because
the DS lanes were thought to write ~11 GB of slots at QUIT against `MAYA_ENGINE_QUIT_S=50` / `docker stop -t 120`.
Measured on the production lane instead; the drain has 5-10× headroom, so the knob and a longer window are both
unneeded.

- **Method** (production `dsv41f1214-iq2xxs` through llama-swap, stock 1.2.45, fedora-tuf): woke the lane (cold
  start 22.8 s incl. reading 246 conversations / 14.49 GB), created two 26,281/26,290-token conversations (0.04 GB
  of KV each, ~1.6 KB/token), then unloaded via llama-swap's `GET /unload` - the same `cmdStop:
  docker stop -t 120` path a switch-away takes - timed with `docker events` TimeNano and
  `docker logs --timestamps`.
- **Drain**: SIGTERM -> process dead in **1.06 s**. The engine logged the QUIT save per conversation as
  "saved a 26290-token conversation (0.04 GB in RAM in 0.0 s)" and "wrote 2 conversation(s) to
  /data/pack/maya-ds4/slots"; both 37.9 MB `.bin` files hit the disk within the same second. Second data point:
  the 13:16 stop the same day wrote 1.22 GB (4 conversations, 212-430 MB each), all mtimes inside one second ->
  **≥1.2 GB/s** effective write throughput on the 980 PRO NVMe. No fault-bound behavior at either scale.
- **Ceiling**: the QUIT flush can never exceed the RAM conversation tier (6.44 GB on this lane): LRU states spill
  to the folder during the session, and clean disk-tier slots are not rewritten - a stop with nothing dirty wrote
  0 bytes (observed). Worst case 6.44 GB at the measured ≥1.2 GB/s is ~5.5 s; even the TODO's ~11 GB figure would
  be ~9 s - both far inside the 50 s engine budget and the 120 s docker window.
- **Integrity**: after the drain the lane reloaded and read 248 conversations (14.57 GB) cleanly (the load-time
  `.bin`/`.meta` validation passed). Test conversations and temp files were removed afterwards; the store is back
  to 246 conversations / 13.87 GB.
- **Decision**: no prefault screen, no llama-swap window change. If a future drain ever regresses, the engine's
  own QUIT lines in `docker logs` ("sessions: wrote N conversation(s)...", the per-save GB and seconds) show it
  without a bench.

# 20261231 Maya 1.2.48: DS/GLM parity on 1.2.48; NC prompt-batch planner regression parks the NC lane on 1.2.45

Current deployed versions: `v1.2.48` on the DeepSeek (1214, 1214-openuncensored) and GLM lanes; the NemoChonk lane
stays on `v1.2.45` (deployed in `deploy/llama-swap.config.yaml` at commit `f24caa3`, NC lane pinned back the same
day). The window is NemoChonk-only upstream (v1.2.46/v1.2.47/v1.2.48, all 2026-12-29): the DS4 and GLM engines are
untouched, and 1.2.48's new workspace planner shrinks our NC lane's prompt batch from 4096 to 16 rows (pp 154 vs
1,817 t/s at 512k; 85% ladder rep watchdog exit 4). Upstream issue #2439 reports the same on 3x 3090 (Nemochonk
95B L). The NC lane runs its verified 1.2.45 image until a release carries the fix.

- **Active image pins**:
  - Image: `ghcr.io/hurui200320/llm-ops-maya:1.2.48-rocm-gfx1100`, digest
    `sha256:13e574cf21b05bccd533431b766620a75f95577b27ab5169be047956e83522c9` (30,378,775,181 B on fedora-tuf; CI
    run `52940138577` / job `163904022858`).
  - Image still deployed for the NC lane: `ghcr.io/hurui200320/llm-ops-maya:1.2.45-rocm-gfx1100`, digest
    `sha256:c90477b870ac7c045f855c2e1239a5c9a9659e136e15fcb4019fbb3bea11dd65` (verified 20261229 below).
  - Build: CI docker build step ~25 min 35 s (09:36:24 -> 10:01:59; 1.2.45: ~29 min 20 s), push ~24 s; engine
    layer 1050.4 s (17.5 min), vision layer 435.5 s (7.3 min).
  - Unchanged invariants: ROCm `7.2.1-complete` (`3db551c4…`), `llama.cpp` `3cf03257…` (setup.py pin matches;
    workflow gate passed), the hipBLASLt table (`gfx1100-glm-hipblaslt-100202.txt`), session ABI `0.1.27`
    (`project(maya VERSION 0.1.27)` unchanged), `src/core` (GLM engine) and `src/ds4` untouched.
    `tools/nemochonk/download.json` bumps the HF revision (`111ec930… -> 77b6990f…`) and adds Maya-XS; the
    Maya-L/M/S, mmproj and refusal-direction pins (sizes/sha256) are unchanged. Workflow smoke tests all OK.
- **Diff classification (39 files, +12,636/−715; 3 release commits, v1.2.46-v1.2.48)**:
  - **DS4 (`maya-ds4`)**: untouched; observed parity only (below).
  - **GLM (`maya`)**: untouched (`src/core` absent from the diff); observed parity only.
  - **NemoChonk (`maya-nemochonk`)**: v1.2.46 adds Maya-XS (`IQ2_XXS` experts + `Q6_K/Q4_K` dense, 28.44 GB,
    8 GB GPU tier, opt-in; not adopted), the multi-GPU `T_Q6_K` embedding gather branches (TP>=2; applies to
    Maya-XS's Q6_K embeddings, Maya-L is BF16 dense so inert here) and external `--mtp` Mistral-native mapping
    (builtin MTP here); v1.2.47 adds non-WMMA CUDA prefill acceleration (guarded `!defined(MAYA_USE_HIP)`, Pascal
    scoped; gfx1100 has_wmma=true), IQ2 hybrid CPU+GPU expert acceleration (`nc_iq_gpu.cu`/`nc_cpu_iq_moe.cpp`,
    IQ quants only), the tightened GPU VRAM planning (new `all_devs_fit_final` recheck of the chosen prompt
    batch, `MAYA_NC_ZIPF_ALLOC` default-on cross-layer expert-slot allocator, expert-profile safe-replacement
    writes, `--repeatable` ignores auto profiles) and the `serve` dashboard's `mistral-5-nano` thinking levels
    (the NC lane `/health` now reports `thinking_levels: [low, high, max]`); v1.2.48 adds on-demand vision VRAM
    lending and expert restore (`nc_vision_lend_tx.h`, +1,262 lines, with a 1,476-line unit test; `nc_vision.cpp`
    +273; `vision_vram_lease` in `nc_vision_gpu.cu`; HIP demote mode `HipSdmaAllT` reads host backing buffers
    over SDMA, no SSD ring; lease only acquires when the GPU encode path's simulated scratch exceeds free VRAM;
    no new env knob). `maya.py` +1,710 lines: setup/download staging hardening (atomic `.maya-meta`), Maya-XS
    wiring, nemochonk setup helpers; no config-schema migration (live configs show no diff line on any lane).
  - **Lossy-default audit**: no new lossy default on any deployed serving path. Maya-XS is opt-in and not
    adopted; `MAYA_NC_ZIPF_ALLOC` is placement-only (same experts computed; logs est hit 93.8% vs 91.1% uniform
    on GPU0, 98.7% vs 98.4% on GPU1); the `--kv f16` pin is untouched.
- **Verification (4 production lanes through llama-swap, stock 1.2.48, 2026-12-31)**:
  - Lanes: `dsv41f1214-iq2xxs`, `dsv41f1214-iq2xxs-openuncensored`, `glm-5.3-flash-iq2s`,
    `nemochonk-nano-mxfp4` (the NC checks below ran on 1.2.48 before the pin-back).
  - Gates: 6/6 `gate.py` + `gate4k.py` on all four lanes; GLM and NC `:ablation` aliases also 6/6 + 4K. 4K
    `prompt_tokens`: 1,146 both DS lanes, 10,579 GLM plain+alias, 1,766 NC plain+alias. Health version `1.2.48`
    on every lane. Cold starts: 25.9 / 25.3 / 34.1 / 35.6 s (ds / ou / glm / nc; 1.2.45: 24.5 / 26.0 / 36.1 /
    35.5 s); NC engine `ready in 21.44 s` (1.2.45: 21.82 s).
  - Live configs: no diff line on any lane.
  - Slots preserved: ds 89 conv / 16.85 GB kept (19 not this model's or incomplete, removed; 1.2.45: 242 / 13.22
    GB), ou 5 / 1.28 GB, glm 4 / 9.57 GB, nc 3 conversations read from `slots.ncslots`.
  - Reserves: DS fresh-key first start ran clean (no crash, 1/1 - the 1.2.44 fault did not reproduce; also clean
    on 1.2.45): vanilla free 1,620 / 1,610 MiB (reserve 1,664; late 0 at plan), 4,547 VRAM experts (2,359 + 2,188)
    and 4,169 RAM-store experts, adaptation warnings stepped 96 -> 256 -> 288 -> 384 and the new build key
    recorded late 384/384; ou first start free 1,618 / 1,612, late 384/416. GLM late 320/288 beside 1,200/650,
    split `[0,24)`/`[24,45)+MTP`, int8 KV, 16K chunks, prestage 160, vision footprint pinned 4,711 MiB; zero
    `glm stall:`/`refused`.
  - Answer identity: DS 1214 on `74b47625…` / off `2665db3a…` (on is a new near-tie variant: `out, x = [], 2`
    vs `out = []` + `x = 2`; off canonical); ou on `f2f6256f…` / off `2665db3a…` (the documented near-tie
    variant `... for p in out:` vs `... if p * p <= x`; off canonical); GLM `f8e30bbe…` (the bimodal probe's
    non-canonical branch, as 1.2.45); NC `781ffb05…` / off `34e55308…` (both canonical).
- **NC 1.2.48 observations (before pin-back)**:
  - Startup placement: `8382-8419 VRAM / 5954-5917 RAM` experts (1.2.45: 8308 / 6028; +74 to +111 VRAM), zipf
    allocator logs: `GPU0 zipf VRAM alloc (13 layers): min=176 max=430 slots/layer, est hit 93.8% (vs 91.1%
    uniform)`, `GPU1 (16 layers): min=218 max=368, est hit 98.7% (vs 98.4%)`.
  - Vision: `gate4k.py` PASS (`prompt_tokens` 1,766) and a max square 2000x2000 (1540x1540, 3,110 prompt
    tokens) PASS; tg probe 74.5 -> 76.0 -> 74.1 t/s mean (pre / after 4K / after square; flat); no residual
    vision VRAM; the vision-lend lease did not engage on this lane (no `vision: borrowed ... restored` line; the
    encode fit in free VRAM plus the shared workspace), so the 1.2.48 feature is untested in practice here.
    Cold start 31.6 s, engine ready 20.55 s, engine experts 8419 / 5917 in that run.
  - **Regression**: prompt batch shrunk `4096 -> 16` rows (index batch 1 row) on every start:
    `nemochonk: shrunk prompt batch from 4096 to 16 rows to stay within VRAM budget and reserve` (gate engine
    log line 11). 512k ladder (production lane, out-pct 1, 2 reps): 40% pp **153.80** / tg **51.35** (reps
    153.20/154.40 pp, 49.10/53.60 tg), 85% rep 1 pp **142.50** / tg 41.90, rep 2 failed: HTTP 503, `the engine
    stopped unexpectedly (exit code 4)` - the watchdog: `request 5 made no progress for 1800.6 s`, stalled at
    357,693 of 433,787 tokens (wall 18:19:42 -> 21:13:17). 1.2.45 baseline: 40% pp 1,816.60 / tg 49.70; 85% pp
    1,580.00 / tg 45.60.
  - **Cause**: the new 1.2.48 recheck `all_devs_fit_final` halves the chosen batch (including the explicit
    `MAYA_NC_BATCH_MAX=4096` override) against `dev_avail`, which is computed after the expert pool has already
    filled VRAM to the reserve and then subtracts `reserve_b` + full-context KV state (`kv_need` ~2.6 GiB at
    512k on GPU0) + `safety` again, leaving ~0 on this non-TP layer-split lane. 1.2.45 had no recheck loop: the
    `BATCH_MAX` override was applied after the fit check and the 4096-row workspace came out of the reserve (the
    tuned ~500 MiB free-with-loaded). Probe matrix (direct container, tune tree, 1.2.48): reserve 0.6 and 12,
    `MAYA_NC_ZIPF_ALLOC=0`, `MAYA_NC_PREFILL_STAGE=0`, `MAYA_NC_WS_ALIAS=1`, `--max-context` 262144 and 131072
    all still choose batch 16; only `MAYA_NC_GPU_EXPERTS_VRAM=50` restores batch 4096 (index 32) at 7271 VRAM /
    7065 RAM experts and 5.2-5.7 GiB free per card, while 55 -> 512 rows (7989 VRAM), 56 -> 128 (8130), 57/58 ->
    16. Upstream #2439 (open, 3x 3090, Nemochonk 95B L, same pp collapse) - not commented (user decision).
  - **Decision**: NC lane pinned back to `ghcr.io/hurui200320/llm-ops-maya:1.2.45-rocm-gfx1100` in
    `deploy/llama-swap.config.yaml`; DS/OU/GLM lanes on 1.2.48. The `MAYA_NC_ZIPF_ALLOC` on/off A/B could not
    be completed (unusable at 512k with 16-row batches); retest the NC lane on the first release with the fix,
    together with the ZIPF A/B and a tight-vision check of the vision VRAM lend (notes/TODO.md).
- **Records**: `/mnt/unenc-xfs/maya/tune/gate1248/` (gates, cold starts, entry/engine logs, health, bits),
  `/mnt/unenc-xfs/maya/tune/vision1248/` (vision/lend check, tg pre/mid/post), `/mnt/unenc-xfs/maya/tune/ladder1248/`
  (the broken 1.2.48 NC ladder), `/mnt/unenc-xfs/maya/tune/probe1248/` (reserve/env/context probes, engine
  logs); scripts `gate1248_all.sh`, `nc1248_vision.sh`, `ladder1248_nc.sh`, `nc1248_probe.sh`, `zipf1248_arm.sh`
  (prepared, not run).
