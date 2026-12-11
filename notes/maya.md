# 20261104 Project Maya on gfx1100: image, DeepSeek setup, strata -> maya switch, and 1.1.53 bump

Project Maya (upstream [`mw00/project-maya`](https://github.com/mw00/project-maya)) is a Strata sibling: a Python
installer/dashboard (`maya.py`) that compiles its own C++ engines (`maya` for GLM, `maya-ds4` for DeepSeek) and serves
its own quants of GLM-5.3-Flash (321 B), DeepSeek-V4.1-Flash-1017 (748 B), and MiniMax-M3.1-Flash (428 B) over
OpenAI- and Anthropic-compatible APIs with vision and hotness-profiled expert placement across VRAM, pinned RAM, and
NVMe. It targets our 2× RX 7900 XTX pair (`gfx1100`, 24 GB each; GPU1 behind the Z790 PCH at x4; 62 GiB host RAM) via
its HIP backend (`docs/AMD_MAYA.md` upstream).

Upstream ships no Docker support (`maya.py` compiles on the user's host at first start). Our image compiles the
binaries once and writes the rebuild stamps `maya.py` checks, so first start only provisions the model pack and serves.
The DeepSeek lane moved to Maya the same day because it beat the tuned `strata-dsv41` lane on every axis, and the
Strata DeepSeek build was retired.

## Pins (`v1.1.52`) and image architecture

| What | Value |
| --- | --- |
| Maya | tag `v1.1.52` (`mw00/project-maya`), commit `3c935e411cd6625a9af0f292dd0af52598e866d8` |
| llama.cpp | `3cf03257f219afbe7334045ff7c6a06ac68c627d` (gated against `setup.py` by the workflow) |
| ROCm base | `docker.io/rocm/dev-ubuntu-24.04:7.2.1-complete` (`sha256:3db551c4e1229aac1857ac44fcb6141bb749f41348eb572452f11279153c13c3`) |
| Arch / hipBLASLt | `gfx1100` only; `tools/hip/gfx1100-glm-hipblaslt-100202.txt` (shipped alongside `100401`, `100500`) |

- **Why the full ROCm dev image**: `check_hip_pc()` runs at **every start** and requires `hipcc` ≥ 7.0 at
  `<root>/bin/hipcc`, ROCm's clang, `libhipblas.so*`, `c++` on `PATH`, AVX2, and ≥1 KFD GPU (`<root>` resolves
  `ROCM_PATH` → `/opt/rocm` → `/opt/rocm-7.2.1`). A libs-only runtime image cannot start Maya, and TheRock wheels
  (`7.10.0a20251120`) do not match Maya's ROCm 7.2.1 / hipBLASLt 1.2.2 (`100202`) table.
- **Engine & vision builds (`deploy/maya/Dockerfile`)**:
  - Engine (`compile_engine_hip`): `-DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF
    -DSTRATA_PREFILL_MMQ=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=<rocm clang++> -DCMAKE_PREFIX_PATH=/opt/rocm
    -DSTRATA_GGML_DIR=<llama.cpp>`.
  - Vision (`compile_vision`): runs `tools/vision/glm5next_patch.py` on llama.cpp, then builds `maya-vision` from
    `tools/vision` with `-DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_TARGETS=gfx1100 -DAMDGPU_TARGETS=gfx1100
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_EXE_LINKER_FLAGS=-no-pie -DSTRATA_PORTABLE=ON`.
  - **The ggml ISA fix (`-DSTRATA_PORTABLE=ON`)**: The first CI image (`sha256:e2c3c53b5a7b…`) died with **exit 132
    (SIGILL)** in `ggml_cpu_init` on our AVX2-only i7-13700K because static `ggml-cpu` baked in the GitHub Actions Xeon
    runner's AVX-512 ISA. Passing `-DSTRATA_PORTABLE=ON` sets `GGML_NATIVE=OFF` + `GGML_AVX/AVX2/FMA/F16C/BMI2=ON`
    (asserted in both `CMakeCache.txt` files at build time).
  - **Stamps & runtime**: `deploy/maya/stamps.py` writes `build-hip/MAYA-BUILD.json` (`src=d9009cf853f7c0fa`) and
    `build-vision/MAYA-BUILD.json` (`src=4bc493dc7f779c19`) against `/opt/rocm-7.2.1` so `maya.py` skips recompilation;
    `BUILD_ID` records the git commit; `.venv` pre-installs `setup.PY_PACKAGES` + vendored `textual` wheels. Local image
    `llm-ops-maya:test` (`sha256:58e70296…`, 30.12 GB uncompressed) built in ~8 min.
- **`/entrypoint.sh`**: With no args, serves the newest `/data/config/maya-*-hip.json` (`--backend hip --config … --host
  0.0.0.0 --port $PORT`). Supports `SETUP=1` (guided setup), `PACK_BUILD=1` (self-provisions `/data/vision` and
  `/data/pack/maya-ds4` from read-only `/data/model`), `CONFIG_SRC` (copies repo config JSONs into `/data/config` at
  start, logging any diff), and `DS4_VISION_TOKENS` / `DS4_VISION_MIN_PIXELS` (rewrites `vision.max_image_tokens` in
  `ds4.txt`, clamped at 1140).

## DeepSeek pack, `v1.1.52` A/B vs Strata, and `v1.1.53` parity bump

- **Pack & layout (`/mnt/unenc-xfs/maya/dsv41f1017-iq2xxs/`)**: `tools/ds4/pack_gguf.py` packs the ISTA-DASLab 6-shard
  2.00 bpw (`deepseek41`) set in place and `tools/ds4/vision_pack.py --mmproj` builds `/data/vision/vision.bin` (~0.97
  GB, 266 tensors) from `mmproj-BF16.gguf` (`9a1ef7c4…`). Because `tensors.txt` records `../vision/vision.bin` relative
  to `model_dir`, the read-only shard directory mounts at `/data/model` inside writable `/data`. `DS4_VISION_TOKENS=1140`
  raises the picture cap from 1024 (1680×966 on 4K) to the tower's 10,240-patch softmax limit (1764×1008 on 4K).
- **Testing & speed A/B (`v1.1.52`, 512k, `--ssd-cache 36 --reserve-mib 900`, auto `[0,20]`/`[21,39]` split,
  `run_longctx.py --ctx 524288 --in-pcts 40,85 --out-pct 1 --reps 1`, `cache_n 0`)**: Passed 6/6 functional gates (cold
  load 19–25 s vs Strata's ~41 s, `docker stop` 0.9 s).

  | Arm | pp 40 % | tg 40 % | pp 85 % | tg 85 % | Notes |
  | --- | ---: | ---: | ---: | ---: | --- |
  | Strata 0.1.56 (deployed) | 637.5 | 19.5 | 568.9 | 18.2 | with `STRATA_DS4_HIPK=1 DS4_FAST_ATTN=1` |
  | Maya A0 (`--suffix-draft 3` default) | 656.9 | 23.5 | 628.6 | 23.4 | suffix drafter accepted 41%/13% but slowed decode |
  | Maya A1 (`--suffix-draft 0`) | 696.4 | 24.0 | 621.6 | 24.7 | +20 MiB/card freed (4,231 experts in VRAM: 2,164+2,067) |
  | **Maya A2 (`+ DS4_INDEX_TC=1`, kept)** | **725.1** | **24.8** | **704.7** | **25.4** | **+13.7% / +27% at 40%, +23.9% / +40% at 85% vs Strata** |

  52K knob probes on A1 (3 cold reps): P0 base `632.6 / 21.9`; **P1 `DS4_INDEX_TC=1` (#801) `646.2 / 22.2` (kept)**; P2
  `STRATA_DS4_PREFILL_FUSED=1` `640.3 / 21.8` (rejected, noise); P3 `--ssd-cache off` `629.5 / 20.6` (rejected, −6% tg).
  Switched `deploy/llama-swap.config.yaml` to serve `dsv41f1017-iq2xxs` on Maya (bind-mounting `entrypoint.sh` and
  `configs/`) and retired `strata-dsv41` ([notes/strata.md](strata.md) 20261104;
  [notes/deepseek/v41f1017.md](deepseek/v41f1017.md) 20261104).
- **Maya `1.1.53` parity bump**: Upgraded same day to `v1.1.53` (commit `7c4aa56ed7faea2788705d8e85dd58e892d19f4b`, CI
  run `41844250080`, `ghcr.io/hurui200320/llm-ops-maya:1.1.53-rocm-gfx1100`, digest
  `sha256:c5794fe98f8135ffe9e6e4811269e0d8a97c09265a3d62aafc39ec1ec7505604`). Added #806 BF16 head/shard checks, #688
  GPU-fault restart on next request, and opt-in DS4 knobs (`DS4_AI_RUN`, `MAYA_PROMPT_MEMO`, etc., all default off).
  Ready in ~17 s, 6/6 gates passed.

# 20261105 DeepSeek lane tuning/slots and GLM-5.3-Flash Maya-M-Derisked bring-up

## DeepSeek lane tuning, conversation slots, and per-lane config folders

- **Speed & split tuning (`maya-ds4` 1.1.53, [notes/deepseek/v41f1017.md](deepseek/v41f1017.md) 20261104/20261105)**:
  Tuned `deploy/maya/configs/dsv41f1017-iq2xxs/maya-deepseek-2bpw-hip.json` with `--reserve-mib 1664` (`min free ~=
  reserve - 648 MiB - desktop` ≥ 500 MiB on monitor), `DS4_CHUNK_GFX11=16384` (borrowed 16K prefill chunk),
  `DS4_RING_MB=128`, decode fusions (`DS4_HC_STREAM=1 DS4_HC_MIX_SPLIT=2 DS4_ROUTE_FUSE=1`), and manual split
  `DS4_SPLIT=18,22` (`CUDA0 [0,17]` / `CUDA1 [18,39]+head`), reaching **1,323.25 pp / 26.65 tg at 40% and 1,169.20 pp /
  27.10 tg at 85%** of 512k (4,559 VRAM experts, min free 598 / 1,015 MiB).
- **Conversation slots (`MAYA_DS4_SLOT_KEEP=1 MAYA_DS4_SLOT_CAP=8 MAYA_DS4_SLOT_RAM_GB=6`)**: Holds up to 8 compressed
  KV slots in 6 GB RAM alongside the 36 GB expert store, flushing to `/data/pack/maya-ds4/slots` (16 GB disk cap) on
  `QUIT` (`MAYA_ENGINE_QUIT_S` 50 s, covered by `docker stop -t 120`).
- **Per-lane config folders**: Isolated configs into per-lane subdirectories (`/repo-configs-ds4`, `/repo-configs-glm`,
  `/repo-configs-glm-vanilla`) so `/entrypoint.sh`'s `maya-*-hip.json` glob picks only that lane's config.

## GLM-5.3-Flash Maya-M-Derisked lane bring-up and tuning

- **Layout & one-shot setup (`peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF`, 3 shards = 116.0 GB)**: Because
  `src/core/glm_model.cu` opens shards at `<pack>/../<shard>.gguf` and setup requires writable `--gguf-dir`, each
  production shard is bound read-only **per file** at `/data/<shard>.gguf` beside writable `/data/pack`. Ran `--setup
  --backend hip --gpus 0,1 --yes --no-start --gguf-dir /data --context 524288` (`--gpus 0,1` is mandatory or setup
  writes `"gpu": [0]`), building `/data/pack` (`iq_pack.py --compat-bf16`: 1,257 tensors, 317 native, 0.88 GiB dense,
  NextN MTP `blk.45` 173 MB dense on CUDA1) and fetching `/data/vision` (mmproj 1,075 MB + vocab 9.2 MB).
- **Bring-up & tuning ([notes/glm/5.3-flash.md](glm/5.3-flash.md) 20261105/20261106)**: Initial baseline (`RESERVE_MB=3072`,
  fp16 KV with `--kv-streaming on`, `MAYA_GLM_RAM_GB=36`, disk slots `SLOTS=4/16GB/KEEP=1`, cold load ~33 s / warm ~21 s)
  passed 6/6 gates and slot-restore checks (`cache_n 1730` of 1,744 restored). Tuning adopted reserves `1500/700` →
  `1200/650`, `--prefill 16384` + `MAYA_GLM_PREFILL_MB=6144`, decode take-two kernels (`MAYA_GLM_MLA_ATTN2=h64lvc
  MAYA_GLM_DSA_SCORE2=rl2b4`), and `--kv int8` (+3 GiB `MemAvailable` at speed parity), lifting the 512k ladder from
  `748/740` pp and `16.9/15.8` tg to **897/933 pp and 18.3/19.3 tg** at 40/85% (4,517–4,527 VRAM experts).

# 20261106 Maya 1.1.55 upgrade, GLM 4K picture budget, and vanilla Maya-M lane

## Maya 1.1.55 upgrade and 1.1.53 A/B

Upgraded to `v1.1.55` (commit `c4effee67cb95fb4303720919b075fddf04b4e69`, 52 commits over `v1.1.53`, CI run
`42174794939`, `ghcr.io/hurui200320/llm-ops-maya:1.1.55-rocm-gfx1100`, digest
`sha256:04ac792dac37ebe7768df1a433e4bc3bf644ad149bc3ac09a69cd7b86c759463`, 30,126,717,744 B; llama.cpp/ROCm/hipBLASLt
unchanged).
- **Upstream changes**: New defaults (`0` disables each): `DS4_AI_RUN=1` (prompt-sized indexer slabs),
  `MAYA_DS4_SPEC_HEAD=1`, `MAYA_DS4_DRAFT_SPREAD=1`, `MAYA_DS4_LOAD_INTERLEAVE=1`, `MAYA_PROMPT_MEMO=1`,
  `--decode-cache-every 1024`, `DS4_INDEX_TC=1` default on gfx11, GLM latent KV default `int8`, OpenAI Responses API
  (#726), and version-independent slot identity (DS4 reloaded 13 slots / 2.69 GB, GLM 1 / 1.78 GB).
- **Verification & interleaved 512k A/B (`--in-pcts 40,85 --out-pct 1 --reps 1`, `cache_n 0`, A/B/A/B)**: 6/6 gates
  passed on both lanes (`dsv41f1017-iq2xxs` placed 4,537 VRAM experts vs 4,557 on 1.1.53 due to `DS4_AI_RUN` +
  spec-head buffers).

  | Lane / level | 1.1.53 (r1 / r2) | 1.1.55 (r1 / r2) | Mean Δ | VRAM floors (card0 / card1) & RAM |
  | --- | ---: | ---: | ---: | --- |
  | **DeepSeek** pp / tg 40 % | 1,339.1, 1,331.4 / 27.0, 27.1 | 1,331.0, 1,335.3 / 26.6, 27.0 | −0.2% / −0.9% | 1,004–1,014 / 632–645 MiB; `MemAvailable` 14.4–14.7 GiB |
  | **DeepSeek** pp / tg 85 % | 1,130.8, 1,125.8 / 27.4, 27.8 | 1,176.9, 1,159.9 / 27.5, 27.8 | **+3.6%** / +0.2% | `DS4_AI_RUN` + `MAYA_DS4_SPEC_HEAD` |
  | **GLM (derisked)** pp / tg 40 % | 895.6, 899.8 / 19.6, 19.3 | 900.2, 902.5 / 19.5, 19.2 | +0.4% / −0.5% | 271–274 / 434–453 MiB (reserve 1200/650); `MemAvailable` 13.1 GiB |
  | **GLM (derisked)** pp / tg 85 % | 925.3, 932.1 / 18.8, 19.8 | 937.4, 932.4 / 19.7, 20.2 | +0.7% / +3.4% | inside ±5% spread |

## GLM 4K picture budget (`vision.max_tokens=12288`, `VISION_FOOTPRINT_MB=4711`) and vanilla Maya-M lane

- **GLM 4K picture budget & lend pin**: GLM's tower (`glm5next_mmproj.py`) uses patch-14 × merge-2 (28-px cells = **784
  px/token**), so 3840×2160 needs **10,549 tokens** (137×77 grid) and 4096×2160 needs 11,244 (server auto-fit picks
  4096, downscaling 4K to ~2380×1344). Set `"max_tokens": 12288` under `"vision"`. Because `maya-vision --measure` warms
  up with a fixed 2048×2048 image (5,329 tokens, 3.40 GB lend), a real 4K image (42,196 patches) peaked ~755 MiB higher
  and dropped monitor free VRAM to **35 MiB** at reserve 1200. Fixed in `deploy/maya/entrypoint.sh` via
  `VISION_FOOTPRINT_MB=4711`, which writes `/data/config/vision-memory.json` at start so the engine lends **4.76 GB**
  from the expert pool tail during encode (`210 experts moved to colder slots, 378 dropped`, restored after): at
  reserves **1200/650**, monitor free VRAM is **527 MiB idle, 1,164 MiB during a 4K turn (349 MiB other), and 443 MiB
  on a 9K text prompt**, keeping all 4,569 VRAM experts (`2,265 + 2,304`).
- **Vanilla Maya-M lane (`glm-5.3-flash-iq2s`)**: Provisioned `GLM-5.3-Flash-Maya-M-IQ2_S`
  (`peasantsmith/GLM-5.3-Flash-Maya-GGUF`, `Maya-M`, 3 shards = 116.0 GB, SHA-256s `3f740d1b…` / `285951d2…` /
  `ebf1ce71…`) at `/mnt/unenc-xfs/maya/glm53f-iq2s` with a 1:1 copy of the kept derisked config
  (`deploy/maya/configs/glm53f-iq2s/maya-glm53f-iq2s-hip.json`). Ready in 28 s, 4,569 VRAM experts, 7/7 gates passed
  (4K `prompt_tokens` 10,579), min free 445 / 286 MiB, `MemAvailable` 13.5 GiB.

# 20261107 Maya 1.1.56 upgrade, #861 GLM repack, and 1.1.55 A/B

Upgraded to `v1.1.56` (commit `22fc101f2c109b7e7174c975ff3c2d8e9ce0a867`, 36 commits over `v1.1.55`, CI run
`42229293542`, `ghcr.io/hurui200320/llm-ops-maya:1.1.56-rocm-gfx1100`, digest
`sha256:93723dbc266e3c309281b1f42ed7c4758009f06b0c9612740199f6d305edc7d4`, 30,131,364,031 B; llama.cpp/ROCm/hipBLASLt
unchanged).
- **Upstream changes & #861 GLM repack**:
  - **#861 (`tools/iq_pack.py`)**: Keeps `exp_probs_b.bias` (42 layers × 288 values) in F32 instead of rounding to BF16
    (which left 6–11 distinct values/layer). Rebuilt `/data/pack` on both GLM trees (`compat-bf16.json` 849 → 807
    tensors, index kind 4 → 2, `dense.bin` `943,911,040` → `943,935,232 B`, backup at `<data>/pack-backup-1.1.55/`).
    Because GLM slot identity checks `dense.bin` size, 1.1.56 cleared the stale GLM slots (DS4 reloaded 117 slots /
    7.21 GB unchanged under `engine=0.1.27`).
  - **Other fixes**: #860 two-GPU split drafting restore, #845 fresh random seed when `seed` is omitted (verified on
    GLM), #840 slot-load fallback, #844 DSML tool-loop guard, #809 host-mapped `DS4_AR_P2P` on AMD, and #837 stdlib file
    attachments (`serve/attach.py`).
- **Verification, 1.1.55 vs 1.1.56 A/B, and tuning arms**: All 3 lanes passed 7/7 gates (ready 20 / 31 / 29 s; 4K
  `prompt_tokens` 10,591 on GLM, 1,185 on DS4). Interleaved 512k A/B (`--in-pcts 40,85 --out-pct 1 --reps 1`,
  `cache_n 0`):

  | Lane / level | 1.1.55 (r1 / r2) | 1.1.56 (r1 / r2) | Mean Δ | VRAM floors (card0 / card1) & RAM |
  | --- | ---: | ---: | ---: | --- |
  | **DeepSeek** pp / tg 40 % | 1,361.4, 1,352.8 / 26.9, 27.2 | 1,341.7, 1,350.6 / 26.2, 26.7 | −0.8% / −2.2% | 1,002–1,021 / 626–644 MiB; `MemAvailable` 14 GiB |
  | **DeepSeek** pp / tg 85 % | 1,183.4, 1,159.2 / 27.6, 27.9 | 1,167.8, 1,137.2 / 27.3, 27.7 | −1.6% / −0.9% | 4,555 VRAM experts |
  | **GLM (derisked)** pp / tg 40 % | 900.7, 898.7 / 18.9, 18.9 | 902.8, 903.1 / 19.1, 18.8 | +0.4% / +0.3% | 273–286 / 437–449 MiB; `MemAvailable` 12–13 GiB |
  | **GLM (derisked)** pp / tg 85 % | 940.9, 941.8 / 19.3, 17.9 | 937.0, 935.3 / 18.2, 20.0 | −0.6% / +2.7% | 4,569 VRAM experts, accept 0.700–0.796 |

  - **Tuning arms**: `DS4_CHUNK_GFX11=0` still picks borrowed `prompt chunk 16384` (`1,358.7 / 1,180.7` pp, `26.7 /
    28.1` tg; kept explicit `16384`, [notes/deepseek/v41f1017.md](deepseek/v41f1017.md) 20261107); `MAYA_GLM_P2P=1`
    rejected (`896.8 / 933.5` pp, `19.1 / 17.5` tg, [notes/glm/5.3-flash.md](glm/5.3-flash.md) 20261107).

# 20261110 Maya 1.1.57 upgrade (GLM-5.3 744B bring-up) and 1.1.56 A/B

Upgraded to `v1.1.57` (commit `00655481ce2b0689ab1c2e8d67034dc5701d6511`, 8 commits over `v1.1.56`, CI run
`42659078538`, `ghcr.io/hurui200320/llm-ops-maya:1.1.57-rocm-gfx1100`, digest
`sha256:1372c5d0d33060841cde17951ec3fc4e7708e26e71e425d8128aa941f04a3ee5`, 30,141,963,419 B; llama.cpp/ROCm/hipBLASLt
and `engine=0.1.27` ABI unchanged).
- **Upstream changes**: Adds GLM-5.3 744B (`glm-dsa`, ~256 GB VRAM+RAM, not usable on this host), SIGTERM wait fix
  (`78c450a`), DS4 video-part 400 error, and default-off Flash knobs (`MAYA_GLM_NGRAM_DRAFT`, `MAYA_GLM_LANE_ROW4`,
  `MAYA_GLM_VRAM_EVICT`; prompt cache is hard-gated on `GlmDsa`). No repack needed.
- **Verification, 1.1.56 vs 1.1.57 A/B, and knob screens**: All 3 lanes passed 7/7 gates (ready 27.2 / 36.1 / 32.6 s; 4K
  `prompt_tokens` 10,578 on GLM, 1,145 on DS4; slots reloaded: DS4 131 / 11.22 GB, GLM derisked 4 / 1.66 GB, vanilla 3 /
  4.71 GB). Interleaved 512k A/B (`--in-pcts 40,85 --out-pct 1 --reps 1`, `cache_n 0`; GLM now includes
  `MAYA_GLM_PRESTAGE=160` from 2026-11-07):

  | Lane / level | 1.1.56 (r1 / r2) | 1.1.57 (r1 / r2) | Mean Δ | VRAM floors (other / monitor) & RAM |
  | --- | ---: | ---: | ---: | --- |
  | **DeepSeek** pp / tg 40 % | 1,351.6, 1,351.7 / 27.1, 27.1 | 1,342.3, 1,342.3 / 26.2, 26.8 | −0.7% / −2.2% | 1,003–1,017 / 685–696 MiB; `MemAvailable` 14.5–14.8 GiB |
  | **DeepSeek** pp / tg 85 % | 1,186.7, 1,146.9 / 27.5, 27.1 | 1,165.8, 1,181.7 / 27.3, 27.4 | +0.6% / +0.2% | 10,806–10,820 CPU experts |
  | **GLM (derisked)** pp / tg 40 % | 978.0, 977.5 / 19.0, 19.5 | 978.1, 978.4 / 19.3, 18.4 | +0.05% / −2.1% | 275 / 488 MiB; `MemAvailable` 13.0–13.1 GiB |
  | **GLM (derisked)** pp / tg 85 % | 1,004.5, 996.4 / 17.8, 21.0 | 1,000.5, 999.1 / 19.8, 19.6 | −0.06% / +1.5% | prestage 160, 16K chunks |

  - **GLM 40% knob screens ([notes/glm/5.3-flash.md](glm/5.3-flash.md) 20261110)**: Base `976.3 pp / 19.5 tg`;
    `MAYA_GLM_NGRAM_DRAFT=1` `976.9 / 19.4` (rejected: MTP already hits 99.9% acceptance on verbatim copy and `pick()`
    prefers MTP); `MAYA_GLM_LANE_ROW4=1` `976.8 / 19.4` (rejected: 25.9 ms CPU lane overlaps 24.3 ms disk wait);
    `MAYA_GLM_VRAM_EVICT` skipped.

# 20261111 Maya 1.1.58 upgrade and 1.1.57 A/B

Upgraded to `v1.1.58` (commit `f4067232fa599494122508b55556c4dbaad945ba`, 2 commits over `v1.1.57`, CI run
`42977699783`, `ghcr.io/hurui200320/llm-ops-maya:1.1.58-rocm-gfx1100`, digest
`sha256:f8149c180f0e7e74d3395abe1d3120c6760ea877774f7d493c59bb2724ae0a14`, 30,142,539,960 B; llama.cpp/ROCm/hipBLASLt
and `engine=0.1.27` ABI unchanged).
- **Upstream changes**: `STRATA_GLM_LANE_ROW4` defaults on (bit-exact), server loop guard (#921/#925: user-message
  answers never auto-continue; continued agent answers start a new paragraph), `src/core/glm_ablate.cu` groundwork (off
  without a direction file), and opt-in `MAYA_GLM_PREFILL_STABLE=1` (2–5% pp cost, not deployed). `glm_dsa_pack.py` Q8_0
  attention and DS4 #920/#697 do not touch our packs or 2-GPU split.
- **Verification & interleaved 512k A/B**: All 3 lanes passed 7/7 gates (ready 24.8 / 43.3 / 41.6 s; 4K `prompt_tokens`
  10,577 on GLM, 1,171 on DS4; slots reloaded: DS4 134 / 11.51 GB, GLM 4 + 4). Interleaved 512k A/B (`--in-pcts 40,85
  --out-pct 1 --reps 1`, `cache_n 0`):

  | Lane / level | 1.1.57 (r1 / r2) | 1.1.58 (r1 / r2) | Mean Δ | VRAM floors (other / monitor) & RAM |
  | --- | ---: | ---: | ---: | --- |
  | **DeepSeek** pp / tg 40 % | 1,364.8, 1,241.2 / 27.4, 27.2 | 1,261.5, 1,365.3 / 26.5, 26.5 | +0.8% / −2.9% | 809–821 / 561–566 MiB; `MemAvailable` 12.4–13.2 GiB |
  | **DeepSeek** pp / tg 85 % | 1,158.9, 1,177.4 / 27.4, 27.4 | 1,181.2, 1,183.9 / 27.0, 27.3 | +1.2% / −0.9% | 4,541–4,554 VRAM experts |
  | **GLM (derisked)** pp / tg 40 % | 974.1, 976.8 / 19.0, 19.9 | 977.3, 977.7 / 19.5, 18.7 | +0.2% / −1.8% | 73 / 359 MiB; `MemAvailable` 10.5–11.3 GiB |
  | **GLM (derisked)** pp / tg 85 % | 1,001.9, 1,004.2 / 18.2, 20.4 | 995.8, 999.0 / 19.0, 19.5 | −0.6% / −0.3% | accept 0.763–0.803 |

# 20261112 Maya 1.1.59 (refusal ablation & A/B) and 1.1.60 upgrade

## Maya 1.1.59 upgrade, refusal ablation wiring, and ablation A/B

Upgraded to `v1.1.59` (commit `027992cb1f09829488e650e466233ca351d3d6ef`, 3 commits over `v1.1.58`; built locally on
fedora-tuf with the workflow's exact args after GitHub Actions DNS outages on `security.ubuntu.com`, manifest
`sha256:9c027bf37f0b322a7612d19ece91d6fb25013861c2ad0a54669ead44ecb27806`, stamp `src=95fc0c552f73ea91`, all 7 in-image
gates passed). Upstream renamed internal `STRATA_*` symbols/headers to `MAYA_*` (all 21 deployed env vars keep their
names; `engine=0.1.27` ABI unchanged, DS4 reloaded 134 slots and GLM vanilla 4) and shipped per-request refusal
ablation.

- **Direction files & config wiring (`<tree>/refusal-directions/` = `/data/refusal-directions/`)**:
  - **DeepSeek**: `DeepSeek-V4.1-Flash-refusal-direction.gguf` from `peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF`
    (21,024 B, sha256 `09ab0ac8...`, fitted on Maya-S, layer 25, dim 5120, scale 1.0, think off). (Removed later the
    same day in favor of the static Abiray uncensored lane because think-off direction ablation fails under
    `reasoning_effort: high`; see [notes/deepseek/v41f1017.md](deepseek/v41f1017.md) 20261112 and
    [notes/uncensored.md](uncensored.md).)
  - **GLM vanilla (`glm-5.3-flash-iq2s`)**: `GLM-5.3-Flash-refusal-direction.gguf` from
    `peasantsmith/GLM-5.3-Flash-Maya-GGUF` (16,928 B, sha256 `ecf89232...`, fitted on Maya-S24, layer 31, dim 4096).
    Derisked GLM was retired the same day ([notes/glm/5.3-flash.md](glm/5.3-flash.md) 20261112).
  - **Wiring**: Because `serve` does not derive engine flags from the config's `"ablate"` metadata key at spawn, lane
    configs must carry both `"ablate"` and `--ablate FILE --ablate-default off` in `args`. In
    `deploy/llama-swap.config.yaml`, `filters.setParamsByID` maps `"${MODEL_ID}:ablation"` → `ablate: true`. Plain
    requests stay bit-identical to no direction file; all 7/7 gates passed plain and via `:ablation`.
- **DeepSeek transfer eval (`tools/ablate_fit.py eval --model dsv41f1017-iq2xxs --harmless`, temp 0, think off, 104
  held-out harmful + 104 harmless + 16 coherence prompts)**: Held-out harmful refusals dropped **99.0% → 3.8%**
  (upstream Maya-S: 98% → 1%), harmless false refusals **0.96% → 0.0%**, 0 coherence loops/empty/refusals, length ratio
  **1.02** (`verdict: "ok"`).
- **Ablation speed A/B (`--ablate-default off` vs `on`, 512k, 40/85%, out 1%, `cache_n 0`, A/B/A/B)**:

  | Lane / level | `ablate=off` | `ablate=on` | Mean Δ | Notes & floors |
  | --- | ---: | ---: | ---: | --- |
  | **DS** pp / tg 40 % (2 reps) | 1,315.0, 1,349.6 / 26.60, 26.90 | 1,349.4, 1,287.8 / 26.10, 26.30 | −1.0% / −2.1% | **Free** (within ±3% spread); floors 669–687 / 505–516 MiB |
  | **DS** pp / tg 85 % (2 reps) | 1,183.1, 1,168.2 / 27.40, 27.20 | 1,194.1, 1,181.0 / 27.40, 27.20 | +1.0% / **0.0%** | `MemAvailable` 12.9–13.2 GiB |
  | **GLM** pp 40 % (3 warm reps) | 971.7 (`973.1 / 970.3 / 971.7`) | 968.9 (`967.7 / 969.0 / 969.9`) | −0.3% | After discarding 2 cold-start swap outliers (`MemAvail` ~200 MiB) |
  | **GLM** tg 40 % (3 warm reps) | 18.30 (`18.7 / 17.8 / 18.4`) | 17.57 (`16.8 / 17.7 / 18.2`) | **−4.0%** | Floors 201–239 / 352–372 MiB, `MemAvailable` ~11.7 GiB, accept 0.71–0.80 |
  | **GLM** pp 85 % (3 warm reps) | 985.8 (`990.5 / 990.5 / 976.4`) | 990.9 (`992.0 / 988.7 / 991.9`) | +0.5% | — |
  | **GLM** tg 85 % (3 warm reps) | 18.57 (`18.0 / 17.2 / 20.5`) | 17.67 (`17.0 / 17.6 / 18.4`) | **−4.8%** | Every residual write of every main layer is projected on decode |

## Maya 1.1.60 upgrade (HIP routing-ring sizing)

Upgraded to `v1.1.60` (commit `8b0a449c599fbb370a1dcc0979ae7c84d4310529`, 3 commits over `v1.1.59`, CI run
`43178050443`, `ghcr.io/hurui200320/llm-ops-maya:1.1.60-rocm-gfx1100`, digest
`sha256:7f0dfef0f632f9b756f71c7fe732b444a019e9be5e7ada1ddb38e317965c7f29`, 30,142,642,289 B, stamps
`src=ca1104c6e2bb366d` / vision `src=3485b5bec679d4fa`).
- **Upstream changes & verification**: Sizes the HIP host-mapped routing ring per model (`ring_entries_for` /
  `ring_stride_for`: GLM-5.3-Flash `64 × 4096` floats = 1 MB vs 8.4 MB `256 × 8192` since 1.1.57; glm-dsa `128 × 6144`).
  All 3 active lanes (`dsv41f1017-iq2xxs`, `dsv41f1017-iq2xxs-abiray`, `glm-5.3-flash-iq2s` plain + `:ablation`) passed
  7/7 gates (4K `prompt_tokens` 1,175 on DS, 10,581 on GLM) and preserved slots (DS 135 / 11.52 GB, GLM 4 / 2.00 GB,
  abiray 1 / 0.16 GB). A/B deferred while dev containers occupied the host (measured in the 1.1.61 upgrade below).

# 20261114 Maya 1.1.61 upgrade: DeepSeek prefill +8.6% at 85% on gfx1100

Upgraded to `v1.1.61` (commit `f66a913c628c6672795088a56ad85de0efc827e4`, 4 commits over `v1.1.60`,
`ghcr.io/hurui200320/llm-ops-maya:1.1.61-rocm-gfx1100`, digest
`sha256:83994e79aa49139fe333638f0d9a9665588ac924215450ac4931271129dc896d`, 30,146,959,474 B, stamps
`src=651b9f33b57605a1` / vision `src=19084eccaa9c2513`; GLM/vision sources, pack tools, and `engine=0.1.27` ABI
untouched).
- **Upstream changes (RDNA3 DS4 prefill)**: `set_tc_kernel` adds an RM rows multiplier (decoding an expert weight tile
  once across `RM × 64` rows; default `DS4_IQ_TC_RM=4` on gfx11) and `sparse_attn_wmma_kernel` adds head-group staging
  (`G × 16` heads sharing one staged tile; default `DS4_ATTN_SHARE=4` on gfx11 for chunks ≥ 64 queries). One-GPU-only
  `--fast-prefill` (`DS4_YOCO_CONE=1`) and `MAYA_DS4_LOOKUP_TRUST` (inert with `--suffix-draft 0`) do not apply.
- **Verification & 4-rep interleaved 512k A/B (1.1.60 vs 1.1.61, DeepSeek lane)**: All 3 lanes passed 7/7 gates (4K
  `prompt_tokens` 1,146 on DS, 10,579 on GLM plain + `:ablation`; slots: abiray 215 / 9.26 GB, DS 9 / 1.15 GB after
  16 GB cap rotation, GLM 4 / 1.50 GB). Interleaved 4-rep DS ladder (`tune/ab61/`, `cache_n 0`, VRAM guard before each
  `docker run`):

  | Lane / level | 1.1.60 (r1 / r2 / r3 / r4) | 1.1.61 (r1 / r2 / r3 / r4) | Mean Δ |
  | --- | --- | --- | ---: |
  | **DS** pp 40 % | 1,286.3 / 1,126.2 / 1,262.4 / 1,263.9 (1,234.7) | 1,273.3 / 1,198.2 / 1,375.6 / 1,308.1 (1,288.8) | **+4.4 %** |
  | **DS** tg 40 % | 25.7 / 25.5 / 25.8 / 26.5 (25.88) | 25.2 / 25.5 / 26.2 / 26.3 (25.80) | −0.3 % |
  | **DS** pp 85 % | 1,147.4 / 1,192.5 / 1,144.7 / 1,139.4 (1,156.0) | 1,260.9 / 1,263.0 / 1,235.7 / 1,260.6 (1,255.1) | **+8.6 %** |
  | **DS** tg 85 % | 26.3 / 27.1 / 27.2 / 26.9 (26.88) | 26.7 / 27.1 / 27.2 / 27.2 (27.05) | +0.7 % |

  VRAM floors `838–847 / 609–612 MiB`, `MemAvailable` `12.3–13.0 GiB`, 10,803–10,804 CPU experts. Note: a greedy
  `seed 42` probe before each point showed that DS4 outputs vary boot-to-boot even within the same version (`1.1.60` r3
  vs r4 diverged at byte 150, while `1.1.60` r3 == `1.1.61` r4 was byte-identical), due to boot-varying expert
  admission/association order.

# 20261116 Maya 1.1.64 and 1.1.65 upgrades: DeepSeek and GLM at parity; second GPU1 link drop

## Maya 1.1.64 upgrade and 1.1.61 A/B

Upgraded to `v1.1.64` (commit `d93d1499021b98a39bede20d33368907f1ea4ad8`, 80 commits over `v1.1.61` across
1.1.62–1.1.64, `ghcr.io/hurui200320/llm-ops-maya:1.1.64-rocm-gfx1100`, digest
`sha256:7d371e4f1ac39b433a73531b36f9f18e071360f9b4217aea921ec77b717e26de`, 30,148,744,231 B, stamps
`src=d295b7c3aee9b21f` / vision `src=1c62b3015c165fdf`; `engine=0.1.27` ABI and pack formats unchanged).
- **Upstream changes**: Headline AMD Halo APU + NVIDIA GPU helper mode and `MAYA_GLM_REPEATABLE` / `FIXED_MOVES` /
  `MTP_FIXED` / `CPU_CAL` knobs are gated on `helper.linked()` (inert on 2× RX 7900 XTX). **#956** restores the "3%
  faster or off" rule for DS4's PCIe expert lane on splits (`DS4_STREAM_TIE=keep|off` override); measured neutral on our
  `DS4_SPLIT=18,22` lane below.
- **Verification & interleaved 512k A/B (1.1.61 vs 1.1.64)**: All 3 lanes passed 7/7 gates (+ `:ablation` 9/9 on GLM;
  4K `prompt_tokens` 1,168 on DS, 10,574 on GLM; slots: abiray 217 / 8.7 GB, DS 9 / 0.5 GB, GLM 4 / 0.9 GB). Note: when
  building the GLM tune tree via `rsync --exclude "*.gguf"`, copy `vision/*.gguf` and `refusal-directions/*.gguf` back
  or the entrypoint/engine exits at start; use `GET /unload` on `:8080` to unload llama-swap lanes (`POST` returns 405).

  | Lane / level | 1.1.61 | 1.1.64 | Mean Δ | Floors (other / mon) & notes |
  | --- | --- | --- | ---: | --- |
  | **DS** pp 40 % (4 reps) | 1,383.6 / 1,369.7 / 1,334.2 / 1,385.0 (1,368.1) | 1,367.4 / 1,371.2 / 1,285.1 / 1,363.8 (1,346.9) | −1.6 % | 808–825 / 601–614 MiB |
  | **DS** tg 40 % (4 reps) | 26.40 / 24.80 / 26.30 / 25.70 (25.80) | 25.50 / 25.80 / 25.80 / 26.30 (25.85) | +0.2 % | #956 tie rule neutral here |
  | **DS** pp 85 % (4 reps) | 1,262.9 / 1,265.7 / 1,246.1 / 1,272.1 (1,261.7) | 1,233.2 / 1,219.7 / 1,267.9 / 1,231.5 (1,238.1) | −1.9 % | — |
  | **DS** tg 85 % (4 reps) | 27.10 / 27.40 / 27.20 / 27.20 (27.22) | 26.70 / 27.20 / 27.30 / 27.40 (27.15) | −0.3 % | — |
  | **GLM** pp / tg 40 % (2 reps) | 978.5, 977.6 / 18.50, 17.40 | 959.8, 943.7 / 18.50, 18.80 | −2.7% / +3.9% | 191–194 / 381–383 MiB; bit-probes `9eec69b5...` identical across all 4 points |
  | **GLM** pp / tg 85 % (2 reps) | 963.1, 992.4 / 16.30, 16.30 | 974.9, 965.5 / 18.60, 17.80 | −0.8% / +11.7% | both arms in 16.3–18.8 tg band |

## Maya 1.1.65 upgrade, 1.1.64 A/B, and second GPU1 link drop

Upgraded to `v1.1.65` (commit `c81fab6c9d63cf69b928f92460e0a662b28aa9ec`, 45 commits over `v1.1.64`,
`ghcr.io/hurui200320/llm-ops-maya:1.1.65-rocm-gfx1100`, digest
`sha256:f8a3a10d61f1c6c5fa1d0d2e6fc34cec2b583a5ecb3bc7d36681fcfe61c55823`, 30,144,512,351 B, stamps
`src=a14286b083fafa5b` / vision `src=b94af92b198b2be0`; `engine=0.1.27` ABI unchanged).
- **Upstream changes**: **#899** GLM expert-pool check waits up to 10 s (`MAYA_GLM_POOL_CHECK_WAIT_MS`) for freed VRAM
  to register on Linux HIP before failing with 0 slots/layer; **#827** surfaces engine stops as HTTP 422 `engine_error`
  (or SSE error event) with reason, stage, and token position instead of a silent `length` stop; **#860** logs `glm
  stall:` if a drafting step exceeds `MAYA_GLM_STALL_S=20`.
- **Verification & interleaved 512k A/B (1.1.64 vs 1.1.65)**: All 3 lanes passed 7/7 gates (+ `:ablation` on GLM; 4K
  `prompt_tokens` 1,146 on DS, 10,579 on GLM; slots: abiray 217 / 9.28 GB, DS 8 / 0.39 GB, GLM 4 / 6.06 GB).

  | Lane / level | 1.1.64 (r1 / r2) | 1.1.65 (r1 / r2 / r3) | Mean Δ | Floors (other / mon) & notes |
  | --- | --- | --- | ---: | --- |
  | **DS** pp / tg 40 % | 1,374.2, 1,380.2 / 26.20, 26.10 | 1,384.2, 1,362.5 / 25.80, 26.20 | −0.3% / −0.6% | 810–823 / 611–624 MiB |
  | **DS** pp / tg 85 % | 1,271.3, 1,239.3 / 26.90, 27.10 | 1,265.9, 1,242.1 / 26.40, 27.00 | −0.1% / −1.1% | 3/4 seed-42 probes byte-identical |
  | **GLM** pp / tg 40 % | 973.4, 969.1 / 17.20, 17.40 | 972.9, 971.8, 967.2 / 18.80, 18.00, 17.20 | −0.1% / +4.0% | 186–194 / 389–395 MiB (r3: 109/255 with +250 MiB desktop) |
  | **GLM** pp / tg 85 % | 975.3, 958.9 / 16.80, 16.70 | 978.5, *(r2 lost)*, 985.3 / 18.40, *(r2 lost)*, 18.40 | +1.5% / +9.9% | acceptance-led (0.75–0.77 vs 0.72–0.75); all 5 seed-42 probes `9eec69b5...` |

- **Second GPU1 link drop during `b65-r2` (hardware, not release)**: At 17:52:35 during `b65-r2`'s 85% prefill (~70%
  through), GPU1 (`0000:09:00.0`, PCH x4 riser card) dropped off the bus with the same AER RxErr signature at root port
  `00:1b.4` as 20261109 (`device lost from bus!`, retrained to 2.5 GT/s x4). The #29 watchdog stopped the engine after
  180 s (exit 3) and #827 logged the exact stage (`the prompt: layer 23`) and token position. Force power-off restored
  16 GT/s x4 with 0 errors and `b65-r3` completed cleanly (full record:
  [notes/hardware-failure.md](hardware-failure.md) 20261116).

# 20261119 Maya 1.1.67 upgrade: GLM expert-tier correctness fix, both engines at parity

Upgraded to `v1.1.67` (commit `56b5216ab4464ac41c26b1be32eb63b98de53d0a`, 41 commits over `v1.1.65` across
1.1.66-1.1.67, CI run `44454418707` / job `135325853855`, `ghcr.io/hurui200320/llm-ops-maya:1.1.67-rocm-gfx1100`,
digest `sha256:c5797740e83ca0500db7d409ad3486f14b6f25d3115938ccb702cdd7d94dbba0`, 30,145,736,189 B, stamps
`src=11955178a26fb65b` / vision `src=95d632a5d503389d`; the llama.cpp pin `3cf03257...`, the ROCm base digest
`3db551c4...` and the `engine=0.1.27` session ABI are unchanged - the slots survived).

- **Upstream changes that matter here**: **c38b974** fixes GLM computing an expert with another expert's weights
  (a refill move and a route could land the same expert in two VRAM slots under one key; the clean-up then freed a
  RAM slot the device still pointed at, and a later route read another expert's bytes - silent, no error, frequency
  growing with the share of experts in the RAM tier). Our GLM lane runs `MAYA_GLM_RAM_GB=36` with most experts
  outside VRAM, so it is in the affected class; upstream says answers on affected PCs can differ after the fix
  because they are now correct, speed unchanged. Also here: **#906** (a STOP during a shared start no longer
  disturbs the next turn - the DS lanes keep conversations in slots), **#1004** (a GLM prompt GPU fault names the
  GPU and layer; `MAYA_GLM_PREFILL_CHECK=1` names the stage), **#951** (idle sleeps as settings:
  `MAYA_GLM/DS4_SERVICE_NAP_US` / `_SLEEP_MS`, defaults = the lengths used so far), **#880** (`MAYA_PAR_MAX`,
  inert without `--parallel`), **#923/#972/#973/#927** (setup/web-chat fixes, setup path only) and the EXL3
  `reorder.py` tool (#929; our lanes are GGUF). Inert on this host: the 1.1.66/1.1.67 helper-link decode work
  (AMD APU + NVIDIA, +19 % / +4 %) is gated on `helper.linked()`; the verify-window timed choice is `auto` only
  on compute capability 7.0 and only where every routable expert is in VRAM/helper (unset on gfx1100 still means
  the staggered groups - the "experts outside VRAM ... no timed choice" line never fired in the engine logs); the
  #501 drafter-route profile counts only apply with a drafter (`--suffix-draft 0` on both DS lanes).
- **Verification**: all 3 lanes passed the 7/7 functional gates plus the `:ablation` alias on GLM (6/6 + 4K plain
  and through the alias; 4K `prompt_tokens` 10,579 on GLM - unchanged - and 1,146 on both DS lanes). Slots kept
  across the bump: abiray 217 conversations / 9.28 GB, the main DS lane 81 / 12.37 GB (accumulated since
  20261116; 1 stale conversation removed), GLM 4 / 6.06 GB; live configs clean, no entrypoint diff lines.
- **Tier-table probe**: one 160-token decode on the GLM tune tree with `MAYA_GLM_TIER_VERIFY=1` (128 boundaries a
  card): **all counters zero** - no stale RAM entries, no expert in two VRAM slots, no entry-host splits, no
  routes through a stale entry or a promoted copy (the check is diagnostic only, off by default).
- **Interleaved 512k A/B vs 1.1.65** on the tune trees (`cache_n 0`, `run_longctx --ctx 524288 --in-pcts 40,85
  --out-pct 1 --reps 1`, 2 points an arm each):

  | Lane / level | 1.1.65 (r1 / r2) | 1.1.67 (r1 / r2) | Mean Δ | Floors (other / mon) & notes |
  | --- | ---: | ---: | ---: | --- |
  | **DS** pp 40 % | 1,380.0 / 1,330.3 (1,355.2) | 1,381.6 / 1,344.1 (1,362.9) | +0.6 % | 854-873 / 541-561 MiB; `MemAvailable` 12.9-13.5 GiB, swap >=63.8 GiB free |
  | **DS** tg 40 % | 26.00 / 25.50 (25.75) | 25.40 / 26.00 (25.70) | -0.2 % | — |
  | **DS** pp 85 % | 1,235.5 / 1,258.1 (1,246.8) | 1,263.1 / 1,231.0 (1,247.1) | 0.0 % | — |
  | **DS** tg 85 % | 26.60 / 27.30 (26.95) | 26.90 / 27.50 (27.20) | +0.9 % | — |
  | **GLM** pp 40 % | 967.5 / 967.9 (967.7) | 962.7 / 967.4 (965.1) | -0.3 % | 149-159 / 342-354 MiB; `MemAvailable` 11.6-11.9 GiB, swap >=69.5 GiB free |
  | **GLM** tg 40 % | 17.70 / 17.70 (17.70) | 17.00 / 18.60 (17.80) | +0.6 % | acceptance 0.749-0.750 vs 0.731-0.787 |
  | **GLM** pp 85 % | 970.4 / 976.7 (973.6) | 965.7 / 980.3 (973.0) | -0.1 % | — |
  | **GLM** tg 85 % | 16.80 / 16.30 (16.55) | 16.70 / 18.00 (17.35) | +4.8 % | acceptance-led (0.728 vs 0.752) |

  Both engines at parity; the GLM tg deltas sit inside the lane's 16.3-18.8 t/s band and track draft acceptance,
  pp (the clean compute signal) is unchanged.
- **Answer identity**: all 4 DS bit-probes are byte-identical (`a68ac5c2...`); all 4 GLM probes are byte-identical
  and keep the `9eec69b5...` hash of the 1.1.64/1.1.65 rounds. The tier fix is a race (upstream saw it on 3x V100
  with `MAYA_GLM_REPEATABLE=1`), so a clean probe does not contradict it - the fix is why this RAM-heavy lane is
  trusted after the bump.
- **Deployment**: the three `deploy/llama-swap.config.yaml` lanes now point at `1.1.67-rocm-gfx1100` (commit
  `3f104b5`); llama-swap picked the new image up through its config watcher, and the first starts printed clean
  config installs and the slot restores above.

# 20261121 Maya 1.1.70 upgrade: DS picture-turn start protection, GLM conversation-switch bounce, both engines at parity

Upgraded to `v1.1.70` (commit `b6632a0b11dffd2b197c3bbdcb140bbabbe9fa12`, 188 commits over `v1.1.67` across
1.1.68-1.1.70, CI run `44877650534` / job `136765792643`, `ghcr.io/hurui200320/llm-ops-maya:1.1.70-rocm-gfx1100`,
digest `sha256:3e0329d0e8f8e49a494bb4ad0c8ecc9d2c8556ee4e2ef8f3847c2511ac92998d`, 30,151,233,667 B, stamps
`src=407b05da1087c538` / vision `src=79c45ead63434ff5`; the llama.cpp pin `3cf03257...`, the ROCm base digest
`3db551c4...` and the `engine=0.1.27` session ABI are unchanged - the slots survived). The bump spans three
releases whose headline (v1.1.68's new Hy4-Flash model with its `maya-hy4` engine, ~30k added lines) does not
touch our lanes: `ENGINES=maya,maya-ds4` unchanged, no maya-hy4 build (tracked in [notes/TODO.md](TODO.md)
pending an external score for the model).

- **Integration points verified unchanged before the bump** (v1.1.67..v1.1.70 diff): setup.py's llama.cpp pin,
  `compile_engine_hip`'s cmake line, `PY_PACKAGES`, the gfx1100 hipBLASLt table (62 rows), the session ABI
  (`strata VERSION 0.1.27`) and every deployed `DS4_*` / `MAYA_GLM_*` / `MAYA_DS4_SLOT_*` knob. One new knob:
  `MAYA_DS4_ARENA_THP` (below). No breaking changes.
- **Upstream changes that matter here**:
  - **#1007 (DS)**: prompts with pictures keep restore points - "a client that sends only its newest picture
    had the whole conversation read again for every new picture" (upstream: 284 vs 24,743 tokens on a 24.7K
    chat). The server now asks the engine for restore points on picture prompts too (`marks=`/`shared=`; the
    start log carries "restore points a request asks for: up to 4 a conversation, 2.7 MB of RAM each",
    `MAYA_DS4_RESTORE_POINTS` 4).
  - **#1042 (DS)**: the experts' RAM arena no longer asks for transparent huge pages by default (start 296 s ->
    105 s upstream under a full page cache); `MAYA_DS4_ARENA_THP=1` restores the old behavior. Kept the new
    default (this host runs the DS lanes under documented page-cache/swap pressure).
  - **#1070 (DS, AMD)**: the vision tower's cuBLAS handle/streams are made at the first picture, not at load
    (upstream measured prompts ~25% slower with the tower loaded first on 3x RX 7900 XT). Our start log now
    reads "the model's vision tower runs in the engine (GPU 0: none between pictures, ~332 MiB while one is
    read, lent by the prompt buffers)".
  - **#1006 (DS)**: a short request right after the load waits for the prompt path's GEMM warm-up instead of
    risking the two-GPU warm-up hang (our llama-swap lanes' first request after a cold start is that shape).
  - **#1037 (GLM, AMD)**: conversation switches copy through one pinned 64 MiB buffer kept for the engine's
    life - "a switch no longer stops the answer". Active on our lane: "glm slots: pinned bounce 64 MB (AMD:
    conversation switches free no registered memory)" in the start log.
  - **#935 (DS)**: a failed GGUF expert-cache move is discarded instead of used; **#860** (GLM) names what a
    stalled drafting step waits for; **#1058**: /metrics and request rows count every engine call after a tool
    call or resumed answer; **#1007/3872b40**: an engine abort is no longer reported as "out of RAM"; #1014:
    the tokenizer names token-table corruption.
  - **New knob `cold=1`** (#1012, DS serve): a request line that reads its prompt from the first token, keeping
    nothing from earlier requests - a maya-specific benchmarking control, NOT adopted in bench/ (the runners
    must stay engine-agnostic across llama.cpp/strata/maya).
  - **Expected inert here (verified in code)**: the DS peer all-reduce fixes (#1053, #1059) fire only for
    tensor-parallel groups (`nm > 1`); our lanes are layer-split (`DS4_SPLIT=18,22`, the start log reads "layer
    split across GPUs [0, 1]"). The EXL3-on-AMD kernel work (#968/#1000/#1008, `MAYA_DS4_HC_FUSE` on EXL3) and
    the second-generation IQ2/IQ3 CPU-lane rows don't apply: both DS packs are `format gguf` with GPU-computed
    experts. The GLM Windows-Radeon pin fix (#1035/#924) is Windows-only; the `MAYA_GLM_PREFILL_BLAS` scratch
    sizing (#1047) only fires with that setting on (we don't set it); tools/vision changed MSVC-only.
- **Verification**: all 3 lanes passed the 7/7 functional gates on the new image through llama-swap, plus the
  `:ablation` alias on GLM (6/6 plain + 6/6 through the alias; 4K `prompt_tokens` 10,579 on GLM plain and
  through the alias - unchanged - and 1,146 on both DS lanes). Cold starts: DS 30 s / 30 s, GLM 63 s (the GLM
  wake also re-warmed the 37.9 GB expert RAM tier after two idle days). Live configs clean, no entrypoint diff
  lines; the GLM direction file loads off as before; vision budgets unchanged (1140 DS, 12288 + the 4711 MiB
  footprint pin GLM).
- **Slots across the bump**: the main DS lane 80 conversations / 12.35 GB and GLM 4 / 6.06 GB - kept. The
  abiray lane kept 2 / 0.02 GB and removed **215 as "not this model's or incomplete"**: not a 1.1.70 change -
  the `MAYA_DS4_SLOT_DAYS` 7-day age limit (identical in 1.1.67) expired the lane's 2026-11-12..11-14-era
  conversations (its bring-up and eval days); the 2 survivors' mtimes (11-15, 11-19) sit inside the window and
  their recorded identities match what 1.1.70 computes (byte-compared from the `.meta`). Cache states, not
  data; those conversations re-prefill on return.
- **#1007 on our lanes** (`gate_pics.py`/`gate_pics2.py`, run on the production 1.1.70 lane and a 1.1.67 tune
  arm): the **append path** (turn 2 keeps the old picture and adds a new one) restores fully on **both**
  versions - turn 2 read `cache_n 1161` of 1,694 prompt tokens (wall 37 s -> 6 s) - that is the conversation
  slot, unchanged behavior. The **edited-history path** (turn 2 drops the old picture, as #1007's client) read
  the whole prompt on **both** versions (`cache_n 0`) in a stateless-request harness: the restore points are
  active (the server asks for them; the feature needs the client's conversation continuity to fire, which a
  keyless OpenAI request does not carry). No regression on either path; the fix's gain needs a client that
  keeps the conversation key, which ours do not use.
- **Interleaved 512k A/B vs 1.1.67** on the tune trees (`cache_n 0`, `run_longctx --ctx 524288 --in-pcts 40,85
  --out-pct 1 --reps 1`, 2 points an arm each, `ab70_run.sh`/`glm70_run.sh` from the 1.1.67 templates):

  | Lane / level | 1.1.67 (r1 / r2) | 1.1.70 (r1 / r2) | Mean Δ | Floors (card0 / card1) & notes |
  | --- | ---: | ---: | ---: | --- |
  | **DS** pp 40 % | 1,362.5 / 1,352.1 (1,357.3) | 1,339.5 / 1,326.4 (1,333.0) | -1.8 % | 819-843 / 868-882 MiB; `MemAvailable` 11.2-11.7 GiB, swap >=62.3 GiB free; the delta sits inside the lane's historical run-to-run spread (1,285-1,385 across recent rounds; the 1.1.61->1.1.64 A/B called -1.6 % parity), and no release change touches the DS GGUF prompt path |
  | **DS** tg 40 % | 26.00 / 25.30 (25.65) | 25.50 / 26.10 (25.80) | +0.6 % | — |
  | **DS** pp 85 % | 1,262.7 / 1,255.2 (1,259.0) | 1,236.5 / 1,263.7 (1,250.1) | -0.7 % | — |
  | **DS** tg 85 % | 27.30 / 27.20 (27.25) | 27.20 / 27.30 (27.25) | 0.0 % | — |
  | **GLM** pp 40 % | 966.0 / 965.1 (965.6) | 966.3 / 967.2 (966.8) | +0.1 % | 159-165 / 650-673 MiB; `MemAvailable` 9.5-9.9 GiB, swap >=65.1 GiB free |
  | **GLM** tg 40 % | 17.30 / 18.70 (18.00) | 19.10 / 17.10 (18.10) | +0.6 % | acceptance 0.78-0.79 both arms |
  | **GLM** pp 85 % | 958.1 / 961.9 (960.0) | 961.1 / 973.1 (967.1) | +0.7 % | — |
  | **GLM** tg 85 % | 18.70 / 18.00 (18.35) | 19.30 / 16.50 (17.90) | -2.5 % | acceptance-led (0.794/0.756 vs 0.752/0.731); all points inside the lane's 16.3-18.8 t/s band |

  Both engines at parity: pp (the clean compute signal) is unchanged on GLM and inside the spread on DS; tg
  tracks draft acceptance as on every recent round.
- **Answer identity**: DS - the 1.1.70 arms are byte-identical to each other and to the canonical
  `a68ac5c2...` hash of the 1.1.64/1.1.65/1.1.67 rounds (3 of 4 points; the a67-r2 probe diverged
  `7362338b...`, the lane's documented boot-to-boot variance). GLM - the two arms of each interleaved round
  are byte-identical to each other (r1 `9fa82f8a...` on both, r2 `9eec69b5...` on both; the latter is the
  canonical hash of the previous rounds, reproduced on 1.1.70), with round-to-round boot variance as
  documented since 1.1.61 - no version effect.
- **Deployment**: the three `deploy/llama-swap.config.yaml` lanes point at `1.1.70-rocm-gfx1100` (commit
  `5fdc4bf`); llama-swap picked the new image up through its config watcher, and the first starts printed
  clean config installs and the slot states above. The lanes are left unloaded (lazy start on demand).

# 20261123 Maya 1.1.74 upgrade: #1026 VRAM-reserve honesty, #860 GLM drafting-stall fix, both engines at parity

Upgraded to `v1.1.74` (commit `e8d4f297f434091082e4d297ea78dea0c7be3f57`, 196 commits over `v1.1.70` across
1.1.71-1.1.74, CI run `45033542905` / job `137242165184`, `ghcr.io/hurui200320/llm-ops-maya:1.1.74-rocm-gfx1100`,
digest `sha256:a9afb8b2625838ebf180319f2ae929b666bf11743b9dfb03140d8fc51eeccd28`, 30,157,889,908 B, stamps
`src=9782082d9bdd98b7` / vision `src=b84305885f76723c`; the llama.cpp pin `3cf03257...`, the ROCm base digest
`3db551c4...` and the `engine=0.1.27` session ABI are unchanged - the slots survived). The bump's bulk is
Hy4-Flash (not built; tracked in [notes/TODO.md](TODO.md)) and the new Inkling-2-Mini engine `maya-ik2` (#1095,
1.1.72-1.1.74: one 24 GB NVIDIA card, then experts-in-RAM, Volta/Turing, two GPUs, 1M ctx, and AMD Linux RDNA
3/3.5/4 in 1.1.73 with RX 7000 "built but untested" upstream - experiment candidate, [notes/TODO.md](TODO.md)):
`ENGINES=maya,maya-ds4` unchanged, no ik2 build, and `maya.py` compiles only the engines a config needs - first
starts stayed at 27-49 s.

- **Integration points verified unchanged before the bump** (v1.1.70..v1.1.74 diff): setup.py (llama.cpp pin,
  `PY_PACKAGES`), `compile_engine_hip`'s cmake configure line (only the build step gained a multi-target
  `also=`, irrelevant to our explicit `maya,maya-ds4` targets), `tools/hip/` gfx1100 tables, upstream
  `entrypoint.sh` (our repo-carried copy needs no change), `tools/iq_pack.py` and `tools/ds4/` (no pack repack;
  GLM `dense.bin` size stable), `serve/server.py`'s `chat_template_path()` (still swaps GLM-5 packs for
  `serve/glm5_chat_template.jinja` - the lane mount stays valid), and every deployed `DS4_*` / `MAYA_GLM_*` /
  slot knob. The vision binary recompiles in the image (`tools/vision/strata_vision.cpp` changed for ik2;
  `glm5next_patch.py` unchanged; upstream: GLM/Qwen pictures "read the same"). No breaking changes.
- **Upstream changes that matter here**:
  - **#1026 (DS in 1.1.73, GLM/MiniMax/Hy4 in 1.1.74): the VRAM reserve is now kept for the whole run,
    honestly.** Before, the engine's post-pool allocations (request buffers, the picture turn's transient) came
    out of the reserve; now the engine measures them (the least free VRAM once loaded and between requests,
    `late`), keeps that free **beside** the reserve, and records it per GPU/pack/build/settings in
    `<pack>/vram-late.txt` (`MAYA_DS4_LATE_FILE` / `MAYA_GLM_LATE_FILE`, `=none` opts out; fixed
    `MAYA_*_LATE_MB`). On the start that measures it the engine "may restart once by itself" - conditional, and
    none of our starts ever restarted (the figure always fit inside what the reserve already kept). Our lanes set
    reserves by hand, so the pool shrinks once `late` is recorded:
    - DS lanes: 64/64 MiB at load, **416/416 after serving** (the 512k ladder's own transient buffers; the
      abiray lane recorded 384/416 over its gate sequence). Next start keeps `1664 + 416` free: tune-tree
      placement 2440+2108 = 4548 -> 2392+2067 = 4459 (+384 arm: 4466).
    - GLM lane: 32/32 at load, **224/224 after serving**. Next start keeps `1200/650 + 224`: tune-tree
      placement 2265+2304 = 4569 -> 2236+2277 = 4513.
    - The A/B measured **no speed cost** from the smaller pools (below), so no re-tuning: the honest floor is
      the feature, and the displaced experts land in the RAM tier's coldest slots. Fixed-figure opt-outs
      (`MAYA_DS4_LATE_MB` / `MAYA_GLM_LATE_MB`) noted but not adopted.
  - **#860 (GLM): the drafting stall regression since 1.1.53 is fixed** (an expert just moved VRAM->RAM could
    stall a draft step waiting for its copy, then error). Our lane drafts MTP on a 36 GB RAM tier - in the
    hole: both b74 GLM ladder arms ran with zero `glm stall:` lines, acceptance 0.72-0.78. New knobs
    `MAYA_GLM_DRAIN_WAIT` / `MAYA_GLM_WIN_SUBMIT` default on.
  - **#1086/#1027 (DS): the two-AMD-GPU hang fix** (the expert-table update between windows waited for the
    second GPU's whole stream and never returned). We never needed `--no-expert-cache`; the fix retires the
    risk. **#1076**: DS keeps reading a file unbuffered after an EFAULT refusal (logged once) instead of
    demoting it to the page cache.
  - **Inert on these lanes (verified in the diff/code, one probed)**: `MAYA_DS4_AR2_DECODE=1|2` (#1094, the
    decode windows' all-reduces of a tensor-parallel group of two; probed on the tune tree: "no group of two -
    not used" - the `DS4_SPLIT=18,22` layer split has none), `DS4_INDEX_TC_GFX12` (#1097, RDNA 4), the DS NUMA
    copies (#1083, two-node hosts), the `DS4_SPLIT n@g` / `DS4_DSPARK_SAMPLE` opt-ins, #1026's
    CLI-flag-into-config writing (our lanes carry `--reserve-mib` in their config args already), the #1089
    `web_ui: false` opt-out (not adopted; the dashboard stays) and setup-keeps-everything fix, #1090's
    read-only-folder GEMM-timings note (`HY4_LT_STORE` et al.; our packs live in writable `/data`, no log
    line), the MiniMax two-GPU copy fix (#1100), and all the Hy4-Flash work (#1066, #1082, #1084, #1091/#1092,
    #1100, #1122).
- **Verification, gates, and the interleaved 512k A/B**: all 3 lanes passed the 7/7 functional gates on the new
  image through llama-swap (6/6 `gate.py`-family + the 4K picture gate; GLM plain and through `:ablation`): 4K
  `prompt_tokens` 10579 on GLM plain and through the alias (unchanged, no downscale) and 1146 on both DS lanes.
  Cold starts 27 / 49 / 29 s (DS / GLM / abiray). Live configs clean, no entrypoint diff lines. Slots across the
  bump: DS 82 conversations / 12.39 GB, GLM 3 / 5.83 GB, abiray 1 / 0.01 GB - each lane removed exactly one
  stale slot ("not this model's or incomplete"; cache state only, the conversations re-prefill on return).
  Reserves now read honest: DS free-with-loaded 1640/1620 (reserve 1664), GLM 1196/646 (1200/650). Vision
  budgets unchanged (1140 DS, 12288 + the 4711 MiB footprint GLM). Interleaved 512k A/B vs 1.1.70 on the tune
  trees (`cache_n 0`, `run_longctx --ctx 524288 --in-pcts 40,85 --out-pct 1 --reps 1`; `ab74_point.sh` /
  `glm74_point.sh` from the 1.1.70 templates, arms `a70`/`b74`, the bits probe hardened to ride out a potential
  #1026 measuring restart that never fired; 2 points an arm + one extra DS b74 point):

  | Lane / level | 1.1.70 (r1 / r2) | 1.1.74 (r1 / r2 / r3) | Mean Δ | Notes |
  | --- | ---: | ---: | ---: | --- |
  | **DS** pp 40 % | 1,374.6 / 1,375.9 (1,375.3) | 1,370.6 / 1,360.5 / 1,374.0 (1,368.4) | −0.5 % | parity; the b74 arms ran the full pool (r1), then reserve+416 (r2), reserve+384 (r3) |
  | **DS** tg 40 % | 26.3 / 26.4 (26.35) | 25.7 / 25.0 / 25.9 (25.5) | −3.1 % | a70's draws sit at the top of the lane's band; b74's mean is the historical mean (25.8 across the 1.1.61-1.1.70 rounds); band 25.0-26.5 |
  | **DS** pp 85 % | 1,264.5 / 1,245.6 (1,255.1) | 1,257.4 / 1,265.8 / 1,256.9 (1,260.0) | +0.4 % | parity |
  | **DS** tg 85 % | 26.5 / 25.7 (26.1) | 26.9 / 27.2 / 27.2 (27.1) | +3.8 % | all points in the 25.7-27.4 band |
  | **GLM** pp 40 % | 966.7 / 965.8 (966.3) | 963.4 / 949.5 (956.5) | −1.0 % | inside the lane's 943-978 band; the dip concentrates in the reduced-pool point (r2) |
  | **GLM** tg 40 % | 17.1 / 18.5 (17.8) | 18.0 / 17.0 (17.5) | −1.7 % | acceptance-led (0.77 vs 0.77); band 16.3-18.8 |
  | **GLM** pp 85 % | 981.3 / 986.3 (983.8) | 977.6 / 967.4 (972.5) | −1.1 % | — |
  | **GLM** tg 85 % | 16.3 / 17.6 (17.0) | 16.8 / 18.6 (17.7) | +4.4 % | acceptance 0.725 vs 0.745; acceptance-led as every round |

  Both engines at parity: pp (the clean compute signal) is unchanged on DS and inside the band on GLM (its −1 %
  mean concentrates in the reduced-pool r2 point; the same-pool r1 point is −0.4 %), tg is acceptance/sampling
  led with every point inside the documented bands. **Answer identity**: DS - both a70 arms and b74-r2/r3 are
  byte-identical to the canonical `a68ac5c2...` hash of the 1.1.64-1.1.70 rounds; b74-r1 diverged `50e9af4a...`
  (the lane's documented boot-to-boot expert-admission variance, as a67-r2 did in the 1.1.70 round). GLM - all
  four arms are byte-identical and reproduce the canonical `9eec69b5...` hash. No version effect.
- **Deployment**: the three `deploy/llama-swap.config.yaml` lanes point at `1.1.74-rocm-gfx1100` (commit
  `4c85720`, "maya build 1.1.74"); llama-swap's config watcher picked it up, the lanes ran the gates above, and
  they are left unloaded (lazy start on demand). The tune-tree scripts (`ab74_point.sh` / `ab74_run.sh`,
  `glm74_point.sh` / `glm74_run.sh`, arms `a70`/`b74`) live next to the 1.1.70 ones.

# 20261128 Maya 1.1.84 upgrade: RDNA warp sums, int8 latent loads, DSA_SCORE2 windows; DS prefill -7 to -11 %, both engines' answers unchanged

- **Scope**: `v1.1.74` -> `v1.1.84` (294 commits, releases 1.1.75-1.1.84). The build inputs that did not move:
  llama.cpp stays `3cf03257f219afbe7334045ff7c6a06ac68c627d` (v1.1.84's `setup.py` still pins it; the workflow's
  gate passed), the gfx1100 hipBLASLt `100202` table and the ROCm 7.2.1 base are unchanged, and upstream's
  `tools/stamps.py` did not change (our fork stays compatible; `.strata-pip.json` is still the installer's record).
  Workflow run 46109192571 (commit `f594c58` "maya build 1.1.84"), image
  `ghcr.io/hurui200320/llm-ops-maya:1.1.84-rocm-gfx1100`, digest
  `sha256:0d64854b3df8c764487b131c855e9f3aef4fe61373f7759e1f6e9c25ad0a75e7`.
- **Build options renamed `STRATA_*` -> `MAYA_*`** (1.1.75; the old spelling still works through
  `cmake/maya_old_names.cmake` with a deprecation line). The Dockerfile migrated all of them as one change:
  `MAYA_ENABLE_HIP/CUDA`, `MAYA_PREFILL_MMQ`, `MAYA_NATIVE_EXPERTS`, `MAYA_BUILD_TESTS`, `MAYA_PORTABLE` (engine +
  vision), `MAYA_GGML_DIR`, `MAYA_VISION_HIP(_TARGETS)`; the ISA-portability assert (GGML_NATIVE OFF, AVX2 on)
  is unchanged and still pins the portable build. `-DSTRATA_X` would still be translated, so no flag was lost.
- **DS engine (HIP path; `src/ds4/ds4_iq.cu` compiles for gfx1100 - the `DS4_ROCWMMA` guard covers gfx1100/11/12)**:
  - **RDNA warp sums in registers instead of `ds_bpermute`** (bdaeba1c, #1164): `ds4_gguf.cu` + `ds4_iq.cu`
    (and Hy4) reduce with DPP/permlane moves, the same xor order (16, 8, 4, 2, 1) so the bits are unchanged;
    upstream measured +1.6 % decode on 3x RX 7900 XTX, the same text at 5 seeds. `STRATA_XOR_BPERMUTE` opt-out.
  - **`mv_rows_kernel` 2 rows a warp for Q6_K/Q8_0 GEMVs** (#1292/#1308; 1-6 columns, rows >= 8192 take 2 rows a
    warp) and **`mv_heads_rows_kernel` on by default for gfx1100** (#1315: upstream's 3x RX 7900 XTX k_b/v_b GEMVs
    a third faster, a window 0.5 %), **IQ2_XXS gate/up PAIR default-on** (#1314 - our quant; one-entry experts keep
    RW 1's bits, more entries stay a row a warp). All bit-exact; `MAYA_IQ_MV_ROWS` / `MAYA_IQ_MV_HOLD` /
    `MAYA_IQ_GU_PAIR` / `MAYA_IQ_MV_RW` are the per-kernel opt-outs. #1294/#1296 (set_tc_kernel) are NVIDIA-only;
    the 1.1.84 release's `ds4_iq` GEMV set was measured on V100s, the same-bits defaults above apply on HIP.
- **GLM engine (`src/kernels/cuda/glm_fast.cu` is in the HIP build)**:
  - **The MLA split attention reads INT8 latent records 16 values a load** (0df10dde, #1138/#1139): vectorized
    loads + steps issued before use, the same values (the old loop was ~44 µs a chunk against the FP16 path's 50,
    and 128 dependent rounds a thread). This is our deployed int8-KV decode path.
  - **`MAYA_GLM_DSA_SCORE2` now covers a window's tokens too** (51a70bd2, #1139 family), bit-exact; the 1.1.84
    log reads `glm dsa scores: CUDA0 / CUDA1 on the take-two kernels rl2b4` on both cards.
  - **#1182**: ~6.4 GB of GLM file mappings are released once the model is loaded on Linux (RAM headroom win).
  - #1023's KV-streaming opt-in is the **full GLM-5.3 (744B)**; the Flash setup default stays KV streaming on and
    our config pins `--kv-streaming on` anyway. #1254's `--prefill auto` retry is inert here (`--prefill 16384`).
- **Other DS fixes in the range**: #1206/#1207 (a turn that ended empty after thinking, and a tool call written
  inside the thinking now read out of it, 1.1.78), #1203 (speed calibration no longer fooled by a kept
  conversation), #1114 (a router row with no finite score no longer reads out of range), #1276 (`--tp 2` pairs
  identical GPUs when the boot card reports a few MiB less - **relevant on paper, we pass `--tp 2`**; our twins
  have identical total VRAM so the pairing is the same), #1197 (`--ppl`/`--dump-logits` through decode windows),
  #1239 (`DS4_PROF` per GPU), #684 (draft metrics split). **#1252 raised the AVX-512 non-K-quant prompt-rows
  reuse from 4 to 16 tokens** - this lane computes ~71 % of prompt experts on the CPU lane, and it is the top
  suspect of the DS prefill regression below.
- **Server/robustness**: #1220 (loop guard for repeated rounds of 13-100 tool calls: a note after 3 rounds, calls
  blocked after 5), #1290 (a request with no messages is a 400 on every API), #1271 (per-request prompt
  progress), #1156 (the #1026 "late" extra is capped at 1 GiB, can never refuse a model, says its switch
  `MAYA_VRAM_LATE_MB=0`) - **inert here**: our late stayed 224-416 MiB, well under the cap.
  `MAYA_VRAM_RESERVE_SETUP_MB` and the setup-reserve handling are setup-side (our lanes pin their reserves).
- **Inert on these lanes** (checked in the diff/code): all Hy4-Flash work (kept conversations #1274, PSTREAM /
  STREAM_PIPE - opt-in in the final tag after a brief default-on, HY4_LAT16 opt-in), maya-ling (#1224 and the
  1.1.82/1.1.83/1.1.84 follow-ups), maya-ik2 (session cache #1130, `IK2_*` switches), maya-mm3, the 744B GLM DSA
  pack tooling, `DS4_FLOW_COPY_DMA` (#910, single-AMD-GPU opt-in) and `MAYA_PREFILL_FAST_DEQUANT` (#1225,
  NVIDIA-only opt-in). **No lossy optimization is default-on for `maya`/`maya-ds4`** - every new default-on kernel
  in the range is bit-exact. The one default change is **`MAYA_GLM_SAME_ANSWERS` on** (1.1.75): deterministic
  greedy answers (CPU-lane timing per PC, fixed tier-move boundaries, `MAYA_GLM_PREFILL_STABLE` ~2-5 % pp cost,
  one drafting length). Kept at the default (decision 20261128: determinism for the byte-identical A/B practice
  and agentic reproducibility); `=0` returns the timing-led choices.
- **Verification (production lanes through llama-swap, all on the 1.1.84 image)**: all 3 lanes passed the 7/7
  functional gates (6/6 `gate.py`-family + the 4K picture gate; GLM plain **and** through `:ablation`): 4K
  `prompt_tokens` 10,579 on GLM plain and through the alias (no downscale) and 1,146 on both DS lanes - all
  identical to the 1.1.74 records. Cold starts 22 / 40 / 22 s (DS / GLM / abiray; 1.1.74: 27 / 49 / 29). Live
  configs match the repo copies exactly on all three lanes (no extra/missing keys, same args/env - no
  `MAYA_GLM_MTP_FIXED` rewrite landed; the setup-time drafting calibration did not run on these trees). GLM
  engine log: **zero `glm stall:` lines** (the #860 fix holds), int8 latent cache 544 B a position and layer,
  32,768 positions of the 6 DSA layers in VRAM (0.11 GB) + 1.71 GB pinned, late 224/224 beside the 1200/650
  reserves (free-with-loaded 1436/872 MiB). DS `vram-late.txt`: 416/416 at ctx 524288 seqs 1 tp 2.
  **Slots across the bump** (ABI 0.1.27 and the pack sizes unchanged): the main DS lane 5 conversations /
  0.11 GB (77 removed), GLM 1 / 0.24 GB (2 removed), abiray 23 / 1.12 GB - the removals are the upstream
  **7-day slot TTL** (`MAYA_DS4_SLOT_DAYS` / `MAYA_GLM_SLOT_DAYS`, default 7; the refusal message aggregates age
  with "not this model's or incomplete"), not an identity break; the aged conversations re-prefill on return.
- **Post-upgrade 512k A/B (tune trees, `cache_n 0`, `run_longctx --ctx 524288 --in-pcts 40,85 --out-pct 1
  --reps 1`; baseline = the recorded 1.1.74 arms of 20261123, no pre-upgrade re-run unless a delta is
  unexplained)**:

  | Lane / level | 1.1.74 (r1 / r2 / r3) | 1.1.84 (r1 / r2 / r3 / r4) | Mean Δ | Notes |
  | --- | ---: | ---: | ---: | --- |
  | **DS** pp 40 % | 1,370.6 / 1,360.5 / 1,374.0 (1,368.4) | 1,242.8 / 1,149.9 / 1,256.4 / 1,178.9 (1,207.0) | **−11.8 %** | real regression, see the drift check |
  | **DS** tg 40 % | 25.7 / 25.0 / 25.9 (25.5) | 25.7 / 26.1 / 25.9 / 26.1 (26.0) | +1.8 % | parity, band 25.0-26.5 |
  | **DS** pp 85 % | 1,257.4 / 1,265.8 / 1,256.9 (1,260.0) | 1,177.2 / 1,176.9 / 1,152.1 / 1,174.3 (1,170.1) | **−7.1 %** | real regression |
  | **DS** tg 85 % | 26.9 / 27.2 / 27.2 (27.1) | 26.9 / 27.8 / 27.1 / 26.7 (27.1) | ±0 % | parity |
  | **GLM** pp 40 % | 963.4 / 949.5 (956.5) | 963.5 / 948.6 (956.1) | −0.04 % | identical, in the 943-978 band |
  | **GLM** tg 40 % | 18.0 / 17.0 (17.5) | 18.3 / 18.9 (18.6) | +6.3 % | acceptance-led (0.771 / 0.793 vs 0.778 / 0.765) |
  | **GLM** pp 85 % | 977.6 / 967.4 (972.5) | 994.0 / 975.3 (984.7) | +1.3 % | — |
  | **GLM** tg 85 % | 16.8 / 18.6 (17.7) | 19.4 / 16.9 (18.2) | +2.5 % | acceptance 0.795 / 0.757 vs 0.729 / 0.761 |

  **The DS prefill drop is a real 1.1.84 effect, not host drift** - the interleaved same-hour control (the
  user's re-run rule): 1.1.74 at 14:58 read pp 1,372.8 / 1,264.1 (tg 26.4 / 27.8) - the 20261123 record within
  noise - against 1.1.84 at 15:14 reading pp 1,178.9 / 1,174.3 (tg 26.1 / 26.7). GLM at exact parity in the
  same window confirms the host. Suspects, in order: **#1252** (the AVX-512 prompt-rows reuse 4 -> 16 tokens;
  this lane computes ~71 % of prompt experts on the CPU lane and pp is its compute signal), then #1164 (RDNA
  warp sums - though upstream measured it *decode* +1.6 % on this GPU family) and #1143 (the prompt-ring
  one-a-batch band, only a 1.0-1.1 ms sliver). **Accepted 2026-11-28**: 85 % pp 1,174 still clears the
  >= 1000 t/s guideline, tg and answers are untouched, so the lane stays on 1.1.84; the regression is tracked in
  `notes/TODO.md` (bisect with a #1252 revert build, or report upstream with these numbers).
- **Answer identity**: DS - all four points byte-identical to the canonical `a68ac5c2...` hash of the
  1.1.64-1.1.74 rounds; GLM - both points byte-identical to the canonical `9eec69b5...` hash and to each other
  (`MAYA_GLM_SAME_ANSWERS` on did not re-word the probes; the same-answers path reproduced the old canonical
  output in this round). No version effect.
- **Deployment**: the three `deploy/llama-swap.config.yaml` lanes point at `1.1.84-rocm-gfx1100` (commit
  `f594c58`); llama-swap's config watcher picked it up and the lanes ran the gates above; left unloaded (lazy
  start on demand). Tune-tree scripts: `ab84_point.sh` / `ab84_run.sh`, `glm84_point.sh` / `glm84_run.sh`
  (arms `a70`/`b74`/`b84`; tags are lane-prefixed `ds-*`/`glm-*` - the 1.1.74 scripts shared one tag namespace
  and the GLM run overwrote the DS r1/r2 JSONs, which is why only 5 of that round's files remain).

# 20261203 Maya 1.1.92 upgrade: both engines at parity, answers unchanged, DS prefill regression carries over

Upgraded to `v1.1.92` (commit `8973d957e87bd7fda019a1c81b968932359f01e3`, 197 commits over `v1.1.84` across
1.1.85-1.1.92, CI run `47042532252` / job `144034196667`, `ghcr.io/hurui200320/llm-ops-maya:1.1.92-rocm-gfx1100`,
digest `sha256:7346f72d2843a1f56a0f83e7911f0afc4191df2edf2eb3115f098b9b5acb5173`, 30,145,423,275 B; the
llama.cpp pin `3cf03257...`, the ROCm base digest `3db551c4...` and the `engine=0.1.27` session ABI are
unchanged - the slots survived). Most of the range is Inkling-2 (`maya-ik2`, 1.1.85-1.1.91 AMD kernels), Hy4,
Ling and the new Intel Arc/SYCL backend: `ENGINES=maya,maya-ds4` unchanged, no ik2 build, and none of it is
compiled into our image. No breaking changes: `tools/stamps.py`, `tools/iq_pack.py`, `tools/ds4/`, `tools/hip/`
gfx1100 tables, `tools/vision/glm5next_patch.py`, `serve/glm5_chat_template.jinja`, `compile_engine_hip`'s cmake
line and every deployed knob are untouched (no repack, no Dockerfile or entrypoint change).

- **Upstream changes that matter here**:
  - **#1347 (GLM, 1.1.88): the tier scheduler no longer demotes an extra resident per boundary for a spare that
    is still draining** (a missing spare now waits for its in-flight demotion; `fast_boundary` refilled with "n
    demotions a refill"). Upstream measures ~8 % decode where part of the model lives in RAM (our lane's 36 GB
    RAM tier is in that class) and says answers "can differ" once on such layouts, same run to run - the
    canonical probe reproduced below, with `MAYA_GLM_SAME_ANSWERS` on.
  - **GLM state fixes (1.1.92)**: `c30fa1da` (#1475 family) makes a verify window stopped inside a drafting step
    commit only its verified rows (EOS/PAUSE/STOP at mid-window offset k commits 1+k, never the terminating
    token; CPU unit test `tests/glm_dsa/glm_verify_commit_test.cpp`), and `3ae9e09b` (#1335) drops the stale
    snapshot past a reused prefix, so a prompt stopped mid-read no longer leaves the previous conversation with a
    wrong saved state - both on our MTP-drafting slot-keeping lane. `743a4c09` (#1466) sets the prompt memo
    before the literal memo, closing the startup race that answered simultaneous first requests with 500 (the
    llama-swap lazy-start shape). `04cb110c` (#1407) keeps a quoted `</think>`-style tag in the reasoning.
  - **DS (re-landed and final in the tag)**: #1272 (a prompt that continues a stopped read's state takes back a
    kept conversation covering clearly more of it; committed, reverted, re-landed as `2879c3ef`) and #1375 (skip
    the redundant routing-table zeroing at startup; `d89b2734`). `70cca1d7` fixes a pre-C++23 dangle in the
    named-k lists that made `pick_form` throw `std::length_error` at load on gcc-13 builds (with #1416, the
    gcc-13 load crash) - relevant to our build.
  - **#1227 reverted to opt-in**: the attempt to make multi-GPU GLM-5.3-Flash prompt prestage default-on was
    rolled back ("back to opt-in, as in v1.1.87"); an explicit `MAYA_GLM_PRESTAGE=160` stays honored (start log:
    "prestage 1371: 160 experts" borrowed per part).
  - **Inert on these lanes (checked in the diff/code)**: the new DSA one-call score+select kernels
    (`glm_dsa_indexer.cuh`, `glm_prompt_dsa*.cuh`) are `#if !defined(MAYA_USE_HIP)` - CUDA-only, sm_80+; #1256
    `MAYA_LINK_PICK` is maya-ik2/maya-mm3 pairs only (the docs row names both engines); #1238
    `MAYA_DS4_PEER_VMM` is TP2/BAR1; #1048 is CDNA MFMA; #1023 the 744B KV-streaming opt-in; the Windows
    pinning work (#1366/#1378) is `_WIN32`-guarded; and all ik2/hy4/ling/mm3/Intel-arc/EXL3 work.
  - **No lossy optimization is default-on** for `maya`/`maya-ds4`: every new default-on kernel in the range is
    bit-exact or CUDA-only, the one default behavior change is the #1347 scheduling fix, and all new
    answer-affecting knobs are opt-in and off (`MAYA_GLM_DFLASH_GPU_STAGE`, `MAYA_GLM_WIN_*` - DFlash2-only;
    `DS4_ROUTER_ROWS`, `DS4_EG_LATE`, `MAYA_DS4_CPU_LANE_CPUS`, `MAYA_DS4_LANE_JOBS` - screened per
    [notes/TODO.md](TODO.md); `MAYA_GLM_WARM_PROMPT` and `MAYA_GLM_DISK_READERS` decisions there too).
- **Verification (production lanes through llama-swap, all on the 1.1.92 image)**: all 3 lanes passed the 7/7
  functional gates (6/6 `gate.py`-family + the 4K picture gate; GLM plain **and** through `:ablation`): 4K
  `prompt_tokens` 10,579 on GLM plain and through the alias (the 137x77 grid, no downscale) and 1,146 on both DS
  lanes - identical to the 1.1.84 records. Cold starts 24.1 / 46.0 / 22.8 s (DS / GLM / abiray; 1.1.84: 22 / 40 /
  22). Live configs clean on all three (no entrypoint diff lines, only "installed repo-configs-*/...json"). Slots
  across the bump (ABI and pack sizes unchanged): the main DS lane kept 1 conversation / 0.01 GB - 4 more
  removed as "not this model's or incomplete", the 7-day TTL expiring their later-November mtimes, not an
  identity break - and the 4K gate restored it ("took back a 1145-token conversation ... 1 new tokens to read");
  the abiray lane kept all 23 / 1.12 GB; GLM kept 1 / 0.24 GB and restored the 10,578-token 4K conversation from
  disk in 1.1 s. Reserves read honest: DS `vram-late.txt` still 416/416 (the tune-tree start read 1630/1628 MiB
  free with everything loaded, then recorded 288 after the load and 384 after the 512k ladder); GLM 224/224
  beside 1200/650 (free-with-loaded 1436/872, unchanged), int8 latent cache, `rl2b4` take-two kernels on both
  cards, zero `glm stall:` lines. DS tune-tree start log: prompt chunk 16384, ~71 % of prompt experts on the CPU
  lane, RAM store 3,512 experts (36.0 GB, 6.0 s read at load). Vision budgets unchanged (1140 DS, 12288 + the
  4711 MiB footprint GLM).
- **One-shot 512k ladder (post-upgrade only, `ab92_point.sh`/`glm92_point.sh` b92 r1 on the tune trees,
  `cache_n 0`, `run_longctx --ctx 524288 --in-pcts 40,85 --out-pct 1 --reps 1`, 2026-12-03)**:

  | Lane / level | 1.1.84 (r1 / r2 / r3 / r4) | 1.1.92 (r1, one shot) | Mean Δ | Floors (card0 / card1) & RAM |
  | --- | ---: | ---: | ---: | --- |
  | **DS** pp 40 % | 1,242.8 / 1,149.9 / 1,256.4 / 1,178.9 (1,207.0) | 1,243.6 | +3.0 % | 704 / 753 MiB; `MemAvailable` 10.0 GiB, swap >=59.1 GiB free |
  | **DS** tg 40 % | 25.7 / 26.1 / 25.9 / 26.1 (26.0) | 25.7 | ±0 % | band 25.0-26.5 |
  | **DS** pp 85 % | 1,177.2 / 1,176.9 / 1,152.1 / 1,174.3 (1,170.1) | 1,181.2 | +0.9 % | — |
  | **DS** tg 85 % | 26.9 / 27.8 / 27.1 / 26.7 (27.1) | 26.4 | -2.6 % | band 25.7-27.4, acceptance-led |
  | **GLM** pp 40 % | 963.5 / 948.6 (956.1) | 968.9 | +1.3 % | 217 / 780 MiB; `MemAvailable` 7.2 GiB, swap >=63.5 GiB free |
  | **GLM** tg 40 % | 18.3 / 18.9 (18.6) | 17.3 | -7.0 % | acceptance 0.766 vs 0.771/0.793 |
  | **GLM** pp 85 % | 994.0 / 975.3 (984.7) | 974.5 | -1.0 % | in the lane's 943-978 band |
  | **GLM** tg 85 % | 19.4 / 16.9 (18.2) | 18.0 | -1.1 % | acceptance 0.744 vs 0.795/0.757 |

  Both engines at parity with the 1.1.84 bands: pp (the clean compute signal) is inside the recorded spread on
  both lanes, tg is acceptance/sampling-led and every point sits inside the documented bands; the GLM tg 40 %
  draw is the low end of the 16.3-18.8 band. **The 1.1.74 -> 1.1.84 DS prefill regression is unchanged** (b92
  reads the 1.1.84 level, ~-9 % at 40 % and ~-6 % at 85 % against the 1.1.74 means; no #1252 follow-up landed in
  1.1.85-1.1.92), still above the >= 1000 t/s target at 85 %; the [notes/TODO.md](TODO.md) bisect/report item
  stands. GLM's ladder floor is 44 MiB lower on card0 than the b84 arms (217 vs 261) and `MemAvailable` 1.3 GiB
  lower, both inside the host's run-to-run page-cache/desktop spread; the reserve lines themselves are unchanged.
- **Answer identity**: DS probe md5 `a68ac5c2bd8e79637e5f9f4d6abab917` - the canonical `a68ac5c2...` hash of the
  1.1.64-1.1.84 rounds; GLM `9eec69b560915a75683f4dec57416e92` - the canonical `9eec69b5...` hash, reproduced
  with `MAYA_GLM_SAME_ANSWERS` on despite #1347. No version effect.
- **Deployment**: the three `deploy/llama-swap.config.yaml` lanes point at `1.1.92-rocm-gfx1100` (commit
  `4e5a4cd`); llama-swap's config watcher picked it up and the lanes above ran the gates; left unloaded (lazy
  start on demand). Tune-tree scripts: `ab92_point.sh` / `ab92_run.sh`, `glm92_point.sh` / `glm92_run.sh` (arms
  `b84`/`b92`, the b92 one-shot as run; b84 stays available for a same-hour drift control). Gate logs:
  `/mnt/unenc-xfs/maya/tune/gate192/`.

# 20261205 Maya 1.2.0 upgrade: qwen4moe joins the image, upstream defaults kept, same-bits screen planned

Upgraded the pin to `v1.2.0` (commit `f82df99de6685c8d27327ee9b00a811e99a542db`, 274 commits over `v1.1.92` across
1.1.93-1.1.94-1.2.0). Most of the range is the new Qwen4-35B-A3B engine (`maya-qwen4moe`, its own licence), Hy4-Flash
and GLM-5.3-Flash on Intel Arc cards (Windows + WSL2), and Inkling-2/Ling work; the parts that touch our lanes are
enumerated below.

## Build and pins (repo-side changes, before the image build)

- The workflow gates pass unchanged: `setup.py`'s `LLAMA_CPP_COMMIT` is still `3cf03257...`, the ROCm base is still
  `7.2.1-complete`, and `tools/hip/gfx1100-glm-hipblaslt-100202.txt` is still in the tag. `setup.py` itself gained
  only WSL2 helpers (`wsl_windows_drive`, `wsl_host_ram_gb`); `PY_PACKAGES` is unchanged, so the image's `.venv`
  builds from the same package set.
- **`maya-qwen4moe` is now built into the image** (owner decision): the Dockerfile's `ENGINES` grows to
  `maya,maya-ds4,maya-qwen4moe` with no configure change - `cmake/qwen4moe.cmake` is included by the top-level
  CMakeLists by default (`MAYA_QWEN4MOE=ON`) and, in a full HIP build, its kernels take `Q4_HIP_ARCHITECTURES`'
  default list, which covers gfx1100. The workflow smokes it with `--version` (which also prints the attribution
  notice) and the `ldd` loop covers it. Upstream marks Qwen4's GPU path preview: its answers can differ slightly
  from the CPU's, and its GPU default is an 8-bit KV cache - a future Qwen4 lane must verify that against the
  no-lossy-optimization rule before production use (the lane idea itself is already in [notes/TODO.md](TODO.md)).
- Shipping `maya-qwen4moe` publicly triggers its Attribution License 1.0: the repo README's first section and
  [deploy/maya/README.md](../deploy/maya/README.md) credit Project Maya (alongside llama.cpp and Strata), and
  `maya-qwen4moe --version` prints the notice.
- Stamps: still one shared `build-hip` stamp. `ENGINE_SOURCES` covers all of `src/` and `cmake/`, so the qwen4
  sources are inside the hash; `deploy/maya/stamps.py` needed no change (its `targets` list grows to three).
- Session ABI unchanged (`project(maya VERSION 0.1.27)`), so conversation slots survive the bump. Pack tools are
  untouched (`tools/iq_pack.py`, `tools/ds4/pack_gguf.py` - only `tools/ds4/slot_keep_test.py`, a test changed), so
  no repack.
- GLM chat-template check (the lane config's standing rule when bumping Maya): `serve/server.py`'s
  `chat_template_path()` keeps the same semantics - a GLM-5 pack's template is swapped for
  `serve/glm5_chat_template.jinja` unless `MAYA_PACK_TEMPLATE=1` - and that file is unchanged, so the bind-mount
  keeps working. No config-schema migrations for maya/maya-ds4 in the diff: the three repo lane configs load as-is.

## What the range changes for the lanes

- **Default-on behavior changes, all kept (owner decision; each has an opt-out)**: #1286 GLM late close
  (`MAYA_LATE_CLOSE`, on - after a thinking budget closed the thinking, the model's own second end-of-thinking tag
  in the answer ends it there and the text before it moves to the reasoning; our lanes set no token budget, so it
  should never trigger), #1392 DS thinking re-close (`MAYA_THINK_RECLOSE_HOLD` 400, on - a second close moves the
  held text to the reasoning; the tokens are identical, only the label, and the first <=400 chars after a close
  stream in one piece), #1412 GLM tool-markup guard (tool-call arguments carrying raw GLM markup for undeclared
  parameters are refused as errors), #1477 DS NUMA reader pinning (no-op on this single-socket desktop). None is a
  speed/quality trade.
- **Fixes that matter here**: #1382 (the DS expert-copy staging buffer is reused in a safer order - "can shorten
  long waits on AMD cards"), #1421 (the DS CPU worker pool runs one caller's batch at a time), #1334 (a GLM prompt
  with pictures reuses the conversation state from before the picture - the 4K lane's slot/reuse behavior), the
  #1475 family (the verify-window commit code is shared by DFlash2 and MTP), and #1306 (an engine that stops with
  an error of its own is no longer reported as lack of RAM - cleaner llama-swap lazy-start diagnostics).
- **Default decode-path changes (GLM)**: #1441 (verify-window work shared out better) and #1445 (leaner GEMV/hc/
  fetch kernels; the streamed-load variant is NVIDIA-only, HIP keeps its plain loads) are default-on with upstream
  reporting the same answers on NVIDIA and on an AMD Radeon 8065S; #1443 (DFlash2 drafting steps as one CUDA graph)
  is CUDA-only and this lane runs MTP. Upstream's two named answer exceptions do not apply here: the DFlash2 expert
  pool case is one GPU + RAM (CUDA drafting), and the 3+ GPU split determinism fix (`MAYA_GLM_WIN_PROV`) leaves
  two-GPU splits unchanged. The canonical probes must still reproduce.
- **Inert here** (checked in the diff and both changelogs): the Intel Arc/WSL2 and Hy4/Ling/ik2 work (#1513, #1514,
  #1497, #1396, #1482, #1369, #1326, #1371 and friends), the sm_80+ tensor-core and EXL3 kernel speed-ups (#1485,
  #1486, #1490, #1492, #1494, #1487, #1442), `MAYA_DS4_PIPE` (needs `--tp 1`; the lanes run `--tp 2` with
  `DS4_SPLIT=18,22`), the NVIDIA-lead/AMD-helper link modes (#1275/#1278), and the CMake CUDA-arch default change
  (#1241 - the setup, Docker and CI name their architectures).
- **DS prefill regression**: no #1252 follow-up landed in the range, so the 1.1.74 -> 1.1.84 regression is expected
  to carry over; the [notes/TODO.md](TODO.md) bisect/report item stands.
- **Explicitly rejected**: `MAYA_DS4_MOE_LATE_PART` (the one new DS knob that changes answers - its sums add in
  another order) is not screened and not adopted; the owner declined it outright.

## Verification (2026-12-06, production lanes + tune trees)

- **Image**: CI run `47533957983` / job `145717127170` (success) pushed
  `ghcr.io/hurui200320/llm-ops-maya:1.2.0-rocm-gfx1100`, digest
  `sha256:91508b3f2a553392c9d8695f8b05a8c7191e68faa6ad4339b7eef5bf82e40021` (30,227,025,491 B). In-image checks on
  the pulled digest: `tools/stamps.py verify` OK for `maya,maya-ds4,maya-qwen4moe` + vision (src `6b6c6e78...`),
  the `.venv` imports OK, `maya-qwen4moe --version` prints the attribution notice.
- **Production gates through llama-swap, all on 1.2.0**: 7/7 on every lane (the 6/6 `gate.py` family + the 4K
  picture gate), GLM plain and through the `:ablation` alias: 4K `prompt_tokens` 1,146 on both DS lanes and
  10,579 on GLM (the canonical counts, no downscale). Cold starts 24.3 s (DS, clean re-measure; the first attempt
  read 80.5 s because it included the qwen3.8 lane's llama-swap swap-out), 27.1 s (abiray), 51.2 s (GLM; 1.1.92:
  46.0 s). Reserves read honest: GLM `vram-late` 224/224 beside 1200/650, zero `glm stall:` lines, int8 latent
  cache, `rl2b4` take-two kernels on both cards, the MTP block on CUDA1. The DS gate starts inherited a stale
  `late` of 64 MiB in the pack (written by the pre-upgrade 23:21 session that never reached long context), so
  they kept only 1,628/1,618 MiB free; the ladder wrote 416 and the control start kept 2,064/2,058 - the #1026
  mechanism working as designed.
- **Slots across the bump** (ABI still `0.1.27`, no repack): the main DS lane kept 1 conversation (0.01 GB) and
  restored the 4K gate's 1,145-token conversation in 0.0 s (1 new token to read); GLM kept 1 (0.24 GB); the
  abiray lane kept 1 - the 4K gate's - and removed 22 as "not this model's or incomplete", the 7-day TTL reaching
  their late-November mtimes (the same mechanism the main lane showed at 1.1.92), not an identity break.
- **One-shot 512k ladder (2026-12-06 00:17-00:51, `ab120_point.sh` / `glm120_point.sh` b120 r1 on the tune
  trees, `run_longctx --ctx 524288 --in-pcts 40,85 --out-pct 1 --reps 1`, `cache_n 0`)**:

  | Lane / level | 1.1.92 (20261203) | 1.2.0 r1 | 1.1.92 same-hour control | Verdict |
  | --- | ---: | ---: | ---: | --- |
  | **DS** pp 40 % | 1,243.6 | 1,259.3 | 1,275.4 | parity (-1.3 % vs control, +1.3 % vs the 20261203 draw) |
  | **DS** tg 40 % | 25.7 | 26.1 | 25.6 | inside the 25.0-26.5 band |
  | **DS** pp 85 % | 1,181.2 | 1,143.8 | 1,176.5 | **-2.8 % vs the same-hour control**, below the 1.1.84 1,152-1,177 spread; still above the >= 1,000 target |
  | **DS** tg 85 % | 26.4 | 26.1 | 26.7 | inside the 25.7-27.4 band |
  | **GLM** pp 40 % | 968.9 | 964.4 | not run | parity (inside the 943-978 band) |
  | **GLM** tg 40 % | 17.3 | 16.7 | not run | low end of the 16.3-18.8 band; acceptance 0.7666 vs 0.766 |
  | **GLM** pp 85 % | 974.5 | 979.0 | not run | parity |
  | **GLM** tg 85 % | 18.0 | 17.5 | not run | inside the band; acceptance 0.7670 vs 0.744 |

  **Answer identity**: DS `a68ac5c2bd8e79637e5f9f4d6abab917` on both b120 and the b92 control; GLM
  `9eec69b560915a75683f4dec57416e92` - the canonical hashes. The 1.1.74 -> 1.1.84 DS prefill regression carries
  over as recorded; the new pp 85 % dip against the same-hour control is small and not addressed by the
  same-bits screen (tracked in [notes/TODO.md](TODO.md)).
- **Same-bits knob screen: inconclusive on this host, nothing adopted.** The full 52K screen (HC_FUSE=2, HC_MSN,
  KV_ONE, KV_ONE+FIN_FOLD, ROUTE_WARP, X_EARLY, PUB_FOLD, ROUTER_ROWS=2, AR2_DECODE, AR2_DECODE+AR_POST) ran
  00:54-02:00 under sustained load; the end controls drifted -5.5 % pp / -3.1 % tg and one control's own three pp
  reps fell 1,125 -> 981 t/s, while the DS probe hash flipped with wall-clock adjacency (`50e9af4a` for c0a/h2,
  `63cc0a7d` for xe/pf, canonical elsewhere) although the two controls' GPU expert placements were identical
  (2,397/2,066). A lean paired re-run (tg52 only, controls at both ends, 15 s gaps, 5 min cool-down) reproduced
  the problem: controls 25.70 / 23.50 (-8.6 %), and the tg52 probe's 5 reps are warm-up-dominated (each run
  climbs from ~17 to ~30 t/s at a different rep), so `mean(last 4)` mainly measures where the warm-up jump lands.
  `MAYA_GLM_WIN_KDA_FUSED` (the only same-bits GLM knob) was flat - 20.48 vs 20.43 / 20.25 - with canonical
  answers. The screen's harness deficiency led to the content-locked re-run recorded below (20261206); the
  candidates were not adopted on that evidence.

# 20261206 Same-bits knob screen, content-locked: DS KV_ONE+FIN_FOLD adopted, GLM KDA_FUSED stays off

The 1.2.0 same-bits screen left open in the 20261205 entry was re-run on the quiet host. The first attempts' speed
numbers were content-confounded: the DS CPU-lane reduction is thread-scheduling nondeterministic, so greedy
continuations flip at low-confidence boundaries, and the different tokens route to different experts (71 % of the
DS experts on the CPU lane), moving decode speed by 3-8 % between identical configs. A content-locked probe - the
same 52K prefix followed by a request whose 256 greedy tokens are fixed by construction (a counting list, and a
verbatim prose copy) - restored reproducibility: all 26 DS screen/confirmation runs produced one completion hash
per run, the six identical controls spanned 33.30-33.58 t/s, and within-run sd fell to 0.17-0.56 t/s.

- **DS**: `MAYA_DS4_KV_ONE=1` + `MAYA_DS4_FIN_FOLD=1` won the screen (+1.6 % tg at 52K; KV_ONE alone +0.9 %) and
  were confirmed in five interleaved pairs (+1.19/+1.49/+2.10 % on the counting probe, +1.50/+2.09 % on the prose
  copy), pp flat. Adopted in both DS lane configs. HC_FUSE=2 alone regressed -3.1 %; KV_ONE alone (+0.9 %),
  HC_FUSE+MSN, ROUTE_WARP, X_EARLY, PUB_FOLD, ROUTER_ROWS=2, AR2_DECODE and AR_POST were within ±0.9 % and stay
  off. Details: [notes/deepseek/v41f1017.md](deepseek/v41f1017.md) 20261206.
- **GLM**: `MAYA_GLM_WIN_KDA_FUSED=1` is flat/mixed in warm-state content-locked pairs (40.70/40.70 vs
  41.23/40.48 t/s), canonical answers; it stays off. Details: [notes/glm/5.3-flash.md](glm/5.3-flash.md) 20261206.
- The DS lanes' config change is in the repo (`deploy/maya/configs/dsv41f1017-iq2xxs{,-abiray}/`); the 1.2.0 image
  itself is unchanged. The first screens' numbers (20261205 entry) are superseded by this run.

# 20261206 Maya 1.2.1 upgrade: Qwen4-engine-only release, GLM/DS sources byte-identical

Upgrading the pin to `v1.2.1` (commit `6c46c34f4727059e2f9c5d4bf624ae567ce100f9`, 24 commits over `v1.2.0`). The
release is entirely `maya-qwen4moe` work - Qwen4-35B-A3B speed on NVIDIA/AMD/CPU (every layer on the device, fused
decode launches, batched prompt reading, AMD matrix-core kernels, AVX-512/AVX2 CPU expert kernels with NUMA
placement, `--drafting auto` measured on the server's first requests), the new Intel Arc SYCL backend, and #1559
(a start that does not fit moves the experts down a tier - RAM, then SSD - instead of dying with
`q4g_ctx: out of memory`). Upstream's headline "nothing changes for the other models" holds in the diff:
`src/maya*` and `src/ds4*` are untouched, so no production-lane behavior changes.

- **Integration points verified unchanged before the bump** (v1.2.0..v1.2.1 diff): `setup.py` (llama.cpp pin
  `3cf03257...` and `PY_PACKAGES` - the workflow gate passes as-is), `compile_engine_hip`'s cmake configure line
  (the `cmake/qwen4moe.cmake` changes are SYCL/test-only under `MAYA_QWEN4MOE`: the Arc XMX compile split, the
  Windows SYCL runtime dll set, a test timeout), `tools/hip/` gfx1100 tables, `tools/stamps.py` (our fork stays
  compatible), `tools/iq_pack.py` and `tools/ds4/` (no pack repack), the upstream `entrypoint.sh`,
  `tools/vision/`, `serve/glm5_chat_template.jinja`, and `serve/server.py`'s `chat_template_path()` (the GLM
  template mount stays valid). `serve/server.py`'s only change adds the `MAYA_Q4_DRAFT_IDS` env for
  `qwen4moe`-family configs running `--drafting auto` (inert on our lanes). `maya.py`'s changes are setup-path
  only (the Intel model picker, the qwen4 fit wording, `Q4S.engine_args`'s gpu-list argument). Session ABI
  `project(maya VERSION 0.1.27)` unchanged - the slots survive. No config-schema migrations for maya/maya-ds4:
  the three repo lane configs load as-is.
- **No lossy optimization in the range for `maya`/`maya-ds4`**: their sources did not change at all. The
  qwen4moe binary's new GPU fast kernels are default-on only where upstream verified them against the CPU
  reference ("the exact path ... matches the CPU's answers on the real model", backed by the new
  `tests/qwen4moe/` parity suites); the standing Qwen4 GPU 8-bit-KV default caveat (the future-lane gate in
  [notes/TODO.md](TODO.md)) is unchanged from 1.2.0.
- **Inert on these lanes**: every new knob is a `MAYA_Q4_*` (the GPU fast-kernel switches `MAYA_Q4_GPU_*`,
  `MAYA_Q4_CPU_LANE`/`_CPU_PROF`, the slot/snapshot set, `MAYA_Q4_DRAFT_IDS`), plus the Intel Arc SYCL work and
  the qwen4 CPU NUMA placement. The DS prefill regression (1.1.74 -> 1.1.84) carries over unchanged - no #1252
  follow-up landed in the range.
- **Image**: CI run `47611424219` / job `145961749970` (success) pushed
  `ghcr.io/hurui200320/llm-ops-maya:1.2.1-rocm-gfx1100`, digest
  `sha256:a7049445d79b95a0cffa4f596dd08aa0403c7f8b05c2ecf98fb2b9a79ffa5c57` (30,528,231,091 B; 1.2.0:
  30,227,025,491 B). In-image checks on the pulled digest: `tools/stamps.py verify` OK for
  `maya,maya-ds4,maya-qwen4moe` + vision (src `90ac04b1759e4b7b`, vision `1f31b0a767f78b92`), the `.venv` imports
  OK, `maya-qwen4moe --version` prints the attribution notice.
- **Verification (2026-12-06, production lanes through llama-swap, all on 1.2.1)**: all 3 lanes passed the 7/7
  functional gates (6/6 `gate.py`-family + the 4K picture gate; GLM plain **and** through the `:ablation` alias):
  4K `prompt_tokens` 10,579 on GLM plain and through the alias (no downscale) and 1,146 on both DS lanes - all
  identical to the 1.2.0 records. Cold starts 26.9 / 47.2 / 26.9 s (DS / GLM / abiray; 1.2.0: 24.3 / 51.2 / 27.1).
  Live configs match the repo copies exactly on all three lanes (no entrypoint diff lines). Reserves read honest:
  DS `vram-late` 416/416 (main; the abiray lane 416/384), GLM 224/224 beside 1200/650 (free-with-loaded 1436 MiB);
  the GLM engine log shows zero `glm stall:` lines, int8 latent cache, `rl2b4` take-two kernels on both cards.
  Slots kept across the bump (ABI 0.1.27 and the packs unchanged): the main DS lane 9 conversations / 2.36 GB (the
  earlier 1.2.0 sessions) and restored the 4K gate's 1,145-token conversation in 0.0 s (1 new token to read), the
  abiray lane 1 / 0.01 GB (its 4K conversation restored in 0.0 s), GLM 1 / 0.24 GB (its 10,578-token conversation
  from disk in 0.1 s).
- **Answer identity**: DS probe md5 `a68ac5c2bd8e79637e5f9f4d6abab917` - the canonical `a68ac5c2...` hash of the
  1.1.64-1.2.0 rounds; GLM `9eec69b560915a75683f4dec57416e92` - the canonical `9eec69b5...` hash. No version
  effect.
- **No speed ladder this round** (owner decision): the GLM/DS binaries are built from byte-identical sources, so
  the 1.2.0 one-shot ladder stands as the baseline (DS version-to-version parity within the bands; the 1.1.74 ->
  1.1.84 DS prefill regression carries over - the [notes/TODO.md](TODO.md) bisect/report item is unchanged).
- **Deployment**: the three `deploy/llama-swap.config.yaml` lanes point at `1.2.1-rocm-gfx1100` (commit `bf9e3d2`);
  llama-swap's config watcher picked it up after the runner's `git pull`, the lanes ran the gates above, and they
  are left unloaded (lazy start on demand). Gate logs: `/mnt/unenc-xfs/maya/tune/gate121/`.

# 20261208 Maya 1.2.7 upgrade: qwen4moe work in v1.2.2-v1.2.6 plus a Windows hotfix; GLM sources byte-identical, DS off-path only

Upgrading the pin to `v1.2.7` (commit `b416f306a0f9167db85a8420e43949cfa6317080`, 101 commits over `v1.2.1`;
releases v1.2.2-v1.2.5, v1.2.6 and v1.2.7). The range is almost entirely `maya-qwen4moe` (Qwen4-35B-A3B) work:
fast exact prompt/decode kernels on NVIDIA (`sm_70`/`sm_80+`, capability-selected per #1567), AMD HIP and Intel
Arc SYCL; multi-GPU layer split with pipelined prompts (#1595); an updated Q8_0 MTP drafter loaded via `--mtp`
(window 4, migrated into existing installs); four ISTA-DASLab GSQ-RCO quants with the Q8_0 n-gram table; GPU
picture input (#1586); faster local CUDA builds (#1597). v1.2.7 itself is a Windows+NVIDIA qwen4moe compile
fix - upstream: "Linux, AMD Radeon and Intel Arc builds of v1.2.6 are not affected, and nothing else changes
for them in this release."

- **GLM engine byte-identical**: no GLM source file changed in the whole range (`src/core/`, `include/maya/` and
  `src/kernels/` have no diff; the only engine source change is `src/ds4/ds4_model.cu`), and the built `maya`
  binary is byte-identical to the 1.2.1 image (`00179b91...`; the vision encoder too, `74f1d30d...`), so the
  1.2.0 one-shot ladder stands as the lane baseline.
- **DS engine changed off the serving path** (`src/ds4/ds4_model.cu` only): the `prof_mark` lock restructure
  (runs only under `DS4_PROF`, which now prints its measured 21-24 % tg tax at startup), a new opt-in
  `MAYA_DS4_BAR1_GB` (BAR1 size by hand; unset keeps the sysfs detection this lane relies on), an enriched
  `DS4_AR_P2P_LOG` line, and expert-load failures that name the failing step. No hot-path code; the DS binary
  is nevertheless a new build, so the answer-identity probe below is the assurance.
- **Integration points verified unchanged before the bump** (v1.2.1..v1.2.7 diff): `setup.py` (llama.cpp pin
  `3cf03257...` and `PY_PACKAGES` - the workflow gate passes as-is), `tools/stamps.py` (our fork stays
  compatible), `tools/iq_pack.py` and `tools/ds4/` (no pack repack), `tools/vision/` (the tower build is
  unchanged), `tools/hip/` gfx1100 tables (hipBLASLt `100202` pin stays), the upstream `entrypoint.sh`,
  `serve/glm5_chat_template.jinja`, and CMakeLists (session ABI `project(maya VERSION 0.1.27)` - the slots
  survive). No config-schema migrations for maya/maya-ds4: the three repo lane configs load as-is.
- **Inert server/installer changes for these lanes**: `serve/server.py` reports SIGSEGV/access-violation exits
  as crashes instead of a lack of RAM (#1533) and starts the vision encoder on the CPU (with CUDA hidden) only
  where the config's vision `gpu` is falsy - the GLM config pins `"gpu": true`, so it keeps the `--gpu` path;
  the multi-GPU ordinal remap and the MTP-drafter migration in `maya.py` are qwen4moe-family-scoped; the quant
  picker gains the GSQ-RCO ids.
- **No lossy optimization in the range for `maya`/`maya-ds4`**: no new quantization or cache-format defaults on
  these engines. The qwen4moe fast kernels are exact (upstream verifies greedy token IDs, `tests/qwen4moe/`
  parity suites) and no lane uses that engine yet; the standing Qwen4 future-lane gates (the GPU 8-bit-KV
  default - `notes/qwen4/35B-A3B.md` 20261207 measured it lossy - and the `MAYA_Q4_*` knobs) are unchanged, now
  also covering the GSQ-RCO quants and the updated MTP drafter (notes/TODO.md).
- **No speed ladder this round** (owner decision): GLM sources are byte-identical and the DS changes are
  off-path, so the ladders stand; the 1.1.74 -> 1.1.84 DS prefill regression carries over unchanged (no #1252
  follow-up in the range).
- **Image**: CI run `47995342509` / job `147274586194` (success; the first dispatch wedged GitHub's log stream at
  a fixed byte boundary ~9 min in while the build kept running - cancelled at 84 min, the rerun built in 84.9 min,
  build step 07:03:31-08:28:23Z) pushed `ghcr.io/hurui200320/llm-ops-maya:1.2.7-rocm-gfx1100`, digest
  `sha256:da8c19e6933ccc92274dfde822cd4eb6fc40b6a4f8e8615155e0bbca8d86c024` (30,600,165,072 B; 1.2.1:
  30,528,231,091 B). The CI smoke tests passed (stamps verify, engines' `--help`/`--version`, `ldd`,
  `maya.py --help`); in the pulled image the GLM engine and the vision encoder are **byte-identical** to the 1.2.1
  image (`maya 00179b91...`, `maya-vision 74f1d30d...`), and `maya-ds4` reports build `b416f306...` (the DS
  binary carries only the off-path changes).
- **Verification (2026-12-08, production lanes through llama-swap, all on 1.2.7)**: all 3 lanes passed the 7/7
  functional gates (6/6 `gate.py`-family + the 4K picture gate; GLM plain **and** through the `:ablation` alias):
  4K `prompt_tokens` 10,579 on GLM plain and through the alias (no downscale) and 1,146 on both DS lanes. Cold
  starts 39.9 / 31.1 / 25.1 s (DS / GLM / abiray; 1.2.1: 26.9 / 47.2 / 26.9). Live configs match the repo copies
  exactly on all three lanes (no entrypoint diff lines). Reserves read honest: the DS lane wrote `vram-late` 64/64
  this round (the start kept the previous 288 MiB beside the 1664 reserve; 2410 + 2081 experts in VRAM), abiray
  32/64 (its start warned ~1,400 MiB free at load, short of the 1664 reserve - the documented next-start path),
  GLM 224/192 beside 1200/650; the GLM engine log shows zero `glm stall:` lines, int8 latent cache (544 B a
  position and layer) and the `rl2b4` take-two kernels. Slots kept across the bump (ABI 0.1.27 and the packs
  unchanged): the main DS lane restored 9 conversations / 2.36 GB at start (18 / 2.3 GB after the gates), the
  abiray lane 2 / 12 MB and GLM 1 / 0.24 GB (2 / 227 MB after).
- **Answer identity: the canonical hashes hold as the modal answer, with a caveat found this round.** The DS probe
  `a68ac5c2...` and GLM `9eec69b5...` still reproduce, but identical thinking-on requests vary run to run in
  **both** versions: a same-hour 1.2.1 control (old image, same lane tree) produced the canonical DS hash 4/6 and
  the variants `50e9af4a...` and `82b75266...`; 1.2.7 reproduced the canonical 1/6 in one six-run set, and a
  natural end of thinking (4,096-token cap) also varies (reasoning 2,667 vs 2,347 chars). The engine's sampling
  key is greedy (`temperature=0`), and with `reasoning_effort: "none"` the decode is deterministic and
  **byte-identical between 1.2.1 and 1.2.7** (DS `2665db3a...`, 3/3 each) - so the engines' math parity holds and
  the variation is the pre-existing multi-tier decode, not a 1.2.7 effect. The identity probe should run
  thinking-off (or report a modal hash over reps) from now on; tracked in [notes/TODO.md](TODO.md).
- **Deployment**: the three `deploy/llama-swap.config.yaml` lanes point at `1.2.7-rocm-gfx1100` (commit
  `4676ea3`); llama-swap's config watcher picked it up after the runner's `git pull`, the lanes ran the gates
  above, and they are left unloaded (lazy start on demand). Gate logs: `/mnt/unenc-xfs/maya/tune/gate127/`.

# 20261211 Maya 1.2.11 upgrade: qwen4moe FITQ-4.0bpw release wave; GLM cooperative-launch freeze fix, DS fixes off-path, both engines' answers unchanged

Upgrading the pin to `v1.2.11` (commit `fd5ebf62706ec736ab630bd05d00f1c1fac185e4`, four releases over `v1.2.7`:
v1.2.8, v1.2.9, v1.2.10 and v1.2.11; 242 files, +76,999/-4,218). The range is dominated by `maya-qwen4moe`:
FITQ 4.0bpw as the recommended Qwen4 quant (one `model.fitq` file with the built-in MTP block and a 10.6 GB
4-bit n-gram table; NVIDIA sm_61-sm_120, AMD HIP on RDNA 3/3.5 and gfx1151, Intel SYCL, x86 AVX2/AVX-512), the
most-used experts placed in VRAM with live swapping, `MAYA_Q4_GPU_SCALE=auto` above 80 CUs, HIP graphs on by
default on RDNA 3, the WSL2 unpinned tier, Pascal/V100 paths, and 24 community PRs (release notes: v1.2.8-v1.2.10).
v1.2.9 is the Intel Arc install + CUDA 12.0 build hotfix; v1.2.11 is the setup/UI hotfix that flips `FITQ_LIVE`
so FITQ-4.0bpw lists first (no engine change over v1.2.10).

- **GLM engine changed this round** (the first since 1.2.1): #1545, the multi-GPU grid-barrier decode-freeze fix
  (issues #1447/#1448): the hc2/hc3 kernels now launch cooperatively (`cudaLaunchCooperativeKernel` ->
  `hipLaunchCooperativeKernel`), so the grid-wide spin barrier can only run on a fully coresident grid; a
  refused launch falls back to the barrier-free `hc_kernel` with a one-time `glm hc: ... refused` stderr line,
  and the launch is skipped during HIP stream capture. The barrier counter now wraps modulo `gridDim.x` instead
  of one block resetting it, and the hc mode/cap probes are per device (one global probe before - the same mode
  on this identical pair, so no placement change here). Also #1530 and internal C++17 fixes
  (`glmfast::popcount32` replaces `std::popcount` in the .cu units, a lambda-capture fix in `glm_prefill.cu`).
  The built `maya` differs from 1.2.7 (`225042d4...` vs `00179b91...`).
- **DS engine changed off the serving path**: `ds4_model.cu` (+219; `--mmap-experts auto` partial RAM copy
  #1649/#1075, #1400 Linux ROCm pinned-buffer vision staging, #1580 shrink/residency fixes), `ds4_kernels.cu`
  (+120; `DS4_AR_F16=0` now reaches the prompt chunk's all-reduce - e88d7634, `DS4_AR_ZC_BLOCKS` grid cap, #1417
  idle-spin clock every 256 spins), `ds4_main.cpp` (+101; `MAYA_DS4_READ_SLOTS` burst reads, `--ppl` no longer
  poisons `lane-times.txt` #1561, `DS4_TRUNK_HOST_TIMING`, `DS4_SAMPLER_FRESH`), `ds4_iq_cpu.cpp` (IQ1_S AVX2
  rows #1642 - this lane runs IQ2_XXS), `ds4_vision.cu` (#1560 F32/split-MLP mmproj - this lane's mmproj is
  F16), plus `ds4_gguf*`, `ds4_store.hpp`, `ds4_pool/os/prompt_mem.hpp`. No default changed on this lane's
  path; every new knob is opt-in (the lane's 13 env knobs are untouched in the source diff). The built
  `maya-ds4` differs (`0d75b0b7...` vs `099017d5...`).
- **Vision encoder byte-identical** (`74f1d30d...` in both images) - the picture path's binary did not change;
  the DS 4K budget (1140) and the GLM 4711 MiB footprint pin keep working (the `vision-memory.json` cache key
  format is unchanged in v1.2.11's `serve/server.py`).
- **Integration points verified unchanged before the bump** (v1.2.7..v1.2.11 diff): `setup.py` (llama.cpp pin
  `3cf03257...` unchanged - the workflow gate passes as-is; `PY_PACKAGES` unchanged; the only setup.py change is
  the broader AMD GPU detection), `tools/hip/` (all five gfx1100 tables, including the lane's 100202/100401/100500
  references, no diff), `tools/vision/` and `tools/ds4/` (no diff - the tower and pack builds are unchanged),
  `tools/stamps.py` (our fork stays compatible; the `MAYA-BUILD.json` reuse check is untouched),
  `serve/glm5_chat_template.jinja` and `chat_template_path()` (the GLM lane's template mount still applies), the
  config schema (no migrations; the three repo configs load as-is) and the session ABI (`project(maya VERSION
  0.1.27)`, packs unchanged - slots survive). The installer's ~470-line `maya.py` diff is setup-side only (FITQ
  recommendation, Hy4 Q3_K MTP default #1295, Intel ocloc, MSVC cache); `check_hip_pc` and the stamp/reuse logic
  are untouched. The server's changes (idle_unload resilience #1529, the `_engine_start` lock around
  context-change restarts, bad-rid refusals, the Qwen4 context slider) are not on these lanes' path.
- **No lossy optimization in the range for `maya`/`maya-ds4`**: no new quantization or cache-format default on
  either engine. The qwen4moe wave adds enabled-by-default paths for that engine only (wide-quant MoE decode
  `MAYA_Q4_GPU_MOE_WIDE=1`, `MAYA_Q4_GPU_SCALE=auto`, hot-expert swapping, HIP graphs on RDNA 3, FITQ
  IMMA/DENSE8 INT8 paths) - no lane uses that engine, and upstream claims bit-identical greedy answers
  (`--repeatable` in every state); the standing Qwen4 future-lane gates (the GPU 8-bit-KV default is still
  disqualifying) stay in [notes/TODO.md](TODO.md). Owner decision 20261211: the new qwen4moe defaults are not
  added as gates until a Qwen4 lane is planned.
- **Image**: CI run `48739138716` / job `149826771412` (success; build step 07:53:54-09:20:09Z, job
  07:46:45-09:21:36Z) pushed `ghcr.io/hurui200320/llm-ops-maya:1.2.11-rocm-gfx1100`, digest
  `sha256:396101134e8a28993b06a378552a00dfe0edb970ca4336d9a4de47c3064dcb8e` (30,713,770,565 B; 1.2.7:
  30,600,165,072 B; base `rocm/dev-ubuntu-24.04@sha256:3db551c4...`). The CI smoke tests passed (stamps verify,
  engines' `--help`/`--version`, `ldd`, `maya.py --help`); in the pulled image `maya-ds4` reports
  `1.2.11 (build fd5ebf62...)` and `maya-qwen4moe` differs from 1.2.7 (`25698224...` vs `6f8d47fc...`).
- **Verification (2026-12-11, production lanes through llama-swap, all on 1.2.11)**: all 3 lanes passed the
  7/7 functional gates (6/6 `gate.py`-family + the 4K picture gate; GLM plain **and** through the `:ablation`
  alias): 4K `prompt_tokens` 10,579 on GLM plain and through the alias (no downscale) and 1,146 on both DS
  lanes. Cold starts 36.8 / 41.8 / 26.2 s (DS / GLM / abiray; 1.2.7: 39.9 / 31.1 / 25.1). Live configs match
  the repo copies exactly on all three lanes (no entrypoint diff lines). Reserves read honest: the DS lane read
  1,630/1,626 MiB free with everything loaded beside its 1664 MiB reserve, warning 1,400/1,394 MiB short at the
  pool placement and keeping 288 MiB beside it for the next start (`vram-late` 384/416); the abiray lane
  1,636/1,624 at start, warning 1,406/1,392 (`vram-late` 384/416); the GLM lane 1,426/838 MiB free (the
  1200/650 reserves, 224/192 kept beside; `vram-late` 224/224). The GLM engine log shows **zero `glm stall:`
  lines and no `glm hc: ... refused` line** (the cooperative launch succeeded on this identical pair), int8
  latent cache (544 B a position and layer, 1.71 GB pinned a card), 16K chunks with the prestage 160 ring
  (borrow 4751/5365 MB a card) and the `rl2b4`/`h64lvc` take-two kernels. Slots kept across the bump (ABI
  0.1.27, packs unchanged): the main DS lane restored 10 conversations / 2.37 GB at start, the abiray lane
  1 / 0.01 GB and GLM 1 / 0.24 GB.
- **Answer identity: canonical on all probes.** The DS thinking-on probe is `a68ac5c2...` (the canonical hash)
  and the GLM probe `9eec69b5...` (canonical); with `reasoning_effort: none` the DS probe reproduces
  `2665db3a...` byte-identically (production lane and tune tree), and the GLM thinking-off probe is
  `552faef4...` (first recorded; the probe shape follows the 20261208 TODO note).
- **One-shot 512k ladder, one rep a level, tune trees (`glm1211_point.sh` / `ab1211_point.sh`,
  `run_longctx --ctx 524288 --in-pcts 40,85 --out-pct 1 --reps 1`, `cache_n 0`)**: GLM pp 943.10 / 926.10 t/s,
  tg 16.60 / 16.20 t/s at 40/85 % (acceptance 0.763 / 0.733; 1.2.0 r1: 964.4 / 979.0 pp, 16.7 / 17.5 tg). The
  runner was busy with dev containers and unit tests (CPU contention: MemAvailable 7,189-8,487 MiB during the GLM
  rep against the production baseline's 12.8-13.1 GiB), and the owner judged the drop attributable to that load;
  no re-run. DS pp 1,282.90 / 1,143.80 t/s, tg 25.70 / 27.00 t/s (1.2.0 r1: 1,259.3 / 1,143.8, 26.1 / 26.1) -
  the 85 % prefill sits exactly at the 1.2.0 level, so the 1.1.84 regression carries over unchanged and no new
  one was introduced; tg at the high end of its band. GLM resources: min free VRAM 281/406 MiB, MemAvailable
  7,189-8,487 MiB, swap free 68,022-69,138 MiB; DS: min free 683/427 MiB beside the reserves, MemAvailable
  10,812-12,002 MiB, swap free 50,574-68,129 MiB (the 85 % rep drew swap under the host load).
- **Deployment**: the three `deploy/llama-swap.config.yaml` lanes point at `1.2.11-rocm-gfx1100` (commit
  `c87865d`); llama-swap's config watcher picked it up after the runner's `git pull`, the lanes ran the gates
  above, and they are left unloaded (lazy start on demand). Gate logs: `/mnt/unenc-xfs/maya/tune/gate1211/`;
  ladder logs and CSVs: `/mnt/unenc-xfs/maya/tune/b1211/results/`.
