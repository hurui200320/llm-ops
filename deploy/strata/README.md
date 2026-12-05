# Strata (AMD / HIP) deployment

The Strata image the lanes run is **our own build**, `ghcr.io/hurui200320/llm-ops-strata:0.2.28-rocm-gfx110x`,
made by [`.github/workflows/strata-image.yml`](../../.github/workflows/strata-image.yml). It carries upstream's
Terminal 0.2.28 (serve + the GGUF preparation tools and the `strata` CLI), upstream's signed-feed 0.1.73 Qwen engine
package, the 0.1.74.1 Qwen4 shape engine (`strata-q4-lite`), the picture reader (`strata-vision`, CPU and GPU), and
the ROCm runtime for the whole RDNA 3 dGPU family (gfx1100 = RX 7900 XTX/XT, gfx1101 = RX 7800/7700 XT, gfx1102 =
RX 7600) — byte for byte what upstream's own `tools/docker/build.sh` assembles from the same tag, plus that one
staged shape engine (the build step's `--shape-engine`, the only deviation). The host needs only the
`amdgpu` kernel driver: no ROCm, no compiler.

0.2.28 (Terminal 0.2.28; Control 0.1.75.0, which the image does not carry; the Qwen engine is 0.1.73, Strata's own
code — no ggml and no llama.cpp matrix kernels; the picture reader is Strata's own too) keeps the **RDNA3
default-on kernel suites** that 0.2.19 turned on (`gfx11_extra.hpp`, unchanged since): ~24 bitwise-exact
prompt/decode switches and 12 KL-validated matrix-core switches (`STRATA_HIP_WMMA`, `STRATA_PF_F16=2`,
`STRATA_PF_P1A_L2`, `STRATA_DFLASH_WMMA`, `STRATA_HIP_FAST_DEC`, …) — upstream measured 1.44–2.10x faster prefill
and +17–22% faster decode on RX 7900 XT. Opt-outs: `STRATA_GFX11_DEFAULTS=0` (all), `STRATA_GFX11_WMMA_DEFAULTS=0`
(only the rounding-changing half), and any switch set in `STRATA_SET` still wins (none of ours collide).
`PcieAuto` stays default-on for discrete RDNA3 and the bare `--prefill auto` prompt-chunk ceiling is 32,768 on
Linux. The 0.2.25–0.2.28 round is the other engines' round — 0.2.25 added Ling-3.2-Air (its own `strata-ling32`)
and moved every engine to 0.1.73, 0.2.26 added Qwen4-35B-A3B (`strata-q4-lite` 0.1.74) while the Qwen engine
stayed 0.1.73, and 0.2.27/0.2.28 are Control/Terminal stamps with no engine changes for Linux AMD (0.2.28 is the
downloads/app round; its only new package is the Mac q4-lite 0.1.74.1) — so for Flash-Next on gfx1100 the
0.1.72 → 0.1.73 engine delta is diagnostics only: the CPU expert-pool stall report now dumps per-thread stacks
(SIGUSR2 + backtrace) and `/proc` thread states (evidence for the 20261121 watchdog stall, should it recur).
Ling's absorbed-MLA kernels, the Inkling elastic VRAM guard and the Ling 16-KiB zstd reader path are other
models' paths; #7884 (the long-chat crash, fixed in the feed's q4-lite 0.1.74.1 packages) is strata-q4-lite-only.
Nothing default-on changed for gfx1100, and AMD keeps FP16 K/V under `--kv auto` (the lanes pin `kv=int8`
anyway). A request that names no sampling keeps the model card's values under MTP (#7070); Control's RAM-based
conversation-cache auto-sizing (#7044) is still kept out by the lanes' explicit `conversation-cache-mib=8192`.
DFlash2 **still refuses beside `--pipeline-windows`** — the lanes stay on MTP (and 0.2.28's entrypoint `DRAFTING
auto` no longer downloads a drafter at a start; the lanes pin `mtp`, which fetches once and is already on both
data trees). On the serve side, Claude Code's
per-request `x-anthropic-billing-header` stamp is pinned llama.cpp-style, so agent prompts keep their
conversation-cache reuse past the first 16K; `preserve_thinking` is still silently dropped by the OpenAI path (the
0.2.17 finding, [notes/strata.md](../../notes/strata.md) 20261121, re-checked on 0.2.22). The layer split
still trims each card's dense weights (#4522) and cuts long prompts into equal ≥5,400/6,144-token pieces.
Hy4-Flash's, Inkling's and Ling's shape engines live in the signed feed but are **not** staged into this image; the
Qwen4 one is (see "Qwen4 lanes").

We build our own image because upstream publishes no Docker images. See "Building the image" and the pins below;
historical context and upgrade records are in [notes/strata.md](../../notes/strata.md). (Until 2026-11-04 the image
also carried our gfx110x `strata-dsv41` DeepSeek engine; the DeepSeek lane moved to Project Maya that day
([notes/maya.md](../maya.md) 20261104) and the build was removed from the workflow
([notes/strata.md](../../notes/strata.md) 20261104).)

## Pins

Current image: `ghcr.io/hurui200320/llm-ops-strata:0.2.28-rocm-gfx110x` (Terminal `v0.2.28` / Control `0.1.75.0`,
engine `0.1.73` rx7900; the 0.2.28 feed — sequence 147 — lists the 0.1.73 packages as assets of the `v0.2.25`
release, which is what the workflow's `ENGINE_RELEASE` resolves them through; Control and the Qwen engine no
longer share one number — Control moved to 0.1.74.x/0.1.75 in the Qwen4 and downloads rounds while the Qwen
engine stayed 0.1.73, and the Hy4 package stays 0.1.67).
Digests, package hashes, and verification records are in
[notes/strata.md](../../notes/strata.md); the workflow `env:` block pins the build inputs.

- **Engine folder**: `/opt/strata/components/engine/0.1.73-linux-x86_64-hip-rx7900` (upstream names
  the folder without the `strata-engine-` prefix; reference the engine as `component:strata-engine`,
  never by path).
- **Qwen4 shape engine**: `strata-q4-lite` **0.1.74.1**, staged at
  `/opt/strata/components/shapes/q4_lite/engine/0.1.74.1-linux-x86_64-hip-rx7900` — upstream's `shape_engine.py`
  layout, beside the Strata engine and never inside it. It is the feed's package for this flavor and carries the
  #7884 long-chat fix (Qwen4 elastic KV on gfx1030; the HIP path here is unaffected), superseding the 0.1.74 the
  0.2.26 notes name. Setup writes `"exe": "component:strata-q4-lite"` into a Qwen4 run config and every start
  re-verifies the package (signature and every-file SHA-256) exactly as it does the Strata engine; the workflow
  gates it (id, shape, archs, pinned version) before the build.
- **Package inventory**: the rx7900 package is verified by the workflow gate (archs gfx1100/1101/1102, manifest,
  hipBLASLt table); its file list and hashes are recorded in [notes/strata.md](../../notes/strata.md) with the
  rollout. A split engine (`strata-split-*`) would be inert here in any case: its Auto rule requires gfx1201,
  exactly 4 cards, context ≤ 128K and the IQ3_S i-quant expert set (the split beats the layer split on 4× R9700;
  on 2–3 cards upstream still measures the layer split faster), so the lanes keep the layer split.
- **hipBLASLt table**: packaged at `tuning/gfx1100-hipblaslt-100200.txt` (TheRock `7.10.0a20251120` /
  hipBLASLt 1.2.0; the workflow gate pins this version until a package re-tunes it). On gfx1100 the table is
  **opt-in**: pass `STRATA_HIPBLASLT_TABLE=on` as a **container environment variable** (`-e`), **not** inside
  `STRATA_SET` (see "The hipBLASLt tuning table").
- **gfx11 default suites (engine 0.1.73, in since 0.1.65)**: on gfx1100 the engine applies its discrete-RDNA3 exact + WMMA switch
  suites by itself and logs them at start (`gfx11 (RDNA3): N … switches on by default`). Nothing in the lanes'
  `STRATA_SET` collides — a switch we set is kept — so no lane change is needed. To A/B the matrix-core half:
  `STRATA_GFX11_WMMA_DEFAULTS=0` (container env); to A/B everything: `STRATA_GFX11_DEFAULTS=0`.
- **Upstream known problem to watch** (R9700/gfx1201 Linux, not named for gfx1100): the engine can log
  `the graphics driver paused the GPU for N ms` around starts — grep the lane logs once after cutover.

Upstream verifies every package against the signed update feed (Ed25519) and re-hashes every file
inside the build; the workflow adds fetch/manifest gates and in-image
Terminal/component smoke checks.

## Run

The first start (or a settings/engine-folder change) prepares the model; every later start goes straight
to serving. Init/pack passes run outside llama-swap:

```sh
docker run -d --name strata-init --init --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt label=disable --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -p 127.0.0.1:8080:8080 \
  --entrypoint /entry-local.sh \
  -e PORT=8080 \
  -v /mnt/unenc-xfs/llm-ops/deploy/strata/entrypoint-local.sh:/entry-local.sh:ro \
  -v /mnt/unenc-xfs/llm-ops/templates:/templates:ro \
  -v /mnt/unenc-xfs/strata/ISTA-DASLab-Flash-Next:/data -v /mnt/unenc-xfs/models:/models:z \
  -e MODEL=IQ3_S -e CONTEXT=512k -e GPUS=0,1 -e PARALLEL=1 \
  -e MODEL_PATH=/models/strata/ISTA-DASLab-Flash-Next \
  -e STRATA_HIPBLASLT_TABLE=on \
  -e CHAT_TEMPLATE_PATH=/templates/qwen3.8/Flash-Next-chat-template-fixed.jinja \
  -e VISION_TOKENS=8192 -e VISION_MIN_TOKENS=1024 \
  -e DRAFTING=mtp \
  -e STRATA_SET="kv=int8 vram-reserve-mib=1536 vram-reserve-later-mib=1024 resident-budget-gib=28 prompt-cache-spread=on conversation-cache-mib=8192 conversation-cache-slots=8 pipeline-windows=2 layer-split=26 trim-stage-weights=on spec-min-p=0.7 STRATA_SCORES_THREAD=1" \
  ghcr.io/hurui200320/llm-ops-strata:0.2.28-rocm-gfx110x
docker logs -f strata-init    # wait for one-time setup to finish, then stop the container
```

This uses the same keyless entrypoint as the swap lanes, so an init run does not create an API key.
Stop the container when setup finishes; the swap lane then reuses the prepared tree. A first setup
writes the GGUF's own template (the fork warns when no pack exists yet), and a repack re-extracts it
after the pre-launch swap; either way the next start installs the repo template (see "Chat template
override").

- `MODEL_PATH` takes a folder of GGUF files or one `.gguf` (`GGUF_DIR` still works as an alias).
  Nothing is downloaded for the model itself; the prepared pack and MTP layer are written under
  `/data` (`Strata-data/`). Make sure each lane's GGUFs and `mmproj` stay co-located in its flat
  folder (a missing shard fails fast, whereas a missing `mmproj` causes setup to download ~907 MB into
  the data tree).
- **KV cache: `kv=int8` in `STRATA_SET`, never `KV=`.** Setup's default is `int8` (the install
  record carries `--kv int8`); the lane pins that value explicitly in `STRATA_SET`, which appends
  `--kv int8` after setup's own copy is stripped, so `desc_matches()` keeps matching on every
  start. Passing `KV=int8`/`KV=fp16` instead changes the launcher's own setting and re-runs setup
  to rewrite the install record — use the `STRATA_SET` key. INT8 KV is half the bytes per token
  (int8 codes + an fp16 scale per 64 values), which is what makes 524288 fit in the F16-262144
  footprint; full five-layer benchmark verification (Synbad, speed, tool-eval-bench, reasoning,
  and SWE-bench coding; see [notes/qwen3.8/Flash-Next.md](../../notes/qwen3.8/Flash-Next.md)
  20261128 and [notes/bench.md](../../notes/bench.md)) confirmed zero quality or tool-call
  regression.
- **Context past 262144 is setup-owned YaRN.** `CONTEXT=512k` fails `desc_matches()` once, re-runs
  setup warm, and setup derives the rope config from the context (`resolve_rope`: past the trained
  262144 an omitted method is `yarn`, factor = context / 262144 = 2) and writes
  `--rope-scaling yarn --rope-scale 2` into the run config. Do not pin rope flags in `STRATA_SET` —
  they would drift from a later context change. The engine logs the resolved config
  (`rope scaling yarn, factor 2 …, --max-context 524288 against a trained context of 262144`) and
  the MTP drafter rotates through the same resolved scaling.
- **`PARALLEL` defaults to "fit to the card"** (3 on 24 GB) and `strata launch` turns that into a
  profile override → `--batch 3` (batch slots are otherwise opt-in and disable `--pipeline-windows 2`).
  Set `PARALLEL=1` for the single-request lane (llama-swap's `concurrencyLimit: 20` is only its queue
  depth).
- **Session files are unavailable on this split lane.** `--slot-save-path` is a `strata serve` option,
  not an engine flag; passing it through `STRATA_SET` sends it to the engine and fails with
  `unknown argument`. Furthermore, the engine refuses session files with a layer split
  (`session files do not support --layer-split`; also `--batch`, `--peer-device`). Our production
  pair is a split, so only conversation parking (`--conversation-cache-*`) works. Do not pass the flag.
- **No `--memory` cap**: Strata plans from the host's RAM and the entrypoint warns when a cgroup cap
  is seen; the 28 GiB resident budget is the control.
- `--stop-timeout 120`: SIGTERM drains, unloads and frees the VRAM (`strata launch --stop`). Docker's
  default 10 s is too short for a big model.
- **Groups are gids, not names**: Docker resolves `--group-add` names against the image's
  `/etc/group` — it has no `render` entry (`--group-add render` fails) and `video` is Ubuntu's 44,
  not the host's — so use the host numbers (`getent group video render`; 39/105 on fedora-tuf).
- **API key**: with the upstream entrypoint, a manual `docker run` uses the LAN bind (`--access lan`)
  and, without `API_KEY` or `--no-api-key`, makes a key on the first start and keeps it at
  `/data/state/api-key`; a client outside the container must send it (`API_KEY=` /
  `API_KEY_FILE=` override). The llama-swap lanes and the init command above use the fork instead:
  it adds `--no-api-key`, writes no key, the container runs on a bridge network, and only
  `127.0.0.1:${PORT}` is published on the host (see "llama-swap wiring").
- **Host layout**: each lane has its own data tree mounted at `/data`:
  - `/mnt/unenc-xfs/strata/ISTA-DASLab-Flash-Next/` (Qwen3.8 Flash-Next vanilla)
  - `/mnt/unenc-xfs/strata/sc117-Flash-Next-uncensored/` (Qwen3.8 Flash-Next SC117)
  Each has `Strata-data/` (packs, MTP/shared metadata), `install/` (run settings, logs), `state/`
  (presets, launch state), `config/`, `home/`. The GGUFs stay under `/mnt/unenc-xfs/models/strata/`.
  Bind mounts only; image updates never touch them.

### Toolbox (bash)

```sh
docker run -it --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  -v /mnt/unenc-xfs/strata/ISTA-DASLab-Flash-Next:/data -v /mnt/unenc-xfs/models:/models:z \
  ghcr.io/hurui200320/llm-ops-strata:0.2.28-rocm-gfx110x sh
```

Any command replaces the server start (`docker run … image strata launch --help`, `… image sh`).
Inside: the bundled Python 3.12, `serve/`, the preparation tools the Terminal bundles —
`INSTALLER_TOOLS` (`tools/iq_pack.py`, `tools/mtp_fetch.py`,
`tools/mtp_pack.py`, `tools/mtp_rt.py`, `tools/pack_index.py`, `tools/strata_pack.py`,
`tools/strata_tokenizer.py`, `tools/gguf_reader.py`, `tools/draft_vocab.py`, `tools/strata_mcp.py`,
`tools/calibrate.py`) plus the by-path scripts setup runs (`tools/nvfp4_local_pack.py`,
`tools/strata_bench.py`, `tools/strata_inspect.py`) — engine-side dev tools such as
`quant_quality.py` are **not** in the image. Also: the Terminal's vendored gguf-py
(`third_party/strata-gguf-py`, frozen at the llama.cpp pin — the image carries **no llama.cpp
checkout** any more, the preparation tools fetch nothing), `docs/TERMINAL_LAUNCH.md`, the frozen
`bench/prompts/standard-v1` fixtures, and the `strata` CLI (`strata components engine`,
`strata models list`, `strata launch --help/--plan`, `strata bench run`). The prep tools read and
write GGUF with Strata's own `tools/strata_gguf.py` and find the vendored gguf-py by themselves;
`STRATA_GGUF_PY` is only an override now (a folder holding llama.cpp's `gguf` package, for the
byte-identical A/B of the pack tools — kept for two releases). There is no
compiler in the image: engine updates are new packages, or a local package built on the host with
`tools/packaging/build_hip_linux.sh` and passed to `tools/docker/build.sh --engine`.
`docker exec strata-init strata status` works from outside.

## Building the image

Run **Actions → strata-image → Run workflow**. [`.github/workflows/strata-image.yml`](../../.github/workflows/strata-image.yml)
is the source of truth: its header says why the image exists and what it changes against an upstream one (nothing
until the Qwen4 shape engine — the first staged shape package, via the `--shape-engine` flag v0.2.19 added; the
last earlier deviation, the pre-staged `engine/third_party/strata-gguf-py` build-context folder, is gone because
v0.2.17's `tools/docker/build.sh` stages it itself; see the workflow's history note for the 0.2.11–0.2.16
deviations), its `env:` block pins the Strata tag,
the engine release, the hipBLASLt table and the q4-lite shape engine version, and its steps are the build and its
gates (signed fetch, package checks for both packages, the in-image smoke tests). The one switch: `push` (off
builds and smoke-tests without publishing). The run
summary carries the digests, which are recorded in [notes/strata.md](../../notes/strata.md).

**No source patch and no build fix-up in the image.** The workflow builds upstream's own assembly:
`tools/docker/build.sh` stages the Terminal's `metal/tools` scripts itself (upstream `5d37280d`, in since v0.2.12)
and the vendored gguf-py folder itself (in since v0.2.17). v0.2.16's packages bundle
`libatomic.so.1` themselves (`tools/packaging/notices/libatomic.txt`), so the 0.2.15 verify-gate patch is gone. The
Terminal sources pair with the sequence-147 signed feed, whose engine packages are assets of the `v0.2.25`
release; the feed's hy4/inkling2/ling32/q4_lite shape packages download into `pkgs/shapes/`, and only `q4_lite`
(0.1.74.1) is staged — upstream's Dockerfile verifies it exactly like the Strata engine.

A local build is those same steps run by hand (Docker + network, no GPU): run upstream's
`tools/docker/fetch-engines.py` and `tools/docker/build.sh`.

A plain upstream image (what the workflow produces) builds with:

```sh
git -C <strata-checkout> worktree add /tmp/strata-v0.2.28 v0.2.28
tar -xzf strata-engine-0.1.73-linux-x86_64-hip-rx7900.tar.gz -C <empty-dir>
/tmp/strata-v0.2.28/tools/docker/build.sh --flavor hip \
  --engine <empty-dir> --repo /tmp/strata-v0.2.28 \
  --version 0.2.28 --tag strata:0.2.28-rocm-gfx110x-local
```

Needs network (base image + the terminal's pinned CPython 3.12 and hash-locked wheels). `--ctx-only` keeps the
assembled context; `STRATA_DOCKER_BUILD_OPTS` adds docker-build options.

## llama-swap wiring

The host llama-swap ([deploy/llama-swap.config.yaml](../llama-swap.config.yaml)) starts this image
with the macro **`docker-server-strata-rocm`** and the models appended at the end of `models:` —
vanilla **`qwen3.8-flash-next-iq3s`**, SC117 **`qwen3.8-flash-next-sc117-iq3s`**, the maya
uncensored **`dsv41f1017-iq2xxs-abiray`**, and the Qwen4 pair **`qwen4-35b-a3b-ud-q8kxl`** /
**`qwen4-35b-a3b-sc117-ud-q8kxl`** ("Qwen4 lanes" below). `${PORT}` is
assigned in **model-ID order** (llama-swap sorts the IDs, not the file): the maya DeepSeek lanes
sort first — vanilla `dsv41f1017-iq2xxs` keeps port 10001, the uncensored `dsv41f1017-iq2xxs-abiray`
takes 10002 ([maya/README.md](../maya/README.md)) — the two Qwen3.8 lanes are 10007/10008, and the
Qwen4 lanes 10009/10010 (SC117 first: `qwen4-35b-a3b-sc117-ud-q8kxl`, then `qwen4-35b-a3b-ud-q8kxl`);
those per-lane ports are internal to the proxy (clients use `:8080`). `CHAT_TEMPLATE_PATH` and the
picture budget `VISION_TOKENS`/`VISION_MIN_TOKENS` are per model entry, not in the
macro.

- **No memory cap.** Upstream advises none and the entrypoint warns on `memory.max`; the engine
  plans from the host's `/proc/meminfo` and the 28 GiB resident budget is the real control.
- **Bind mounts only**, same tree as the manual recipe (`/data`, `/models`, `/templates`). No named
  volumes and no comgr cache: the engine is AOT-built. `/templates` is the repo's `templates/` checkout,
  read-only: Strata never reads it directly — the entrypoint fork copies the lane's template out of it
  (see "Chat template override").
- **Gids, not names**: Docker resolves `--group-add` names against the image's `/etc/group` (no
  `render`, `video` is 44) — the macro passes the host numbers (39/105 on fedora-tuf).
- **Keyless, on a Docker bridge.** Strata makes the API key optional; upstream's entrypoint
  hardcodes `--access lan` (0.0.0.0). Each lane runs on the default Docker bridge with
  [entrypoint-local.sh](entrypoint-local.sh), a fork of upstream's entrypoint that passes
  `--no-api-key` when no key is set, suppresses upstream's false "Strata made one" warning,
  installs `CHAT_TEMPLATE_PATH` over every pack's chat template, and writes the picture token budget
  (`VISION_TOKENS`/`VISION_MIN_TOKENS`, fork change 4). `DRAFTING` is upstream's own env since 0.2.16.
  Docker publishes only `127.0.0.1:${PORT}`
  (`-p 127.0.0.1:${PORT}:${PORT}`) on the host, where llama-swap proxies; there is no
  `--network host`. `launch` stores no key, so llama-swap stays `apiKeys: []` and clients send no
  header; the LAN reaches Strata only through llama-swap. **The macro passes
  `-e STRATA_ALLOWED_HOSTS=fedora-tuf`** for Strata's DNS-rebinding Host protection on keyless
  servers: llama-swap forwards the client's Host header, and without the flag
  `http://fedora-tuf:8080/...` (and the `/upstream` UI) is answered with
  `403 Host ... is not allowed` while a LAN-IP URL still works. The browser UI works at
  `http://<fedora-tuf>:8080/upstream/qwen3.8-flash-next-iq3s/` (the app uses relative asset and API
  paths, which llama-swap's prefix stripping preserves).
- **Re-diff the entrypoint fork on every image bump.** Extract the new
  `/opt/strata/entrypoint.sh` from the image
  (`docker run --rm --entrypoint /bin/sh IMAGE -c 'cat /opt/strata/entrypoint.sh'`) and compare it
  with `entrypoint-local.sh`; re-apply the four local changes (the `--no-api-key` conditional, the
  final keyless warning, the pack chat-template swap, and the Qwen picture-reader token budget) and
  nothing else. The fork must exist in the fedora-tuf checkout before the
  first start (mode 755): a missing bind source is created by Docker as a root-owned directory and the
  container dies on `--entrypoint`.
- **Preset/key state.** Each lane's `docker` preset is `"access": "lan"`, `"no_key": true`,
  `"api_key": null`; the private launch config gets `"api_key": "none"` (the server's "no key"
  sentinel), and no `/data/state/api-key` is written. A manual run with `API_KEY` still creates
  and uses a key.
- **Per-model knobs**: `healthCheckTimeout: 600` on Qwen (llama-swap bounds the graceful stop by this
  value so `cmdStop: docker stop -t 120 ${MODEL_ID}` fits), `concurrencyLimit: 20` (queue depth for
  the single engine slot so concurrent requests queue
  instead of getting HTTP 429), `checkEndpoint: /health` (answers without a key); `capabilities` is
  declared, not probed. llama-swap selects its prober from `/v1/models`' `owned_by`, which Strata
  omits, so discovery would fall back to the listing-only prober (context + text; no tools/image).
- **Env passthrough**: `MODEL`, `CONTEXT`, `GPUS=0,1`, `PARALLEL=1` (Qwen lanes), `MODEL_PATH`, and
  the `STRATA_SET` string (with `kv=int8` on Qwen); plus the container env
  `STRATA_HIPBLASLT_TABLE=on` and `DRAFTING=mtp` (Qwen lanes). Never `KV=`, never
  `--slot-save-path`, never `DRAFTING` inside `STRATA_SET`. No entry passes `PRESET`: the
  image default `docker` is saved per lane under each tree's `config/strata/launch-presets/`.
- **Upstream model name (`useModelName`)**: Strata's serve rejects a request whose
  model name looks like a Strata catalog ID but does not match the loaded one (#6621, in
  with the 0.2.20 round; not named in the release notes): `The model '…' is not loaded;
  currently serving 'qwen3.8-flash-next-iq3_s'`. Both packs serve
  `qwen3.8-flash-next-iq3_s` (family + quant, not the file name — the SC117 pack too),
  while the public llama-swap aliases stay `…-iq3s`; both Qwen entries therefore set
  `useModelName: qwen3.8-flash-next-iq3_s`. Without it every request 404s
  (`model_not_found`) even though `/health` passes — 0.2.19 did not check the name.
- **Uncensored Qwen lane (`qwen3.8-flash-next-sc117-iq3s`)**: serves the SC117 abliterated IQ3_S
  transplant with the same configuration as the vanilla lane, differing only in its `/data` mount
  (`/mnt/unenc-xfs/strata/sc117-Flash-Next-uncensored`) and `MODEL_PATH`. It requires its own
  `/data` tree, native pack, and `mmproj` because 95 tensors changed type and 1,214/1,223 offsets
  moved relative to the vanilla ISTA GGUF (see [notes/strata.md](../../notes/strata.md)).

## Qwen4 lanes

Qwen4-35B-A3B is a different geometry from Qwen3.8-Flash-Next (`qwen4_moe` vs `qwen4_exp`) and runs on its own
shape engine, `strata-q4-lite` — the one shape engine the image build stages. The host llama-swap lanes are
`qwen4-35b-a3b-ud-q8kxl` (Unsloth vanilla) and `qwen4-35b-a3b-sc117-ud-q8kxl` (SC117 abliterated), both with the
same basic bring-up configuration.

- **Model files (own-folder install).** Setup's Qwen4 installer reads both shards and `mmproj-BF16.gguf` from one
  flat folder (`MODEL_PATH`). Shard 1 is the weight file; **shard 2 is the PLE n-gram table** (Q8_0,
  21,760,487,616 B, the same bytes in Unsloth's UD-Q6_K_XL/UD-Q8_K_XL folders — `GGUF_PLE_SHARDS` upstream). The
  `--ple q4|q8` launch option applies to `.strata` builds only; for GGUF builds upstream warns that it does not
  apply because the second file already holds the table, so the TODO's "ngram Q8_0" is that shard and the lanes
  pass no PLE flag. The installer takes shard 2 under its quant's name (#7881) and any `mmproj-*.gguf`, but it
  does not accept an `abliterated`-infixed name; the SC117 folder's shards therefore carry the UD-Q8_K_XL names
  (the bytes are the abliterated weights, and the folder README keeps the SC117 provenance).
- **Context.** The GGUF records a 262,144-token trained context (the HF `config.json`'s 1,048,576 is the
  model's extended figure; setup reads the file). `CONTEXT=512k` therefore gets setup-owned rope scaling —
  YaRN x2, the same experimental configuration the Flash-Next lanes run — and the start warns "512K is more
  than the model was trained on (256K)". Let the warning stand; it is the configured 512K window, not a fault.
- **KV.** The lanes pin `kv=int8` through `STRATA_SET`, the same key the Flash-Next lanes use. The q4-lite
  engine's own default is FP16 and setup's fit may step the format down for a start; the resolved `--kv` in the
  lane's run config (`/data/install/strata-qwen4-35b-a3b-ud-q8_k_xl.json`) is the check.
- **Drafter.** MTP only — DFlash2 is Flash-Next-only. A fresh tree's first entrypoint start **defers** the draft
  layer (upstream's rule for a Load/Prepare of files already on disk with Drafting Auto), and the entrypoint has
  no MTP env. The init pass therefore runs one direct launch with `--mtp on` (below); setup builds `mtp-rt`
  (~923 MiB) from the pinned public `Qwen/Qwen4-35B-A3B` revision by range requests, and the lane's
  `DRAFTING=mtp` then serves with it (`--spec 3`; the engine logs "draft layer loaded (native Q8_0/Q8_0), 926 MiB
  of VRAM"). Unsloth's `MTP/` sidecar is not downloaded.
- **Vision.** The Qwen4 tower is the same family as Flash-Next's (patch 16, hidden 1152, depth 27, spatial merge
  2), with a smaller output projection (2048 vs 2560); for GGUF builds its reader runs on the **CPU**
  (`"gpu": false`). The lanes carry the same picture budget as Flash-Next, `VISION_TOKENS=8192` and
  `VISION_MIN_TOKENS=1024` (one token per 1024 px), written by the entrypoint fork; the running reader carries
  `--max-tokens 8192 --min-tokens 1024` (verified 20261205).
- **Init pass and lane reuse.** The lane entries omit `MODEL_PATH`; only the one-time init pass sets it. The
  Qwen4 install names its prepared trunk view — a `.gguf` under `<data>` — and the launcher does not reuse a
  `--model-path` launch whose config names a `.gguf` outside that folder (C08), so a lane that kept
  `MODEL_PATH` would re-run setup (and re-hash 40.5 GB) at every start. After the init pass, the run config's
  `"gpu"` must name the asked card list (`[0, 1]`): the q4 installer writes only the main card (`"gpu": 0`) and
  the entrypoint's card guard deletes a record whose `gpu` differs from `GPUS`, which would also force setup
  every start. Both are upstream gaps for this family — re-check them on an engine/upgrade. With the record
  normalized and `MODEL_PATH` gone, a start reuses the install (≈35 s cold, no setup) and the entrypoint's
  vision patch sticks.
- **Served name.** Both lanes report `qwen4-35b-a3b-ud-q8_k_xl` (the build's family+quant `model_key`,
  lowercased), not the folder or file name, so both entries set `useModelName` for the strict name check.
- **Prepared files.** The install writes a trunk view (~38.8 GB), the pack (~3.6 GB) and the MTP runtime into
  `<data>/models/qwen4-35b-a3b/prepared/<quant>` — about 44.5 GB per lane beyond the model bytes
  (`qwen4_fit.gguf_quant()["extra_gb"]`). Check `df` before provisioning the second lane: the host's free space,
  not the model folder, is the limit.
- **`LOOP`.** `LOOP=on|off` is a Qwen4-35B-A3B-only launch option (a 2-step looped transformer: slower, and
  upstream says higher quality with much less thinking). Upstream marks it for "Strata's own builds"; the lanes
  leave it unset (off) until it is checked against a custom Unsloth `MODEL_PATH` install.

### Qwen4 init pass

Run once per lane, outside llama-swap, before the lane is used; the swap lane reuses the prepared tree. The
command below is lane 1 (Unsloth); lane 2 uses its own `/data` tree
(`/mnt/unenc-xfs/strata/sc117-qwen4-35b-a3b`) and `MODEL_PATH=/models/strata/sc117-qwen4-35b-a3b`. Wait for
"Strata is serving.", then stop the container. The first pass hashes the shards once and writes the trunk view,
pack and profile (~39 GB).

```sh
docker run -d --name strata-init-qwen4 --init --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt label=disable --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -p 127.0.0.1:18080:18080 --entrypoint /entry-local.sh -e PORT=18080 \
  -v /mnt/unenc-xfs/llm-ops/deploy/strata/entrypoint-local.sh:/entry-local.sh:ro \
  -v /mnt/unenc-xfs/llm-ops/templates:/templates:ro \
  -v /mnt/unenc-xfs/strata/unsloth-qwen4-35b-a3b:/data -v /mnt/unenc-xfs/models:/models:z \
  -e FAMILY=qwen4-35b-a3b -e MODEL=UD-Q8_K_XL -e CONTEXT=512k \
  -e GPUS=0,1 -e PARALLEL=1 \
  -e MODEL_PATH=/models/strata/unsloth-qwen4-35b-a3b \
  -e STRATA_HIPBLASLT_TABLE=on \
  -e CHAT_TEMPLATE_PATH=/templates/qwen4/35B-A3B-chat-template-fixed.jinja \
  -e VISION_TOKENS=8192 -e VISION_MIN_TOKENS=1024 \
  -e DRAFTING=mtp -e STRATA_SET="kv=int8" \
  ghcr.io/hurui200320/llm-ops-strata:0.2.28-rocm-gfx110x
```

Then build the MTP runtime with one direct launch that names it (`--mtp on`, and **always** `--data-dir
/data/Strata-data` — a direct launch without it picks another data root). `--no-tui` returns after the health
check, so the container stops on its own:

```sh
docker run -d --name strata-mtp-qwen4 --init --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt label=disable --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -p 127.0.0.1:18080:18080 \
  -v /mnt/unenc-xfs/strata/unsloth-qwen4-35b-a3b:/data -v /mnt/unenc-xfs/models:/models:z \
  --entrypoint /opt/strata/terminal/bin/strata \
  ghcr.io/hurui200320/llm-ops-strata:0.2.28-rocm-gfx110x \
  launch --family qwen4-35b-a3b --model UD-Q8_K_XL --context 512k \
    --gpu 0,1 --parallel 1 --model-path /models/strata/unsloth-qwen4-35b-a3b \
    --data-dir /data/Strata-data --mtp on --drafting mtp --vision on --set kv=int8 \
    --no-api-key --access lan --port 18080 --no-tui
```

Finally normalize the run config's card list once (the q4 installer writes the main card only; without this the
entrypoint's card guard re-runs setup at every start):

```sh
sudo python3 - <<'PY'
import json
p = "/mnt/unenc-xfs/strata/unsloth-qwen4-35b-a3b/install/strata-qwen4-35b-a3b-ud-q8_k_xl.json"
d = json.load(open(p)); d["gpu"] = [0, 1]; d["gpus_asked"] = True
json.dump(d, open(p, "w"), indent=1)
PY
```

## The DeepSeek lane (moved to Maya)

DeepSeek-V4.1-Flash used to run here on our gfx110x `strata-dsv41` build (`deepseek-v4.1-flash-2bpw`,
port 10001). The lane moved to Project Maya on 2026-11-04 — faster pp and tg at the same knobs, and no
engine to compile ([notes/maya.md](../maya.md) 20261104); the strata record stays as history in
[notes/strata.md](../../notes/strata.md) and [notes/deepseek/v41f1017.md](../../notes/deepseek/v41f1017.md).
Nothing on this image serves DeepSeek any more, and the workflow no longer builds the engine.

## Chat template override

Strata has no `--chat-template-file` (unlike `llama-server`). Setup extracts the chat template into
the prepared pack at `<data>/Strata-data/packs/<pack>/tokenizer/chat_template.jinja`, and the server
reads that copy at every start. A one-time swap survives re-installs, but a fresh pack or a
pack-format bump re-extracts the GGUF's own template — so every lane re-applies its own repo copy
on every start:

- `entrypoint-local.sh` compares `CHAT_TEMPLATE_PATH` with every pack's copy and replaces it when it
  differs (silent when equal; warns when no pack exists yet).
- The macro mounts the repo's `templates/` at `/templates:ro` — a directory mount, like the llama.cpp
  lanes: a single-file mount would go stale because `fetch-templates.sh` replaces the file by rename —
  and each Qwen model entry names its own `CHAT_TEMPLATE_PATH`
  (`/templates/qwen3.8/Flash-Next-chat-template-fixed.jinja` and
  `/templates/qwen4/35B-A3B-chat-template-fixed.jinja`, the serving copies — see the next bullet).
- **Keep the template renderable by the serving runtimes.** Hugging Face's current Qwen3.8-Flash-Next and
  Qwen4 templates carry `{% generation %}` / `{% endgeneration %}` markers (assistant-token masks for
  training; they render nothing). Strata compiles the template with plain Jinja and has no such
  extension, so a template carrying them stops the server at start (`TemplateSyntaxError:
  Encountered unknown tag 'generation'`) before any request is served. The lanes therefore point at
  the `-fixed.jinja` copies (`templates/qwen3.8/Flash-Next-chat-template-fixed.jinja`, and
  `templates/qwen4/35B-A3B-chat-template-fixed.jinja` for the Qwen4 lanes), the fetched templates with those
  whole-line markers removed; `templates/fetch-templates.sh` regenerates those copies after every fetch (its
  header says so). Never point `CHAT_TEMPLATE_PATH` at the fetched file directly.

Updating the template: run `templates/fetch-templates.sh` (it re-syncs the fetched files and
regenerates the `-fixed.jinja` serving copies), commit both, `git pull` in `/mnt/unenc-xfs/llm-ops`,
then restart the lane. Nothing is repacked and no GGUF is re-downloaded. A start that runs setup
(fresh pack, repack) serves the GGUF's template once (the fork warns only when no pack exists yet);
the next start installs the repo copy. After a template change on a Qwen lane, verify a short chat and a
declared tool call. (`preserve_thinking` — stripping historical thinking via `chat_template_kwargs` — is silently
dropped by Strata's OpenAI request path, 0.2.16–0.2.22 alike; recorded in
[notes/strata.md](../../notes/strata.md) 20261121.)

## Vision token budget

For the Qwen lanes, setup writes the picture reader's budget into the lane's run settings
(`/data/install/strata-<tag>.json`, the `"vision"` section: `max_tokens`, and `min_tokens` as a key
setup does not write) and the server passes it to the reader as `--max-tokens` / `--min-tokens` at
every start. Setup's defaults are 1024 (GPU reader) and 300 (CPU reader); there is no per-launch
option (`strata launch --set` reaches the engine only). Each Qwen model entry therefore sets
`VISION_TOKENS` / `VISION_MIN_TOKENS`, and entrypoint fork change 4 writes them into every run
config that has a `"vision"` section before the server starts:

- Both Qwen lanes run `VISION_TOKENS=8192 VISION_MIN_TOKENS=1024`: at most 8192 image tokens per
  picture, smaller ones scaled up to 1024. The reader sizes a picture into that budget at one token
  per 1024 px, so 8192 ≈ an 8.4 MP picture (a 4K screenshot fits). Background and token math:
  [notes/strata.md](../../notes/strata.md).
- A config this image has to make from nothing (first install, an engine-folder change, a changed
  `GPUS`) serves setup's default once; the next start applies the budget. Setup keeps the value when
  it writes the config again (same reader device for `max_tokens`; `min_tokens` is carried over), so
  no manual edit is needed and the repo stays the source of truth.
- Verification: the start log prints `Vision budget: strata-<tag>.json: max_tokens=…, min_tokens=…`
  when it changes anything, and the reader process carries
  `--max-tokens 8192 --min-tokens 1024`. A bigger budget costs encoder VRAM and time per encode (the
  reader's warm-up runs at 4096 tokens with this cap); watch the engine's free-VRAM line after a large
  picture before raising `vram-reserve-mib`.
- The picture reader is Strata's own (`strata-vision`) on every backend since 0.2.16; upstream's A/B shows
  text answers unchanged (and one deliberately changed picture answer on Strix Halo). The token math above is
  unchanged, there is no llama.cpp reader fallback any more, and the reader's context retries are bounded by
  time (18 s) as well as count (12).

(The retired DeepSeek lane had no separate reader: its engine's own tower sized each picture from the
pack's `vision.max_image_tokens`, the tower's hard maximum. The maya lane mirrors that budget now; see
[notes/maya.md](../maya.md) 20261104.)

## Drafting (Qwen lanes)

Both Qwen lanes run the model's own **MTP** draft layer (`DRAFTING=mtp`, upstream's entrypoint env since
0.2.16; `pipeline-windows=2`, `spec-min-p=0.7` in `STRATA_SET`). Upstream makes **DFlash2** the Auto
drafter for Qwen3.8-Flash-Next on gfx1100; it cannot run beside `--pipeline-windows` (the MTP's
speculative next window, which DFlash2 has no counterpart for), and that flag is our big
prompt-speed win, so **DFlash2 was tried and reverted the same day**:

- Measured on the vanilla lane, engine 0.1.56, 2026-11-03 (`run_longctx.py --ctx 262144 --reps 2`):
  DFlash2 60% pp 2,100.5 / tg 54.80, 85% pp 2,170.9 / 52.65 — against MTP 1,993.1 / 65.00 and
  2,119.2 / 64.30 on the same engine. Decode is 16–18% slower (draft acceptance 0.42–0.44 vs
  0.65), prompt within noise. The DFlash2 pack (~860 MB) stays on both data trees.
- A DFlash2 chosen by name serves several requests at once (a drafter per request,
  `--draft dflash2 --batch N`); `--pipeline-windows` still blocks it, so the arm stays the MTP.
- The arm is **pinned**, not left to Auto: `--save-preset` stores `drafting` in the lane's preset,
  and 0.2.11's launch precedence makes the `STRATA_SET` keys explicit launch values (explicit, then
  persisted overrides, then calibrated, then Auto) — a key left out of a later launch is gone, so
  the lanes pass the full `STRATA_SET` at every start. The 0.2.10 migration that predates that rule
  wrote preset backups (`docker.json.bak-0.2.10-*`).
- **Re-test** if a later release lets DFlash2 run beside `pipeline-windows` or lifts its decode:
  set `DRAFTING=dflash2` and drop `pipeline-windows=2 spec-min-p=0.7` from the lane's `STRATA_SET`.
  Speed records:
  [notes/qwen3.8/Flash-Next.md](../../notes/qwen3.8/Flash-Next.md) and
  [notes/strata.md](../../notes/strata.md).

## The hipBLASLt tuning table

The gfx1100 table routes the dense prompt GEMMs through hipBLASLt (`docs/AMD_HIP.md`: +40–60% prompt
speed on the 7900 XTX); its solution ids are valid only for the hipBLASLt version the engine runs
with. The AMD engine package carries `tuning/gfx1100-hipblaslt-100200.txt` (listed and
hashed in `engine-component.json`) and records `hipblaslt_version: 100200` in `BUILD.json`. The
**engine** finds that file beside itself at start (`src/prefill/gemm.cu`):
by itself on gfx1151 only, on another card with `STRATA_HIPBLASLT_TABLE=on`; it validates
magic/arch/version itself. The server does not write a `STRATA_HIPBLASLT_TUNING` path into the run
config; a run config's `"hipblaslt_table": true/false` is
copied to the engine as `STRATA_HIPBLASLT_TABLE=on/off` unless the shell already chose. The workflow
gate verifies the packaged table against the manifest and records its hash in
[notes/strata.md](../../notes/strata.md).

- On gfx1100 the packaged table is **opt-in**: set `STRATA_HIPBLASLT_TABLE=on` as a container env var
  (`-e`), the route both lanes use. Without it the start logs `... is in this package and not used by
  default (faster prompts, but answers can differ in the last digits)` and the prompt GEMMs run plain
  hipBLAS. The engine reads the switch from its own environment (it inherits the container env); a
  config-level `"hipblaslt_table"` boolean still reaches the engine through the server's `apply()` copy.
- `STRATA_HIPBLASLT_TABLE=off` never uses a table; `auto` uses it by default only on gfx1151.
- A `STRATA_HIPBLASLT_TUNING` you set yourself still wins (the same table is fine) and stays the
  fallback for a package whose table is missing. Copy one out of the image if ever needed:
  `docker run --rm IMAGE sh -c 'cat /opt/strata/components/engine/*/tuning/gfx1100-hipblaslt-100200.txt'`.
- Start log line to check (the engine's own; it proves the table loaded):

      prefill gemm: hipBLASLt tuning enabled (26 rows, gfx1100, version 100200)

  The server-side `hipBLASLt tuning table: gfx1100-hipblaslt-100200.txt (faster prompts; …)` line is not
  in the lane logs (neither the container log nor `docker.engine.log`); with the container
  switch set, the engine picks the table by itself, so the engine line above is the check.

  A mismatch (`version mismatch: file=100200 runtime=<N>`) means the package's `BUILD.json`/table
  pairing is wrong; pick the matching `gfx1100-hipblaslt-<N>.txt` (or none) and re-check.
