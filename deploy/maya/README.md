# Maya (AMD / HIP) deployment

The Maya image is **our own build** (pushed by the workflow, tag `1.2.48-rocm-gfx1100`), made by
[`.github/workflows/maya-image.yml`](../../.github/workflows/maya-image.yml). It carries Project Maya `v1.2.48`
with its **GLM-5.3-Flash engine** (`maya`), its **DeepSeek-V4.1-Flash engine** (`maya-ds4`), its **Qwen4-35B-A3B
engine** (`maya-qwen4moe`), its **NemoChonk engine** (`maya-nemochonk`, Mistral 5 Nano 95B-A7B Preview) and the
**GPU vision encoder** (`maya-vision`), compiled for **gfx1100** (RX 7900 XT / XTX)
inside AMD's ROCm `7.2.1` dev container, plus
the installer's Python environment (`.venv`) and the "already compiled" stamps `maya.py` checks. The host needs only
the `amdgpu` kernel driver: no ROCm, no compiler. The image is ~30 GB uncompressed (the ROCm SDK is most of it);
our own layers are ~0.65 GB.

We build our own image because upstream publishes none: `maya.py` compiles the engines on the user's machine at
first start. Our image does that compile once, the way the installer does it, so the first start only downloads the
model (or uses files you already have), builds its pack and serves. Historical context, pins and verification records:
[notes/maya.md](../../notes/maya.md).

## Pins

Current image: `ghcr.io/hurui200320/llm-ops-maya:1.2.48-rocm-gfx1100` (Maya `v1.2.48`, GLM + DeepSeek + Qwen4 +
NemoChonk engines, `gfx1100`). The workflow `env:` block pins the build inputs; the image digest of each build is in
[notes/maya.md](../../notes/maya.md).

| Input | Pin |
| --- | --- |
| Maya source | `mw00/project-maya` tag `v1.2.48` |
| llama.cpp | commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` (maya's `setup.py` pin; gated by the workflow) |
| Base image (build + runtime) | `docker.io/rocm/dev-ubuntu-24.04:7.2.1-complete` |
| GPU arch | `gfx1100` only |
| hipBLASLt tuning table | `tools/hip/gfx1100-glm-hipblaslt-100202.txt` (ROCm 7.2.1's hipBLASLt 1.2.2) |
| ggml ISA | `MAYA_PORTABLE=ON` (AVX2 baseline: `GGML_NATIVE=OFF` + AVX/AVX2/FMA/F16C/BMI2; asserted in the build) - the image must run on every host maya accepts, not just the builder |

The base is `-complete` on purpose: `maya.py`'s `check_hip_pc` runs at **every start** and requires `hipcc` ≥ 7,
ROCm's clang and `libhipblas` inside the environment, so a libs-only runtime image would refuse to start. The
hipBLASLt table matches the SDK in the image; the engine accepts only its own arch + hipBLASLt version and falls
back to plain hipBLAS otherwise (the engine log says which).

Licences and credit: the deployment runs three upstream engines — [llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT), [Strata](https://github.com/Niko1221/Strata) and [Project Maya](https://github.com/mw00/project-maya) (MIT;
its `maya-qwen4moe` and `maya-nemochonk` engines ship under the Project Maya Attribution License 1.0, credited in the
repo README's first section and printed by `maya-qwen4moe --version` / `maya-nemochonk --version`). Upstream marks
Qwen4's GPU path as preview: its answers can differ
slightly from the CPU's, and its GPU default is an 8-bit KV cache — a future Qwen4 lane must verify that against the
repo's no-lossy-optimization rule before production use.

## Run

Host prerequisites (once): the `amdgpu` kernel driver, `/dev/kfd` and `/dev/dri`, and the host's `video`/`render`
group ids (Docker resolves `--group-add` names against the **image's** `/etc/group`, not the host's — pass numbers,
e.g. `getent group video render` → 39/105 on fedora-tuf):

```sh
docker run -d --name maya --init --restart unless-stopped \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt label=disable --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -p 127.0.0.1:8080:8080 \
  -v /mnt/unenc-xfs/maya/<model name>:/data \
  -v /mnt/unenc-xfs/models/maya/<shard folder>:/data/model:ro \
  -e PACK_BUILD=1 \
  -e PORT=8080 -e GPU=0 \
  ghcr.io/hurui200320/llm-ops-maya:1.2.48-rocm-gfx1100
```

`1.2.48-rocm-gfx1100` is the image's only tag; `ghcr.io/hurui200320/llm-ops-maya:latest` is not published.

- One **data tree per model** (the strata pattern): `/mnt/unenc-xfs/maya/<model name>` holds everything the lane
  derives — the pack, the vision tower, the installed configs (`/data/config/`) — so lanes never share state. The
  **GGUF shards stay in the production folder** (`/mnt/unenc-xfs/models/maya/…`) and are bind-mounted **read-only**
  at `/data/model`: the engine opens them in place through the pack's `model_dir` — no hard links, no copies. The
  tower and the pack are built into the writable `/data` (see "First start").
- Why the shards are mounted **inside** `/data` and not a shared `/models` mount like the strata lanes use: the
  pack records the vision tower's file relative to the model dir (`pack_gguf.py` writes `../vision/vision.bin`
  into the pack's file list; the engine resolves that path against `model_dir` at every load — there is no engine
  flag for it). So a **writable** `vision` folder must sit beside the model dir inside the container. The shared
  models folder cannot host it: the mount is read-only (the production tree is shared state) and `vision.bin` is
  built from the mmproj, i.e. derived state that belongs in the lane's data tree. `/data/model` + `/data/vision`
  are siblings, so `../vision` resolves into `/data`.
- The container publishes `127.0.0.1:${PORT}` only (same layout as the Strata lane); the LAN reaches it through
  llama-swap. It listens on `0.0.0.0` inside the container so the port mapping works. Without `API_KEY` anyone who
  can reach the published port can use it.
- `--init` reaps the engine process tree; `--stop-timeout 120` lets a start/stop drain instead of SIGKILL;
  `--ulimit memlock=-1` is what the expert cache's pinned RAM tier needs (native Maya asks for it too);
  `--shm-size 2g` keeps the prompt staging off the default 64 MB `/dev/shm`.

### First start

With `PACK_BUILD=1` and the shard folder mounted at `/data/model`, the first start **self-provisions**: the
entrypoint builds whatever is missing into the writable data tree and then serves (a restart only stats):

1. **Vision tower** → `/data/vision/` (`vision.bin` + `vision.json`): `tools/ds4/vision_pack.py --mmproj` reads the
   mount's `mmproj-*.gguf` (~1 GB written). Skipped when `vision.bin` is already there; delete it to force
   a rebuild.
2. **Pack** → `/data/pack/maya-ds4/` (`ds4.txt`, `tensors.txt`, `engram.bin`, `tokenizer/`): 
   `tools/ds4/pack_gguf.py --model /data/model --out /data/pack/maya-ds4 --vision /data/vision --shards …`
   reads the shards' headers only (seconds — no copy of the ~240 GB). The entrypoint passes every `.gguf` in the
   mount except `mmproj-*.gguf` (the tower's source, architecture `clip`, which `pack_gguf.py` would otherwise
   take as a shard; ISTA's sixth shard publishes under the Engram name and is included). Skipped when `ds4.txt`
   is there; delete the folder to force a rebuild (e.g. after a pack-tools change upstream).
3. The entrypoint then normalizes every pack's `model_dir` to `/data/model` (a pack built elsewhere — e.g. on the
   host — still resolves inside the container) and applies the picture budget before the first load, so even a
   fresh pack serves with `DS4_VISION_TOKENS` right away.

Without `PACK_BUILD=1` a missing pack or tower stops the start with the fix instead of the engine's load error.

The 1214 lane's pack is built once host-side instead of through the entrypoint: the 1214 weight shards declare a
5-shard split while its Engram side file carries the 6-of-6 layout metadata without the `general.architecture:
deepseek41-engram` marker, so the entrypoint's all-files-as-`--shards` invocation fails (`6 of the 5 shards are
here`). Build it with `pack_gguf.py --model /data/model --out /data/pack/maya-ds4 --vision /data/vision --engram
/data/model/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf --shards <the 5 weight shards>` in a one-off container
([notes/deepseek/v41f1214.md](../../notes/deepseek/v41f1214.md)); with `ds4.txt` present the entrypoint only stats.

The NemoChonk lane has no pack and no vision-tower build: its one-time setup extracts the tokenizer from shard 1,
verifies the mmproj against the image's pinned manifest, downloads the refusal direction and writes the config
(the SETUP pattern below; see "The NemoChonk lane"). The entrypoint does not self-provision those files - if
`/data/maya-nemochonk/` is deleted, re-run that setup container once.

The SETUP path below is for **Maya-managed quants** (a Maya quant id in `MODEL` — GLM Maya-S and friends, downloaded
or given via `--gguf-dir`); the DeepSeek-style lanes above never use it (their config comes from `CONFIG_SRC` and
their pack from `PACK_BUILD`):

```sh
# Maya-managed quants: files you already have (GGUF/EXL3), or let the container download
docker run -d --name maya-setup --init --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt label=disable --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 --shm-size 2g \
  -v /mnt/unenc-xfs/maya/<model name>:/data \
  -e GPU=0 -e CONTEXT=262144 \
  ghcr.io/hurui200320/llm-ops-maya:1.2.48-rocm-gfx1100 \
  --setup --backend hip --yes --no-start \
  --model glm-maya-s --gguf-dir /data/models/GLM-5.3-Flash-Maya-S \
  --host 0.0.0.0 --port 8080
docker logs -f maya-setup    # wait for the setup to finish, then it exits
```

- **Any arguments are passed to `maya.py` unchanged** (`--check`, `--setup`, `--bench`, `--report`, `--calibrate`…):
  the image only wraps the start.
- `--gguf-dir` takes the folder with all GGUF files (or the first `.gguf` of a split model); the folder must be
  writable because the pack is written inside it. DeepSeek: `--model deepseek-maya-s --model-dir <folder>`.
- To let the container download the model instead (a Maya quant id in `MODEL`, ~96.5 GB for GLM Maya-S):
  `-e SETUP=1 -e DOWNLOAD=1 -e MODEL=glm-maya-s` with no arguments.
- `--no-start` makes the setup exit when it is done; the serve container then reuses the prepared tree. The setup
  copies its config to `/data/config/` (Maya writes it into its own folder, which is the container layer).
- Pictures: the GLM vision encoder is built into the image; the setup downloads its ~1.14 GB of files into the model
  folder. `--no-vision` leaves them out.

### Serve

```sh
docker run -d --name maya ... ghcr.io/hurui200320/llm-ops-maya:1.2.48-rocm-gfx1100
```

With no arguments the entrypoint serves the newest `/data/config/maya-*-hip.json` (`--backend hip --config … --host
0.0.0.0 --port $PORT`), which is what the dashboard on `/` and the OpenAI/Anthropic API on `/v1` use. `GET /health`
is the readiness probe (the healthcheck waits up to 30 min for a first load).

## Environment (no-argument start)

| Variable | Default | Meaning |
| --- | --- | --- |
| `PORT` | `8080` | dashboard + API port inside the container |
| `HOST` | `0.0.0.0` | bind address inside the container |
| `GPU` / `GPUS` | `0` / unset | one card (`--gpu N`) or a layer split (`--gpus 0,1`) |
| `MODEL` | `glm-maya-s` | setup id, used only when `SETUP=1` and no config exists |
| `CONTEXT` | Maya's default | context for that setup (e.g. `262144`) |
| `MODELS_DIR` | `/data/models` | where `SETUP`-installed (Maya-managed) models live |
| `API_KEY` | unset | require this key from API clients |
| `SETUP` / `DOWNLOAD` | `0` / `0` | run the setup when no config exists / download the model in it |
| `PACK_BUILD` | `0` | build the vision tower (`/data/vision`) and the pack (`/data/pack/maya-ds4`) from the shards mounted at `/data/model` when missing — the fresh-data-tree self-provisioning of the DeepSeek-style lanes; without it a missing pack or tower stops the start with the fix |
| `DS4_VISION_TOKENS` | unset | DeepSeek picture budget (prompt tokens), written into every `maya-ds4` pack's `ds4.txt` (`vision.max_image_tokens`) at every start; the tower's hard maximum is 1140 (10,240-patch attention) and a larger value is clamped with a warning. Unset: the pack keeps its own value (`pack_gguf.py` writes 1024) |
| `DS4_VISION_MIN_PIXELS` | unset | DeepSeek: upscale a small picture to at least this many pixels (the pack's `vision.min_pixels`). Unset: the pack keeps its own value |

## Data layout

One tree per model (the strata pattern). The DeepSeek lane mounts its shards as a **folder**; the GLM lane
binds its shards **per file** (the GLM engine has no `model_dir` key: it opens the shards as siblings of its
pack — `src/core/glm_model.cu` reads `<pack>/../<shard name>`).

```
DeepSeek lane (maya-ds4)
/data/                                   one tree per model (the strata pattern)
  model/                                 READ-ONLY mount of the production shard folder
                                         (the GGUFs the engine reads in place; an empty dir on the host -
                                         it only has content inside the container)
  vision/                                the vision tower, built from the mount's mmproj (vision.bin, vision.json)
  pack/maya-ds4/                         the pack: ds4.txt (geometry + model_dir /data/model), tensors.txt,
                                         engram.bin, tokenizer/, the engine's expert profile and caches
  config/maya-<quant>-hip.json           the lane's installed config, copied from CONFIG_SRC at every start
                                         (newest wins; one lane per folder)
  models/                                only SETUP-installed (Maya-managed) models land here

GLM lane (maya)
/data/                                   one tree per model
  GLM-…-0000X-of-00003.gguf              READ-ONLY per-file binds beside pack/, where the engine opens them
                                         (Docker leaves 0-byte root-owned placeholders on the host; the mounts
                                         cover them while the lane runs - do not delete or repurpose them)
  pack/                                  the pack: index.txt, native_experts.txt, dense.bin (0.88 GiB), tokenizer/
  pack/slots/                            the GLM engine's conversation slots (disk, 4 slots / 16 GB, kept across runs)
  vision/                                mmproj + vocab GGUF, downloaded by the setup (maya-vision encodes)
  config/maya-<quant>-hip.json           the lane's installed config, copied from CONFIG_SRC at every start
                                         (newest wins; one lane per folder)

NemoChonk lane (maya-nemochonk) - no pack: the engine reads the GGUF shards in place
/data/                                   one tree per model
  NemoChonk-…-0000X-of-00002.gguf        READ-ONLY per-file binds; --model <shard 1>, shard 2 is opened beside it
                                         (Docker's 0-byte root-owned placeholders, as in the GLM lane)
  vision/mmproj-NemoChonk-…-BF16.gguf    READ-ONLY bind; the path must stay the manifest's vision.folder name,
                                         which is what lets the setup verify the local file instead of
                                         re-downloading the 3.34 GB
  maya-nemochonk/tokenizer/              Tekken tokenizer + Mistral v15 chat template, extracted from shard 1
  maya-nemochonk/nc-eprof.bin            the engine's expert-profile warm-up across runs (MAYA_NC_PROFILE)
  maya-nemochonk/slots.ncslots           session parking file, written at QUIT (MAYA_NC_SLOT_FILE, 16 GiB cap)
  refusal-directions/NemoChonk-…-refusal-direction.gguf   the ablation direction (12.9 KB)
  config/maya-nemochonk-mxfp4-hip.json   the lane's installed config, copied from CONFIG_SRC at every start
```

Per-start settings (context, expert cache…) live in the config; the dashboard edits it. Logs go to
`/opt/maya/maya-<quant>-hip.log` in the container layer (mount nothing there; use `docker logs` for the server).

### Configs from the repo (lanes)

`deploy/maya/configs/` holds version-controlled configs for lanes, **one subfolder per lane** named after the
llama-swap model id (`dsv41f1214-iq2xxs/`, `dsv41f1214-iq2xxs-openuncensored/`, `glm53f-iq2s/`,
`nemochonk-nano-mxfp4/`, plus the retired `dsv41f1017-iq2xxs/` and `dsv41f1017-iq2xxs-abiray/` kept for
rollback),
each holding one `maya-*-hip.json`
so the entrypoint's glob finds it. Each lane mounts **its own** folder read-only and points `CONFIG_SRC` at it (the
llama-swap macro mounts none): the entrypoint serves the newest copied JSON, so a shared folder would let one
lane's config take over the other on its next restart. The entrypoint copies the JSON into `/data/config` at
**every** start, so the repo file is the declared state (the equivalent of the strata fork's `STRATA_SET` env)
and dashboard edits last until the next lane restart. Never mount a repo config writable straight into
`/data/config`: maya.py touches (and may rewrite) the config on every start, which would dirty the checkout. The
Deployed DeepSeek lanes are `configs/dsv41f1214-iq2xxs/maya-deepseek-2bpw-hip.json` (the 1214 post-train: the
same architecture and tensor inventory as 1017, re-quantized weights; shards on the expansion store
`/mnt/unenc-xfs2/models/maya/ISTA-DASLab-dsv41f1214`) and
`configs/dsv41f1214-iq2xxs-openuncensored/maya-deepseek-2bpw-hip.json` (the local OpenUncensored bake of the
same 1214 IQ2_XXS set: 62 dense tensors edited and re-encoded Q8_0, routed experts byte-identical, Engram +
mmproj hardlinked from the vanilla folder; shards `/mnt/unenc-xfs2/models/maya/openuncensored-dsv41f1214`).
The retired `configs/dsv41f1017-iq2xxs/maya-deepseek-2bpw-hip.json` (the 1017 vanilla ISTA-DASLab quant; 1214
beat it on the 2026-12-24 comparison bench) and `configs/dsv41f1017-iq2xxs-abiray/maya-deepseek-2bpw-hip.json`
(Abiray's uncensored re-quant of the 1017 set; superseded by the OpenUncensored 1214 bake on 2026-12-28) are
kept on disk for rollback ([notes/deepseek/v41f1214.md](../../notes/deepseek/v41f1214.md)) - together with
their lane trees and shards.
All deployed DeepSeek configs carry identical engine settings: 512k, `--ssd-cache 36
--reserve-mib 1664 --suffix-draft 0`, env `DS4_INDEX_TC=1 DS4_ATTN_W_CACHE=0 DS4_CHUNK_GFX11=16384 DS4_RING_MB=128 DS4_HC_STREAM=1
DS4_HC_MIX_SPLIT=2 DS4_ROUTE_FUSE=1 DS4_SPLIT=18,22 MAYA_DS4_EG_LATE=1 MAYA_DS4_KV_ONE=1 MAYA_DS4_FIN_FOLD=1
MAYA_DS4_SLOT_KEEP=1 MAYA_DS4_SLOT_CAP=8 MAYA_DS4_SLOT_RAM_GB=6`; only `model_name` and the installer note differ
(rationale, tuning arms and numbers: notes/deepseek/v41f1017.md 20261104/20261105/20261203/20261206, the
abiray lane: 20261112, the 1214 and OpenUncensored lanes:
[notes/deepseek/v41f1214.md](../../notes/deepseek/v41f1214.md)).

The NemoChonk lane's config is `configs/nemochonk-nano-mxfp4/maya-nemochonk-mxfp4-hip.json`: the 1.2.35 setup's own
config (`maya.py --setup --backend hip --yes --no-start --model nemochonk-maya-l --model-dir /data --models-dir
/data --gpus 0,1 --context 524288 --kv f16`) ported with `--ram-gb 32`, the tuned speed/headroom knobs
(`--reserve-gb 2.4`, `MAYA_NC_BATCH_MAX=4096`) and an env block (below; tuning arms and numbers:
[notes/nemochonk/nano-95b-preview.md](../../notes/nemochonk/nano-95b-preview.md) 20261223). The `-hip` suffix
is ours: maya.py writes this family's config as `maya-nemochonk-maya-l.json` with no backend suffix, while the
entrypoint's glob needs `maya-*-hip.json`.

The engine knobs on that lane, in one line each (they exist only as engine environment, not config keys):

| Knob | Why |
| --- | --- |
| `DS4_SPLIT=18,22` | layer split (maya CUDA0 gets layers [0,17], CUDA1 [18,39]+head). The auto planner balances *streamed expert bytes* and assumes both links are equal; on this pair the monitor card also carries the desktop's ~460 MiB, so it ends 21/19 and pays a lot for the marginal experts. Spreading towards the x4 card frees expert room on the monitor card: 4,559 experts in VRAM (auto 4,499), pp +41 % at 40 % and +44 % at 85 % |
| `DS4_CHUNK_GFX11=16384` | raises gfx11's hard 4096 chunk cap so the engine's **borrowed** 16K prompt chunk engages: the chunk's row buffers overlay expert slots between prompts, so pp gains ~40 % at 210K *and* the resident chunk buffer shrinks (4,500 experts in VRAM instead of 4,076). Upstream now recommends `0` (the default chunk) for a discrete card; measured 2026-11-07 it resolves to the same borrowed 16K chunk on this split (same pp/tg within noise), so the explicit cap is equivalent here ([notes/deepseek/v41f1017.md](../../notes/deepseek/v41f1017.md) 20261107) |
| `DS4_RING_MB=128` | caps the prompt ring (the default sizes it from the card's link: 394 MB on the x16 monitor card); pp-neutral, +28 experts |
| `DS4_HC_STREAM=1` | keeps the hybrid-cache mix/split on the layer's own stream (HIP defaults to a side stream): +4 % tg, bit-identical math |
| `DS4_HC_MIX_SPLIT=2` | one launch for a window's hc_mix + hc_split on the side stream (exact, load-checked) |
| `DS4_ROUTE_FUSE=1` | a decoded token's router gate and the next layer's guess in one launch (exact, load-checked): the largest single tg gain of the decode fusions |
| `DS4_ATTN_W_CACHE=0` | 1.2.35's new default-on attention-weight cache reconstructs the FP16 attention weights once per slab and then runs the projections through `gemm_cached` -> `cublasGemmEx` (hipBLAS), whose gfx1100 dense kernels are much slower than the hipBLASLt picked algorithms on the stock `gemm()` path. It engages on our TP2 lanes because the 16K chunk runs in attention slabs (`c.A` ~1024 rows on 24 GiB cards), even though `slab_ar` itself is `nm > 2` only. `0` restores the hipBLASLt path: 52K probe pp 948 -> 1,214 t/s, 512K ladder 40 % 1,022.8 -> 1,219.6 t/s (85 % 955.9 -> 1,112.7 t/s; tg 31.70 / 34.10), canonical answer hashes unchanged; adopted 2026-12-22 ([notes/maya.md](../../notes/maya.md) 20261222) |
| `MAYA_DS4_KV_ONE=1` | one decode window's attention core copies the ring's rows out, finishes the window's new KV rows (norm, rotation, rounding) and writes them back into the ring in one launch instead of three (bit-exact; a DSpark block keeps its ring as it was). Screened 2026-12-06: +0.85 % tg at 52K alone |
| `MAYA_DS4_FIN_FOLD=1` | the attention output's finish (its inverse rotation) in the few-queries sparse-attention kernel, each block its own head's vector, and with `MAYA_DS4_KV_ONE=1` also q's rotation in extra blocks of that launch: two launches fewer a layer, bit-exact. With KV_ONE: **+1.6 % tg at 52K** in the content-locked screen, confirmed +1.2-2.1 % in three counting pairs and +1.5/2.1 % in two prose-copy pairs, pp flat; adopted 2026-12-06 ([notes/deepseek/v41f1017.md](../../notes/deepseek/v41f1017.md) 20261206) |
| `MAYA_DS4_EG_LATE=1` | a one-chunk prompt's layers start before all its Engram rows are read (each Engram layer waits for its own table; same rows, same bits): short one-chunk pp +2.4-5.9 % at ~4-16K tokens (largest when the rows come cold from the SSD), long-prompt pp neutral at 40/85 % of 512k, 7/7 gates; screened and adopted 2026-12-03 ([notes/deepseek/v41f1017.md](../../notes/deepseek/v41f1017.md) 20261203) |
| `MAYA_DS4_SLOT_KEEP=1` | conversation slots: a conversation another request takes the model from is set aside (state + compressed KV) instead of dropped, so switching back reads only its new tokens; it persists across engine runs in `<pack>/slots` (the engine writes the RAM slots there at QUIT, so a llama-swap stop/restart reads on from them) |
| `MAYA_DS4_SLOT_CAP=8` | conversations kept in RAM (engine default 4); past it the least recently used spills to the slot folder and is read back from there |
| `MAYA_DS4_SLOT_RAM_GB=6` | steady-state RAM byte cap for the parked conversations (engine default `0` = count-limited only); a slot is tens to hundreds of MB (V4.1's compressed KV is ~1.1 KB/position per card, ~0.45 GB at 200k tokens on this pair) |

`--reserve-mib 1664` is the headroom knob, not a speed knob: the engine subtracts it per GPU before placing
experts. Since 1.1.73 (#1026) the reserve is kept free for the whole run, and the engine's measured post-pool
allocations (`late`, from `<pack>/vram-late.txt`, keyed per GPU, pack, settings and engine build stamp: 416 MiB
a card for the 1.2.45 build, the latest measured; a new build re-measures it on its first start) are kept **beside** it
from the next start - with it kept, free-with-loaded reads ~2,000 MiB a card (reserve 1,664 + 416 `late`) and
the pool places ~4,460 experts; without it the first start of a freshly built image falls to ~1,294 MiB free
over the first requests and the engine can die once with a GPU memory access fault before the server restarts it
and saves the figure (first seen on 1.2.44, not on the 1.2.45 first start; notes/maya.md 20261228/20261229; tune
tree `crash1244/`). Earlier: 64 MiB a card at load, 416 after 512k serving (notes/maya.md
20261123/20261128/20261203). Raising it still costs ~12 experts a card per 100 MiB; lowering it eats the
desktop's headroom first.

### The GLM lane (Maya-M)

One GLM-5.3-Flash lane, the vanilla Maya-M quant:
`configs/glm53f-iq2s/maya-glm53f-iq2s-hip.json` (llama-swap `glm-5.3-flash-iq2s`). The config sits in its own
subfolder like every lane (see "Configs from the repo"): the lane mounts only its folder and points `CONFIG_SRC`
at it. Baseline is the setup's own config
(`maya.py --setup --backend hip --gpus 0,1 --gguf-dir /data --context 524288`), ported with the knobs below:
`--glm-pack /data/pack --max-context 524288 --expert-cache auto --prefill 16384 --kv-streaming on
--expert-profile /opt/maya/data/expert-profile-glm.bin`. Tuning record, arms and numbers:
[notes/glm/5.3-flash.md](../../notes/glm/5.3-flash.md), deployment records: [notes/maya.md](../../notes/maya.md).
(The second GLM lane this config was tuned on, `glm53f-iq2s-derisked` / Maya-M-Derisked, was retired on
2026-11-12: a third-party directional weight edit, experimental and "not measured yet" upstream, always on, and
unable to take the direction file without ablating twice - the vanilla lane + the `:ablation` alias below covers
the same need with off = 100% vanilla. Record: [notes/glm/5.3-flash.md](../../notes/glm/5.3-flash.md) 20261112.)

| Setting | Why |
| --- | --- |
| `--max-context 524288` | 512k. KV streaming (`--kv-streaming on`, setup default) keeps 32768 positions a layer in VRAM and the latent cache in pinned RAM: 1.71 GB a card at 512k with the deployed int8 KV (3.22 GB with fp16) |
| `--kv int8` | **int8 KV** (deployed 2026-11-06): halves the latent cache to 544 B/position/layer (3.22 -> 1.71 GB a card) and the VRAM window (0.20 -> 0.11 GB), freeing 3 GiB of pinned RAM (`MemAvailable` ~10 -> ~13 GiB) and ~11 more experts. Measured pp identical and tg unchanged within +-3 %. **The slot identity does not include the KV format**, so clear `<pack>/slots` when switching (`--kv fp16` reverts). 1.1.55 defaults GLM to int8, so the flag is pinned here explicitly |
| `--prefill 16384`, `MAYA_GLM_PREFILL_MB=6144` | the prompt chunk. Auto caps a split at 8192; the engine's chunk buffers overlay expert slots between prompts, so a bigger chunk costs nothing at decode. 16K measured **+16 % pp at 40 % and +23 % at 85 %**; 32K added only ~2 % more and cost 2.7 GiB of MemAvailable plus swap. `PREFILL_MB=6144` is the loan cap that lets a 16K chunk fit (the measured borrow is 3.6-4.2 GB a card) |
| `MAYA_GLM_PRESTAGE=160` | the prompt **prestage ring** (deployed 2026-11-07). The engine skips it on a split by default (`ring_max = has_moe && n_parts_ == 1 ? kPreSlots : 0`); 160 experts of the next layer's most routed RAM-tier ones are copied into a pool-tail buffer while attention runs, when the PCIe link is otherwise idle. Costs 1,371 MB of the prompt borrow (3,381/3,994 -> 4,751/5,365 MB a card, still under the 6,144 cap) and nothing at decode: **+8.0 % pp at 40 % and +5.4-7.3 % at 85 %** (screening 973.7 / 1012.7 t/s, 2-rep final 968.5 / 994.9, controls 901.7 / 944.2); tg, floors (271 MiB other / 434 MiB monitor) and `MemAvailable` (12.8-13.1 GiB) unchanged, swap flat. 240 experts brushes CUDA1's borrow cap and measures 0.6 % slower. Mechanism: RAM-sourced demand staging 17.5 -> 0.10 GB a chunk, total PCIe 33.7 -> 17.7 GB |
| `MAYA_GLM_RESERVE_MB=1200` | headroom kept free on the **monitor** card, sizing its expert pool. Since 1.1.74 (#1026) the reserve is kept free for the whole run and the engine's measured post-pool allocations (32 MiB at load, 224 after serving; `<pack>/vram-late.txt`) sit beside it: free-with-loaded 1436 MiB on 1.1.92 (reserve 1200 + 224 `late`), the next start places ~28 fewer experts on this card at no measured cost (notes/maya.md 20261123/20261128/20261203). It stays 1200 because the picture turn is lent from the pool, not the reserve: **527 MiB idle, 1164 MiB during a 4K picture turn** (with `VISION_FOOTPRINT_MB` below; without it the encoder's shortfall dipped the turn to 28-35 MiB) |
| `MAYA_GLM_RESERVE_LATER_MB=650` | the same for the later (x4, no-display) card: free-with-loaded 872 MiB (the 224 MiB `late` beside it) on 1.1.92. The asymmetric reserve is why the x4 card's pool can grow without over-reserving the monitor |
| (pins retired 1.2.19) | the 1.1.84 "take-two" pins `MAYA_GLM_MLA_ATTN2=h64lvc` / `MAYA_GLM_DSA_SCORE2=rl2b4` selected the decode-only kernels for the F32 MLA split attention and the sparse indexer (bit-exact; +1 % at 52K, +5-10 % tg at 200-450K). 1.2.19's default-on HIP kernels supersede both: `glm_hip_mla` (WMMA2 + INT8 latent attention) intercepts decode attention before the old MLA take-two path, and the new bit-exact `sl1b2` DSA-score default runs when unpinned - screened 20261216: pp neutral, 52K tg mean +6.7 % (never below control), 512K ladder +8.5 % tg at 40 % / parity at 85 %, canonical answer hash; pins removed from the lane config ([notes/glm/5.3-flash.md](../../notes/glm/5.3-flash.md) 20261216) |
| `MAYA_GLM_RAM_GB=36` | fixed pinned RAM expert tier - the DeepSeek lane's `--ssd-cache 36` analogue. Measured: 35.98 GB across the parts (17.57 + 18.41); the rest of the off-card experts stream from the SSD. 40 GB buys ~5 % tg at 85 % but costs ~5 % pp and ~3 GB of swap on this 62 GiB host |
| `MAYA_GLM_SLOTS=4`, `MAYA_GLM_SLOT_GB=16` | conversation slots on **disk** (`<pack>/slots`). GLM has no RAM-slot tier: one 512k fp16 slot is ~5.9 GB of KV, so the DS4 lane's RAM parking (`MAYA_DS4_SLOT_RAM_GB=6`) would hold a single slot. 16 GB holds ~2 full-context slots, more when shorter |
| `MAYA_GLM_SLOT_KEEP=1` | slots survive a llama-swap stop/restart (the engine writes them at QUIT; `docker stop -t 120` covers `MAYA_ENGINE_QUIT_S` 50) |
| `MAYA_GLM_SAME_ANSWERS` (default on since 1.1.75) | the same greedy answers on every start: the CPU-lane timing is taken once per PC and kept (`MAYA_GLM_CPU_CAL`), tier moves go live at fixed boundaries, prompts take the stable products (`MAYA_GLM_PREFILL_STABLE`, ~2-5 % prompt speed) and drafting keeps one measured length (`MAYA_GLM_MTP_FIXED`; 2 until a calibration). `0` = the timing-led choices of v1.1.74. Kept at the default (2026-11-28): determinism for the byte-identical A/B practice and agentic reproducibility; the 1.1.92 probe reproduces the canonical `9eec69b5...` hash (the probe is bimodal: `f8e30bbe...` also appears on 1.2.40 and 1.2.44, notes/maya.md 20261228) |
| `vision.max_tokens=12288` | the picture budget (prompt tokens) `maya-vision` resizes each image to. GLM's tower is 1 token per 28x28 px (patch 14 x merge 2 = 784 px), so a naive 4K (3840x2160) needs **10,549** tokens and 4096x2160 needs 11,244; 12288 feeds both un-downscaled. Unset, the server auto-fits 4096/2048/1024 by the encoder's measured VRAM (15% rule) - 4096 on these cards, which downscales 4K to ~2380x1344. The Qwen3.8-Flash-Next strata reference (`VISION_TOKENS=8192`) is **not** enough here: its tower is 1 token per 1024 px (patch 16), GLM's is ~30% denser |
| `VISION_FOOTPRINT_MB=4711` | the episode's other half: the encoder's VRAM lend. The server sizes it from `maya-vision --measure`, whose warm-up is a fixed 2048x2048 picture (**5,329 tokens** here), so at 12288 the measurement covers only half a 4K picture's patches and under-covers the peak by ~750 MiB - the encoder then dips into the monitor reserve (28-35 MiB free at a 4K turn). The entrypoint pins the cached footprint to **4711 MiB** (a real 4K picture's peak measured ~4.14 GB plus slack) under the key the server would use, so the engine lends ~4.6 GiB from the expert pool's tail only while a picture encodes: the 4K turn then keeps **1164 MiB** free on the monitor card and the reserve stays 1200 (the monitor pool keeps 2,265 experts, +90 over the 1950 reserve, back to the 1.1.55 level). Drop the pin when the upstream warm-up scales with the budget ([notes/TODO.md](../../notes/TODO.md)) |

Kept slots: the session identity carries the session ABI (`engine=0.1.27`) and the pack files' sizes (GLM:
`index.txt`, `dense.bin`, `native_experts.txt`; DS: `ds4.txt`/`engram.bin`/`tensors.txt` + the shard sizes), so an
engine bump alone keeps the conversations but a pack rebuild clears them. Slots also expire after 7 days unused
(`MAYA_DS4_SLOT_DAYS` / `MAYA_GLM_SLOT_DAYS`, default 7); aged conversations re-prefill on return. An engine bump
alone leaves the packs and slots as they are (the serve path never re-runs `pack_gguf.py`; upstream's `model_name`
write only appears on a setup/pack rebuild); each bump's kept conversations and TTL refusals are recorded in
[notes/maya.md](../../notes/maya.md). Bump records: [notes/maya.md](../../notes/maya.md) 20261107 onward.

Bump verification (the functional gates, cold starts, live-config equality, reserve honesty, slot outcomes,
answer-identity hashes, 512k ladders and the opt-in knob screens behind every number above) is recorded per bump
in [notes/maya.md](../../notes/maya.md): 1.2.48 on 20261231, 1.2.45 on 20261229, 1.2.44 on 20261228, 1.2.40 on 20261225, 1.2.35 on 20261222, 1.2.33 on 20261221, 1.2.19 on 20261216, 1.2.12 on 20261212, the bumps
before it 20261104-20261211.
With the prestage ring (2-rep final, 2026-11-07 on 1.1.56):
**pp 968.5 / 994.9 t/s, tg 19.75 / 20.65 t/s at 40 / 85 %**, `cache_n` 0 on
every rep, acceptance 0.760 / 0.788; auto split [0,24) / [24,45)+MTP, int8 KV, 16K chunks, **min free VRAM
434 MiB monitor / 271 MiB other** (targets 400 / 200), 12.8 GiB MemAvailable, swap flat, 6/6 functional gates
(chat, tool call, `reasoning_effort: none`, primes, fenced code, a picture turn). The 4K
picture turn (2026-11-06, camera check; the vision budget unchanged): `prompt_tokens` 10,579 = the 137x77 grid
with no downscale, answer correct, **527 MiB monitor free idle, 1164 MiB during the turn** (349 MiB on the other
card), 2,265 + 2,304 = 4,569 experts in VRAM; the encoder lends 4.76 GB from the pool for the ~15 s encode and
gives it back. The tuning arms, the 1.1.53
numbers and the against-setup deltas: [notes/glm/5.3-flash.md](../../notes/glm/5.3-flash.md); the #861
repack and the picture budget: [notes/maya.md](../../notes/maya.md) 20261107. Stop 1-2 s.

The lane's own bring-up (2026-11-06, the config above) measured the same within noise: auto split `[0,24)` /
`[24,45)+MTP`, 2,265 + 2,304 = 4,569 experts, int8 KV, 16K chunks, 35.98 GB RAM tier; ready in 28 s; 7/7
functional gates including the 4K picture (`prompt_tokens` 10,579, no downscale); min free VRAM 445 / 286 MiB,
13.5 GiB `MemAvailable`, swap flat. Its 1.1.92 restart repeats the 7/7 gates plus the `:ablation` alias
(10,579 picture tokens) on the new image. Record:
[notes/maya.md](../../notes/maya.md) 20261106/20261107/20261110-20261203.

The kept knobs above are what moves this lane; the rejected ones (per-card CPU lanes, promotion limits,
`SPEC_WIN`, `MV_RDNA`, `GU22_TUNED`, DFlash2, no MTP at all (`MAYA_GLM_NO_MTP`, -19 % tg), the disk-skip
approximation (`DISK_SKIP_W`/`_FROM`, a residency-dependent quality trade, not adopted), a manual split, a
40 GB RAM tier, `MAYA_GLM_P2P`, the decode lookahead (`MAYA_GLM_AHEAD`, -9 to -20 % tg in a dose-dependent
sweep), `MAYA_GLM_PREFETCH_N`, the prompt CPU gate (`MAYA_GLM_PREFILL_CPU_GATE=0`, neutral), a traffic-traced
expert profile (-2.7 % vs the shipped one) and 32K chunks on the prestage base (-2 to -3 % pp)) - and, one day
later, the 2026-11-09 CPU-vs-PCIe share pin + 4-piece disk reads (tg52/short-decode wins that reversed to
-4 to -14 % tg on the 2 %-out production ladder; `READ_CHUNKS=4` alone: +2.9 % at 40 %, -7.4 % at 85 %); the
reasons are in [notes/glm/5.3-flash.md](../../notes/glm/5.3-flash.md) 20261109. The layer split is auto on
purpose: moving layers
to the monitor card buys up to +11.6 % pp but costs 6-13 % tg (the pipelined decode costs the slower
part), and tg is this lane's weak axis.

### The NemoChonk lane (NemoChonk Nano 95B-A7B, Maya-L)

One NemoChonk lane, the lossless Maya-L MXFP4 repack (MXFP4 routed experts + BF16 dense, inline MTP) of
NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano): `configs/nemochonk-nano-mxfp4/maya-nemochonk-mxfp4-hip.json`
(llama-swap `nemochonk-nano-mxfp4`), on the `maya-nemochonk` engine. There is no pack and no `maya-vision`: the
engine reads the two GGUF shards in place (`--model <shard 1>`) and runs the BF16 mmproj itself (`nc_vision`, on
demand on GPU 0, 0 MiB resident between pictures). The one-time setup (2026-12-22, the SETUP pattern above)
extracted the tokenizer from shard 1, verified the mmproj against the image's `tools/nemochonk/download.json`
pins, downloaded the pinned refusal direction to `/data/refusal-directions/` and wrote the config this file is
ported from. The shards and mmproj live on `/mnt/unenc-xfs2/models/maya/nemochonk-nano-maya-l/` (`/mnt/unenc-xfs`
is 90% full; all four files sha256-verified) and are bind-mounted read-only: the shards at `/data/<name>` and the
mmproj at `/data/vision/<name>`. The mmproj's container path is load-bearing: it is the manifest's
`vision.folder`, and it is what makes the setup verify the local file instead of re-downloading the 3.34 GB.

| Setting | Why |
| --- | --- |
| `--max-context 524288` | 512k context (a supported setup context; the model's trained context is 1M) |
| `--kv f16` | **F16 KV pinned explicitly** (the no-lossy-optimization rule). The engine default is already F16, and its `--kv auto` stays F16 to 512K and switches to Q8 only past it; the explicit pin keeps that independent of the default. Engine log at load: `context 524288, kv f16 (f16) 5.62 GiB at the full context` |
| `--gpus 0,1`, `--reserve-gb 2.4` | both cards, layer split (auto resolves to `GPU0:18L GPU1:22L`; ROCm GPU0 = the monitor card `/sys card1`, GPU1 = the headless `/sys card0`). Maya-L is 60 GB of weights on 2x24 GiB: 8307 routed experts live in VRAM and 6029 in the host RAM tier (CPU-computed), 0 on SSD (all 14336 resident). The reserve is the VRAM headroom knob and **symmetric per card** (no per-card knob in the engine): the setup's 3.0 left the serving plateau at ~2.1 GiB/card; 2.4 plus the batch workspace below lands free-with-loaded at ~500 MiB on the monitor card and ~530 MiB on the headless card through a 512k ladder, with a ~370 MiB transient dip on the monitor card during a 4K in-engine vision encode (the encoder runs on GPU0, 6 s, then returns; on 1.2.48 the encode borrows through the vision-lend row below instead, re-measured with the 1.2.48 verification). 3.0 → 1.45 (before the batch change) bought +960 VRAM experts and +4 % pp ([notes/nemochonk/nano-95b-preview.md](../../notes/nemochonk/nano-95b-preview.md) 20261223) |
| `--ram-gb 32` | host RAM expert tier budget (KV RAM is subtracted from it). The setup leaves `--ram-gb auto` on discrete AMD, which sizes the tier from `MemAvailable` (~43 GB on this 62 GB host); explicit 32 keeps host headroom for the desktop. `MAYA_NC_MMAP_EXPERTS=1` (zero-copy OS-cached residency, 0 RAM experts) is the alternative arm if RAM pressure returns ([notes/nemochonk/nano-95b-preview.md](../../notes/nemochonk/nano-95b-preview.md) 20261222) |
| `--drafting auto` | built-in MTP drafter (the setup default on multi-GPU HIP): MTP + n-gram lookup, adaptive verify window ≤ 8 and a self-planned confidence cutoff. `--spec-min-p 0.7`, `MAYA_NC_DRAFT_PROG_CONF=1` and the CPU-lane variants were screened and stay off (2026-12-23) |
| `MAYA_NC_BATCH_MAX=4096` | the prefill row group. The HIP auto pick is capped at 1024 (fit-checked) and an explicit value bypasses that cap: 1024 → 2048 buys +11 % pp, 2048 → 4096 +4 % more (512 costs −20 %). The workspace is ~300 MiB/card per doubling and is **not** charged to the expert pool (it comes out of the reserve), so the reserve was raised to 2.4 to pay for it at the same ~500 MiB monitor floor. Adopted 2026-12-23: the 40/85 % ladder (out-pct 1) and the full 20/40/60/85 curve (out-pct 10) are in [notes/nemochonk/nano-95b-preview.md](../../notes/nemochonk/nano-95b-preview.md) 20261223 |
| `--mmproj /data/vision/…` | vision enabled, in-engine (`nc_vision`); no `maya-vision`, no `VISION_FOOTPRINT_MB`. The tower caps pictures at **1540 px** (`max_image_size` baked into the mmproj: patch 14 x merge 2 = 28 px/token; a 3840x2160 picture is resized to 1540x868, 1705 vision rows / 1766 prompt tokens). The engine has no flag to raise it, so there is no vision budget knob; the GLM-lane `vision.max_tokens` and the DeepSeek `DS4_VISION_TOKENS` do not apply |
| vision VRAM lending (new in 1.2.48) | the encoder stays on demand (0 MiB resident between pictures), and since 1.2.48 its VRAM is also borrowed only for the encode: when the expert pool is tight the engine demotes GPU-resident experts to their host backing buffers for the picture turn (discrete HIP reads them back over SDMA, no SSD ring) and restores them before text generation continues, so text tg after a picture keeps the pre-picture expert residency. Automatic, no knob; the reserves are preserved and an image request that cannot fit recovers cleanly. Measured with the 1.2.48 verification: [notes/maya.md](../../notes/maya.md) 20261231 |
| `--ablate … --ablate-default off` | refusal direction loaded off by default; the `:ablation` alias turns it on per request (below) |
| `MAYA_NC_VISION_CACHE_MIB` (unset = auto) | host RAM budget for the vision picture-embedding cache: 1/32 of host RAM clamped 512..4096 MiB, **2,002 MiB on this host** (1.2.44; was a fixed 512 MiB / 64 entries); `0` disables it. Since 1.2.44 a picture whose token span lies wholly inside a reused KV prefix skips vision encoding regardless of cache size |
| `MAYA_NC_PROFILE=/data/maya-nemochonk/nc-eprof.bin` | the engine's expert-profile warm-up across runs, kept in the lane tree with the tokenizer. Since 1.2.48 the profile file is written via safe replacement (a staged write, so an interrupted save cannot truncate it) |
| `MAYA_NC_ZIPF_ALLOC` (default on since 1.2.48) | VRAM expert-slot placement: greedily allocates the slots across layers by marginal hit-probability per byte from the profile's hit data, keeping a safe floor per layer so flatter layers retain core experts (quality-neutral, placement only). `0` restores the pre-1.2.48 placement. The default-vs-`0` A/B is part of the 1.2.48 verification: [notes/maya.md](../../notes/maya.md) 20261231 |
| `MAYA_NC_SLOT_KEEP=1`, `MAYA_NC_SLOT_FILE=/data/maya-nemochonk/slots.ncslots`, `MAYA_NC_SLOT_FILE_MIB=16384`, `MAYA_NC_SLOT_MIB=8192` | session parking: switched-out conversations park in RAM (8 GiB cap; one full 512k f16 slot is ~6 GB) and persist at QUIT to the lane tree's `.ncslots` file (16 GiB cap) |

Bring-up and verification (2026-12-22, stock 1.2.35): the 1.2.33 image could not load the RAM tier in reasonable
time (mmap page-fault reads, 10-20 min cold; the 1.2.33 attempt history is in
[notes/nemochonk/nano-95b-preview.md](../../notes/nemochonk/nano-95b-preview.md)); 1.2.35's O_DIRECT chunked
uploads fix it: **ready in 21.02 s** on the runner, `[experts: 7935 VRAM, 6401 RAM (CPU 16T/1N avxvnni-i8), 0 SSD]`,
host used ~30 GB with swap flat. Through llama-swap: 6/6 `gate.py` plus the 4K `gate4k.py` pass (4K picture 1766
prompt tokens, resize logged as 3840x2160 -> 1540x868), `/health` reports `max_context` 524288, `images` true,
`ablate` available with default false; a `:ablation` request resets its conversation cache as designed; a clean
llama-swap stop wrote `slots.ncslots` (127 MB) and `nc-eprof.bin` and the lane reloaded healthy in ~20 s.

Speed tuning (2026-12-23, same image, tune tree): `--reserve-gb 3.0 → 2.4` (VRAM headroom calibration +
more VRAM experts) and `MAYA_NC_BATCH_MAX=4096` (prefill row group) took the 40/85 % ladder (out-pct 1,
2 reps) from 1,471 pp / 51.2 tg at 40 % and 1,318 / 43.8 at 85 % to **1,772 / 50.9** and **1,551 / 43.9**
(F16 KV unchanged, bit-identical greedy probes); the 4-level curve (20/40/60/85 %, out-pct 10) is
1,880 / 1,764 / 1,659 / 1,547 pp and 53.4 / 53.1 / 48.3 / 45.9 tg. Free-with-loaded through the
ladder: ~520 MiB headless / ~500-520 MiB monitor, with a ~370 MiB monitor-card transient during a 4K
in-engine vision encode. Final config passed `gate.py` 6/6, `gate4k.py` and the `:ablation` alias both
on the tune tree and through llama-swap. Rejected arms (CPU-thread variants, CPU flow schedule, chunk
size, GDP WY Ozaki-TC, spec-min-p, layer splits, draft progressive confidence, CPU spin) and the full
arm tables are in [notes/nemochonk/nano-95b-preview.md](../../notes/nemochonk/nano-95b-preview.md)
20261223.

Because that copy resets whatever changed the live config — dashboard edits, and maya.py's own rewrites after an
upstream bump (schema migrations) — the entrypoint first **summarizes the difference** in the log, e.g.

```
maya: /data/config/maya-deepseek-2bpw-hip.json differs from the repo copy (args (- --ssd-cache 36 + --ssd-cache off); only in live: expert_profile). The repo copy replaces it: dashboard edits and maya's own rewrites are reset - port wanted changes into the repo file.
```

That line is how a maya-side config change is noticed at all: when it fires on a lane that nobody touched, port
the named changes into `deploy/maya/configs/<lane>/maya-<quant>-hip.json`, commit, and `git pull` on the runner.
- The macro also bind-mounts `deploy/maya/entrypoint.sh` over the image's own (the same file, mode 755 in git), so
  an entrypoint change ships with a git pull + lane restart instead of a ~30 GB image rebuild — the maya analogue
  of the strata fork mount. The DeepSeek lane sets `DS4_VISION_TOKENS=1140`: the picture budget the entrypoint
  writes into the pack's `ds4.txt` at every start (the strata fork's change 6 mirrored; 1140 is the tower's
  10,240-patch maximum, where Maya's pack default 1024 downscales a 4K screenshot to 1680×966; notes/maya.md).

## Refusal ablation (`:ablation` alias)

Maya 1.1.60 can project a refusal direction out of every residual write for the requests that ask (upstream
`docs/SETTINGS.md`, "Refusal ablation per request"). The GLM and NemoChonk lanes load their model's direction
file at start and leave it off; a request turns it on per call, with no restart. The NemoChonk direction ships in
the same repo as its shards (`peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF`, pinned in the image's
`tools/nemochonk/download.json`; stored on the Hub as `.bin`, saved locally as `.gguf`; layer 25, scale 1.75,
fitted on Maya-L, shared across L/M/S). The DeepSeek lane carries none since 2026-11-12:
the direction is fitted on thinking-off prompts and does not hold under this deployment's reasoning workload
(upstream's own measurement, `docs/SETTINGS.md`: thinking "high", scale 1 refused 92/120 held-out harmful
prompts and 1.375 refused 12 at ~2.6x the thinking length, 76 s -> 130 s a request; a direction refitted on
thinking-on prompts did not help) - the eval that verified the transfer on this lane (refusals 99.0 % -> 3.8 %,
notes/deepseek/v41f1017.md 20261112) ran with think off. Uncensored traffic that needs thinking is the static
uncensored quant lane's job - deployed as `dsv41f1214-iq2xxs-openuncensored` (notes/deepseek/v41f1214.md
20261228; method and the when-to-use-what: notes/uncensored.md):

- **Plain requests are untouched**: the server injects `--ablate FILE --ablate-default off` from the config's
  `"ablate"` key (the file must exist at start, else the switch stays hidden), and a request without the field
  never carries the projection - its engine line and its answer are the same as without a direction file.
- **`<model-id>:ablation`** (per-lane `filters.setParamsByID` in `deploy/llama-swap.config.yaml`) adds
  `"ablate": true` to any JSON body - OpenAI, Anthropic and Maya's model API all read it, and the
  maya server never validates the body's `model` field. The engine line then carries `GEN ablate=1`
  (`INFO ablate=1 ablate_default=0` at load).
- The dashboard's Models-page switch (`ablate.default`) stays off; the alias is the only activation path.

| Lane | Direction file (in the lane tree's `refusal-directions/`, = `/data/refusal-directions/` in-container) | sha256 (head) |
| --- | --- | --- |
| `glm53f-iq2s` | `GLM-5.3-Flash-refusal-direction.gguf` (16,928 B; layer 31, dim 4096, scale 1.0) | `ecf89232…` |
| `nemochonk-nano-mxfp4` | `NemoChonk-Nano-95B-A7B-Preview-refusal-direction.gguf` (12,864 B; layer 25, scale 1.75, fitted on Maya-L) | `502dd874…` |

The GLM file is a control-vector GGUF from the shards' own repo (`peasantsmith/GLM-5.3-Flash-Maya-GGUF`, fitted on
Maya-S24; the lane packs Maya-M), so it is native to these shards; the NemoChonk one is likewise from its shards'
repo and fitted on this lane's own quant. The DeepSeek direction this lane family used
until 2026-11-12 (`peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF`, fitted on Maya-S while the lane packs
ISTA-DASLab IQ2_XXS - same base model and hidden size) transferred: `tools/ablate_fit.py eval` (2026-11-12,
production lane, think off) measured refusals on 104 held-out harmful prompts **99.0 % -> 3.8 %**, harmless
false refusals 0.96 % -> 0.0 %, no coherence loops or empty answers, length ratio 1.02, verdict "ok"
(notes/deepseek/v41f1017.md 20261112) - but only under thinking-off, which is why the wiring came off.

Measured cost of an ablated request (2026-11-12 interleaved 512k A/B, off vs `--ablate-default on`, warm states,
notes/maya.md 20261112): **GLM: pp free, tg -4.0 % (40 %) / -4.8 % (85 %)** (18.30 ->
17.57 and 18.57 -> 17.67 t/s) - the projection touches every residual write of every layer on the decode path,
and the cost lands only on the requests that ask for it; draft acceptance is unchanged. (The DS lane measured no
cost while it carried the alias - all pp/tg deltas inside the +-3 % spread.)

Operational notes:

- The projection covers every residual write of the main layers on every path - prompt chunks, verify windows,
  batched `--parallel` rows, both cards of a split. The draft heads only
  propose; the main layers verify, so the kept tokens are the ablated model's.
- Switching ablate on a live conversation restarts that conversation's cache (no cached prefix, restore point,
  kept conversation or shared start crosses the two settings), and an ablated conversation is never kept as a
  slot: a `:ablation` request on a conversation the plain model already holds pays a full prompt re-read.
- An upstream refit replaces the file: re-run the one curl (the pinned URL and sha256 are in
  notes/maya.md); the lane picks it up at its next restart, no image rebuild.

## Build it yourself

On a machine with Docker and ~40 GB free (the ROCm SDK, the compile and the image), e.g. fedora-tuf:

```sh
git clone --depth 1 --branch v1.2.48 https://github.com/mw00/project-maya.git maya   # next to this repo
docker build -f deploy/maya/Dockerfile \
  --build-arg BASE_IMAGE=docker.io/rocm/dev-ubuntu-24.04:7.2.1-complete \
  --build-arg ROCM_VERSION=7.2.1 \
  --build-arg LLAMA_COMMIT=3cf03257f219afbe7334045ff7c6a06ac68c627d \
  --build-arg HIP_ARCH=gfx1100 \
  --build-arg ENGINES=maya,maya-ds4,maya-qwen4moe,maya-nemochonk \
  --build-arg MAYA_REV=v1.2.48 \
  --build-arg BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  -t llm-ops-maya:local .
```

The compile runs with at most 4 jobs (`maya.py`'s own HIP heuristic: half the cores, 2-4 GB per clang). No GPU is
needed to build; the workflow's smoke tests (engine `--help`/`--version`, `ldd`, the stamp check,
`maya.py --help`) run without one. `maya.py --check` needs the GPU: `docker run … IMAGE --check --backend hip --gpu 0`.

After an upstream bump, move `MAYA_REF`/`LLAMA_COMMIT`/the table version in the workflow's `env:` as one reviewed
change, and re-run the workflow. The tag is manual-only.
