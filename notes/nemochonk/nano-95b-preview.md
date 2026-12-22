# 20261222 NemoChonk Nano 95B-A7B lane bring-up (Maya-L MXFP4, Maya 1.2.35)

Brought up the `nemochonk-nano-mxfp4` lane on `ghcr.io/hurui200320/llm-ops-maya:1.2.35-rocm-gfx1100` (the
`maya-nemochonk` engine joined the image's ENGINES on 2026-12-21, notes/maya.md 20261221; a first attempt on 1.2.33
failed on load time, "History" below). Config:
`deploy/maya/configs/nemochonk-nano-mxfp4/maya-nemochonk-mxfp4-hip.json`, llama-swap entry in
`deploy/llama-swap.config.yaml`, operations in `deploy/maya/README.md` ("The NemoChonk lane"). Scope: config
correctness and bring-up (F16 KV, 512k context, vision, `:ablation` alias); speed is not tuned.

- **Weights and layout** (`/mnt/unenc-xfs2/models/maya/nemochonk-nano-maya-l/`, on the second NVMe since
  `/mnt/unenc-xfs` is 90% full; all four files sha256-verified against the image's `tools/nemochonk/download.json`,
  `peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF` @ `111ec930…`, vision @ `f8440a01…`, ablate @
  `cd123c9a…`):
  - `NemoChonk-Nano-95B-A7B-Preview-Maya-L-MXFP4-00001-of-00002.gguf` (44,087,605,248 B, `5fe92c8e…`) and
    `…-00002-of-00002.gguf` (15,873,604,288 B, `6680ddce…`): lossless MXFP4 routed experts + BF16 dense, inline MTP.
  - `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (3,339,266,208 B, `6086fe4e…`): in-engine vision
    (`nc_vision`).
  - `NemoChonk-Nano-95B-A7B-Preview-refusal-direction.bin` (12,864 B, `502dd874…`): control-vector GGUF stored as
    `.bin` on the Hub; the setup saves it locally as `…-refusal-direction.gguf`.
  - The flat folder is fine; no renames. A second set, `nemochonk-nano-obliteratus` (OBLITERATED MXFP4 + its own
    mmproj), is staged beside it for a possible future uncensored lane (notes/TODO.md Mistral entry).
- **One-time setup** (2026-12-22, clean on 1.2.35; the stale 1.2.33 data tree and `maya-nc-setup` container were
  removed first):
  ```
  docker run … -v /mnt/unenc-xfs/maya/nemochonk-nano-mxfp4:/data \
    -v /mnt/unenc-xfs2/…/…-00001-of-00002.gguf:/data/…-00001-of-00002.gguf:ro \
    -v /mnt/unenc-xfs2/…/…-00002-of-00002.gguf:/data/…-00002-of-00002.gguf:ro \
    -v /mnt/unenc-xfs2/…/mmproj-…-BF16.gguf:/data/vision/mmproj-…-BF16.gguf:ro \
    ghcr.io/hurui200320/llm-ops-maya:1.2.35-rocm-gfx1100 \
    --setup --backend hip --yes --no-start --model nemochonk-maya-l --model-dir /data --models-dir /data \
    --gpus 0,1 --context 524288 --kv f16 --host 0.0.0.0 --port 8080
  ```
  No pack: the engine reads the shards in place. The setup extracted the Tekken tokenizer + Mistral v15 chat
  template from shard 1 into `/data/maya-nemochonk/tokenizer`, verified the mmproj against its pinned sha256,
  downloaded the pinned direction into `/data/refusal-directions/` and wrote the config (as
  `maya-nemochonk-maya-l.json` in the container layer; the repo copy is renamed
  `maya-nemochonk-mxfp4-hip.json` so the entrypoint's `maya-*-hip.json` glob finds it). `--models-dir /data` is
  load-bearing: the direction file's path is recorded in the config's `ablate.file`; with the default it would land
  in the container layer and the `:ablation` alias would silently not exist.
- **Config (ported from the setup output)**: `--serve --backend hip --model /data/…-00001-of-00002.gguf
  --max-context 524288 --kv f16 --gpus 0,1 --reserve-gb 3.0 --ram-gb 32 --drafting auto --mmproj
  /data/vision/…-BF16.gguf --ablate /data/refusal-directions/…-refusal-direction.gguf --ablate-default off`;
  env `MAYA_NC_PROFILE=/data/maya-nemochonk/nc-eprof.bin`, `MAYA_NC_SLOT_KEEP=1`,
  `MAYA_NC_SLOT_FILE=/data/maya-nemochonk/slots.ncslots`, `MAYA_NC_SLOT_FILE_MIB=16384`, `MAYA_NC_SLOT_MIB=8192`;
  sampling defaults from the model table (temp 1.0, top_p 1.0, min_p 0.005), reasoning effort high, model_name
  `nemochonk-nano-95b`.
  - `--kv f16` is pinned explicitly per the lossy-default audit: the engine's `--kv auto` stays F16 to 512K and
    switches to Q8 only past it, so the explicit pin costs nothing at 512K and keeps the KV format independent of
    the default. Engine log at load: `context 524288, kv f16 (f16) 5.62 GiB at the full context`.
  - `--reserve-gb 3.0` is the setup's own HIP value (`max(2.0, hip_reserve_mib/1024)` = 3072 MiB per card);
    `--drafting auto` is the setup default on multi-GPU HIP.
  - `--ram-gb 32` is the one deviation from the setup output (which leaves `--ram-gb auto` on discrete AMD, sizing
    the tier from `MemAvailable`, ~43 GB on this 62 GB host): explicit 32 keeps host headroom for the desktop.
- **Vision finding**: the tower is in-engine (`nc_vision` over the BF16 mmproj; no `maya-vision`, no
  `VISION_FOOTPRINT_MB`, no `DS4_VISION_TOKENS`), and the mmproj itself caps pictures at **1540 px**
  (`nemochonk.vision_encoder.max_image_size = 1540`; patch 14 x merge 2 = 28 px/token; 30L ViT h=2048 heads=16
  ff=6144, 3.11 GiB, on-demand GPU 0, 0 MiB resident between pictures). The engine has no flag to raise the cap
  (only `--mmproj`, `--vision-threads`, `--vision-cpu`), so there is no vision budget knob to set: the model's
  default is the ceiling. Measured: a 3840x2160 picture is resized to 1540x868 (`1705 rows of 3072`, 6.0 s GPU
  encode; 1766 prompt_tokens including template tokens), logged as `the vision tower reads a picture of 3840 x
  2160 pixels (1540 x 868 after the resize)`. This matches the notes/TODO.md Mistral entry's model-config note.
- **Engine log at load (1.2.35)**: `nemochonk, 40 blocks (32 GDP, 8 sparse-MQA), 4 dense / 28 MoE / 8 none, 512
  experts top-10, vocabulary 262144, trained context 1048576, MTP block built into model`; layer split
  `GPU0:18L/23.7GiB GPU1:22L/29.0GiB +MTP [experts: 7935 VRAM, 6401 RAM (CPU 16T/1N avxvnni-i8), 0 SSD]; ready in
  21.02 s` - all 14336 experts resident across VRAM and the RAM tier, none on SSD. The 1.2.35 backend's O_DIRECT
  chunked uploads (`upload_h2d_chunked`/`tiers::DirectFile`) replaced the 1.2.33 mmap page-fault load path.
  Refusal direction: `ablate:0-39 from /data/refusal-directions/…-refusal-direction.gguf, scale 1.75; INFO
  ablate=1 ablate_default=0 (only a request with ablate=1)`. Slots line: `MAYA_NC_SLOT_KEEP=1 MAYA_NC_SLOT_CAP=4
  MAYA_NC_SLOT_MIN=1024 MAYA_NC_SLOT_MIB=8192 MAYA_NC_SLOT_FILE=… MAYA_NC_SLOT_FILE_MIB=16384 (state_io=1)`.
- **Verification through llama-swap (2026-12-22)**:
  - First load via llama-swap: trigger 13:05:44 -> first response 13:06:09 (~25 s total; engine ready 21.02 s).
    Host during/after load: 30.1 GB used, 34.0 GB available, 4.7 GB baseline swap (flat); VRAM 23.54 + 23.70 GB
    of 25.76 GB used.
  - `gate.py` (MODEL re-pointed at the lane): **6/6** (chat, tool call `get_weather/Paris`, reasoning none,
    primes, code, 420x420 vision); `gate4k.py`: PASS (red/blue correct, 1766 prompt tokens). Short-answer probes
    decoded at ~55-94 tok/s; the 4K prompt read at 246.8 tok/s. No ladder run (speed not a goal).
  - `/health`: `max_context` 524288, `images` true, `ablate` available true / default false. `:ablation` alias is
    listed in llama-swap `/v1/models` aliases; a `:ablation` request restarted the conversation cache as the
    design requires (plain 28 reused -> alias 0 reused -> plain 28 reused).
  - Clean stop (llama-swap unload): wrote `maya-nemochonk/slots.ncslots` (127,012,167 B) and `nc-eprof.bin`
    (167,956 B); the next start logged `slots: read 1 conversation from /data/maya-nemochonk/slots.ncslots` and
    `took back a conversation of 30 tokens (3 restore points)`, ready in 21.31 s.
- **History - the 1.2.33 attempt**: on `1.2.33-rocm-gfx1100` the load never became healthy within 600 s. The
  normal RAM-tier arm (plain anon expert copies, not pinned) thrashed under the host's `vm.swappiness` 60/30: the
  kernel swapped the anon tier into zram while keeping the mmap'd GGUF pages; with runtime `vm.swappiness=0` the
  swap growth stopped but the cold load still crawled through mmap page-fault reads (~50-110 MB/s, still loading
  at 19 min). The `MAYA_NC_MMAP_EXPERTS=1` arm (zero-copy OS-cached mmap residency, 0 RAM experts) loaded in ~7 s
  warm but failed the 4K picture gate and decoded at a few tok/s. The earlier session stopped there (repo changes
  stayed in a git stash; data tree and setup container were the leftovers cleaned up on 2026-12-22). On 1.2.35 the
  same config with `--ram-gb 32` loads in 21 s cold-ish with swap flat and passes every gate.
- **Open items**: ablation quality eval on this lane (notes/TODO.md: "test if ablation is good enough", thinking-on
  refusal behavior); the staged OBLITERATED set as the uncensored alternative; speed tuning later (no ladder);
  re-check `--ram-gb 32` vs auto if host memory pressure changes (the `MAYA_NC_MMAP_EXPERTS=1` arm remains the
  fallback).
