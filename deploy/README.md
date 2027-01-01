# Deploy

Running on fedora-tuf, which has two AMD 7900XTX.

```
/mnt/unenc-xfs/llama-swap -config /mnt/unenc-xfs/llm-ops/deploy/llama-swap.config.yaml -watch-config
```

+ No API key anywhere: `apiKeys` is `[]` (home LAN, single user — see "Security"). The Strata lane
  is keyless too: the fork [strata/entrypoint-local.sh](strata/entrypoint-local.sh) passes
  `--no-api-key`, the container runs on the default Docker bridge, and only
  `127.0.0.1:${PORT}` is published on the host, where llama-swap proxies; the LAN reaches Strata
  only through llama-swap.
+ `/mnt/unenc-xfs/models`: copy the archive/LLM content from NAS
+ `/mnt/unenc-xfs2/models`: model files on the second NVMe (added 2026-12-22, since `/mnt/unenc-xfs` is 90% full):
  the NemoChonk Nano shards live at `maya/nemochonk-nano-maya-l/`; the Maya lane data trees stay on
  `/mnt/unenc-xfs/maya`
+ `/mnt/unenc-xfs/llm-ops`: git clone of this repo

The Strata deployment (second backend, running `ghcr.io/hurui200320/llm-ops-strata:0.2.28-rocm-gfx110x` built by [.github/workflows/strata-image.yml](../.github/workflows/strata-image.yml) with the signed-feed Qwen engine) is documented in [strata/README.md](strata/README.md).

The Maya deployment (GLM-5.3-Flash, DeepSeek-V4.1-Flash and NemoChonk Nano 95B-A7B on gfx1100, running `ghcr.io/hurui200320/llm-ops-maya:1.2.48-rocm-gfx1100`; the NemoChonk lane stays on `1.2.45-rocm-gfx1100` until the upstream 1.2.48 planner fix, see [maya/README.md](maya/README.md) and `notes/maya.md` 20261231; built by [.github/workflows/maya-image.yml](../.github/workflows/maya-image.yml)) is documented in [maya/README.md](maya/README.md).

To download llama-swap (download to /mnt/unenc-xfs/llama-swap):

```
curl -sL https://api.github.com/repos/mostlygeek/llama-swap/releases/latest | jq -r '.assets[] | select(.name | test("linux_amd64")).browser_download_url' | xargs curl -sL | tar xz -C /mnt/unenc-xfs/ llama-swap
chmod +x /mnt/unenc-xfs/llama-swap
```

The llama.cpp lanes pin `ghcr.io/ggml-org/llama.cpp:full-rocm-b12973` (digest
`sha256:e943df16c9eb174a3f8178d361c979e9a9a7435df949a17551f47a80deba9c28`). Upstream
publishes a per-build tag matching each digest; to update, pull the new build tag,
record its digest, and update the pin in `llama-swap.config.yaml`:

```
docker pull ghcr.io/ggml-org/llama.cpp:full-rocm-b<build>
```

Note that llamacpp's docker image is not the latest, it will build docker image on fixed interval.
If the pinned image does not work, build our own image:

```bash
docker build \
  -f .devops/rocm.Dockerfile \
  --target full \
  --build-arg BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  --build-arg APP_VERSION="$(git describe --tags --always)" \
  --build-arg APP_REVISION="$(git rev-parse HEAD)" \
  --progress=plain \
  -t ghcr.io/ggml-org/llama.cpp:full-rocm-b12973 .
```

### Cache budgets

| Model family | Context per slot | Slots | Checkpoints per slot | Saved-prompt RAM limit |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 26B | 262144 | 2 | 20 | 26624 MiB |
| Gemma 4 31B QAT | 262144 | 1 | 16 | 26624 MiB |

The llama.cpp Gemma lanes run with one 26624 MiB (26 GiB)
saved-prompt budget inside each 32 GiB container, leaving about 6 GiB for
checkpoints, load staging and process overhead. The budget is an LRU ceiling, not
an allocation: states above it are rejected (logged as "exceeds cache size
limit") and re-prefill on return. It was lowered from 40960 MiB (40 GiB), then
from an intermediate 28672 MiB (28 GiB), after multi-conversation sweeps filled
the container cap and thrashed (notes/llamacpp.md 20261204); a full-length
conversation's saved state now trims earlier, so older-history edits can require
more re-prefill. See the corresponding model notes for measured sizes, latency
and the tradeoff.

## Memory and cache tuning

The host has 64 GB of RAM. The serving containers have a hard 32 GiB RAM cap
plus up to 32 GiB of swap: `--memory-swap` is the *combined* RAM+swap cap, so
`--memory 32g --memory-swap 64g` allows 32 GiB of swap. This is host memory,
not the two GPUs' VRAM. The cap does not make llama-server automatically
shrink its caches: excessive anonymous allocations can still cause a container
OOM kill. Model loading and charged file cache also count toward the RAM cap,
so check the cgroup peak, not just process RSS.

The host keeps a two-tier swap area; the kernel fills it by priority:

| Device | Size | Algorithm | Priority | Role |
| --- | ---: | --- | ---: | --- |
| `/dev/zram0` | 48 GiB | zstd | 100 | First stop: swapped pages compressed in host RAM |
| `/mnt/unenc-xfs2/swapfile` | 24 GiB | — | −1 | Cold overflow: disk I/O instead of OOM under a host-wide squeeze |

zram's compressed data still costs host RAM (~1.5–2.5:1 for F16-ish KV), so it
is not free headroom: `zramctl` DATA/COMPR show the live size and the achieved
ratio, and `swapon --show` / `free -h` show what each area actually holds. The
zram area is sized by the `/etc/systemd/zram-generator.conf` override (the
package default in `/usr/lib` is smaller and uses lzo-rle); the swapfile
persists across reboots via its `/etc/fstab` entry (`defaults,pri=-1`).

The swapfile sits on its own NVMe (`nvme1n1`, plain xfs mounted at
`/mnt/unenc-xfs2`), so swap I/O is isolated from the root disk and the
`unenc-xfs` model disk, and the swap unit is ordered after that mount
automatically. Create with `fallocate -l 24G`, `chmod 600`, `mkswap`,
`swapon`; xfs needs no extra flags.

In the serving containers the active conversation's KV is hot — touched every
decode step — and should stay in RAM; what belongs in swap is the *idle*
conversation's saved-prompt state (the `--cache-ram` pool), touched only on
restore. A swap restore costs a sequential read of the saved state (seconds)
instead of a full re-prefill (minutes). The bad layout is active KV itself
being swapped: `memory.swap.current` climbs *during decode* and tg collapses.
Mitigations, in order: lower `--cache-ram`, enlarge zram, lower `vm.swappiness`
host-wide (60 → 30; affects dev containers too).

For the cgroup-v2 counters, find the container's init PID with
`docker inspect --format '{{.State.Pid}}' <model>`, read its `/proc/<pid>/cgroup`,
and inspect that directory under `/sys/fs/cgroup`. Useful counters are
`memory.current`, `memory.peak`, `memory.stat` (especially `anon` and `file`),
`memory.swap.current`, and `memory.events`. An increasing `max` counter may mean
file-cache reclaim; check `oom` and `oom_kill` separately. `docker stats` alone
does not show the complete cgroup-memory breakdown.

`--cache-ram` only limits saved prompt states. Active context checkpoints have
a separate **per-slot** count limit and can include draft-model state. Minimum
checkpoint spacing is not a promise to create periodic checkpoints across the
entire context. Changing checkpoint counts does not change the context window,
but can make edits to older conversation history require more re-prefill.

Keep both target and draft K/V caches at their original F16 precision. Do not
trade coding or agentic-loop reliability for KV-cache quantization. Changes to
host-side caches should be checked with repeated turns, recent-history edits,
and every private slot populated, in addition to the cold-prefill speed test.

Raw synthetic tuning results belong in the gitignored `bench/results/` tree;
dated findings belong in the corresponding model notes. Never record real
conversation prompts or responses in this public repository.

## Model startup

The commands disable automatic fitting with `--fit off`: context, GPU placement,
batch sizes and slots are already set explicitly. Inference warmup remains enabled.

All models use `--load-mode dio` for faster cold loads and rotation across the
collection. Unlike `mmap`, direct I/O bypasses the page cache for most weight
reads, so even a previously cached model must be read again. `mmap` remains an
alternative if usage changes to a small frequently revisited subset whose
weights stay fully cached in RAM.

The Docker named volume `llm-ops-comgr-cache` preserves ROCm compilation results
under `/root/.cache/comgr` when serving containers are removed. Docker creates it
automatically. This is a compiler cache, not a model-weight or conversation cache.
Its pruning policy targets 256 MiB and checks at most once per hour; it is not a
hard disk quota. Compiler/version inputs participate in cache keys, so a new
image can compile fresh entries without discarding the old ones first.

Set `AMD_COMGR_CACHE_DIR` explicitly, and use only a policy verified by the runtime.
The tested COMGR build rejects `prune_expiration` despite examples in AMD's docs;
an invalid policy silently disables caching at normal log verbosity. Check for
`llvmcache-*` files in the mounted directory when validating a new image.

Measurements and loading-mode comparisons are recorded in
[notes/model-loading.md](../notes/model-loading.md).

## Security

This config and deployment setup is meant to be used in LAN, more specifically, my home LAN.

So it's wide open with no API keys configured, as I am the only living human in my house.
And I know I will be the only user.
