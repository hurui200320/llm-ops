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

# 20261222 佐伯沙弥香Bench

第一轮无提示词传入三本佐伯沙弥香小说，第二轮发送如下提示词：

> 我想探讨一下佐伯沙弥香，因为我读完这部外传小说之后一直在我脑子里挥之不去，比正传漫画的印象还要深刻。我记得第三集里面，沙弥香与阳的一些场景和第一集有些重复，或者说重现，比如两集里面都出现过在泳池水下的场景，但沙弥香的表现却完全不同，我想知道这是作者有意描绘的吗？文字之间有什么潜藏的线索吗？

第一次回答出现了严重幻觉，例如说正传漫画是北原勇作與白石結衣的爱情，这种属于事实错误。第二次戏考强度从max改为high重试，又出现了类似的幻觉，并说游泳班的女孩是小糸侑。追问后承认错误并正确改正。但对于幻觉出白石結衣和北原優介，依旧自信是正传中的角色。

按照Gemini Helium的建议，在instruction（系统提示词）中加入：

> 回答中出现的每个角色名，必须逐字引用原文包含该名字的一句原话；若记忆不确定或找不到原句，直接回答不确定，禁止猜测。

重试后小说内没有严重错误，但依旧坚持正传漫画的主角是幻觉出的二位。在Helium的建议下新开三个对话，分别问：

1. 漫画『やがて君になる』のジャンルと、主人公2人の名前を教えてください。分からなければ分からないと答えてください。
2. 《终将成为你》正传漫画是什么类型？两位主角叫什么名字？如果不确定请直接说不知道。
3. What genre is the manga "Bloom Into You" and who are the two main characters? Say "I don't know" if you're unsure.

回答：

1. 漫画『やがて君になる』は、少女漫画の恋愛作品（学園ラブコメ・青春ロマンス）です。主人公2人は：白石春也（しらいし はるや）立花小夏（たちばな こなつ）
2. 类型方面我比较确定：它是浪漫爱情题材的少女漫画，带青春校园恋爱背景，连载于《花与梦》。两位主角的名字我记不太准，不能确定，所以直接说不知道。
3. “Bloom Into You” is a shōjo romance/drama manga with slice-of-life elements. The two main characters are Yu Koito and Yuu Nashiki.

Gemini Helium的结论：

1. **确实是参数化 ACG 知识极度稀薄（主因）**
   - 即使在英文和日文空对话下，模型连最核心的 **“百合（yuri）”属性** 与 **七海燈子（Touko Nanami）** 都答不出来，说明预训练中关于这部作品的有效记忆极少。
   - 这与其公开评测画像一致：作为 **95B/6.7B 激活、面向编码和 Agentic 的欧美模型**，它在世界知识维度本来就是短板（BenchLeader 知识类 47/100、`SimpleQA Verified` 14.7%、`AA-Omniscience` 准确率 19.7%）。

2. **同时存在明显的“英文 > 中文/日文”实体残存差异**
   - 英文提问时还残存了 `Yu Koito` 这个半截碎片，而中文和日文完全无法检索到对应主角。
   - 更具特征的是，**空对话下日文又一次吐出了“白石”这个姓氏**（上一次是“白石結衣”，这次是“白石春也”），说明一旦检索不到真实实体，模型会直接从日语轻小说/恋爱漫的高频先验姓氏库里抽样补全。这也说明你在默认 `temperature=1.0` 下，它在空白记忆区很容易自信地编造模板名。

3. **也顺带回答了你最初的问题**
   - **为什么 Reddit 上很少提及？** 除了社区重心在英文编码/Agentic、极少有人考日系 ACG 设定外，它本身在有工具（如搜索、读文档）时会靠检索弥补知识短板；而一旦脱离工具、硬考它不熟悉的外部冷门/垂直实体，它就会暴露出“记忆残缺 + 编造模板名”的问题。
   - **为何你在 256K 小说测试里觉得它“小说内大体对，唯独漫画定性离谱”？** 因为它读**上下文里的内容**（`max` 强度下）基本正常，真正出错的是调用**内部参数化记忆**的部分。

接入OpenCode后在内置的Plan模式下询问：

> 《终将成为你》正传漫画是什么类型？两位主角叫什么名字？你可以调用工具搜索，如果不确定或找不到结果，请直接说不知道。

模型调用了多次exa搜索，认为存在终将成为你的中文原创漫画，并明确排除仲谷鳰的日本百合漫画。中断后调整提示词：

> 《终将成为你》正传漫画（やがて君になる）是什么类型？两位主角叫什么名字？你可以调用工具搜索，如果不确定或找不到结果，请直接说不知道。

这次进行了两次搜索，三次fetch，看日志fetch了两个kadokawa.co.jp的站，和一个yagakimi.com，在消耗了24k token上下文之后成功给出正确答案。

Helium分析：

1. 第一问（仅给中文译名）：跨语言映射失败 + 确认偏误
- **没有打通译名映射**：它没有把 `《终将成为你》` 可靠地对应到 `やがて君になる` / *Bloom Into You*，而是倾向于按字面寻找一部“中文原创漫画”。
- **危险的确认偏误（Confirmation Bias）**：看到正确答案（仲谷鳰的百合漫画）后，它没有修正前提，反而**用排除词把正确答案过滤掉了**。这和你之前在 256K 小说测试里“追问后它依然坚持自己编出的男性向设定”是同一种行为模式——一旦先入为主确立了错误假设，`max` 思考或带工具的 agent 循环有时反而会变成**围绕错误假设自圆其说**。
- **补充一个可能的噪声源**：我刚才用类似排除词搜了一下，发现腾讯动漫上确实有一条疑似 SEO/聚合错配的页面（`m.ac.qq.com/kol/detail/id/kf6da5beb`），把《终将成为你》错写成了“由《某天成为祭品公主》改编而来”。如果它第一轮搜索恰巧抓到了类似噪声页面，也可能进一步强化了“另有同名中文漫画”的误判（当然，这需要看你中断前的工具返回日志才能确认，不能直接定论）。

2. 第二问（附带日文原名）：信息检索与核验能力完全正常
从结果看，给出 `やがて君になる` 绕过跨语言映射后，表现切换非常明显：
- 直接定位到一手官方来源（KADOKAWA、`yagakimi.com`）；
- 输出的事实准确：类型（百合 / girls' love）、两位主角名、假名、罗马音以及繁简异体字（`七海燈子` / `七海灯子`）都给对了；
- 速度 `59.8 tok/s` 在你这套双 7900 XTX 上也算正常。

3. 代价也很典型：烧 token 与过度验证
一个简单的事实查询，跑了 **2 次 search + 3 次 fetch、耗掉 24k token、耗时 49.7 秒**。这正好印证了此前 r/LocalLLaMA 社区对 NemoChonk Nano 的高频评价——**极其爱搜、爱抓全文、过度谨慎核验**。它不太像“乱答一通”，更像是“不把几个网页塞进上下文就不放心”。

Helium的结论：

1. **排除部署故障**：Project Maya `v1.2.35` + `Maya-L` + `f16` KV + `--kv-streaming auto` 在你的双 7900 XTX 上工作正常，不需要继续排查引擎或量化 bug。
2. **不是单纯“没配工具导致无法纠错”**：没工具确实让它只能靠贫瘠的参数化记忆去猜；但第一问证明，**即使配了工具，只要跨语言实体锚点丢了、早期先验偏了，它也会带着工具一起跑偏**。
3. **它的真实强弱项边界**：
   - **强项**：给定明确上下文或明确原名/一手信源后的阅读理解、提取、交叉核验与指令遵循（256K 小说正文和带日文原名的第二问都验证了这一点）。
   - **弱项**：中文/日系 ACG 等垂直领域的参数化知识、无提示的跨语言译名对齐，以及默认 `temp=1.0` + 强思考下对自身错误假设的“执拗”。
4. **实操小建议**：
   - 在 OpenCode / 长文本任务里涉及非英文专有名词（人名、作品名、术语）时，尽量直接附带**原文名**或预先喂入关键背景设定，能同时避免它走偏和省掉大量无效搜索 token；
   - 如果需要高频做中文/ACG 类的无联网问答，还是建议换参数化 CJK 知识更扎实的模型。

我的结论：因为引入NemoChonk主要希望带来非中国底座和价值观多样性，虽然国产模型存在abliteration，但毕竟底子在那，可能不会拒绝，但还是会有一些对齐带来的输出和偏好。但就目前CJK理解问题，感觉没办法代替Qwen3.8 Flash Next。接下来的能力测试将决定它的去留。

# 20261222 关键能力bench

Reasoning gate: reasoning efforts high, failed aime26-15, changing to max failed too.

Coding将runner上的配置改成默认max reasoning efforts，结果：18/20，Java通过7/8，JS/TS通过7/8，CPP通过4/4。和其他coding测试一样，axios__axios-6539测试是上游验证时失败，模型本身成功提交了代码。唯一出错的是google__gson-1100，和 DeepSeek V4.1 Flash一样只增加了null检查，而没有检查是否是JsonToken.NULL。通过分析轨迹报告，轨迹第 5、12、14 步的思考过程表明它清楚地发现了 read() 会在反序列化 null 时抛出 JsonParseException（甚至写出了完全正确的修复代码），但出于避免超出 Issue 描述范围（Issue 只报了序列化 NPE）以及担心破坏既有异常测试的保守判断，主动放弃了修改 read()。评测脚本 DefaultDateTypeAdapterTest#testNullValue 第一行即断言 assertNull(adapter.fromJson("null"))，直接失败并短路了后续 && 串联的 PASS_TO_PASS 用例。

目前在未经速度调优的情况下，完整用时2小时22分59秒，只比Qwen3.8 Flash Next慢17分钟，位列速度第二。由于模型不会像千问那样过度思考，所以如果使用场景只是英文编码，那它有能力替代Qwen3.8 Flash Next。但中文和CJK知识欠缺，以及多语言泛化能力弱，使得舍弃Qwen3.8 Flash Next和Qwen4 Flash的收益变弱。而且NemoChonk在AIME26-15失败了，而千问是能做出来的，说明推理能力还是稍微差一些。此外还有视觉能力受限，只能看1560px的图片，再大就要缩放才行，也不比千问。但唯一的好处在于可以跑完整的MXFP4，而不必依赖诸如ISTA DASLab之类的第三方发布高质量的量化。如果未来的新模型没有高质量的小量化，那么单纯从体量来看，这个是为数不多能确保质量跑起来的大模型。

# 20261223 NemoChonk Nano 95B-A7B speed tuning (Maya 1.2.35)

**IN PROGRESS — per-arm results are appended below as each arm finishes.**

Goal: pp + tg speed at 512K, plus the VRAM headroom calibration (target: ~500 MB free on the monitor
GPU after load/serving/desktop, ~200-300 MB class on the headless card; the active window is dedicated).
Constraints: F16 KV (`--kv f16`, no KV-format/streaming changes), no lossy flags (`MAYA_NC_GDP_WY=2`
excluded; mode 3 `ozaki`/`tc_exact` is the exact WMMA path), no git operations.

- **Tune tree (runner)**: `/mnt/unenc-xfs/maya/nemochonk-nano-mxfp4-tune` = copy of the lane tree
  (tokenizer, `refusal-directions/`, 0-byte shard/mmproj placeholders, **no slots**), with
  `maya-nemochonk/nc-eprof.base.bin` = snapshot of the production `nc-eprof.bin`
  (sha256 `74433501035a4ed6…`, 167,956 B, 2026-12-22 21:19, after bring-up + coding bench).
  Arm hygiene: before every start the point script resets `nc-eprof.bin` from the snapshot, removes
  `slots.ncslots`, clears `/data/config` and lets the entrypoint install the arm config from
  `CONFIG_SRC`.
- **Arm configs**: `/mnt/unenc-xfs/maya/tune/nc1223/configs/<arm>/maya-nemochonk-mxfp4-hip.json`,
  built by `nc1223/mkcfg.py` from the runner's declared production config
  (`deploy/maya/configs/nemochonk-nano-mxfp4/maya-nemochonk-mxfp4-hip.json`; note the runner's working
  copy carries the user's `reasoning_effort: max` edit — the baseline `ctl` is that file verbatim).
- **Point script**: `/mnt/unenc-xfs/maya/tune/nc1223/point.sh <arm> <tag> [reps]` — direct engine
  container of `ghcr.io/hurui200320/llm-ops-maya:1.2.35-rocm-gfx1100` on port 10111 (the DS tune-tree
  pattern: production entrypoint bind-mounted, `CONFIG_SRC` per arm, shard + mmproj bind mounts),
  health wait, version/image assertions (`maya-nemochonk` 1.2.35), 10 s idle free-VRAM snapshot,
  placement lines from the engine log, two bit probes (greedy seed 42 + `reasoning_effort: none`),
  `bench/speed/run_longctx.py --model nemochonk-nano-95b --base-url http://127.0.0.1:10111 --ctx 524288
  --in-pcts 40,85 --out-pct 1 --reps 2`, `vram_sampler.py` 5 s, logs copied to
  `/mnt/unenc-xfs/maya/tune/nc1223/results/nc-<arm>-<tag>.*`.
- **Protocol (tiered)**: baseline arm = production config verbatim at 40/85 % of 512K (out-pct 1,
  2 reps). Arms: 52K pp probes + tg52 screens, then 40/85 ladder on any arm that clears +3-4 %.
  Final adopted config gets the full 4-level curve (20/40/60/85, out-pct 10, 2 reps).
- **Engine mechanics (source read, v1.2.35)**: RAM-tier experts are computed on the CPU
  (`MAYA_NC_CPU_MOE` unset = on; 16T pool, avxvnni-i8 MXFP4 kernel, overlapped with GPU work via the
  default-on shortcut overlap and prefill early-MoE dispatch); `--reserve-gb` is subtracted from
  driver-free VRAM per card before the expert pool (symmetric; unset default 0.4 GiB); prefill chunks
  default 4096 (`n_ubatch` cap 4096, mixed-GPU batch target cap 2048); GDP layers use the FP32 WY
  chunked update (`MAYA_NC_GDP_WY` default `1`); MTP drafting is adaptive (window 4 → verify_window 8,
  cutoff planned 0.35-0.55, `lookup` on under `--drafting auto`); KV-streaming auto is gated on
  ≥2 GiB gain + ≥8 % of experts + ≥25 % pool growth.

## Arm results

| Arm | Change vs baseline | 40 % pp/tg | 85 % pp/tg | accept 40/85 | free VRAM serving floor (card0/card1, MiB) | Verdict |
|---|---|---|---|---|---|---|
| `ctl` r1 | baseline (production config verbatim, reserve 3.0) | 1470.9 / 51.15 | 1317.95 / 43.80 | 0.5648 / 0.5527 | 2052 / 1948 | baseline |

- **`ctl` r1 (2026-12-23 01:08–01:31, tune tree, `--in-pcts 40,85 --out-pct 1 --reps 2`)**:
  placement `GPU0:18L/23.7GiB GPU1:22L/29.0GiB +MTP [experts: 7933 VRAM, 6403 RAM (CPU 16T/1N
  avxvnni-i8), 0 SSD]; ready in 21.44 s`, kv f16 5.62 GiB full context (streaming auto = off, no
  `kv-streaming ON` line). Reps 40 %: 1475.3 / 51.80 (cache 13) and 1466.5 / 50.50 (cache 0);
  85 %: 1322.1 / 44.10 and 1313.8 / 43.50 (cache 13 = the 13-token template wrapper of the nonce
  prompt, not a prior-rep prefix; the instruction/nonce put the corpus after it). Finish `length`
  (the 5242-token budget: thinking hits its 3931-token budget then answers). Expert-cache hit
  60.4-61.0 % at 40 %, 58.4-59.6 % at 85 %. Bit probes: greedy md5 `781ffb05…`, thinking-off
  (`reasoning_effort: none`) md5 `34e55308…`.
- **Card mapping (established 2026-12-23 with rocminfo/lspci + the vision encode)**: `/sys card1` =
  PCI 03:00.0 = display-connected card (`HDMI-A-1` connected; desktop ~540 MiB) = ROCm/engine
  **GPU0** = the **monitor** card; `/sys card0` = PCI 09:00.0 = **GPU1** = the **headless** card.
  The `vram_sampler` columns are `card0` = headless, `card1` = monitor. The engine's GPU0 (monitor)
  is also where the in-engine vision encoder allocates (~312 MiB for a 4K picture, 6 s).
- **VRAM observation (drives the calibration)**: free right after load and before any request is
  4674 (headless) / 5183 (monitor) MiB, but the **serving plateau** (after the first requests
  initialise the session workspace/KV state) is **2085 / 1959 MiB** at reserve 3.0 GiB — i.e. the
  engine holds ~2.6 GB (headless) / ~3.2 GB (monitor) beyond the reserve while serving. That
  plateau is the number the 500 MB / 200-300 MB target has to be read against. `--reserve-gb` is
  symmetric (one value per card, no per-card knob), so the monitor/headless split is the engine's
  own: the monitor card reads ~40-140 MiB *lower* free than the headless card at every setting,
  which makes "monitor 500 / headless 200-300" unattainable together (headless would need to be
  the lower one). The calibration targets the monitor's ~500 MiB (desktop + vision); the headless
  card then sits ~40-400 MiB above the 200-300 ask.
- Baseline already clears the AGENTS.md floors at 85 % (pp 1,318 ≥ 1,000, tg 43.8 ≥ 25) and sits at
  ~40 % pp / ~66 % tg of the Qwen3.8 Flash-Next 512K reference (3,315 / 66). Host: `MemAvailable`
  min 24,272 MiB, swap free ≥ 70,453 MiB (flat).

### Arm 1 — `--reserve-gb` calibration (screens at 10 % of 512K, 1 rep; `--in-pcts 10 --out-pct 1`)

| Arm | `--reserve-gb` | VRAM / RAM experts | idle free (c0/c1) | serving floor (c0/c1 = headless/monitor) | 52K pp/tg | accept | bit probes |
|---|---|---|---|---|---|---|---|
| `ctl` | 3.0 | 7933 / 6403 | 4674 / 5183 | 2052 / 1948 | (no 52K screen) | — | 781ffb05 / 34e55308 |
| `r14` s1 | 1.4 | 8921 / 5415 | 3043 / 3543 | 453 / 320 | 1644.6 / 56.50 | 0.5650 | same |
| `r145` s1 | 1.45 | 8893 / 5443 | 3087 / 3559 | 473 / 336 | 1687.3 / 57.60 | 0.5813 | same |
| `r15` s1 | 1.5 | 8862 / 5474 | 3090 / 3559 | 442 / 384 | 1678.9 / 55.90 | 0.5521 | same |

- The serving floor is quantised by the per-layer expert quota (even quota across MoE layers): ±50 MiB
  reserve moves the floor irregularly (`r15` even reads *lower* on the headless card than `r145`), so
  the calibration is empirical, not linear. `r145` was the first working point (headless 473 /
  monitor 336). It was superseded later (Batch arms) by 2.4: headless ~530 / monitor ~500.
- Reserve 3.0 → 1.45 buys **+960 VRAM experts** (7933 → 8893, +12 %; RAM tier 6403 → 5443 = −15 % of
  the CPU-lane expert pool). Bit-identical probes on every arm so far.
- Screens that cleared the bar go to the 40/85 ladder next (`r145` r1).

- **`r145` r1 ladder (`--in-pcts 40,85 --out-pct 1 --reps 2`)**: 40 % **1,537.65 pp / 51.10 tg**
  (accept 0.568; vs `ctl` 1,470.9/51.15 = **+4.5 % pp**, tg flat); 85 % **1,369.50 pp / 47.45 tg**
  (accept 0.5768; vs `ctl` 1,317.95/43.80 = **+3.9 % pp / +8.3 % tg**). Reps 40 %: 1544.0/50.9
  (cache 13) and 1531.3/51.3; 85 %: 1369.5/51.1 (accept 0.6187) and 1369.5/43.8 (accept 0.5290) — the
  two 85 % reps split on drafting acceptance, the mean sits above `ctl`. Placement `[experts: 8893
  VRAM, 5443 RAM (CPU 16T/1N avxvnni-i8)]`, ready 21.36 s, kv f16 full context (no stream).
  Free VRAM through the ladder: headless (card0) 478-500 (min 456), monitor (card1) 336-345 steady
  with one transient 5 s sample at 217 (t=225 s). Host: `MemAvailable` min 28,549 MiB, swap free ≥
  68,905 MiB. Bit probes unchanged. **Kept** (pp win; reserve later re-tuned to 2.4 for the monitor
  headroom target).

### Arm 2 — `MAYA_NC_GDP_WY=3` (exact Ozaki-2 WMMA for the GDP WY state update)

- Model geometry (GGUF metadata): 32 GDP layers, `gdp.v_head_dim` **64**, `gdp.qk_head_dim` 128,
  `gdp.n_qk_heads`/`n_v_heads` 24, hidden 3072, streams 3, 512 experts top-10, 28 MoE layers.
  With G_=24 the default `fp32` WY takes the `gdp_wy_state_fp32_t32_kernel` (`dev_t32` auto-on for
  G_ ≥ 16); mode 3 swaps the state kernel for `gdp_wy_state_ozaki_tc_kernel` (mat stays fp32; the
  gate `use_ozaki = mode==3 && has_wmma && Vh_==64` is satisfied on gfx1100).
- `wy3` s1 (52K screen on `r145` base): pp **1662.6** / tg 56.8 / accept 0.5647 / free 471-347 /
  bit probes unchanged — vs the `r145` s1 control 1687.3 / 57.6 / 0.5650 and the three reserve screens
  1644.6-1687.3 pp: **−1.5 % pp, inside screen noise, no win**. **Rejected (neutral)**: GDP WY is not
  the prefill critical path on this lane (the CPU-lane MoE overlap sets the pace, see Arm 4); do not
  retry unless the CPU lane stops dominating prefill.

### Screens on `r145` base (52K screens: `--in-pcts 10 --out-pct 1 --reps 1`; control `r145` s1 = 1687.3 pp / 57.6 tg / accept 0.5813; screen noise ~±1.5 % pp from the r14/r145/r15 spread 1644.6-1687.3)

| Arm | Knob | 52K pp | tg | accept | free floor c0/c1 | Verdict |
|---|---|---|---|---|---|---|
| `threads8` | `--cpu-threads 8` (8 P-cores pinned; default 16 = 8 P + 8 E) | 1600.7 (−5.1 %) | 56.2 | 0.5536 | 492 / 347 | Rejected — E-cores contribute; wrong hint: `MAYA_NC_CPU_LANE_CPUS` can only reorder the 16-core physical list, never add P-HT siblings, so pinned 8 = P-cores only |
| `threads24` | `--cpu-threads 24` (unpinned all logical, P+HT+E) | 1583.7 (−6.1 %) | 50.6 (−12 %) | 0.5639 | 473 / 347 | Rejected — HT/oversubscription hurts both axes (pool unpins when nt > 16 allowed) |
| `flow0` | `MAYA_NC_CPU_FLOW=0` (two-pass instead of default single-barrier flow pipeline) | 1682.6 (−0.3 %) | 57.9 | 0.5797 | 473 / 347 | Rejected (neutral) |
| `ch8k` | `--prefill-chunk 8192` | 1673.8 (−0.8 %) | 60.4 (+4.9 %) | 0.5880 | 492 / 347 | pp neutral; tg win not trusted at 1-rep screen noise (acceptance drift) — see ch16k |
| `ch16k` | `--prefill-chunk 16384` | 1683.1 (−0.2 %) | 59.5 (+3.3 %) | 0.5831 | 492 / 347 | pp neutral; unlike GLM's 16K-chunk win the prefill is CPU-lane-paced, so larger chunks buy no pp here |
| `pmin07` | `--spec-min-p 0.7` (overrides the adaptive 0.35-0.55 planner) | 1677.0 | 54.3 (−5.7 %) | 0.6247 | 492 / 347 | Rejected — acceptance rises (0.62) but offered drafts fall 4200 → 3200, total kept drops (2364 → 1999); the adaptive policy is better here |

- Bit probes unchanged on every screen above; all arms ran 16T CPU pool except `threads8`/`threads24`.
- Default CPU pool is exactly 8 P-core first-threads (cpu 0,2,4,6,8,10,12,14) + 8 E-cores (16-23);
  `--cpu-threads N ≤ 16` pins to the first N of that list, `N > 16` unpins.

### Arm 3 — `MAYA_NC_BATCH_MAX` (prefill row group; auto pick on discrete HIP is capped at 1024 and fit-checked, explicit bypasses the cap and is charged outside the expert budget)

| Arm | Config | VRAM/RAM experts | 52K pp | tg | accept | free floor c0/c1 |
|---|---|---|---|---|---|---|
| `r145` s1 (ctl) | auto (resolves to 1024) | 8893 / 5443 | 1687.3 | 57.6 | 0.5813 | 473 / 347 |
| `bm512` | `MAYA_NC_BATCH_MAX=512` | 8893 / 5443 | 1344.0 (−20.3 %) | 57.8 | 0.5731 | 648 / 567 |
| `bm1024` | `MAYA_NC_BATCH_MAX=1024` | 8893 / 5443 | 1675.1 (−0.7 %) | 57.2 | 0.5696 | 492 / 413 |
| `bm2048` | `MAYA_NC_BATCH_MAX=2048` | 8893 / 5443 | **1879.0 (+11.4 %)** | 57.2 | 0.5536 | 188 / 109 |
| `r175bm2048` s1 | accept 2048 + reserve 1.75 | 8708 / 5628 | **1876.2 (+11.2 %)** | 56.3 | 0.5662 | 488 / 429 |
| `r245bm4096` s1 | accept 4096 + reserve 2.45 | 8275 / 6061 | **1955.9 (+15.9 %)** | 55.9 | 0.5517 | 584 / 537 |

- The auto pick (`r145` sigil 1687) equals `bm1024` within noise; halving to 512 costs 20 % pp,
  doubling to 2048 buys +11 %, 4096 adds only +4 % more. The workspace scales ~300 MiB/card per
  doubling at the top (bm1024 → 2048 → 4096) and is **not** charged to the expert pool: `bm2048` at
  reserve 1.45 pushed the free floor to 188 (headless) / 109 (monitor) MiB (below the headroom
  target) while keeping 8893 experts; the reserve has to be raised to pay for the workspace and the
  pool shrinks accordingly (8708 experts at 1.75).
- Two candidates at matched free-VRAM (~490 / 430): **A** = `reserve 1.75 + batch 2048` (8708
  experts, 52K pp 1876) vs **B** = `reserve ~2.55 + batch 4096` (~8200 experts, 52K pp 1956 = +4 %
  pp / −6 % VRAM experts). A's 40/85 ladder runs first; B's follows if the pp/tg split at depth
  needs it.

- **`r175bm2048` r1 ladder (candidate A)**: 40 % **1,704.20 pp / 50.30 tg** (accept 0.5329; vs `r145`
  1,537.65/51.10 = **+10.8 % pp**, tg −1.6 %); 85 % **1,499.70 pp / 44.85 tg** (accept 0.5543; vs
  `r145` 1,369.5/47.45 = **+9.5 % pp**, tg −5.5 % inside the 2-rep drafting spread). vs `ctl`: +15.9 %
  pp at 40 %, +13.8 % pp at 85 %; tg within spread. Reps 40 %: 1709.3/50.0 (cache 13) and
  1699.1/50.6; 85 %: 1499.2/44.9 and 1500.2/44.8. Free floors **461 / 419 MiB** (headless steady
  461-488, monitor 419-429), `MemAvailable` min 26,409 MiB, swap free ≥ 69,063 MiB. Placement
  `[experts: 8708 VRAM, 5628 RAM]`, ready 21.33 s, bit probes unchanged.

- **`r235bm4096` r1 ladder (candidate B, adopted base)**: 40 % **1,773.95 pp / 49.75 tg** (accept
  0.5401), 85 % **1,553.95 pp / 43.00 tg** (accept 0.5403). vs A: **+4.1 % pp / −1.1 % tg at 40 %,
  +3.6 % pp / −4.1 % tg at 85 %** (the 371-expert pool cut: 8337 vs 8708). Reps 40 %: 1779.4/49.8
  and 1768.5/49.7; 85 %: 1551.6/42.5 (cache 0) and 1556.3/43.5 (cache 13, early stop 4177). Free
  floors **493 / 419 MiB** (headless / monitor; the monitor card reads ~40-80 MiB lower). `MemAvailable`
  min 26,392 MiB, swap free ≥ 69,094 MiB. Placement `[experts: 8337 VRAM, 5999 RAM (CPU 16T/1N
  avxvnni-i8)]`, ready 20.91 s, bit probes unchanged. **Kept as the base**: the pp gain is the harder
  axis; the tg difference sits inside the observed drafting spread.

### Screens on the B base (52K screens; control `r235bm4096` s1 = 1963.8 pp / 57.7 tg / accept 0.5799; free 520 / 429)

| Arm | Knob | Split / experts | 52K pp | tg | accept | free c0/c1 | Verdict |
|---|---|---|---|---|---|---|---|
| `b4096_ch16k` | `--prefill-chunk 16384` | 18/22, 8337 | 1961.2 | 55.7 | 0.5684 | 520 / 429 | Rejected (neutral) — chunk size does not move a CPU-lane-paced prefill at 4K batch either |
| `b4096_sp1624` | `--layer-split 16,24` | 16/24, 8290 | 1967.5 | 55.9 | 0.5631 | 494 / 468 | Rejected — pp flat, fewer VRAM experts, tg not better; auto 18/22 stays |
| `b4096_sp2020` | `--layer-split 20,20` | 20/20, 8383 | 1944.6 | 54.2 | 0.5289 | 533 / 392 | Rejected — below control on all three |
| `b4096_progc` | `MAYA_NC_DRAFT_PROG_CONF=1` | 18/22, 8337 | 1961.2 | 56.9 | 0.5520 | 520 / 429 | Rejected (neutral, acceptance lower) |
| `b4096_spin50` | `MAYA_NC_CPU_SPIN_US=50000` | 18/22, 8337 | 1959.0 | 55.8 | 0.5649 | 520 / 429 | Rejected (neutral; the pool spin is not on the critical path) |

- Bit probes unchanged on every screen above.
- **Adopted config (final)**: `--reserve-gb 2.4` + env `MAYA_NC_BATCH_MAX=4096` (everything else the
  production config verbatim: `--kv f16`, `--drafting auto`, `--ram-gb 32`, `--max-context 524288`,
  auto layer split 18/22, adaptive MTP + lookup, ablate loaded off by default; reasoning_effort stays
  at the committed `high`). Free-with-loaded: headless ~522-536, monitor ~497-501 through the ladder
  (final2 gates: fresh-serving 522 / 497), with a ~312 MiB monitor-card transient dip during a 4K
  in-engine vision encode (128 MiB floor for 6 s; encode still runs on GPU in 6.0 s). Why the CPU
  lane is the ceiling (bandwidth arithmetic): each RAM-tier expert is ~3.3 MB of MXFP4; a decode
  round touches ~T x 280 x 40 % unique experts from RAM (~1.4 GB at T=4), i.e. tens of milliseconds
  at ~50 GB/s host bandwidth — tg scales with the VRAM expert share, which is why the `--reserve-gb`
  arm is the only lever that moves tg.
- **Reasoning-effort provenance**: all arms and the `ctl` baseline above were built at 01:05-03:40
  from the runner working copy while it carried the user's `reasoning_effort: max` edit (every
  engine start log confirms `thinking level when a request names none: max`). The runner checkout
  was reset to HEAD (`692822d`, config committed as `"high"`) at 01:49; the `final` arm config was
  therefore built from the committed file (`high`). NemoChonk's server thinking budget is 32768
  tokens at every level (`think_budget_max` is GLM-only), so the level does not change the token
  rate; the knobs under test (reserve / batch / workspace layout) are structural. The final full
  4-level ladder + gates run on the committed `high` config and are the authoritative deployment
  numbers.
- **Runner state for recovery**: tune tree `/mnt/unenc-xfs/maya/nemochonk-nano-mxfp4-tune`,
  arm configs `/mnt/unenc-xfs/maya/tune/nc1223/configs/<arm>/`, results (logs, csv, json, engine
  logs) `/mnt/unenc-xfs/maya/tune/nc1223/results/nc-<arm>-<tag>.*`, scripts `nc1223/point.sh`
  (arm ladder/probe), `nc1223/mkcfg.py` (arm config builder), `nc1223/gates.sh` (gate.py 6/6 +
  gate4k + vision VRAM sampler + ablation smoke). `final` arm = reserve 2.35, `final2` = the
  shipped reserve 2.4 config.

### Final validation

- **Full 4-level curve (out-pct 10, 2 reps, tune-tree arm `final`, reserve 2.35 / 8,337 experts)** —
  the reference curve; `final2` is this config with +0.05 GiB reserve (8,307 experts):

  | in % | pp t/s | tg t/s | accept | reps (pp/tg, osl, finish) |
  |---:|---:|---:|---:|---|
  | 20 | 1,879.8 | 53.35 | 0.5396 | 1891.5/52.7 (7954 stop), 1868.1/54.0 (12474 stop) |
  | 40 | 1,764.4 | 53.05 | 0.5544 | 1767.7/51.3 (9333), 1761.1/54.8 (16290) |
  | 60 | 1,659.4 | 48.30 | 0.5494 | 1659.3/48.9 (12112), 1659.5/47.7 (8711) |
  | 85 | 1,546.9 | 45.85 | 0.5554 | 1542.7/44.9 (7488), 1551.1/46.8 (25657) |

  All reps finished naturally (`stop`); free floors 497 (headless) / 412 (monitor) MiB; `MemAvailable`
  min 27,439 MiB; swap free ≥ 68,804 MiB; bit probes `781ffb05…` / `34e55308…` (unchanged from `ctl`).

- **Shipped config ladder (`final2` = reserve 2.4, batch 4096, reasoning `high`; 40/85 %, out-pct 1,
  2 reps)**: 40 % **1,771.80 pp / 50.85 tg** (accept 0.5477; reps 1777.5/51.0, 1766.1/50.7); 85 %
  **1,550.90 pp / 43.90 tg** (accept 0.5338; reps 1548.5/44.4, 1553.3/43.4). vs the `ctl` baseline
  (1,470.9/51.15 and 1,317.95/43.80): **+20.5 % / +17.7 % pp**, tg at parity inside the drafting
  spread (the 3.0→2.4 reserve + batch change did not lower tg). Free floors **513 (headless) / 522
  (monitor) MiB**; `MemAvailable` min 26,947 MiB; swap free ≥ 68,948 MiB; ready 20.97 s; placement
  `[experts: 8307 VRAM, 6029 RAM (CPU 16T/1N avxvnni-i8), 0 SSD]`; bit probes unchanged.
  AGENTS.md floors at 85 %: pp 1,551 ≥ 1,000, tg 43.9 ≥ 25 ✓. Against the Qwen3.8 Flash-Next
  512K/INT8-KV reference (3,315 pp / 66 tg at 85 %): pp ~47 %, tg ~66 % — the remaining gap is the
  model/engine class (95B-A7B with 42 % of expert activations CPU-computed vs a fully-resident
  Strata layout), not a tuning miss.

- **Gates on `final2` (tune tree, `gates.sh`)**: `gate.py` **6/6**; `gate4k.py` PASS
  (`prompt_tokens` 1766, 3840x2160 → 1540x868, GPU encode 6.0 s, `1705 rows of 3072`); `/health`
  `max_context` 524288, `images` true, `ablate` available/default false, version 1.2.35; ablation
  smoke plain vs `ablate:true` both answered `ALPHA`. Fresh-serving free 522 (headless) / 497
  (monitor); during the 4K encode the monitor card dips ~370 MiB (floor 128 MiB, 6 s) and returns to
  620 — the encoder runs on GPU0 (the monitor card).
- **Production port and validation (2026-12-23 ~07:00, through llama-swap :8080)**: config copied to
  the runner checkout's `deploy/maya/configs/nemochonk-nano-mxfp4/maya-nemochonk-mxfp4-hip.json`
  (reserve 2.4, `MAYA_NC_BATCH_MAX` 4096, `reasoning_effort` high), README + llama-swap comment
  updated (uncommitted working-tree changes for review). Lane wake 40.8 s (includes slot restore),
  engine ready 21.56 s, live config carries `--reserve-gb 2.4` + `MAYA_NC_BATCH_MAX=4096`, placement
  `8307 VRAM / 6029 RAM`. Through llama-swap: `gate.py` **6/6**, `gate4k.py` PASS (1766 prompt
  tokens, GPU encode 6.0 s), `nemochonk-nano-mxfp4:ablation` answered with the conversation cache
  reset (cached_tokens 22 → 13), `/upstream/.../health` clean. Free right after that short serving:
  520 (headless) / 530 (monitor) MiB. Lane unloaded via `GET /unload?model=nemochonk-nano-mxfp4`
  (200; container gone, GPUs back at idle).
- **Notes/measurement caveat**: the maya server handles NemoChonk's thinking budget by closing the
  first engine GEN at ~3,940 tokens and continuing from a restore point (`cancel (STOP)` + a second
  `serve` line with the partial output reused); `run_longctx`'s pp/tg still come from the first
  prefill and the aggregate decode (all ladders above reconcile with the engine log), but its
  `cache_n` field occasionally reports the continuation's reused count (the "cache_n=13" warnings are
  the 13-token template wrapper; one screen read a garbled 52,074). The out-pct-10 full curve is
  single-GEN (`stop`) and unaffected.

### Rejected / do-not-repeat (summary; tables above carry the numbers)

| Knob | Result | Why |
|---|---|---|
| `MAYA_NC_GDP_WY=3` (exact Ozaki-2 WMMA) | pp −1.5 % (noise) | GDP WY not the prefill critical path (CPU-lane paced) |
| `--cpu-threads 8` / `24` | pp −5-6 %, tg −2 to −12 % | 16T default (8 P first-threads + 8 E, pinned) is best; E cores contribute, HT/oversubscription hurts |
| `MAYA_NC_CPU_FLOW=0` | neutral | default single-barrier flow stands |
| `--prefill-chunk 8192` / `16384` | pp neutral at 4K batch | chunk does not matter when the row group (batch) is the lever |
| `MAYA_NC_BATCH_MAX=512` / `1024` | −20 % / −0.7 % pp vs auto | auto = 1024; 2048 = +11 %, 4096 = +4 % more (adopted 4096) |
| `--spec-min-p 0.7` | tg −5.7 % | acceptance 0.62 but kept tokens drop 2364 → 1999; adaptive policy is better |
| `MAYA_NC_DRAFT_PROG_CONF=1` | neutral | acceptance lower (0.552) |
| `--layer-split 16,24` / `20,20` | pp flat/below, fewer experts | auto 18/22 stands |
| `MAYA_NC_CPU_SPIN_US=50000` | neutral | pool spin not on the critical path |
| `--kv` / `--kv-streaming` / `--kv-resident` | untouched | constraint: F16 KV, streaming auto resolves off (5.62 GiB full context in VRAM) |
| `--kv q8`, `GDP_WY=2` (tc), `MAYA_NC_MMAP_EXPERTS`, `HOT_SWAP`, `EXP_PROMOTE`, `TP`, CUDA-only `PIPE_P2P`/`AR_*`, `SDMA_STAGE`, `BF16_TC`, `IQ_CPU_TIER` AVX-512 | not run | lossy, rejected in bring-up, or off the gated code path (see source notes in the plan) |
| `--ram-gb` change | not run | all 14,336 experts already resident (0 SSD); `MemAvailable` ≥ 26.9 GiB, swap flat |
