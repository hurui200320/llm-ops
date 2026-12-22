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