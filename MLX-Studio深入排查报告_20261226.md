# MLX Studio 深入排查报告

> ⚠️ **2026-12-26 后续复查**：本报告排查的是 `/Users/feng/Desktop/开源/MLX-Studio`（12-19 的开源仓库快照），**不是正在运行的源码**。运行源码在 `/Users/feng/.ours/mlx_studio/`（launchd `com.ours.mlxstudio` 实际运行的目录，与本仓库 `server.py / api_full.py / music_workbench.py / model_catalog.json / ui/console.html` 均不一致）。针对运行代码的逐条复验与新增问题见 **[MLX-Studio运行源码复查_20261226.md](MLX-Studio运行源码复查_20261226.md)**；本报告中的 C1、H1 等结论以运行代码复查为准。

- 排查对象：`/Users/feng/Desktop/开源/MLX-Studio`（HEAD `3bf09bd`，工作区起始干净）
- 日期：2026-12-26
- 范围：顶层 95 个自有 Python 模块（约 25,500 行）逐模块阅读 + 重点运行验证；桌面 Swift、`ui/console.html`、`install.sh`、CI 检查脚本；`port_*` 与 `vendor` 只做一致性排查（第三方源码未逐行读）。
- 说明：本机没有可用的 MLX 运行环境/模型权重，因此**没有加载任何模型**。标「已实测」的项目是本机实际启动临时内核或调用纯 Python 逻辑复现的；标「静态确认」的是源码可以确定的逻辑缺陷；涉及 MLX 线程/硬件行为的标「推断（需真机验证）」。

## 一、结论速览（按优先级）

| 编号 | 问题 | 严重度 | 状态 |
|---|---|---|---|
| C1 | `/out//<绝对路径>` 无鉴权任意文件读取（实测可读 `/etc/passwd`） | 严重 | 已实测 |
| C2 | 模型目录「两套真相」：catalog 下载到 `~/mlx-models`，install/多个引擎只找 `~/.ours`；导致下载后找不到、删不掉、默认模型不可用 | 高 | 静态确认 |
| C3 | `api_full` 的图片/配音/语音/决策/嵌入等生成路径绕过全局 GPU 串行锁；且进程里存在两套 MLX Worker 线程 | 高 | 静态确认 |
| C4 | 流式 `/v1/messages`、`/v1/responses`、WebSocket、`/api/chat`、`/api/generate`、神经 TTS、配音、决策在 HTTP 线程直接跑 MLX，违反线程绑定 | 高 | 静态确认（有源码注释/上游源码佐证） |
| C5 | LLM 前缀缓存三处错账（丢 prompt token、重复喂 prompt、缓存命中时全程禁 EOS），会污染多轮对话输出/使缓存失效 | 高 | 静态确认 + 对照 mlx_lm 源码 |
| C6 | `/v1/messages`、`/v1/responses`、`/v1/completions`、Ollama、决策等忽略请求里的 `model`；请求未下载模型时会加载默认权重却回请求的模型名 | 高 | 静态确认 |
| C7 | 默认出图模型 MOSS（及 Z-Image）走 mflux 时任何条件/编辑请求直接 500「暂不支持条件生成」；MOSS 还是默认模型但不可下载 | 高 | 已实测（编辑/条件路径） |
| C8 | `/v1/video/generations` 丢掉 ref_images/ref_videos/audio/sound=false 等大量参数；`num_frames/25` 错算帧数；Wan2 121 帧变 113 帧；`stream:true` 直接空响应 | 高 | 部分实测 |
| C9 | `/v1/video/mv` 的 `_resolve()` 接受任意绝对路径且相对路径前缀判断可绕过，可把本机任意音频/图片混进产物回传 | 高 | 已实测 |
| H1 | `images/sound/speech` 流式入口 `swork()/work()` 零参但被 `work(emit)` 调 1 参，必抛 TypeError | 中高 | 已实测 |
| H2 | `TTSEngine.load()` 初始 `backend=="macos-say"` 永远提前返回，Kokoro-MLX 即使就绪也永不加载 | 中 | 已实测 |
| H3 | 模型删除根目录遗漏 HF/另一模型根；`/v1/unload-all` 不停止自研 MLX 出歌子进程；删出歌权重不先停进程 | 中 | 静态确认 |
| H4 | 出歌链路：非法 `duration_seconds` 直接断连接；`audio_music` 的 `task/cot/ref_audio` 等收而不传；流式回调用 `_video_raw` 读音频；`music_mlx` 吞锁超时；事件不校验 id | 中 | 部分实测 |
| H5 | MCP `submit_image` 默认 `steps=0`，内核校验 1..50 必 400，导致 MCP 出图默认参数必失败 | 中 | 已实测（num_param） |
| H6 | 批量出片/MV 的 `model`、`out_dir` 契约失效；批量目录建了却不用 | 中 | 静态确认 |
| H7 | H3-Image 远端出图小尺寸不缩回（1024 请求返回 4MP）；参考图/远端临时文件泄漏；远端失败后 `_force_local` 永久粘住 | 中 | 静态确认 |
| H8 | `Srv.evict` 在定时器线程直接 `pop/unload/_flush` 无锁；过期 `sessions` 永久阻塞视频换模型；`responses_store` 与各 `_jobs` 无限增长 | 中 | 静态确认 |
| H9 | 老路由异常未统一捕获（实测非法时长直接断连）；`Content-Length: -1` 可挂住处理线程；流式断连只停 chat，其余仍在空烧 GPU | 中 | 部分实测 |
| H10 | 配音：`make_sample:false`（真布尔）崩溃；`voice_list/voice_delete` 的 `touch` 让配音引擎永不自动卸载；`/v1/voices/speak` 等缺 GPU 锁/线程封装 | 中 | 静态确认 |
| H11 | 路径穿越/任意路径写入面：音乐批量 `out_dir`/`title`、配音批量 `name`、配音 `ref_audio_path`、`library/import`、`load_image_any` 等缺少统一校验 | 中 | 静态确认 |
| H12 | 前端与接口错位：`/v1/outputs action=reveal` 无后端实现；模型页「重扫」的目录被忽略；部分直连 fetch 丢 server/apiKey；视频“取消”只是改文案 | 中 | 部分实测 |
| H13 | `install.sh`：复用已有 venv 时 `$BASE` 未定义导致 MCP 独立 venv 建不出来；ffmpeg 转发壳可能自递归；主 venv 不校验 Python≥3.10；`import imageio-ffmpeg` 写法错误；CI 的 `check_port_sync` 当前必挂 | 中 | 静态确认 / CI 实测 |

> 全量静态检查结果：`compileall` 通过；`tools/check_catalog.py` 通过；`tools/check_private_paths.py` 通过；全部 `*.sh` 的 `bash -n` 通过；`pyflakes`（自有代码 + port 层）0 条。**唯一既有失败是 `tools/check_port_sync.py`（dit.py / packing.py 不同步）**。

---

## 二、详细发现

### C1（严重，已实测）`/out/` 任意绝对路径文件读取

- 位置：`server.py:1956-1968`（重点 1961-1967）
- 原因：`do_GET` 对 `/out/` 下的路径只检查 `".." in name`，随后：
  1. `outputs.abs_from_rel(name)` 用 `lstrip("/")` 把绝对路径限制在输出根内（安全）；
  2. 失败后退到 `/tmp + basename(name)`（会泄露 `/tmp` 下任意同名文件）；
  3. 再失败后退到 `os.path.join(here, "out", name)`。`name` 此时仍是原始字符串；若 `name` 以 `/` 开头（请求路径 `/out//etc/passwd`），`os.path.join` 会**丢弃前两段**，直接得到 `/etc/passwd`。
- 实测：临时启动 `server.py --port 18999` 后，`GET /out//etc/passwd` 返回 `HTTP/1.0 200 OK`，`Content-Length: 9350`（系统 passwd 文件长度）。
- 影响：`/out/` 在 `H._auth_ok()` 之前被豁免鉴权（`server.py:1892`），即使配置了 `--api-key` 也能无认证读取任意可读文件；本机/局域网暴露面都受影响。`/tmp/<basename>` 回退还会把 `/tmp` 里的临时参考音频、临时 TTS 输出等暴露出去。
- 修复建议：先把 `/out/` 解析到 `outputs.ROOT` 的真实路径（`realpath`），并强制 `commonpath`/前缀带分隔符校验；删除 `/tmp` 与 `here/out` 的回退；只允许白名单扩展名；给 `/out/` 增加与 API 一致的鉴权策略（或明确的随机 token 路径）。

### C2（高，静态确认）模型目录/权重解析存在两套真相

证据链：

1. `mlx_paths.py:10-17`：`MLX_HOME` 默认 `~/.ours`，生产注释说会设 `~/mlx-models`；`install.sh` 全文**没有导出 `MLX_HOME`**，生成的 `env.sh`（`install.sh:515-602`）也只是到处写 `$HOME/.ours/...`。
2. `model_catalog.json` 中绝大多数下载型模型 `local` 指向 `~/mlx-models/...`：
   - `krea-turbo`: `~/mlx-models/quant/krea-2-turbo-4bit`
   - `z-image-turbo`: `~/mlx-models/quant/z-image-turbo-4bit`
   - `moss-image-sft`: `~/mlx-models/quant/moss-image-sft-4bit`
   - `qwen3-tts-base` / `voice-*` / `qwen3-*`: `~/mlx-models/models/...`
   - `whisper-large-v3-turbo`: `~/mlx-models/cache/huggingface/...`
   - `ours/ace-step-v15-turbo-mlx`: `~/mlx-models/models/ace-step-mlx`
3. 下载器 `/v1/models/download`（`server.py:3267-3315`）**按 catalog 的 `local` 作为落盘目标**（`ms` 分支 target=local，HF 分支 target=local）。所以新装机器按 README 跑 `./install.sh` 后，在界面下载这些模型会落到 `~/mlx-models/...`。
4. 但多个引擎把路径写死在 `~/.ours`，或只认 `mlx_paths` 默认的 `~/.ours`：
   - `image_engine_mflux.py:34-67` 的 `_MODELS[*].dirs` 全是 `~/.ours/quant/...`、`~/.ours/models/...`
   - `qwen3_tts_engine.py:59-65` + `find_model_dir()` 只搜 `~/.ours/models/...`
   - `voice_studio.py:41-43, 59-123, 152-169` 写死 `~/.ours/models/...`，且 `glob` 也从 `~/.ours/models` 起
   - `music_mlx.py:41-46` 默认 `CHECKPOINTS=~/.ours/models/ace-step-mlx`（`env.sh` 里又写死 `~/.ours`）
   - `cap_engines.py:98-109` 的 `EmbedEngine.CANDIDATES` 全走 `mlx_paths`（默认 `~/.ours`）
   - `image_engine.py:36-46` 的 Krea 候选也全走 `mlx_paths`，不含 `~/mlx-models`
   - `server.py:2930-2943` 的 `_model_roots()` 只包含 `mlx_paths.MODELS_DIR/QUANT_ROOT`、`MODELSCOPE_CACHE/models`、`~/.mlx-serve/models` 和启动参数 `model_dirs`，**不包含 `MLX_HOME/cache/huggingface`，也不包含 catalog 中另一套根**。
5. `server.py:2640-2643` 的 `/v1/models/delete` 校验目录必须在 `_model_roots()` 里。于是：
   - 若 `MLX_HOME=~/.ours`（install 默认）：所有 `~/mlx-models/...` 模型卡片显示可删（`api_full.py:545-548` 只要 `os.path.isdir(local)` 就 `deletable=True`），点击删除却 400「不在模型目录里」；同时下载后引擎加载找不到权重。
   - 若 `MLX_HOME=~/mlx-models`（开发机手工配置）：`h3-4bit` 等 `local=~/.ours/quant/...` 的模型又不在 roots 里；HF 缓存的 whisper 仍不在 roots。
6. 额外：默认出图模型 `moss-image-sft` 的 `downloadable=false`，`pull=""`、`ms=None`、`dl_script=None`——界面没有下载入口，服务端 `/v1/models/download` 也会 400「没有下载源」，而它是 `default: true` 的默认模型。
7. `server.py:3040-3103` 的 `_models_resp` `present` 依赖 `_model_dir(it, loc)`，`loc` 不在新机器上时回退 `pull` 的 `~/mlx-models`/`~/.ours` 命名布局，仍匹配不到 `~/.ours/models/mlm/Qwen3-4B-MLX`（默认 LLM 路径）——模型列表可能显示默认模型 `absent`，但 `LLMEngine()` 却能加载它。

- 影响：全新安装用户按 README 操作时，部分下载模型「列表显示在盘、加载报权重不在」，「删除按钮点了报错」，默认 MOSS 没有下载入口；不同机器的 `MLX_HOME` 决定哪一批模型坏掉。
- 修复建议：建立单一根目录常量。建议统一 `MLX_HOME`（install 明确导出 / 写入 `env.sh`），所有 catalog `local`、所有引擎硬编码路径、`_model_roots` 全部改走 `mlx_paths`；给每类模型提供「catalog local 不存在时按 pull/名称解析」的统一 helper；给 MOSS 补下载源或把 default 改成可下载模型；`_model_roots` 纳入 `HF_HOME`/`MLX_HOME` 下实际存在的根；CI 增加路径一致性检查。

### C3（高，静态确认）全局 GPU 串行锁在 `api_full` 生成路径被绕过 + 双 MLX Worker

- 项目把「所有 GPU 活必须全局串行」写成硬要求，`mlx_mem.gpu_lock` 跨进程文件锁；但 grep 全部加锁点，只有：
  - `server.py:886`（`_do_video`）、`server.py:1653`、`server.py:2170/2689`（老 `/image`、`/v1/images/generations` 旧路由）、`server.py:2215/2221/2779/2791/2802`（老 `/llm`、`/v1/chat`、`/v1/responses` 旧路由）、`server.py:2526`（`/v1/load-model` 普通分支）
  - `music_workbench.py:330`（出歌）、`music_workbench.py:708`（装出歌）
  - `music_mlx.py:457`（出歌内层）
  - `tools/long_batch.py:161`
- 但界面/agent 实际走的是 `api_full.handle` 的新路由，以下路径**没有**拿这把锁：
  - `/v1/images/generations`（`api_full.py:2171-2230`，`work()` 里 `srv.load` + `srv.mlx.call` 全程无锁）
  - `/v1/images/edits`（`api_full.py:2336-2364`）
  - `/v1/audio/speech`（`api_full.py:2434-2556`，TTS/Kokoro/神经 TTS 无锁）
  - `/v1/voices/*`（`api_full.py:3265-3381`）
  - `/v1/decisions`（`api_full.py:2981-3018`）
  - `/v1/embeddings`（`api_full.py:1224-1263`；虽 CPU torch，但会占内存）
  - `/v1/chat/completions`、`/v1/messages`、`/v1/responses` 新路由只走进程内 MLX Worker 队列，没有跨进程 `gpu_lock`。
- 进程内还有**两套独立 MLX 专属线程**：
  - `server.Srv.mlx = _MLXWorker()`（`server.py:233-283, 466`）——视频、LLM、H3-Image、cap 引擎走它；
  - `mlx_thread._WORKER`（`mlx_thread.py:29-74`）——`ImageEngine` / `MFluxImageEngine` 的 `load/generate/unload` 自己再 `mlx_thread.run(...)`（`image_engine.py:74-79, 103-106, 116-133`；`image_engine_mflux.py:115-159`）。
  这意味着图片引擎实际在第二个线程上创建/求值数组；虽然当前多数入口先经过 `server.mlx` 排队，但线程模型与 `server.py:233-248` 文档不一致，任何直接调用（或未来入口）都可能出现「两个线程同时动 MLX / 跨线程 stream」。
- 影响：视频正在出片（`_do_video` 持 GPU 锁）时，另一个进程/或并发新路由的 `/v1/images/generations` 可以同时装载图像模型；这正是 12-06 内存 panic 场景要防的事。此外同一进程内若图片走 `mlx_thread`、LLM/视频走 `server.mlx`，两者并不由同一队列串行化（图片生成期间 `server.mlx` 被嵌套调用阻塞，但直接走 `mlx_thread` 的其他调用会并发）。
- 修复建议：把 `_gpu_serial` 锁收口到 `api_full` 的每个生成入口（或更彻底：在 `Srv.load`/`Srv.mlx.call` 统一加）；删掉 `mlx_thread` 或让 `ImageEngine` 使用注入的同一 worker；在锁内再校验内存/冲突引擎。

### C4（高，静态确认；需真机验证异常文本）流式/语音/配音/决策在 HTTP 线程直接跑 MLX

`server.py:233-248` 明确说明 MLX stream 是线程本地的，所以所有加载+推理必须进同一个 `_MLXWorker`；`api_full.chat_completions` 已按此修复（`api_full.py:1072-1126` 用 `srv.mlx.call(_gen)`）。但其余路径没改：

1. **`/v1/messages`（Anthropic）流式**：`api_full.py:1323-1343` 直接 `for piece in eng.stream(...)`，该函数在 HTTP handler 线程执行；非流式 `api_full.py:1360` 用了 `srv.mlx.call`，同一文件内两条路不一致。
2. **`/v1/responses` 流式 / WebSocket**：`api_full.py:3632-3652` 的 `responses_events()` 生成器里直接 `eng.stream(...)`；`responses_stream`（`api_full.py:3731-3743`）在 HTTP 线程迭代，WS 在 `server.py:2288-2291` 的 handler 线程迭代。
3. **Ollama**：`api_full.py:1587-1602`（`ollama_chat`）、`1625-1638`（`ollama_generate`）流式直接 `eng.stream`。
4. **决策**：`api_full.py:3005-3009` -> `cap_engines.py:1080-1100` 直接 `llm.generate(...)`，未用 `srv.mlx.call`。
5. **神经 TTS**：`api_full.py:2506-2513` 直接 `neural.speak(...)` -> `qwen3_tts_engine.py:237-263` 在 HTTP 线程 `model.generate`；`api_full.py:2503` 的 `/v1/load-model` 分支也是 `neng.load()` 直接在 HTTP handler 线程。
6. **配音工作台**：`api_full.py:3277-3287`（`voice_clone`）、`3310-3313`（`voice_speak`）、`3353-3364`（`voice_dub`）全部直接调 `VoiceStudio`；`voice_studio.py:383-385` 在 HTTP 线程 `load_model`，`501-517` 在 HTTP 线程 `model.generate`；没有任何 `srv.mlx.call`。
7. **TTS Kokoro**: `api_full.py:2515-2520` `cap_engine(srv,"tts").speak` 直接 HTTP 线程执行；如果加载修好（见 H2），`mlx` 的 `pipe.generate`（`cap_engines.py:239`）也在 HTTP 线程。

- 影响：在 MLX 模型已加载/换线程请求时，期望出现 `There is no Stream(gpu, N) in current thread`；即使未抛错，两个 HTTP 线程并发调用同一 MLX 模型会踩全局 scheduler/cache，尤其是 `/v1/audio/speech`、`/v1/voices/speak` 无任何串行保护；同时 C3 的 GPU 锁也缺失。
- 修复建议：所有 `eng.stream/generate`、`VoiceStudio`/`Qwen3TTSEngine`/`DecisionEngine` 的调用统一包进 `srv.mlx.call`（流式用 chat_completions 的 `_gen` + SSE 写法）；把这些引擎的 load/unload 也放到同一线程；入口外统一 `_gpu_serial`。

### C5（高，静态确认 + 对照 mlx_lm 源码）LLM 前缀缓存三处账目错误

位置：`llm_engine.py:222-342`；对照 `~/.venvs/mtx/lib/python3.11/site-packages/mlx_lm/generate.py:389-475`（`generate_step` 把传入 prompt token 追加在已有 `prompt_cache` 之后，不会跳过已缓存长度）。

1. **`_pcache_ids` 丢 prompt token**：`_reuse_prefix_cache` 把 `self._pcache_ids` 设成 `ids[:n]`（仅公共前缀，`llm_engine.py:264`），随后 `_raw_stream` 生成结束执行 `base = list(self._pcache_ids); self._pcache_ids = base + list(_gen_ids)`（`llm_engine.py:338-341`）。新 prompt 的后缀 tokens（`ids[n:]`）从未记入 `_pcache_ids`；第一次请求 `n=0` 时 `_pcache_ids` 仅包含生成出的 tokens。`_commit_prefix_cache`（`270-275`，正确实现 `list(ids)+list(gen_ids)`）**全文件无调用**，是死代码。
   - 后果：第二次请求计算公共前缀时从生成 token 开始比对，`n=0`，只裁掉旧生成 tokens，缓存里仍留着上一轮完整 prompt（如 20K system prompt）；然后又把完整新 prompt `ids[0:]` 传进去 -> `generate_step` 在已有 20K cache 上再算一遍 20K prompt，**prompt 被喂了两遍**（输出质量/上下文长度/耗时都会坏）。
2. **完全命中/前缀命中时重复喂最后一个 token**：`_reuse_prefix_cache` 当 `n >= len(ids)` 时返回 `[ids[-1]]`（`llm_engine.py:265-268`）。但此时若 `n == len(ids)`，cache 已经被裁到/本来就含完整 `ids`（逻辑上已包括最后一个 token）；再送入 `ids[-1]` 会让模型看到末尾 token 重复。正确做法是先裁到 `len(ids)-1` 再送最后 1 个，或允许空前缀。
3. **缓存命中后全程禁 EOS**：`_raw_stream` 用 `plen = len(self.tokenizer.encode(prompt))`（完整 prompt 长度，`llm_engine.py:290-295`）创建 `_no_eos_processor(plen)`，其判断 `n - plen >= MIN_NEW_TOKENS`（`llm_engine.py:356-362`）。但 `generate_step` 传给 logits processor 的 `tokens` 只包含**本次实际传入的 prompt tokens**（缓存命中时只是后缀 `ids[n:]`）。当 `n>0` 时 `len(tokens) - full_plen` 恒为负数（20K prompt + 1K 输出也远小于 0），EOS 被禁整轮 -> 无法自然停止，必跑满 `max_tokens`/预算；Think 阶段同样受影响。
- 影响：多轮对话/长 system prompt 场景前缀缓存不但没省 prefill，反而重复喂 prompt；缓存命中时回答不收尾、截断异常。项目注释称 12-13 加缓存是为盘古 20K system prompt，这条会直接影响核心使用体验。
- 修复建议：让 `_raw_stream` 记录本轮完整 token 序列（`full_ids`）作为 `_pcache_ids`；把 `_prompt_arg` 的起始长度传给 `_no_eos_processor`（用实际输入长度而非完整 prompt 长度，或直接用 `plen = len(_prompt_arg)` 且考虑 cache 时传 `-len` 偏移）；完全命中/前缀命中先 `trim_prompt_cache` 到 `len(ids)-1`；删除死代码 `_commit_prefix_cache` 或启用它；补单测覆盖「首次请求 -> 同 prompt 第二次 -> 追加消息第三次」。

### C6（高，静态确认）非 chat 端点忽略请求 `model`；缺权重时“假回执”

1. **忽略 model**：
   - 只有 `chat_completions` 调 `srv.load_llm(model)`（`api_full.py:1051`）。
   - `anthropic_messages`: `api_full.py:1304` `srv.load_llm()` 无参；
   - `completions`: `api_full.py:1212`；
   - `responses_prepare`: `api_full.py:1454`（HTTP 流式/非流式、WS 都走它）；
   - `ollama_chat`: `api_full.py:1583`；`ollama_generate`: `api_full.py:1622`；
   - `responses_compact`: `api_full.py:1521`；
   - `decisions`: `api_full.py:3006`。
   - `Srv._load_impl("llm", None)`（`server.py:1199-1203`）在已有 llm 引擎时直接 `touch` 返回当前引擎——完全不切模型。因此请求 `"model":"qwen3-8b"` 但当前驻留 4B 时，会用 4B 生成，响应却写 `model:qwen3-8b`。
2. **缺权重假回执**：
   - `server.py:1250-1256`：`_p=_model_weight_path(self,mid) if mid else None; e=LLMEngine(path=_p) if _p else LLMEngine(); if mid: e.model_id=mid`。如果请求的 `mid` 权重不存在，`_p=None`，会加载默认 `LLMEngine()`（默认 `~/.ours/models/mlm/Qwen3-4B-MLX`），然后把 `e.model_id` 设为请求的 `mid`；`/v1/models` 甚至按这个 `model_id` 标 loaded。
   - `image`（`server.py:1234-1242`）、`video`（`1223-1228`）同样没有在 `_load_impl` 内校验权重；`/v1/load-model` 只在 `_ent is not None and not builtin` 时检查权重存在（`server.py:2467-2478`），未知 id 且带 capability 时跳过检查，`kind` 还默认落到 `"llm"`（`_engine_kind_for_model` 的 `cap_map.get(cap,"llm")`），会加载默认 LLM 并回 `loaded:true`。
   - `default_model_with_cap`（`api_full.py:128-141`）第 3 个循环会返回 `state=="absent"` 的模型（与注释“只认在位”矛盾），导致不带 model 的请求也可能挑到无权重模型，然后走上面的默认权重回退。
- 修复建议：所有 LLM 入口统一 `load_llm(model)`；`_load_impl` 在 mid 非空且找不到权重时直接抛 `MemGuardError/FileNotFoundError`，禁止静默回退默认权重并改写 `model_id`；`resolve_model` 对 `state=="absent"` 给明确 503/400；`default_model_with_cap` 在没有 present 模型时返回空；`load-model` 对未知 id 直接 404；给 `anthropic/responses/completions/ollama` 加模型切换回归测试。

### C7（高，部分已实测）默认出图模型 MOSS/Z-Image 的条件生成必 500；MOSS 还是不可下载默认模型

- 位置：`image_engine_mflux.py:195-197`：`generate_advanced` 直接 `raise NotImplementedError("%s 暂 不 支持 条件 生成" % self.model_id)`。
- 调用方：
  - `api_full.py:2202-2219`：只要 `src_pil/ref_pils/negative_prompt/guidance>1/transparent` 任一成立（`need_adv=True`）且 `hasattr(eng,"generate_advanced")`（MFlux 类有该属性）就调用 `srv.mlx.call(eng.generate_advanced, ...)`，异常由外层 `2222-2265` 捕获并回 500。界面上「源图片」拖入一张图、填负向提示词、把引导系数设 >1 或高级模式选编辑/变体都会触发。
  - `api_full.py:2349-2359`：`images_edits` 同理，MOSS/Z-Image 执行「图生图/编辑」直接 500。
- 实测（系统 Python 3.11 + fake srv，单测路径）：
  - `images_edits(model="moss-image-sft", image=... )` -> `500 {'error': {'message': 'image edit failed: moss-image-sft 暂 不 支持 条件 生成' ...}}`
  - `images_generations(model="moss-image-sft", negative_prompt="blurry")` -> `500 {'error': {'message': 'moss-image-sft 暂 不 支持 条件 生成' ...}}`
- 叠加问题：`model_catalog.json` 把 `moss-image-sft` 标为 `default: true`，但它的 `downloadable:false`、无 `ms`/`pull`/`dl_script`（见 C2）；新用户界面默认选它、又无法在模型页下载，下载后（若有权重）还因 `~/.ours` vs `~/mlx-models` 找不到（C2）。
- 修复建议：在 `images_generations`/`images_edits` 中检查引擎的 `supports_advanced` 或捕获 `NotImplementedError`，回退到 `cap_engine("edits")` 的 PIL 管线（`images_generations.py:2220-2228` 已写了兜底分支，只是被 `hasattr` 短路）；为 MOSS 增加下载路径或把 default 换为可下载的 Z-Image；修 C2 路径。

### C8（高，部分已实测）`/v1/video/generations` 参数大量被丢弃 + 帧率算错 + `stream` 空响应

- 位置：`api_full.py:2767-2936`。
- 实测（fake srv 捕获 `_do_video(q)`）：请求 `{model:"h3-4bit", prompt:"a cat", num_frames:121, width:512, height:512, reference_images:["AAAA"], audio:"AAAA", ref_videos:["vv"], sound:false, first_frame_image:...}`
  - 实际传给 `_do_video` 的 q 只有：`prompt, sec:"4.84", steps, seed, width, height, first_frame_image, model`；
  - **没有** `ref_images`/`reference_images`、`audio`、`ref_videos`、`num_frames`、`sound`；
  - 响应 `applied` 里却写 `audio: true, ref_videos: 1, num_frames: 121`（误报已生效）。
- 逐项：
  1. `ref_images = _ref_list(b, "ref_images")`（`api_full.py:2810`）只认 `ref_images`，不认老路由/文档里的 `reference_images`；即使传 `ref_images`，`work()` 组装 q（`2875-2892`）也没把它塞进去；`ref_videos`/`ref_audios`/`audio_b64` 只计数不传。
  2. `num_frames`：`api_full.py:2867-2868` 用 `num_frames / 25.0` 得到秒数，但 H3/Wan 都是 24fps；虽然 H3 的 `align_num_frames` 把大多数 17n+5 帧数“救”回来，**Wan2** 会实际错帧：
     - UI Wan 默认 `frames=121`、`seconds=121/25=4.84` -> `Wan2Engine.generate`（`engine.py:847-852`）`want=round(4.84*24)=116`，`num_frames=(116//4)*4+1=117`，`117!=116` 再算 `((116-1)//4)*4+1=113` -> 实际 113 帧（UI 显示 121 帧/5.04s）；而且 `Wan2Engine.generate` 本身对 4n 边界的取整逻辑与注释“抬到 121”相反（会向下取）。
     - 而且 `q` 没有 `num_frames`，`_video_windows` 单窗口路径也不会把 `num_frames` 传给引擎（`server.py:702-709` 仅在 `_nfq` 存在时传），只靠 seconds 反推。
  3. `sound:false`：老路由 `_run_video_v1`（`server.py:2761-2770`）会 `VM.strip_audio`，新 `video_generations` 完全不读 `sound`；UI 的「要声音」勾选框（`ui/console.html:3390, 3170`）走新路由，取消勾选无效。
  4. `turbo` 检查（`api_full.py:2842-2853`）：`find_model(srv, model)` 返回的 entry 没有 `path` 字段（`model_entries` 不输出 local/path），`_mdir` 永远为空，回退到 `mlx_paths.quant_dir("h3-mlx-4bit")`；实际 h3-4bit 目录是 `h3-mlx-4bit-adaln8`，turbo_lora 放对目录也会被拒；`turbo` 也从未写进 q。
  5. `preview_frames` 参数校验后只写进 `applied`，`_video_preview` 固定取 1 帧（`api_full.py:1975-1984`）。
  6. `stream: true`：`api_full.py:2930-2932` 调 `_media_stream(h, work)`，该函数是空占位（`api_full.py:1897-1899`），什么都不发送就返回；实测 curl 收到空响应（0 字节，连接关闭），而普通错误/成功路径不会走到。
- 修复建议：把 q 构造集中到一个 helper，与老路由字段对齐（`ref_images/ref_videos/ref_audios/audio/sound/num_frames/turbo/chain_*`）；统一按模型 FPS 计算（H3 24 / Wan 24）；修 Wan2 帧数取整（`((want-1)//4)*4+1` 向上到最近合法值或按注释 `((want+3)//4)*4+1`）；`stream` 要么用 `_media_stream2` 实现真正流式，要么明确 400/501。

### C9（高，已实测）MV `_resolve()` 允许任意本地文件 + 相对路径前缀绕过

- 位置：`video_mv.py:98-110`：
  ```python
  if os.path.isabs(path):
      return path if os.path.isfile(path) else None
  p = os.path.normpath(os.path.join(root, str(path).lstrip("/")))
  if not p.startswith(os.path.normpath(root)):
      return None
  return p if os.path.isfile(p) else None
  ```
- 两个问题：
  1. 绝对路径完全不校验是否在输出目录内；实测 `_resolve("/etc/hosts")` -> `"/etc/hosts"`。
  2. 相对路径前缀检查没有 `root + os.sep` 边界；实测创建 `vroot2/x.png` 后 `_resolve("../vroot2/x.png")` 返回该文件（`.../vroot/../vroot2/x.png`）。
- 利用链：
  - `music` 字段：`video_mv.submit`（`video_mv.py:424`）用 `_resolve(music)`，`mux_music`（`262-277`）把任意本地音频文件混进 MV，产物落在输出目录并通过 `/out/视频/...` 返回；任意本地音频（例如用户私人录音/音频）可被远程 API 调用者取走。
  - `frames` 字段：`_materialize`（`video_mv.py:134-137`）也走 `_resolve`，任意本地图片被 `_b64` 读入并作为生成条件（`video_mv.py:453-457`），可能把本地图片内容反馈到输出/远端节点。
- 修复建议：`_resolve` 对绝对路径同样要求 `realpath` 在 `outputs.ROOT` 内；用 `os.path.commonpath([root, p]) == root` 或 `p.startswith(root + os.sep)`；`/v1/outputs` 所有外部路径统一走同一校验函数并加单测；`video_mv._resolve` 限制到输出目录/上传临时目录（不要放行任意绝对路径）。

### H1（中高，已实测）`_media_stream2` 的回调签名与调用方不匹配

- 位置：`api_full.py:2094-2108`：`body = work(emit)`（固定传 1 个参数 `emit`）。
- 三个调用方定义成无参：
  - `api_full.py:2251-2260` `images_generations` 内 `def swork(): ...`
  - `api_full.py:2538-2544` `audio_speech` 内 `def work(): ...`
  - `api_full.py:2751-2757` `audio_sound` 内 `def swork(): ...`
- 实测：
  - `POST /v1/images/generations {"prompt":"x","stream":true}` -> SSE `{"type":"progress"...}` 后 `{"type":"error","message":"images_generations.<locals>.swork() takes 0 positional arguments but 1 was given"}`
  - `POST /v1/audio/sound-generations {"prompt":"rain","duration_seconds":0.5,"stream":true}` -> 同样 `swork() takes 0 positional arguments...`
  - `audio_speech` 同一写法，静态可确认。
- 对比：`audio_music` 的 `swork(emit)`（`api_full.py:2689-2697`）签名正确；说明是复制遗漏。
- 修复：三个函数都改为 `def ...(emit=None):`；加 `stream:true` 的 API 回归测试。

### H2（中，已实测）Kokoro TTS 永远加载不出来

- 位置：`cap_engines.py:190-202`：
  ```python
  def __init__(self):
      self.pipe = None
      self.backend = "macos-say"
      ...
  def load(self):
      if self.pipe is not None or self.backend == "macos-say":
          return
      from mlx_audio.tts.generate import load_model as _load
      self.pipe = _load(self.model_dir)
  ```
- `backend` 初始就是 `"macos-say"`，`load()` 第一条件永远命中 -> 即使 `_kokoro_ready()` 为 True，`speak()` 调 `self.load()` 后 `self.pipe` 仍是 None，`self.pipe.generate(...)` 抛异常，被 `except` 吞掉后降级 macOS `say`，`backend` 又被设回 `"macos-say"`，形成死循环。
- 实测（Python 3.9 + numpy，mock `_kokoro_ready=lambda: True`）：`TTSEngine().load()` 后 `pipe` 仍为 `None`。
- 修复：把 `self.backend == "macos-say"` 改为基于 `_kokoro_ready()` 的判定，或在 `__init__` 设置 `backend="kokoro-mlx"` 当且仅当权重就绪；单元测试覆盖 `pipe` 加载。

### H3（中，静态确认）卸载/删除的清理不完整

1. `/v1/unload-all`（`server.py:2565-2580`）只遍历 `srv.engines` 调 `srv.unload(k)`，然后 `_ace_stop()`；对「我们自研 MLX 出歌」引擎，`srv.unload("music")` 对 dict 引擎不会调任何 `unload`，而 `MW.stop_our_mlx()` / `MW.unload_music()` 都没调用 -> 出歌子进程继续占显存（只等它自己的 30 分钟 idle timer，或永远若 timer 未启动）。对比 `/v1/unload-model` 的 music 分支（`server.py:2548-2559`）会 `MW.unload_music()` + `_ace_stop()`。
2. `/v1/models/delete`（`server.py:2648-2654`）只 `srv.unload(kind)` 然后 `shutil.rmtree(tgt)`；`kind=="music"` 时不会先停止自研/ACE 进程，权重被删了进程还活到 idle；另外对 `music` 的 `unload` 只是 pop dict。
3. `_model_roots` 缺 `HF_HOME` 与 catalog 另一根（见 C2）导致 whisper / 另一根模型删不掉。
- 修复：抽一个 `stop_music_engine()` 供 unload-all/unload-model/delete/evict 共用；删除前先停引擎并等进程退出；统一 roots。

### H4（中，部分已实测）出歌/音乐链路多处问题

- **非法时长直接断连接（已实测）**：`music_workbench.py:292-298`：
  ```python
  try: dur = float(raw_dur)
  except (TypeError, ValueError): dur = 60.0
  ...
  if dur_info is None and float(raw_dur or 0) > max_dur:  # raw_dur 仍为非数字字符串
  ```
  `POST /v1/music/generate {"prompt":"x","duration_seconds":"abc"}` -> `ValueError: could not convert string to float: 'abc'` 在 `_do_POST` 的 `self.srv.mlx.call(MW.generate,b)` 中抛出，未被捕获，curl 收到空响应，服务端 stderr 打印 traceback（临时 server 已复现）。
- **`audio_music` 收而不传**（`api_full.py:2559-2707`）：`task`、`cot`、`ref_audio`、`src_audio`、`track_classes`、`steps`（MLX 路径 `_OURS.generate` 无 steps 参数）、`timesignature`（它只进闭源 MLX-Serve 的请求 body，`MW.generate` 的 MLX/ACE 路径都不消费；ACE 兜底甚至直接用原始 prompt，bpm/keyscale/timesignature 都不生效）都只校验/计入 `applied`，没传给真正工作的引擎；另外 `MW.generate` 传给 `_OURS.generate` 的 `language` 参数在 `music_mlx.py:395-409 _compose_prompt` 中也未被使用 -> 选语言无效。
- **流式出歌用 `_video_raw` 读音频**（`api_full.py:2688-2697`）：`raw = _video_raw(vp)` 对 mp3/wav 调 ffprobe/ffmpeg `-pix_fmt rgb8` 取裸视频帧，返回的是音频文件解析出的无意义/空帧数据，而不是音频字节；`stream:true` 的结果不可用。
- `audio_music` 的 MLX 分支 `except Exception: pass`（`api_full.py:2649-2650`）静默吞掉模型异常，降级为 ACE/程序化合成，用户无法知道发生了错误，且可能误以为是模型产出。
- `music_mlx.generate`（`music_mlx.py:455-468`）：
  ```python
  try:
      _gpu_guard = _mm.gpu_lock("出歌", timeout=1800)
      _gpu_guard.__enter__()
  except Exception:
      _gpu_guard = None
  ```
  锁等待超 1800s / 获锁异常时**静默无锁继续生成**，直接违背硬要求；应像 `music_workbench._gpu_lock` 一样抛错。
- `_generate_locked`（`music_mlx.py:471-506`）不校验事件里的 `id`（请求 req 带 `uuid`，但读取 `ev` 不看 id），超时/重试后旧 `done/error` 事件会串到下一次请求。
- `music_workbench.generate` 对 MLX 失败后 `mlx_ready()` 仍可能为 True（因为 `_OURS.available()`），会尝试打 `MLX_SERVE` `127.0.0.1:11296`（`music_workbench.py:348-365`）；若外部 11296 实为本服务/别的服务，行为不可控，且多等一次连接超时。
- `_music`（老 ACE 胶水，`server.py:1589-1597`）：`has_lyr` 先按 lyrics 判定，若 `instrumental=True` 且 lyrics 非空，`body["lyrics"]=""` 但 `has_lyr` 仍 True，不会设置 `audio_duration`，最终时长可能不是 `sec`。
- 修复：统一参数转发 + 抛错；`duration_seconds` 在 `try` 内校验；移除 `_video_raw` 误用（改为读音频 base64/流式 chunk）；锁获取失败必须抛；事件按 `id` 过滤并清空超时残留；MLX 失败要明确日志/错误。

### H5（中，已实测校验）MCP `submit_image` 默认 `steps=0` 必失败

- `mcp_server.py:334-341`：`_tool_submit_image(..., steps: int = 0, ...)`，worker 把它原样发给 `/v1/images/generations`（`mcp_server.py:147-154`）。
- `api_full.py:291-308 num_param` 对 `steps=0` 视为显式值（`0` 不等于 `None`/`""`），`lo=1` -> 抛 `ParamError("'steps' must be between 1 and 50")`，`images_generations` 返回 400（`api_full.py:2141`）。实测 `num_param({"steps":0},"steps",4,1,50,integer=True)` 确实抛错。
- 结果：agent 调用 MCP `submit_image` 不传 steps 时，任务永远进 error 状态。
- 修复：MCP 默认传 `None`/省略 `steps`（或 kernel 支持 `steps=0` 表示默认）；worker 里只在 `p.get("steps")` 为真时带上；加 MCP e2e 测试。

### H6（中，静态确认）批量视频/MV 参数与输出目录契约失效

- `video_batch.py:87-131`：
  - `batch(..., model="h3-4bit", ...)` 里 `_one` 构造的 q 没有 `model`（`114-122`）-> `_do_video` 用默认 `_video_mid_default()`（h3-4bit）；选 Wan2 批量出片被忽略。
  - `out_dir` 只用于 `os.makedirs(out_dir)` 并塞进 q（`118-119`）；`_do_video`（`server.py:960-968`）只取 `os.path.basename(_odir)` 作为 `outputs.path_for(..., sub=...)`，实际产物落在 `outputs/视频/<basename>`，不是调用方指定的 `out_dir`；批量目录里只有空子目录（烘焙时创建的空目录留垃圾）。
- `video_mv.py:302-311`：`_shot_local` 同样不把 `model` 放进 q；`submit(..., model="h3-4bit")` 的 model 只用于 `record_library`，MV 镜头永远 h3-4bit；`submit` 的 `out_dir` 用于关键帧和记录，但 `_do_video` 仍以 basename 写到 `outputs/视频/MV...`；`_shot_local` 传的 `out_dir` 同样不生效；`shot_dir`（`video_mv.py:448-449`）创建后没有实际用于输出。
- 修复：q 中显式带 `model`；`_do_video` 对 `out_dir` 做白名单/规范化后真正按该目录落盘（或明确返回值并让批量层按返回路径归集）；避免创建空目录；`video_batch`/`video_mv` 返回 `out_dir` 应和实际一致。

### H7（中，静态确认）H3-Image 远端出图与临时文件

- 远端小尺寸不缩回：`image_engine_h3image.generate_remote`（`image_engine_h3image.py:263-298`）把 `gen_w/gen_h`（`plan_size` 对小请求升到 4MP 的尺寸）传给远端 CLI；远端 `h3image_cli.py:55-57` 直接 `pipe.generate(width=args.width,height=args.height).save(args.output)`，输出 4MP 图回传；本地 `297` 行判断 `if (out_w, out_h) != (width, height)`，而 `plan_size` 对 1024x1024 请求返回 `out_w==width==1024`，条件为假，**不会调用 `_resize_png`** -> 用户请求 1024 得到 2048x2048（4MP）图。本地 `_generate_ours` 分支（`211-212`）则正确 resize 到 `out_w/out_h`。
- 临时文件泄漏：`_save_refs`（`339-355`）每次为 PIL 参考图创建 `tempfile.mkstemp(..., prefix="h3img_ref")`，`_generate_ours` / `generate_remote` 用完从不删除；`generate_remote` 还把 refs scp 到远端 `/tmp/h3img_ref_*` 并在远端生成 `/tmp/h3image_*.png`，从不清理 -> 本地/远端 `/tmp` 持续堆积参考图。
- `generate` 的远端失败兜底（`189-203`）设置 `self._force_local = True`，而 `unload()`（`175-177`）不重置它 -> 一次远端抖动后，本进程此后永远不再尝试远端，直到重启。
- 修复：`generate_remote` 用 `(gen_w, gen_h) != (out_w, out_h)` 判断或直接按 `out_w/out_h` 缩放；`_save_refs` 返回并清理临时文件（`try/finally`），远端生成后删除远端 refs/png；`_force_local` 加冷却时间/请求级重试而非永久开关。

### H8（中，静态确认）淘汰/响应存储/任务记录：线程安全与内存泄漏

1. `Srv.evict`（`server.py:1666-1698`）：
   - 在 `tick()` 线程（每 60s）直接遍历 `self.engines` 并 `pop`/调用 `e.unload()`，**不持有 `self.lock`**，也不走 `self.mlx` worker；可能与 `_load_impl`/`_unload_impl`/生成线程并发修改字典。
   - 循环结束调用 `_flush()`（`server.py:367-375`），从 tick 线程直接调 `mx.metal_flush/flush`；`VoiceStudio.unload` 从 tick 线程调 `mx.clear_cache()`（`voice_studio.py:360-364`），都违反「所有 MLX 调用在专属线程」约束（还可能撞上项目文档里强调的 eval 期间释放 buffer 导致 IOGPU 死锁风险）。
   - `_engine_in_use` 只检查 `_inflight`/`_video_busy`/活跃 sessions，不检查 `_image_running`；而 `do_GET` 老路由 `/image`、`/llm`、`/music` 没有 `_begin_use`，长生成期间可能被 tick 误判闲置（默认 30min，边角但存在）。
2. **过期 session 永久阻塞换视频模型**：`server.py:1158-1159` 的 `_held = [k for k,v in sessions.items() if v["kind"]=="video"]` 不过滤 `time.time()-v["last"]`，而 `self.sessions` 从不在过期时清理（只有 `session_active`/`_sessions_snapshot` 按时间过滤）。只要历史上开过一个视频 session 且未 close（浏览器崩溃、脚本异常路径、video_batch 异常未 close），之后 `load("video", 新模型)` 永远报「出片引擎还在用」。同时 `sessions` 字典无限增长。
3. `responses_store`（`server.py:478,555-560`；`api_full.py:1411,3687`）每次 `/v1/responses`（含 WS/流式）都把完整响应体存入字典，只支持显式 DELETE；长跑服务内存持续增长。
4. `music_workbench._batch_jobs`、`video_batch._jobs`、`video_mv._jobs`、`_DL_JOBS` 均无上限/过期清理；`batch_status`/`status` 在锁内只做浅拷贝 `**j`，返回的 `items/log/shots` 列表与后台线程继续 append 共享，序列化时可能不一致。
- 修复：evict 改为拿 `self.lock` 并通过 `self.mlx.call(self._unload_impl, k)` 卸载；清理过期 sessions（或 `_held` 过滤时间）；响应/任务字典加 TTL/容量上限，返回深拷贝或加锁快照；`_engine_in_use` 纳入 `_image_running`。

### H9（中，已实测部分）异常处理与请求解析健壮性

1. `H.do_POST`（`server.py:2305-2313`）只在 `api_full.handle` 外层捕获异常（`server.py:2327-2331`）；随后老路由的异常（`_run_image_v1`/`_run_image`/`_run_video_v1`/`_do_video` 的 MemGuardError/RuntimeError/参数解析、`/v1/music/generate` 的 `MW.generate`、`_download_model` 等）没有统一捕获，直接冒泡到 `BaseHTTPRequestHandler`，客户端收到空响应/连接关闭。实测 `/v1/music/generate` 非法时长即如此（见 H4）。`do_GET` 也只包了 `api_full.handle`，老 `/video`、`/image`、`/llm` 等异常同样会断连。
2. `_body_json`（`server.py:1804-1813`）：
   - `Content-Length` 超过 `limit` 时只读 `limit` 字节且不返回 413；HTTP/1.0 下会丢弃剩余 body，但处理函数仍用截断出来的 `{}` 继续跑；
   - `Content-Length` 非整数抛未捕获 ValueError；
   - `Content-Length: -1` 时 `min(-1,limit)=-1`，`self.rfile.read(-1)` 会一直读到连接 EOF（客户端不关就永久挂住 handler 线程）。`_body_multipart` 同样处理 `int(Content-Length)` 和 `min(ln,limit)`，未做负值/上限拒绝。
3. 流式断连：只有 `chat_completions` 检查 `sse()` 返回值并停生成（`api_full.py:1100,1107`）；`anthropic_messages`（`1323-1343`）、`responses_stream`（`3731-3743`）、`sse_event`/`sse_done` 不检查写失败，客户端断连后 CPU/GPU 仍继续生成直到结束；`responses_stream`/`anthropic` 也没有 chat 的 `: ping` 心跳（长 prefill 易触发客户端 90s idle 超时）。
4. `sse()` 的全局 `_SSE_LOCK`（`api_full.py:352-368`）对全部 SSE 客户端共用；`chat_completions` 在 MLX worker 线程写 SSE，若客户端不读导致 socket 阻塞，会持有锁并阻塞 MLX worker，进而让整个服务 GPU 队列冻结。`_serve_file` 无 socket 超时同理可占线程。
- 修复：`H._do_POST`/`do_GET` 全局捕获并统一映射（`MemGuardError`->503、`ParamError`->400、其余 500）；读取 body 校验 `int`/`0<=len<=limit`，超限返回 413 并 `close_connection=True`；SSE 写入加每连接锁/超时/独立发送队列，所有流式循环检查写入结果并在断连时停止生成；给所有流式补心跳。

### H10（中，静态确认）配音工作台问题

- `voice_clone`（`api_full.py:3277-3287`）：`make_sample=str(b.get("make_sample","1")).lower()` 未调用 `str()`，若客户端传 JSON 布尔 `false`，`False.lower()` -> AttributeError，被 catch 成 400「克隆失败」。应统一 `str(b.get("make_sample","1")).lower()` 或用稳健布尔解析。
- `voice_list`（`api_full.py:3212-3225`）与 `voice_delete`（`3384-3389`）在只读接口里 `srv.touch("voice")`；前端每次刷新音色列表都会刷新闲置计时，VoiceStudio 的 30min 自动卸载永远不触发——和 `neural_tts` 注释里特意避免的行为相反。应只在 speak/dub/clone 真正使用时 touch。
- `voice_speak`/`voice_dub` 直接 HTTP 线程调用 `st.synthesize`/`st.batch`（见 C4），且不走 GPU 锁；`voice_clone` 未 `_begin_use("voice")`，长克隆期间可能被换模型/淘汰。
- `_voice_ref_file`（`api_full.py:3228-3262`）接受任意 `ref_audio_path`/`audio_path` 本地路径，以及 multipart 上传无大小限制（`_body_multipart` 256MB 上限）；应限制到输出/上传临时目录并校验扩展名/时长。

### H11（中，静态确认）路径/写入边界问题汇总

- `music_workbench.batch`（`music_workbench.py:586-660`）：`out_dir` 直接 `b.get("out_dir")`（`server.py:2377-2379`）可任意绝对路径 `os.makedirs`；`_one` 里 `sub = os.path.join(out_dir, "%03d-%s" % (idx, title))`（`623-625`）的 `title` 来自请求 items 未清洗，`../..` 可创建/写入输出根之外；且主路径 MLX `_stage_audio`（`232-254`）忽略 `out_dir` 直接写 `outputs/音频`，造成契约与实际不一致。
- `voice_dub -> VoiceStudio.batch`（`voice_studio.py:544-546`）：`name` 来自请求 `b.get("name") or "批量配音"`（`api_full.py:3363`），直接拼进 `job_dir = os.path.join(base, "%s_%s" % (name, time))`，`name="../../../../tmp/x"` 可越界建目录/写 wav/mp3。
- `library_import`（`api_full.py:3054-3094`）：`src` 支持任意绝对路径，`os.path.isfile(src)` 即 `record_library`；返回项带绝对 `path`，`/out/` 的 `outputs.rel` 对根外路径退化为 basename，结合 `/tmp` 回退可能暴露同 basename 的临时文件；`kind`/`ext` 未限制。
- `load_image_any`（`api_full.py:198-226`）：`file://` 和裸本地路径会被直接打开；`images_generations` / `images_edits` 的 `image` 字段接受这种字符串（`2160, 2307`），可让服务读取任意本地图片并参与生成/变体；建议 API 输入只收 base64/data URL。
- `_voice_video_path`（`api_full.py:3323-3340`）：绝对路径同样直接放行（配音时 `ffmpeg` 读取任意视频），应限制在输出目录/上传目录。
- `/v1/music/audio` -> `music_workbench.audio_path`（`471-487`）：用 `abspath` 而非 `realpath`，允许根目录内符号链接逃逸；且不校验扩展名（可读允许目录内任意文件）。`LOCAL_MUSIC_DIRS` 包含 `~/Desktop/workspace/ComfyUI_Output`、`~/Applications/ace-step/...` 等用户目录，扩大了读取面。
- `music_workbench.reveal`（`744-753`）：任意 `os.path.isfile` 路径即可 `open -R`（Finder 定位），无根校验。
- `video_batch._decode_frame`（`32-57`）做了输出根校验，是这批接口中做得好的样本；建议把同样的校验抽成公共工具给上面所有入口。

### H12（中，部分已实测）前端/接口错位

1. **「在访达中显示」无后端实现（已实测）**：`ui/console.html:1066-1071` `outReveal` 调用 `POST /v1/outputs {"action":"reveal","path":rel}`；服务端 `/v1/outputs`（`server.py:2412-2436`）只处理 `action=="open"`，`reveal` 会落到最后的目录统计，返回 200 计数 JSON。`api()` 只按 `res.ok` 判断不抛错，前端于是提示「已在访达中显示」，实际什么都没做。实测临时 server `POST /v1/outputs {"action":"reveal","path":"x.mp4"}` 返回 `{"ok":true,"root":...,"kinds":...}`。
2. **模型页「扫描模型目录」输入框无效（已实测）**：`ui/console.html:1986-1992` 把输入框 `dir` 发给 `POST /v1/models/rescan`；`api_full.handle`（`3526-3533`）只调 `srv.scan_model_dirs()`，`Srv.scan_model_dirs`（`server.py:544-547`）只重扫启动时的 `self.model_dirs`，完全不读 `body["dir"]`。实测带 `dir` 指向含 fake 模型（config.json+model.safetensors）的目录后，`models` 仍 32，fake 模型未出现。
3. **直连 fetch 丢 `state.server`/apiKey**：
   - `ui/console.html:1495` `sendPlain` 的流式 chat 用相对路径 `/v1/chat/completions`，没带 `state.server` 和 `Authorization`；远程服务器/API key 模式下失败。`sendWithTools` 第一段用 `api()`（正确），第二段 `1595` 带了 `state.server` 但没带 Authorization。
   - `1667` `/v1/audio/transcriptions`、`4976` `/v1/music/duration`、`5211` `/v1/music/generate` 直接 `fetch`，均未带 `state.apiKey` 头；远程/带 key 部署会 401。建议统一走支持 base+auth 的 `fetchRaw()` helper。
   - `runTool`（`1357-1362, 1384-1387`）把出图/出视频模型写死为 `krea-turbo`/`h3-4bit`，不按当前模型/默认模型走；用户没装 Krea 时聊天工具出图必失败。
4. **视频「取消」不生效**：`ui/console.html:3442` 只把提示文案改成「已取消（当前镜头仍会跑完）」，没有置取消标志；多镜头循环（`3395-3415`）继续请求剩余镜头，并非“当前镜头跑完后停止”。
5. **直连 `/v1/video/generations` 的 UI 默认 MOSS/Krea 选择**：前面 C7 已说明；另外 `#i-go` 若用户挂了源图/参考图，界面默认模型为 MOSS 会 500。
6. **桌面端**：`desktop/Sources/main.swift:482-507` 状态栏「输出文件夹」在远程模式下向远端 `/v1/outputs` 要 `root`（远端机器路径），然后在本机 `NSWorkspace.open` 本地同名路径；应远程时禁用或本地缓存/提示。`Kernel.rawHealth()`（`103-154`）只支持 IPv4 数字 `inet_addr(host)`，远程主机名时回退失败，会把在线内核误判离线。
7. **冗余/死资源**：`shell/mlx_studio_shell.html`（604KB）与 `shell/run_shell.sh` 未被任何 Python/Swift/脚本引用（桌面 App 加载 `/` 即 `ui/console.html`）；`video_stream.py` 仅被 `tools/test_video_stream.py` 引用；`music_engine.py`、`music_proxy.py` 无引用；`api_full._media_stream` 空占位（C8）；`llm_engine._commit_prefix_cache` 死代码（C5）。

### H13（中，静态确认 + CI 实测）`install.sh` 与 CI

1. **`$BASE` 复用已有 venv 时未定义**：`install.sh:266-280` 只有在 `PY` 为空的分支里才 `BASE="$(command -v python3 || true)"`；若已有 `~/.venvs/mtx|h3m3|mlxstudio` 带 mlx（升级/重装最常见情况），`PY` 非空，`BASE` 未定义；后面 `install.sh:331-334` `"$BASE" -m venv "$VENV_MCP"` 在 `set -e` 下失败（有 `|| warn` 所以只 warn）-> MCP 专用 venv 建不出来，`import mcp` 检查跳过，MCP 装不上。应无条件 `BASE="$(command -v python3 || true)"` 或在复用分支用 `$PY`/`command -v python3`。
2. **ffmpeg 转发壳可能无限自递归**：`install.sh:310-320` 生成 `~/.ours/bin/ffmpeg`：
   ```bash
   EXE="$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null)"
   if [ -x "$EXE" ]; then exec "$EXE" "$@"; fi
   exec ffmpeg "$@"
   ```
   若 `imageio_ffmpeg` 未装/导入失败且系统没有 Homebrew/`/usr/local` ffmpeg（且 `PATH` 包含 `~/.ours/bin`：`env.sh:528` 中顺序是 `/opt/homebrew/bin:$HOME/.ours/bin:/usr/local/bin:$PATH`，无 `/opt/homebrew/bin/ffmpeg` 时最终会命中自己），`exec ffmpeg "$@"` 会解析到脚本自身，无限 exec 自旋（测试时表现为命令永久卡住/CPU 跑满）。应解析系统路径时排除自身目录，或找不到时 `exit 127` 报错。
3. **主 venv 不校验 Python 版本**：`install.sh:269-281` 用系统 `python3` 建主 venv；若系统是 macOS 自带 3.9，能装上 mlx 但 `h3image_pipeline.py`/`image_engine_h3image.py` 使用 `str | None`、`list | None`（PEP 604，3.9 下运行时 TypeError），`h3image` 路由/`/v1/load-model` 会炸。ACE 环境有 >=3.10 检查（`428-440`），主环境没有；应在主 venv 分支加版本检查并选用 ≥3.10 的解释器。
4. **依赖检查写错**：`install.sh:302` `for pkg in huggingface_hub safetensors imageio imageio-ffmpeg ftfy einops; do "$PY" -c "import $pkg"` —— pip 名 `imageio-ffmpeg` 不是合法 import 名（应为 `imageio_ffmpeg`），每次都会判成缺失并重装（`|| true` 掩盖）。
5. **CI 当前必挂**：`tools/check_port_sync.py` 比较 `port_minimax_h3_mlx` 与 `vendor/minimax-h3_mlx_src/minimax_h3_mlx`；当前：
   - `dit.py`：port 多了 `from typing import TYPE_CHECKING` + `if TYPE_CHECKING: from .adaln import ModulationCache`；
   - `packing.py`：port 删了 `TAG_TEXT` import（vendor 里该符号也未再使用，功能等价）。
   运行 `python3 tools/check_port_sync.py` 返回 1，打印 `❌ 不同步: dit.py / packing.py`。上一条「pyflakes 0」提交只改了 port 侧 cleanup，没同步 vendor/port 另一侧；需要二选一同步（建议把改动同步到 vendor，或改检查忽略注释性差异）。

### M1（低/中）其他代码级问题

- `server.py:3040-3090 _models_resp` 的 `it2_loaded` 未在每个循环开头初始化：
  - 若 catalog 第一条是 `builtin` 或 `h3-image*`，会 `UnboundLocalError`；
  - 当前顺序下前面非音乐条目会把 `it2_loaded=None`，掩盖了问题；但任意调整 catalog 顺序会让 builtin 条目继承上一轮音乐的 `loaded_hint`。建议循环内 `it2_loaded = None` 开头。
- `api_full.py:550-560 model_entries` 字典字面量重复 `"object": "model"` 两次（无害但应清理）。
- `server.py:2972-3017 _model_dir` 只要 `os.path.isdir(loc)` 就返回，不校验权重文件；下载中断留下的空目录会被当 `present=True`，加载才炸；建议复用 `_hf_ready`/`mlx_scan._has_weights` 类校验。
- `api_full.py:214-226 load_image_any`、`_sips_convert`：`_sips_convert` 使用临时文件/删除正确；但 `load_image_any` 对 `file://` 任意路径读取（见 H11）。
- `server.py:367-375 _flush` 在 tick 线程调用 MLX API（见 H8）。
- `pyproject.toml` 的 `py-modules` 只列了 16 个模块，缺 `mlx_mem`, `mlx_paths`, `mlx_scan`, `mlx_thread`, `h3image_pipeline`, `h3image_refvae`, `h3image_cli`, `licenses`, `msdl`, `remote_node`, `video_batch`, `video_mv`, `voice_studio`, `music_engine`, `music_duration` 等；若有人 `pip install .` 会得到缺模块的包（README 走 install.sh，但 pyproject 仍应补全或标注仅 dev 用）。
- `llm_engine.py:119-123 _vlm_kind()`、`567-576 _is_chatml()` 每次调用打开 `config.json`（`_is_chatml` 的 `json.load(open(cfg))` 不关文件），`generate/stream` 每请求多次读盘；应在 `load()` 时缓存模型类型。
- `api_full.py:2980-3018 decisions`：没传 `model` 时直接 `find_model("")` -> None -> 503，未走 `default_model_with_cap`（catalog 中 `ours/decisions` builtin 存在）；`audio_sound`/`three_d_generations` 则走了默认逻辑，行为不一致。`responses_prepare`（`1438-1445`）同样在未传 model 时直接 404/503，没有默认模型逻辑。
- `api_full.py:254-255 num_param` 的 `integer=True` 用 `int(f)` 对超大浮点会抛 OverflowError 未捕获（`1e309` 已被 finite 拦；`1e20` 可过）；边界小问题。
- `api_full.py:_size_wh`（`1838-1840`）中 `model_hi` 实际总是覆盖全局 `hi`（`if model_hi:` 两分支最终都等价于 `hi=model_hi`）；若某模型 `max_size` 配得离谱（无上限）会失去 4096 保护，建议 `hi=max(hi, min(model_hi, 6272))` 之类。
- `server.py:1770-1784 _serve_file`：`Range: bytes=5-2` 得到 `start>end`，返回 206、`Content-Length: 0`、`Content-Range: bytes 5-2/...` 非法；应 416 或按后缀处理。
- `server.py:1873-1884 _auth_ok`：只比较字符串 `"Bearer "+key`，无 `hmac.compare_digest` 常量时间；对局域网 key 存在时序侧信道（低）。
- `server.py:130-131 /v1/audio/music-generations` 等 `PATH_KINDS` 中 `/v1/images/edits` 误包含 `"tts"`（`PATH_KINDS` 第 122 行），每次图片编辑会 touch `tts` 计时，干扰 TTS 闲置卸载。
- `server.py:1584-1597 _music`：`instrumental` 与 lyrics 同时给出时缺 `audio_duration`（见 H4）。
- `desktop/Sources/main.swift:54` 仍保留开发机路径 `~/Desktop/rea/ours/mlx_server`（开源仓库应清掉/换注释或环境变量，避免个人信息残留；CI 的 private path 检查未覆盖不代表应保留）。
- `ui/console.html` 中 `state.server` 与 API key 用在部分请求上，但多处直接 fetch 未统一（见 H12）。
- `MAIL`/`mcp_server.py:503` 的 `_selfcheck` 只检查 `/health` 和 `/v1/models`，不调用任何工具；H5 这类默认参数错误无法被自检发现。

---

## 三、可优化项（性能/工程）

1. **模型清单/健康探测缓存（收益最大）**
   - `server._models_resp`（`3040-3089`）对每个 `cap=="music"` 条目都同步 `urlopen(ACE_MUSIC+"/health", timeout=4)`（当前 3 条音乐模型 -> 每次调用 3 次网络请求）；`api_full.model_entries` 调 `srv.models_resp()`；`find_model`（`652-656`）又每次重建完整列表。一次 `/v1/chat/completions` 会走 `resolve_model` + `think_budget_for` + `_load_impl`/`_catalog_entry` 等多次 `model_entries`，即一次请求约 9 次 ACE health 探测；一次 `/v1/images/generations` 里 `_model_str_field/_model_max_size/_model_field` + 模型循环（`2120-2137`）再加 `resolve_model` 又会调用多次。
   - 建议：`_models_resp` 开头只探一次 ACE health，把结果传给每个音乐条目；对模型列表做 2-5s TTL 缓存并在 load/unload/rescan/delete 后失效；`model_entries` 复用同一份结果；`images_generations` 先把目标模型 entry 取出一次，避免每个字段扫描全表。
2. **消除 `Srv.evict` 的锁/线程问题**：见 H8；同时把 tick 周期与闲置判断解耦，避免每 60s 做全量 `ps`/vm_stat/ioreg 查询（`metrics_snapshot` 多次 `gpu_util_pct()`，虽然 1.5s 缓存但每次仍 stat/ioreg 多次调用；`rss_gib` 每次 `ps` 子进程，`metrics_snapshot` 调 `rss_gib()` 3 次 + `gpu_util_pct()` 4 次，建议一次采样复用）。
3. **前端日志/历史**：`ui.console_html()` 每次请求读 310KB 文件（`ui.py:20-32`，`server.py:1936-1954`）；按 mtime 缓存内容。`/v1/music/works`、`local_square`（`music_workbench.py:490-583`）每次请求递归遍历 `~/Desktop/workspace/ComfyUI_Output`、`ACE-Step 缓存` 等大目录且无缓存，和之前资料库 Documents 卡顿同源；改成后台/定时扫描 + 索引缓存。`/v1/models` 中 `_model_dir` 模糊名匹配对每个缺失目录 `os.walk(MLX_HOME)`，大目录下放大延迟，可复用 `mlx_scan` 结果做索引。
4. **LLM 性能**：修 C5 缓存账目；`_vlm_kind`/`_is_chatml` 缓存 config；`_eos_ids`、tokenizer 编码（`_raw_stream:292-295` 与 `_reuse_prefix_cache:244` 各编码一次；`_eos_ids` 每次 encode 两个 token）缓存；`_iter` 重试时避免丢弃已生成的缓存状态；`build_chat_prompt` 的 `chat_prompt()` 里 `self.load()` 可在已加载时短路。
5. **MLX Worker 统一**：见 C3；去掉 `mlx_thread` 第二线程，减少线程与队列管理；与 `server._MLXWorker` 合并后所有引擎（图片 mflux 等）共享一个线程和队列，也让 GPU 锁语义一致。
6. **临时文件治理**：`qwen3_tts_engine.b64_to_file`（`93-107`）、`Qwen3TTSEngine.speak` 默认 `/tmp/mx_qwen3tts_*.wav`（`236`）/`audio_speech` 未指定 out_path；`h3image` `_save_refs`（`339-355`）与远端 scp refs；`music_proxy` `/tmp/mx_music_*.wav`；`voice_studio` 归一化/临时文件；统一用 `tempfile` 受控目录 + 请求结束清理；TTS 产物应落 `outputs.path_for("tts",...)` 而不是 `/tmp`（否则资料库跨重启/OS 清理后失效）。
7. **网络/下载**：`_hf_download` 与 `msdl.ms_download` 重复看门狗逻辑，可抽公共；`_resolve_pull_name` 每次 cache miss 执行 `mlx-serve pull --help` 最长 60s 且 `json.dump(m, open(cache,"w"))` 未 with-close；下载任务 `_DL_JOBS` 加 TTL/上限与并发串行。
8. **请求层**：`_body_json`/`_body_multipart` 上限拒绝 + 流式读取 + 超限 413；`_j` 统一异常捕获；理论 HTTP/1.0 每次连接新建开销，但改成 HTTP/1.1 需同时处理 keep-alive/Content-Length/chunked，不建议轻改（现有 HTTP/1.0 + Content-Length 是有意为兼容性）。
9. **视频/图片流式**：`_media_stream2` 只有 progress/complete 两态，可复用真实 diff 进度（`Engine.on_step_done` 已接 `_step_done`）而不是只在开始/结束发；`video_generations` stream 实现或明确拒绝；图片 `preview` 已有 `res.video` 帧数据，不必再起 ffmpeg 子进程读盘（`_video_preview` `1975-1984`）。
10. **重复/死代码清理**：`server._v1_image/_v1_video/_v1_music/_v1_load` 老路由与 `api_full` 功能重叠（`Srv._v1_image` 还调用了不存在的 `self._j`，若被调用会 AttributeError）；`server._music` 是旧 ACE 胶水而 `MW.generate` 已有更完整；统一或标注 legacy；删除未引用的 `shell/`、`video_stream.py`、`music_engine.py`、`music_proxy.py` 或补 README 说明。
11. **install.sh**：见 H13；另 `pip install -q $ACE_PINS` 未加引号按空格拆分，版本 pin 较多，建议列数组/换行；装完自检可加 `import mflux, ensemble`；CI 加 `pyflakes`（自有代码）、`check_port_sync` 和最小 API 冒烟（例如用临时端口测试 `/out/` 校验、模型列表、参数 400）。
12. **测试**：仓库目前无 pytest 自动化测试（只有 `smoke_*.py` / 手动脚本），上述 C1/C5/C7/C8/H1/H5/H12 都是可被单测稳定捕获的回归点；建议先为 `server.handle`/`api_full.handle` 造 fake handler+srv 的轻量测试（本次排查已用这种方式验证 C1/C7/C8/H5/H12）。

---

## 四、本次验证记录

在本机以临时目录（scratchpad）为输出根，不触碰用户输出目录/模型目录：

1. `python3 -m compileall -q -x ...`：通过；`tools/check_catalog.py`：通过；`tools/check_private_paths.py`：通过；所有 `*.sh` `bash -n`：通过；`pyflakes`（自有 95 文件 + port 层）：0。
2. `python3 tools/check_port_sync.py`：退出码 1，`❌ 不同步: dit.py / packing.py`。
3. 临时启动 `server.py --port 18999`（Python 3.11，无 numpy/mlx 不影响路由验证）：
   - `GET /out//etc/passwd` -> 200，9350 字节；
   - `POST /v1/images/generations {"prompt":"x","stream":true}` -> SSE `swork() takes 0 positional arguments...`；
   - `POST /v1/video/generations {"prompt":"x","stream":true}` -> 空响应；
   - `POST /v1/music/generate {"prompt":"x","duration_seconds":"abc"}` -> 服务端 `ValueError: could not convert string to float: 'abc'`，客户端空响应。
4. 临时启动 `server.py --port 18998`（系统 Python 3.9 + numpy）：
   - `POST /v1/audio/sound-generations {... "stream":true}` -> SSE `swork() takes 0 positional arguments...`；
   - `POST /v1/outputs {"action":"reveal",...}` -> 返回目录统计 JSON（未执行 reveal）；
   - 带 `dir` 的 `POST /v1/models/rescan` -> `models: 32`，新目录未被扫入。
5. 进程内单元验证：
   - `api_full.num_param({"steps":0},...)` -> `ParamError: 'steps' must be between 1 and 50`；
   - `video_mv._resolve("/etc/hosts")` -> `/etc/hosts`；`_resolve("../vroot2/x.png")` -> 跨 sibling 目录成功；
   - `video_generations` fake srv：捕获 q 仅含 prompt/sec/steps/seed/width/height/first_frame_image/model，`applied` 却报 audio/ref_videos/num_frames；121 帧传入得到 `sec=4.84`；
   - MOSS/MFlux `images_edits`/`images_generations(negative_prompt)` -> 500「moss-image-sft 暂不支持条件生成」；
   - `TTSEngine()._kokoro_ready=lambda:True; load()` -> `pipe` 仍为 None；
   - `_models_resp()` 在现有 catalog 顺序下 builtin 的 `loaded_hint` 为 None（说明该 bug 是顺序相关的潜在问题，未被当前顺序触发）。

## 五、覆盖与限制

- 逐行读过：`server.py`（全 3,464 行）、`api_full.py`（全 3,743 行）、`cap_engines.py`、`engine.py`、`llm_engine.py`、`music_workbench.py`、`music_mlx.py`、`qwen3_tts_engine.py`、`voice_studio.py`、`video_batch.py`、`video_mv.py`、`image_engine.py`、`image_engine_mflux.py`、`image_engine_h3image.py`、`image_advanced.py`、`outputs.py`、`mlx_paths.py`、`mlx_thread.py`、`mlx_mem.py`（重点段）、`video_stream.py`、`ui.py`、`mcp_server.py`、`install.sh`、`clean.sh`、`run_local_dev.sh`、`desktop/Sources/main.swift`、`ui/console.html`（关键生成/模型/音频/输出/对话 JS 段）、`mlx_scan.py`、`msdl.py`、`licenses.py`、`music_duration.py`。
- 未逐行：`vendor/`、`vendor_src/`、`ace-step-engine/` 第三方源码，`port_wan2_mlx`、`h3image_refvae.py`、`h3image_pipeline.py` 细节，桌面打包脚本 `package.sh`、`tools/*` 探针脚本；`shell/mlx_studio_shell.html` 仅做引用检查。
- 本机没有 mlx / 模型权重，C3/C4/C5 的 MLX 运行时异常未在真机复现；但 C5 已对照 `~/.venvs/mtx` 中实际 `mlx_lm/generate.py` 的 `prompt_cache` 处理逻辑，逻辑链完整。
- 结论中 `file:line` 以 HEAD `3bf09bd` 工作区为准；未修改任何源码（仅新增本报告文件）。
