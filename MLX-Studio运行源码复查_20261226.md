# MLX Studio 运行源码复查（2026-12-26）

- **排查对象**：`/Users/feng/.ours/mlx_studio/`（launchd `com.ours.mlxstudio` 实际运行目录；进程 `/Users/feng/.venvs/mtx/bin/python .../mlx_studio/server.py --port 11251 --idle-evict-secs 1800`）。
- **不是** `/Users/feng/Desktop/开源/MLX-Studio`（12/19 开源快照）也不是 `/Users/feng/.ours/mlx_server`（旧目录）或 `/Applications/MLX Studio.app/.../kernel`（打包副本）。
- **对比基线**：运行目录与 12/19 仓库快照的 `server.py`、`api_full.py`、`music_workbench.py`、`music_mlx.py`、`music_duration.py`、`outputs.py`、`mcp_server.py`、`video_mv.py`、`image_engine_h3image.py`、`model_catalog.json`、`ui/console.html`、`desktop/Sources/main.swift` 均不同；运行目录还多了 `gen_contract.py`、`yue_romanize.py`、`env.sh`、`*.bak-*`、`library.json`、`err.log` 等。上一份报告（`MLX-Studio深入排查报告_20261226.md`）只对 12/19 快照有效，已加警示；本报告只以运行目录为准。
- **验证方式**：阅读运行目录当前源码；用临时端口 `18997/18998/18999` + 临时 `MLX_OUT_DIR` 启动运行目录的 `server.py`（不碰真实输出目录/模型目录），以及进程内直接调用运行目录的 `api_full / music_duration / music_workbench / video_mv`。本机 Python 3.11 无 mlx/numpy/PIL，因此不加载真实模型；标「已实测」的是逻辑/路由层复现。

## 一、在运行代码上已确认修复的（user 已修的两项）

1. **`/out//etc/passwd` 任意文件读取 — 已修复**
   - `server.py:1956-1971` 现在只认 `outputs.abs_from_rel(name)`（`outputs.ROOT` 内），删除 `/tmp` 与 `here/out` 两个回退；`..`/`\x00` 直接 400。
   - 实测：临时启动运行目录 `server.py --port 18997`，`GET /out//etc/passwd` 返回 `404`（不再是 200/9350 字节）。
2. **`_media_stream2` 零参 `work()` 被 `work(emit)` 调 — 已修复**
   - `api_full.py:2120-2151` 新增 `_call_work(work, emit)`，用 `inspect.signature` 判断是否要传 `emit`。
   - 实测：临时运行目录 server `POST /v1/images/generations {"prompt":"x","stream":true}` 现在 SSE 先回 `progress`，随后是真实的引擎错误 `No module named 'mflux'`（本机测试环境没装 mflux），不再是 `swork() takes 0 positional arguments...`；进程内 `_call_work` 对零参/一参函数均验证正确。

## 二、运行代码上仍然存在的旧报告问题（已按运行源码重新对位）

| 旧编号 | 运行源码状态 | 运行代码位置 / 实测 |
|---|---|---|
| C2 模型根路径分裂 | **本机被软链掩盖，装新机仍会坏** | 运行机 `env.sh` 末尾有手工追加的 `MLX_HOME=${MLX_HOME:-$HOME/mlx-models}`（env.sh 不在 install.sh 模板里），且 `~/.ours/models -> ~/mlx-models/models`、`~/.ours/quant -> ~/mlx-models/quant` 是手建软链；运行目录 `install.sh` 仍没有导出 `MLX_HOME`/建软链，`image_engine_mflux.py:34-67`、`voice_studio.py:59-123`、`qwen3_tts_engine.py:59-65` 仍硬编码 `~/.ours`。新机按 install.sh 安装仍会「下载到 `~/mlx-models`、引擎不到」。另外 `_model_roots`（`server.py:3074-3087`）仍未包含 `HF_HOME`：运行机 `~/mlx-models/cache/huggingface/hub/models--...whisper...` 实际存在，但 `/v1/models/delete` 的 realpath 校验会拒绝删除 whisper（界面却显示可删）。 |
| C3 全局 GPU 锁绕过 + 双 MLX Worker | **仍在** | `grep` 全部加锁点仍只在 `server.py` 老路由、`music_workbench.py:680/1063`、`ace_serial_app.py`；`api_full.py` 的 `/v1/images/generations`（`2152-2306`）、`/v1/images/edits`（`2314` 起）、`/v1/audio/speech`（`2480` 起）、`/v1/voices/*`（`3296` 起）、`/v1/decisions`（`3065` 起）、`/v1/embeddings` 仍不拿锁；`server._MLXWorker` 与 `mlx_thread._WORKER` 仍是两套线程。运行目录的 `tools/check_serial.py` 只检查 `server.py`，所以对 `api_full` 的绕过是“体检通过、实际未管”。 |
| C4 流式/语音/配音/决策在 HTTP 线程跑 MLX | **仍在** | 运行 `api_full.py`：Anthropic 流式 `1350`、Ollama chat `1619`、Ollama generate `1657`、`responses_events` `3717` 仍直接 `eng.stream`；`load_llm` 调用同 `C6`；`audio_speech`、`voice_speak`、`voice_clone`、`voice_dub`、`decisions` 仍直接调用模型/`VoiceStudio`，无 `srv.mlx.call`。 |
| C5 LLM 前缀缓存三处错账 | **仍在（`llm_engine.py` 与 12/19 快照逐字节相同）** | 运行目录 `cmp -s llm_engine.py /Users/feng/Desktop/开源/MLX-Studio/llm_engine.py` 退出 0；`_pcache_ids` 只记 `ids[:n]`、`_raw_stream` 结束只拼 `_gen_ids`、`_commit_prefix_cache` 死代码、全命中重复 `ids[-1]`、`_no_eos_processor` 用完整 prompt 长度。 |
| C6 非 chat 端点忽略 `model` + 假回执 | **仍在** | 运行 `api_full.py` 只有 `1077`（chat）传 model；`1238`（completions）、`1297/1307`（compact）、`1330`（anthropic）、`1480`（responses_prepare）、`1547`（ollama? 实为 `ollama_generate` 附近）、`1609`（ollama_chat）、`1648`（ollama_generate）、`3090`（decisions）均无参 `load_llm()`。`server._load_impl` 的 llm 缺权重回退默认 `LLMEngine()` 并改写 `model_id` 仍在（`server.py:1199-1256`）。 |
| C7 MOSS/Z-Image 条件生成 500 | **仍在，已实测** | 运行目录 `image_engine_mflux.py:195-197` 仍 `raise NotImplementedError`；`api_full.py:2247` / `2395` 仍 `hasattr` 后调用。进程内用运行目录 `api_full.images_generations(model="moss-image-sft", negative_prompt="blurry")` 实测返回 `500 {'error': {'message': 'moss-image-sft 暂 不 支持 条件 生成'}}`；`images_edits` 同样。`model_catalog.json` 中 MOSS 仍是 `default:true` 且 `downloadable:false`、无 `ms/pull`。 |
| C8 video 参数丢失 / 25fps / Wan 帧数 / stream 空响应 | **仍在，已实测；加了 gen_contract 外壳但 q 没变** | 运行 `api_full.py:2843-3017`。进程内 fake srv 捕获 `video_generations` 的 q：仅 `prompt/sec/steps/seed/width/height/first_frame_image/model`；传入 `reference_images/ref_images/audio/ref_videos/sound:false/num_frames:121` 后 q 仍没有这些字段；`applied` 却回报 `audio:true, ref_images:1, ref_videos:1, num_frames:121`；`sec='4.84'`（`num_frames / 25.0`，`2944` 行），Wan2 会算成 113 帧。`sound:false` 未处理；`stream:true` 仍走空 `_media_stream`（`3014-3015`，实测空响应）。`turbo` 仍找 `find_model(...).get("path")`（entry 没有 path，回退到 `h3-mlx-4bit`），`turbo` 未写进 q；`preview_frames` 仍不用。 |
| C9 MV 任意本地文件 / 前缀绕过 | **仍在，已实测** | 运行 `video_mv.py:98-110` `_resolve()` 仍对绝对路径直接 `os.path.isfile` 返回；相对路径 `startswith(normpath(root))` 无分隔符边界。实测运行目录 `_resolve("/etc/hosts")` -> `/etc/hosts`；`_resolve("../vroot2/x.png")` 跨 sibling 目录成功。`music` 字段（`video_mv.py:424`）可把任意本地音频混进输出 MV 回传。 |
| H2 TTSEngine Kokoro 永不加载 | **仍在（`cap_engines.py` 与快照相同）** | `cap_engines.py:188-202` `__init__` 置 `backend="macos-say"`，`load()` 首条件 `self.backend == "macos-say"` 直接 return。 |
| H3 unload-all / delete / roots | **仍在** | 运行 `server.py:2642-2655` `/v1/unload-all` 仍只 `srv.unload(k)` + `_ace_stop()`，不调 `MW.stop_our_mlx()`/`MW.unload_music()`；`/v1/models/delete` 对 music 仍不先停子进程；`_model_roots` 仍缺 HF 根（见 C2）。 |
| H4 出歌链路 | **仍在 + 新增 `music_duration` 崩溃** | 运行 `music_workbench.py:624-648`：`duration_seconds:"abc"` -> `647` 行 `float(raw_dur or 0)` 抛 ValueError（实测运行目录 `MW.generate` 抛 `could not convert string to float: 'abc'`）；`audio_music`（`api_full.py:2605`）的 `task/cot/ref_audio/src_audio/track_classes` 仍只回显不传；`2769` 流式仍用 `_video_raw` 读音频；`audio_music` 的 MLX `except Exception: pass` 仍静默降级；`music_mlx.py:531-534` 获锁异常仍吞掉继续无锁；`music_mlx.py:545-563` 仍不校验事件 id；`server._music` 的 instrumental+lyrics 缺 `audio_duration` 仍在原文件逻辑。 |
| H5 MCP `submit_image` steps=0 | **仍在（music 工具已改进，image 没改）** | 运行 `mcp_server.py:153` worker 仍发 `"steps": p.get("steps", 0)`；`mcp_server.py:343-348` 默认 `steps=0`；运行 `api_full.py:291-308 num_param` 与原版相同，`steps=0` 抛 `ParamError`（lo=1）。 |
| H6 批量视频/MV 契约 / 模型 | **仍在 + 新增 MV 默认模型错位** | `video_batch.py:114-122` q 仍无 model；`_do_video` 仍按 `basename(out_dir)` 写到 `outputs/视频/<basename>`。`video_mv._shot_local`（`302-311`）q 仍无 model；运行 `video_mv.submit` 默认已改成 `model="h3-8bit"`（`407-408`），但 `_shot_local` 不传 model -> `_do_video` 实际仍用默认 `h3-4bit`；record/返回却写 h3-8bit。 |
| H7 H3-Image 远端 | **仍在 + 新增硬编码内网主机** | 运行 `image_engine_h3image.py:277` 仍用 `(out_w,out_h) != (width,height)` 判断 resize（1024 请求远端出 4MP 不缩回）；`_save_refs`（`319-332`）仍不清理临时参考图；运行代码**新增** `image_engine_h3image.py:46-48` 默认 `REMOTE_HOST="fmstudio@192.168.31.249"`、`REMOTE_PY="/Users/fmstudio/.venvs/h3m3/bin/python"`、`REMOTE_CLI="/Users/fmstudio/.ours/mlx_studio/h3image_cli.py"`，并删除了 `_remote_host()` 对 remote_node/env 的读取和空配置报错 —— 会把内网 IP/用户名带进开源同步；在本机以外会无条件尝试 SSH 到该内网地址。`tools/check_private_paths.py` 在运行目录已对这三行报 ❌。 |
| H8 evict/sessions/responses/任务记录 | **仍在** | 运行 `server.py:1666` `evict` 仍在 tick 线程直接 `pop/unload` + `_flush()`；`1158-1159` `_held` 仍不过滤过期 session；`responses_store`、`_batch_jobs`、`_jobs` 等仍无 TTL/上限。 |
| H9 异常处理 / 请求解析 | **仍在，已实测新触发** | 运行 `server.py:2309-2353` `_do_POST` 仍只在 `api_full.handle` 外 catch；`/v1/music/generate` 的异常直接冒泡。临时运行目录 server 上 `POST /v1/music/generate {"duration_seconds":"auto","instrumental":true}` 因 `music_duration` 崩溃返回空响应（日志 `UnboundLocalError`）；`_body_json`/`_body_multipart` 负 Content-Length、超限截断未改。 |
| H10 配音 | **make_sample 布尔 bug 已修；其余仍在** | 运行 `api_full.py:3370` 已改成 `str(b.get("make_sample","1")).lower()`（这处已修）；但 `voice_list`/`voice_delete` 仍 `touch("voice")`（`3296` 起 / `3468` 起），`voice_studio.py:545` `job_dir = os.path.join(base, "%s_%s" % (name, ...))` 的 `name` 仍可路径穿越，`_voice_ref_file` 仍接受任意 `ref_audio_path`，配音合成仍 HTTP 线程直调 `mlx_audio`。 |
| H11 路径/写入边界 | **仍在** | 运行 `music_workbench.py:983-985` `sub = os.path.join(out_dir, "%03d-%s" % (idx, title))` 仍用原始 `title`（新加的 `safe_name` 只保护最终音频文件名，不保护子目录）；`out_dir` 仍可任意绝对路径；运行 `outputs._audio_out_path` 只改成品名；`_stage_audio`（`447-471`）仍忽略 `out_dir` 写回统一音频目录 -> 批量 MLX 路径实际不进批次目录。`library_import`、`load_image_any`、`_voice_video_path`、`audio_path` 的边界问题同旧报告。 |
| H12 前端 | **仍在** | 运行 `ui/console.html` 仍：`outReveal` 调 `/v1/outputs action=reveal`（`1086-1094`），但运行 `server.py:2424-2455` 仍只有 `action=open`，`action=reveal` 返回目录统计 200（临时运行目录 server 已复现）；模型页 `2029` 仍传 `dir` 给 `/v1/models/rescan` 而被忽略；`1516/1616/1688/5304/5712` 等处直连 fetch 仍缺 `state.server`/API key（新增的粤拼预览 `5385` 也直接 `fetch('/v1/music/romanize')`，同样缺 base/auth）；`3552` 视频取消仍只改文案；`runTool` 出图/出片模型仍写死。 |
| H13 install.sh / 工具 | **仍在，且运行环境自检有报错** | 运行 `install.sh:271/334/302/318` 的 `$BASE` 未定义（复用 venv 时 MCP venv 建不出）、`import imageio-ffmpeg` 非法、ffmpeg 转发壳可能自递归、主 venv 不校验 Python≥3.10 均未改；运行目录 `install.sh:602` 模板是 `MLX_WIRED_LIMIT_GIB:-0`，但运行 `env.sh:76` 当前是 `auto`（旧生成物 + 手工追加段未同步）-> `python3 tools/check_serial.py --root ~/.ours/mlx_studio` 报 1 项不合格（`MLX_WIRED_LIMIT_GIB=auto`）。运行目录 `tools/check_private_paths.py` 对当前源码/日志共报 8108 行（大量为 err.log / *.bak；但 `image_engine_h3image.py:46-48` 是真源码违规），同步前必须清理。 |

## 三、运行代码上发现的**新增**问题（12/19 快照里没有）

### N1（高，已实测）`music_duration.estimate(instrumental=True)` 必抛 UnboundLocalError

- 位置：运行 `music_duration.py:301-359`。`struct_agg` 只在 `else:`（非纯音乐）分支里 `struct_agg = {}`（`310`），但 `if struct_agg:`（`352`）在 `if instrumental:` 分支也会执行；纯音乐时变量未赋值。
- 实测：
  - `MD.estimate("la la", instrumental=True)` -> `UnboundLocalError: local variable 'struct_agg' referenced before assignment`。
  - 临时运行目录 server `POST /v1/music/duration {"lyrics":"la la","instrumental":true}` -> `500 {"error":{"message":"cannot access local variable 'struct_agg' ..."}}`。
  - `POST /v1/music/generate {"prompt":"x","duration_seconds":"auto","instrumental":true}` -> `music_workbench.py:638` 调 `MD.estimate(...)` 抛同一异常；`srv.mlx.call` 抛回 `_do_POST` 无捕获 -> 客户端空响应、服务端 traceback。
- 影响：界面「自动时长」+「纯音乐」组合直接不可用；`/v1/music/duration` 与 `/v1/music/generate` 且 `audio_music` 的 auto 分支虽 catch 但会退化成 60 秒默认。
- 修复：在 `if instrumental:` 分支（或函数开头）先初始化 `struct_agg = {}`；给 `estimate("", instrumental=True)` 加单测。

### N2（中，已实测）`/out` 修复后，Qwen3-TTS 的 `/tmp` 输出变成 404

- `qwen3_tts_engine.py:236` 仍默认 `out_path = "/tmp/mx_qwen3tts_%d.wav"`；运行 `api_full.audio_speech` 神经通路 `2554` 调 `neural.speak(...)` **不传 `out_path`**，随后 `2583 record_library("audio", out, ...)`、`2587/2595 out_url(h, out)`。`outputs.rel("/tmp/...")` 在根外退化为 basename，返回 `/out/mx_qwen3tts_....wav`。
- 现在 `/out/` 只服务 `outputs.ROOT`（`server.py:1956-1971`），不再回退 `/tmp`：
  - 运行机 `library.json` 里实际有一条 `/tmp/mx_qwen3tts_1798293665054.wav`；
  - 实测该 URL `GET http://127.0.0.1:11251/out/mx_qwen3tts_1798293665054.wav` 返回 **404**（`/tmp` 文件存在、输出目录内无同名文件）。
- 同类：`library_import`（运行 `api_full.py:3138-3178`）相对路径找不到时仍回退 `/tmp/basename`，导入后 URL 同样 404；`outputs.rel` 对根外路径回退 basename 的调用方需要一起清理。
- 修复：`Qwen3TTSEngine.speak` 默认 / 调用方传入 `outputs.path_for("tts","mx_tts",...)`；`record_library`/`out_url` 只对输出目录内路径生成 `/out/` URL（根外路径返回明确错误或复制进输出目录）；清理/迁移已有 `/tmp` 资料库条目；`library_import` 删除 `/tmp` 回退。

### N3（高，源码静态 + 工具实测）运行 `image_engine_h3image.py` 硬编码内网 IP / 用户名 / 家目录

- 运行 `image_engine_h3image.py:46-48`：
  ```python
  REMOTE_HOST = os.environ.get("H3IMAGE_REMOTE", "fmstudio@192.168.31.249")
  REMOTE_PY = os.environ.get("H3IMAGE_REMOTE_PY", "/Users/fmstudio/.venvs/h3m3/bin/python")
  REMOTE_CLI = os.environ.get("H3IMAGE_REMOTE_CLI", "/Users/fmstudio/.ours/mlx_studio/h3image_cli.py")
  ```
- 同时 `_remote_host()`（读取 `remote_node` / `~/.ours/node.json` / `H3IMAGE_REMOTE` 且空则返回 ""）被删，`generate_remote` 开头原来的空配置报错也被删。
- 后果：a) 开源/同步回仓库会泄露内网 IP、用户名、家目录路径（`tools/check_private_paths.py` 在运行目录对这 3 行报 ❌）；b) 任何没有 H3-Image 本地权重、也没配远端的环境都会无条件尝试 SSH 到 `192.168.31.249`，在不相关网络里超时或把提示词/参考图发到该私网地址；c) 与仓库版 remote_node 配置语义不一致。
- 修复：恢复 `_remote_host()` / `remote_node` 的方式，硬编码默认值改为 `""`；需要远端时通过 env/node.json；同步回仓库前跑 `check_private_paths`。

### N4（中，静态）`video_mv.submit` 默认模型改成 `h3-8bit`，但实际仍跑 `h3-4bit`

- 运行 `video_mv.py:407-408` `def submit(..., model="h3-8bit")`；`_shot_local`（`302-311`）构造 q 没有 `model`；`_do_video` 无 `q["model"]` 时用 `Srv._video_mid_default()`（`server.py:513-520`，默认 `h3-4bit`）。
- 远端分支 `_shot_remote_node` 的 payload 也没有 `model`，远端 `/v1/video/batch` 也不传 model。结果：MV 默认实际总是 4bit，但 `record_library("video", mv_path, model, ...)`（`video_mv.py:513-514`）记 h3-8bit，返回/日志也声称 8bit。
- 修复：`_shot_local` / 远端 batch 显式带上 `model`，并让 batch 的 `_one` 也放入 q。

### N5（中，静态）`music_workbench` 新增人声/粤语处理中的细节问题

- 标签里解析出的语言没有真正传给引擎：`music_workbench.generate`（`547-780`）里 `vlang` 由 `tag_lang` 兜底（`558-560`），但 MLX 分支调用 `_OURS.generate(..., language=payload.get("vocal_language"), ...)`（`680-687`）用的是原始 payload，不是 `vlang`；closed-source `body` 和 ACE 兜底（`740`/`768`）也用原始 `payload.get("vocal_language")`。当用户只通过 `[Verse 1｜男声 粤语]` 标签指定语言而 `vocal_language` 为空时，`yue` 只进了提示词描述符，没进引擎 `options["language"]`。
- `audio_music`（`api_full.py:2634`）默认 `lang = b.get("vocal_language") or b.get("lang") or "en"` 是 `"en"`，传给 `MW.generate` 后 `vlang` 因非空不会采用 `tag_lang`，标签语言对 `/v1/audio/music-generations` 完全无效。
- `parse_lyric_tags`（`music_workbench.py:146-191`）：`_TAG_RE` 把任意整行 `[...≤60 字]` 当段落标签；`_canon_section` 对未知标签注释说“只留 ASCII”，但 `re.sub(r"[^\w\s\-]", "", ..., re.UNICODE)` 中 `\w` 包含中文，未知中文标签仍原样保留（注释与行为不一致）。像 `[笑]`/`[oh]` 这类歌词旁白会被改写成 `[Verse]` 或压缩；建议只对白名单结构词做标签解析，其余保留为歌词。
- `to_cantonese_chars`（`music_workbench.py:532-545`）对全文做单字替换（`不->唔`、`了->咗`、`他/她/它->佢` 等），会改到不在词表里的词（如「不过」→「唔過」、「了解」→「咗解」）；属启发式转换，建议按词/白名单处理或默认关闭（目前需 `cantonese_chars` 显式开启，风险较低）。
- `music_mlx.start()`（`music_mlx.py:384-386`）每次起引擎 `open("/tmp/ace_engine.log", "a")` 且从不关闭旧 `_elog` 文件句柄；反复换模型/重启会泄漏 fd，日志无限增长且含提示词/歌词（/tmp 默认权限）。
- `music_mlx.generate` 锁获取失败静默继续（`531-534`）与事件不校验 `id`（`545-563`）仍在。

### N6（中，静态）运行 `env.sh` 与 `install.sh` 模板不一致，`check_serial` 当前报红

- 运行 `env.sh:76` `MLX_WIRED_LIMIT_GIB=${MLX_WIRED_LIMIT_GIB:-auto}`；运行 `install.sh:602` 模板已是 `0`。`tools/check_serial.py` 期望 `0`，在运行目录执行会返回 1：`env.sh 里 MLX_WIRED_LIMIT_GIB=auto —— 串行 的话 应该 是 0`。
- 运行 `env.sh` 末尾 `MLX_HOME`/`MODELSCOPE_CACHE`/`HF_HOME` 覆盖段是手工追加，不在 `install.sh` 模板中；`install.sh` 重装会把它冲掉（只剩 `~/.ours` 路径）。同步/修复时需要把这一段正式写进 install.sh 模板，或统一路径常量。

### N7（低，静态）其他运行目录差异

- 运行 `server.py` `/v1/load-model` / `/v1/unload-model` 新增 `_force = body.get("engine","")`；`api_full._engine_kind_for_model` 的 `cap_map` 仍对未知 cap 回落 `"llm"`；`/v1/load-model` 传未知 `engine`/未知 `model` 仍可能回 `loaded:true` 但没真正加载（低风险，建议校验 engine 在允许集合内）。
- 运行 `mcp_server._job_path`（`90-91`）仍 `os.path.join(JOB_DIR, job_id + ".json")` 未清洗 `job_id`，`job_status` 可读 JOB_DIR 外任意 `.json`（本地 MCP 低风险）。
- 运行 `desktop/Sources/main.swift` 仍保留开发机路径 `~/Desktop/rea/ours/mlx_studio`；`openOutputFolder` 远程模式下仍打开远端 root 本地路径（旧问题未变）；新增编辑菜单/`--dump-menu` 是正常改进。
- 运行目录 `library.json` / `err.log` / `*.bak-*` / `probe_ms*.py` / `env.sh.bak*` 等运行残留不属于源码；`check_private_paths.py` 在当前目录报 8108 行，绝大多数来自这些文件。

## 四、给“是否同步回仓库”的建议

**不要直接整目录同步**。运行目录混有：
- 含本机绝对路径的 `env.sh`、`*.bak-*`、`err.log`、`library.json`、`.gpu_loaded.old`、`__pycache__/`、`mlx_studio.egg-info/`、`mlx-studio_逆向报告.md` / `逆向规格.md`；
- 源码里真违规的 `image_engine_h3image.py:46-48`（`fmstudio@192.168.31.249`、`/Users/fmstudio/...`）；
- 手工追加的 `MLX_HOME` 覆盖段（install.sh 模板没有对应段）。

如果要做带 git 历史的版本：
1. 新建分支（不动主分支），按黑名单排除上述运行数据/备份/日志/缓存/第三方大目录（`ace-step-engine/`、`vendor*/`、`krea2_engine_src/`、`minimax-h3_mlx_src/`、`__pycache__/`、`*.bak-*`、`*.log`、`library.json`、`env.sh`、`egg-info` 等），并按用户给的清单排除 `env.sh`、`*.log`、`*.bak-*`、`__pycache__`、`ace-step-engine/`、`vendor*/`、`krea2_engine_src/`、`minimax-h3_mlx_src/`。
2. 先修掉/回退 N3 私有地址、N1 的 `struct_agg`、N2 的 `/tmp` TTS 输出、N4 的 MV model 默认不一致，再同步；否则等于把当前运行版的已知回归带进开源仓库。
3. 把运行 `env.sh` 的 `MLX_HOME`/`HF_HOME`/`MODELSCOPE_CACHE` 覆盖段正式补进 `install.sh` 模板，并处理 `~/.ours/models|quant -> ~/mlx-models/...` 软链（或统一所有引擎走 `mlx_paths`，不要硬编码 `~/.ours`），然后清掉 `env.sh` 与模板的 `MLX_WIRED_LIMIT_GIB` 不一致。
4. 同步后至少跑：`tools/check_catalog.py`、`tools/check_private_paths.py`（排除运行日志）、`tools/check_serial.py --root <目标>`、`compileall`、`pyflakes`，以及本报告中的临时端口 API 冒烟（`/out//etc/passwd` 404、`/v1/images/generations stream:true` 不抛签名错、`/v1/music/duration instrumental` 不 500、`/v1/music/generate` 非法/自动纯音乐不空响）。

## 五、本次运行源码验证摘要

| 检查 | 结果 |
|---|---|
| `GET /out//etc/passwd`（临时运行目录 server :18997） | 404（旧 C1 已修） |
| `POST /v1/images/generations {"prompt":"x","stream":true}` | SSE error `No module named 'mflux'`（旧 H1 已修，不再签名 TypeError） |
| `POST /v1/music/duration {"lyrics":"la la","instrumental":true}` | 500 `UnboundLocalError: struct_agg`（N1） |
| `POST /v1/music/generate {"duration_seconds":"auto","instrumental":true}` | 空响应 + 服务端 `UnboundLocalError` traceback（N1） |
| 进程内 `MW.generate({"prompt":"x","duration_seconds":"abc"})` | `ValueError: could not convert string to float: 'abc'`（H4） |
| 进程内 `MD.estimate("la la", instrumental=True)` | `UnboundLocalError: struct_agg`（N1） |
| 进程内 `video_mv._resolve("/etc/hosts")` | 返回 `/etc/hosts`（C9） |
| 进程内 live `api_full.images_generations(moss, negative_prompt)` | 500 `moss-image-sft 暂不 支持 条件 生成`（C7） |
| 进程内 live `video_generations` fake srv 捕获 q | 缺 `ref_images/audio/ref_videos/num_frames/sound`；`sec="4.84"`；`applied` 误报（C8） |
| `POST /v1/outputs {"action":"reveal"}`（临时运行目录 server） | 200 目录统计 JSON，未执行 reveal（H12） |
| `GET /out/mx_qwen3tts_1798293665054.wav`（真实运行服务 :11251，只读） | 404；`/tmp` 文件存在，`library.json` 有该条记录（N2） |
| `python3 tools/check_serial.py --root ~/.ours/mlx_studio` | 1 项不合格：`MLX_WIRED_LIMIT_GIB=auto`（N6） |
| `python3 tools/check_private_paths.py`（运行目录） | 主源码违规 `image_engine_h3image.py:46-48`；其余大量为日志/备份（N3） |

**限制**：运行目录没有独立 git 历史；本次未修改运行目录任何源码或数据（临时 server 使用独立端口与临时输出目录）；因本机测试 Python 无 mlx/numpy/PIL，真实模型加载/推理路径未执行；C3/C4/C5 的 MLX 运行时异常仍需在真实 mtx/ace venv 上做短请求验证。
