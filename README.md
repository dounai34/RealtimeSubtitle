# RealtimeSubtitle — 实时视频翻译悬浮字幕

监听系统正在播放的声音（WASAPI loopback，不需要麦克风），实时语音识别 + 翻译，以悬浮字幕窗叠显在视频窗口上方。目标端到端延迟 **2–4 秒**。

默认开箱组合：**faster-whisper small + argos 离线翻译（本地运行，不上传任何数据）+ PySide6 悬浮窗**，有 NVIDIA 显卡时自动切 CUDA，无卡自动回退 CPU。

## 功能

- **系统声音捕获**：pyaudiowpatch（WASAPI loopback）为主，soundcard 回退；silero-vad 流式分段（静音断句 + 超长强制切分），无 VAD 环境降级为定时分段。
- **语音识别**：faster-whisper（tiny/base/small/medium/large-v3 可选），自动检测语言或手动指定；模型进程级缓存，启停不重载。
- **翻译**：`Translator` 接口 + 5 种实现 —— argos 离线（默认）、DeepL、OpenAI 兼容接口、百度翻译、Google 免费（实验性）；长句自动分段，CJK 目标语言拼接不添空格。
- **悬浮字幕窗**：无边框、永久置顶、半透明圆角黑底、不抢焦点；拖拽移动（位置持久化）、滚轮调字号（8–80）、右键菜单（显示模式/锁定/点击穿透/隐藏）、黑描边白字任意背景可读、超宽自动折行、`max_lines` 滚动保留最新、无新字幕自动淡出。
- **主控窗口**：开始/停止、设备/语言/模型/引擎选择、凭据管理、双语/仅译文切换、实时日志（含每条字幕的端到端延迟）。
- **全局热键**（Windows）：`Ctrl+Alt+T` 开始/停止、`Ctrl+Alt+H` 显隐字幕窗、`Ctrl+Alt+L` 锁定/解锁字幕窗（可在 config.json 改）。
- **降级与容错**：设备拔出/模型加载失败/API 超时 → 管线停止或跳过该条并在日志提示，不崩溃；配置文件损坏 → 自动回退默认值。

## 环境要求

- Windows 10/11（loopback 捕获与全局热键为 Windows 专用）
- Python 3.10–3.13（3.13 需 sentencepiece ≥ 0.2.1，pip 会自动解析）
- 可选：NVIDIA 显卡 + CUDA 12.x 驱动（仅装驱动即可，无需装 CUDA Toolkit；ctranslate2 自带运行时）

## 安装

```bat
cd RealtimeSubtitle
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

:: argos 离线翻译需安装语言对（英→中约 270MB）：
.venv\Scripts\argospm install translate-en_zh
```

> Python 3.13 下若 `argostranslate` 依赖 `sentencepiece` 安装失败，请先
> `pip install "sentencepiece>=0.2.1"` 再重试；或直接改用云端引擎（不装 argos 也能跑，见下文引擎对比）。

首次运行会自动下载 whisper 模型（small 约 460MB）到 HuggingFace 缓存目录。

## 运行

```bat
start.bat          # 或：.venv\Scripts\python main.py
```

流程：播放视频 → 主窗口点「开始翻译」（或 Ctrl+Alt+T）→ 字幕窗出现在屏幕下方 → 可拖到视频字幕位置 → 右键菜单/主窗口调样式 → 再点一次停止。

## 分步验证脚本

遇到问题时按链路逐段定位（平台相关 API 均附脚本）：

| 脚本 | 验证内容 | 命令 |
|---|---|---|
| `scripts/verify_loopback.py` | WASAPI loopback 设备枚举 + 捕获（RMS 可视化） | `python scripts/verify_loopback.py [--seconds 8 --device 2]` |
| `scripts/verify_asr.py` | 音频捕获→ASR→控制台打印 最小链路 + RTF | `python scripts/verify_asr.py [--model tiny --seconds 10]` |
| `scripts/verify_translate.py` | 各翻译引擎单条文本 + 分段拼接 | `python scripts/verify_translate.py [--engine deepl --key xxx]` |

## 配置（config.json）

程序首次保存设置后会在根目录生成 `config.json`（含 API key，已加 .gitignore）；字段说明见 `config.example.json` 内注释式命名与下表要点：

- `audio.device_id`：null = 默认输出设备；其余从主窗口「刷新」后选择。
- `audio.vad_*`：阈值越高越保守；外放噪音大时调高 `vad_threshold`（0.6+）。
- `asr.model`：tiny（~75MB）→ base → small（~460MB，推荐）→ medium → large-v3（~3GB）。
- `asr.initial_prompt`：可填领域词表（如游戏术语）提升专有名词识别。
- `translate.segment_chars`：超长文本切段阈值，越小首字越快。
- `ui.overlay.*`：字体/字号/颜色/描边/背景透明度/行数/淡出秒数/位置。
- `ui.hotkeys.*`：与系统冲突时启动日志会提示，可改为 `ctrl+shift+f9` 等。

## 延迟与权衡（2–4 秒如何达成）

端到端 = 语音段等待（静音判定 ~0.5s）+ ASR（small GPU 单段 <1s / CPU 1–3s）+ 翻译（argos <0.2s，云端 0.3–1s）+ UI。

- **要更快**：模型换 tiny/base；`vad_silence_ms` 调到 400；`max_segment_seconds` 调到 5（段短延迟低，但断句更碎、识别准确率略降）。
- **要更准**：模型换 medium/large-v3；`beam_size` 调到 2（更慢）；`vad_silence_ms` 调到 700（句子更完整）。
- CPU 模式下建议 small 以内；`int8` 量化已默认启用。

## 平台说明

- **WASAPI loopback**：捕获的是「默认输出设备」正在播放的声音，无需立体声混音设置，不占用麦克风。若视频播放器选了非默认输出设备，请在主窗口切换到对应 loopback 设备。
- **全屏兼容**：字幕窗以 `Qt.Tool` + 不抢焦点方式置顶，窗口化与无边框全屏游戏一般可叠加；**独占全屏**（DirectX exclusive mode）会盖住任何置顶窗，此时请把游戏切为「无边框窗口」模式。
- **点击穿透**：开启后鼠标事件直达下层窗口，字幕窗菜单不可再用，恢复方式为主窗口取消勾选「点击穿透」。
- **隐私**：默认组合（argos + 本地 whisper）全部数据留在本机，无任何上传；切换 DeepL/OpenAI/百度后音频转写文本会发送到对应服务商，请自行评估。

## 引擎对比

| 引擎 | 联网 | 凭据 | 质量 | 速度 | 备注 |
|---|---|---|---|---|---|
| argos（默认） | 否 | 无 | 中 | 极快 | 需 `argospm install translate-en_zh`；缺语言对时报错并给出安装命令 |
| DeepL | 是 | API Key（免费版 `:fx` 结尾） | 高 | 快 | 免费 50 万字/月 |
| OpenAI 兼容 | 是 | API Key | 高 | 中 | base_url/model 可换成任意兼容网关 |
| 百度翻译 | 是 | APPID:KEY | 中高 | 快 | 免费额度按月计 |
| google_free | 是 | 无 | 中 | 快 | 非官方接口，实验性，随时可能失效 |

## 常见问题

- **抓不到声音**：先跑 `scripts/verify_loopback.py`；确认系统有声音输出、音量非静音；选对输出设备。
- **识别全空**：跑 `scripts/verify_asr.py` 看 RTF；音乐/纯背景音无语音属正常（VAD 会过滤）。
- **argos 报语言对缺失**：按报错里的命令 `argospm install translate-<src>_<tgt>` 安装；英→非中文走 en 中转。
- **GPU 没生效**：日志里的 `device=` 若为 cpu，检查显卡驱动是否为支持 CUDA 12 的版本；也可在 config.json 把 `asr.device` 显式设为 `cuda` 复现报错。
- **热键无效**：被其他程序占用，改 `ui.hotkeys`。

## 目录结构

```
RealtimeSubtitle/
├── main.py                  # 入口
├── audio/                   # loopback 捕获（双后端）+ VAD/定时分段
│   ├── base.py              #   AudioCapture 接口 + 16k 重采样
│   ├── pyaudiowpatch_capture.py / soundcard_capture.py
│   ├── vad.py               #   silero-vad 封装
│   └── chunker.py           #   VADSegmenter / FixedSegmenter
├── asr/                     # faster-whisper 引擎（设备自动检测 + 缓存）
├── translate/               # Translator 接口 + argos/DeepL/OpenAI/百度/Google
├── core/
│   ├── models.py            # AudioChunk/SpeechSegment/ASRResult/SubtitleItem
│   └── pipeline.py          # 4 线程 + 3 有界队列 + PipelineBridge(Qt 信号)
├── ui/
│   ├── overlay.py           # 悬浮字幕窗（重点）
│   ├── main_window.py       # 主控窗口
│   └── hotkeys.py           # Windows 全局热键
├── config/settings.py       # pydantic 配置模型 + 读写
├── scripts/verify_*.py      # 分步验证脚本
└── config.example.json
```
