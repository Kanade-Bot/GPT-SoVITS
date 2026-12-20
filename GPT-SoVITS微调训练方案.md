# GPT-SoVITS 游戏角色音色微调方案（日文数据 · 中日双语 · 纯 CPU 部署）

> 适用环境：训练机 RTX 4060Ti 16G 显存 / 部署机 16G 内存无显卡
> 素材形态：日服 event 剧情语音（单句干声 mp3 + 游戏内置逐字稿，无情绪标签）
> 生成日期：2026-10-29
> 更新记录：2026-11-14 数据准备按实际素材具体化（§1.3）；2026-12-17 代码并入本仓库，数据与日志统一放到仓库根的 `local/`（§1.3），并整理进试听说明、交付说明和训练提示词里的内容（§1.1、§2.1、§2.4–2.6、§3.2–3.3、§4）

---

## 0. 结论速览

| 事项 | 结论 |
|---|---|
| 版本 | v2（CPU 部署最稳）；追求音质且 CPU 速度余量大时考虑 v4 |
| 数据源 | 日服 event 剧情语音，按 characterId 聚合，近 2–3 年的 event 优先 |
| 数据规模 | 精选 1–3 小时（约 700–2200 句 ≈ 主役 event 5–15 个） |
| 中文能力 | 日文训练 + 跨语种合成中文；不稳则混入 0.5–1h 中文数据重训 |
| 训练参数（v2） | batch 8；SoVITS 6–8 epoch；GPT 6–10 epoch；每 2 epoch 存档 |
| 预计耗时 | 特征提取约 1h + 训练 2–5h（4060Ti） |
| 部署内存占用 | v2 双模型 + 前端约 3–5GB，16G 内存足够 |
| 本次实测（角色 kanade） | 1274 句、约 85 分钟；GPT 10 epoch、SoVITS 8 epoch，每 2 epoch 存档；21 组对比试听（§2.6） |

---

## 1. 需要准备的东西

### 1.1 软件环境（训练机）

| 项目 | 要求 |
|---|---|
| Python | 3.11–3.14，推荐 3.12（uv 可自动下载；仓库不再固定 `.python-version`，要指定版本用 `uv sync --python 3.12 …`；`pyopenjtalk`、`jieba-fast` 需源码编译，要有 C++ 编译器和 Python 头文件） |
| uv | ≥ 0.13（全部依赖版本锁在 `uv.lock`） |
| PyTorch | 随设备分组锁定（不设版本上限）：cu132 = 2.16（需支持 CUDA 13.2 的驱动）/ cu126 = 2.14（CUDA 12.x 旧驱动）/ cu128 = 2.11 |
| GPT-SoVITS | 本仓库源码，装在**全英文路径**下 |
| FFmpeg | 音频转码用（整合包自带；数据提取脚本也依赖 ffmpeg/ffprobe） |

安装（在仓库根目录，按显卡驱动二选一；会在根目录创建 `.venv/`）：

```bash
uv sync --group cu132 --group full   # torch 最新；nvidia-smi 右上角显示 CUDA Version >= 13.2 时用
uv sync --group cu126 --group full   # 驱动只支持 CUDA 12.x 时用
```

设备分组本身只装推理 + WebUI + API / WS 节点需要的包；`--group full` = `train`（TensorBoard 日志，训练必需）+ `asr`（数据集 ASR 标注）+ `denoise`（语音降噪），只做微调训练写 `--group train` 就够。其它按需追加的可选组：`onnx`（ONNX 导出）、`quant`（torchao 量化）、`gui`（PyQt5 桌面界面）、`mlx`（仅 Apple Silicon），定义见 `pyproject.toml` 的「功能分组」。

Linux / macOS 纯 CPU 推理机（部署机）用 `uv sync --group cpu`（即精简版，比训练机少装约 340 MB）。注意：不带 `--group` 的 `uv sync` 是精确同步，会把 torch 等分组内的包从 `.venv` 里删掉；`uv run ruff ...` 这类命令不受影响（uv run 只做增量同步），跑项目脚本则统一用 `.venv` 里的解释器或 `uv run --no-sync python ...`。

Windows 注意事项：

1. `pyopenjtalk`、`jieba_fast` 只有源码包，需要 [VS Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)（MSVC）编译；`cmake` 由 uv 自动作为构建依赖拉取
2. 运行统一用 `.venv\Scripts\python.exe`（`kanade_pipeline.py` / `kanade_infer.py` 已按此路径写死）
3. 验证：`.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` 输出 `True`
4. 代码检查 / 格式化：`uv run ruff check .`、`uv run ruff format .`（ruff 在 dev 分组，默认已装）

### 1.2 预训练底模（训练必需）

放到 `GPT_SoVITS/pretrained_models/` 下，**版本必须与训练版本一致**（v2 底模训 v2）：

| 文件 | 用途 |
|---|---|
| `gsv-v2final-pretrained/s2G2333k.pth` / `s2D2333k.pth` | SoVITS **v2** 底模（生成器/判别器） |
| `gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt` | GPT **v2** 底模 |
| `chinese-roberta-wwm-ext-large` / `chinese-hubert-base` | 中文 BERT / HuBERT 前端 |

> 注：`pretrained_models/` 根下的 `s2G488k/s2D488k` 与 `s1bert25hz-2kh-*` 是 **v1** 底模，本方案用不到但整合包自带。全部模型可以从 `GPT-SoVITS-v2-240821` 整合包里提取（本次就是这样做的），整目录拷去训练机即可。

国内下载：HF-Mirror 或 ModelScope，整合包一般已内置。

### 1.3 数据准备（从日服 event 剧情语音提取）

数据来自游戏资产 `Data/jp-assets/`。游戏资产不入库，和提取出来的数据一起放在仓库根的 `local/` 下（即 `local/Data/jp-assets/`）；提取脚本以 `local/` 为数据根目录，`character2ds.json`、`eventStories.json` 也放在这里。不要改放到 `TEMP/`：`webui.py` 启动时会清空那个目录。映射关系已于 2026-11-14 逐条验证：

```
eventStories.json
  eventId → assetbundleName（如 event_stella_2020，尾缀即年份）
    └─ eventStoryEpisodes[].scenarioId（如 event_01_01）
         ├─ 对话数据: Data/jp-assets/event_story/<assetbundleName>/scenario/<scenarioId>.json
         │    TalkData[] 每条: TalkCharacters[0].Character2dId / WindowDisplayName（显示名）
         │                      / Body（台词全文）/ Voices[0].VoiceId
         └─ 语音文件: Data/jp-assets/sound/scenario/voice/<scenarioId>/<VoiceId>.mp3
```

实测共 222 个 event / 1832 话，本地已有 scenario json 1797 话，缺的 35 话由脚本自动跳过。TalkData 共 15.4 万条，其中带语音的 144,115 条，VoiceId → mp3 **对应率 100%**；音频为 44.1kHz 单声道 mp3，句长中位数约 4s。`Body` 就是逐字稿，**游戏文本即权威转写，无需任何 ASR 打标/校对环节**。

提取工具在 `scripts/` 下，只依赖 Python3 标准库和 ffmpeg/ffprobe：

- `scripts/list_events.py` —— 列出 event 清单（年份/话数/剧情梗概）供挑选
- `scripts/extract_dataset.py` —— 按角色 + event 白名单提取，直接产出可训练的 wav + .list
- `scripts/llm_filter.py` —— 可选，用 LLM 剔除纯语气句（见本节第 5 步）

#### 第 1 步：选定目标角色（characterId）

**必须用 `character2ds.json` 的 `characterId` 选角色，不要用对话数据里的 `Character2dId`**——后者是立绘 ID，同一角色在不同组合/皮肤下有多个（如奏有 10 个），按它提取会漏数据。虚拟歌手（21–26）各组合皮肤同属一个 characterId，CV 相同，可直接聚合使用。

| characterId | assetName | 组合 | 显示名 | 全量语音 |
|---|---|---|---|---|
| 1 | 01ichika | Leo/need | 一歌 | ~5.6k |
| 2 | 02saki | Leo/need | 咲希 | ~5.7k |
| 3 | 03honami | Leo/need | 穂波 | ~4.9k |
| 4 | 04shiho | Leo/need | 志歩 | ~5.1k |
| 5 | 05minori | MORE MORE JUMP! | みのり | ~5.9k |
| 6 | 06haruka | MORE MORE JUMP! | 遥 | ~5.6k |
| 7 | 07airi | MORE MORE JUMP! | 愛莉 | ~5.4k |
| 8 | 08shizuku | MORE MORE JUMP! | 雫 | ~5.1k |
| 9 | 09kohane | Vivid BAD SQUAD | こはね | ~5.0k |
| 10 | 10an | Vivid BAD SQUAD | 杏 | ~5.5k |
| 11 | 11akito | Vivid BAD SQUAD | 彰人 | ~5.4k |
| 12 | 12touya | Vivid BAD SQUAD | 冬弥 | ~5.1k |
| 13 | 13tsukasa | ワンダーランズ×ショウタイム | 司 | ~6.7k |
| 14 | 14emu | ワンダーランズ×ショウタイム | えむ | ~5.1k |
| 15 | 15nene | ワンダーランズ×ショウタイム | 寧々 | ~5.6k |
| 16 | 16rui | ワンダーランズ×ショウタイム | 類 | ~5.2k |
| 17 | 17kanade | 25時、ナイトコードで。 | 奏 | ~5.1k |
| 18 | 18mafuyu | 25時、ナイトコードで。 | まふゆ | ~4.5k |
| 19 | 19ena | 25時、ナイトコードで。 | 絵名 | ~5.9k |
| 20 | 20mizuki | 25時、ナイトコードで。 | 瑞希 | ~6.0k |
| 21 | 21miku | ピアプロ（各组合皮肤） | ミク | ~3.5k |
| 22–26 | 22rin 等 | ピアプロ（各组合皮肤） | リン/レン/ルカ/MEIKO/KAITO | ~2.0–2.5k |

脚本已内置的显示名（`WindowDisplayName`）过滤规则：

- 「幼い○○」「小学生の○○」「中学生の○○」= 幼年/学生时代配音，音色不同 → 剔除
- 「○○の声」「○○のメッセージ」= 电话/留言配音，可能带通信滤波 → 剔除
- 变装/演戏马甲（【K】、【えななん】、怪盗チョコマニア 等）CV 不变 → 保留
- mob 杂项立绘（`characterType != game_character`，含 2dId 0/900000 的 NPC 池）→ 自动排除
- 个别 2dId 下混有同立绘的不同角色（如瑞希 2dId 297 下有「こさめ」37 条），可用 `EXTRA_DROP_NAMES` 排除

#### 第 2 步：手动挑选 event 子集（重要，不要全量）

1. **较早年份的配音与现在略有区别**（录音条件与演出风格变化），建议只从近 2–3 年的 event 里挑。assetbundleName 尾缀即年份，分布：2020×9 / 2021×35 / 2022×36 / 2023×37 / 2024×36 / 2025×36 / 2026×33
2. 剧情类型影响语气构成：日常/温情剧情以平稳口吻为主；打斗/演唱会/冲突剧情喊叫与哭腔比例高，酌情少选。用 `outline`（日文梗概）人工判断
3. 量级参考（实测）：主役 event 提取后约 10–15 分钟/个，非主役 1–5 分钟/个 → 目标 1–3 小时 ≈ 主役 event 5–15 个，或主役 + 若干非主役
4. **验收集**：从挑好的 event 里留 1–2 个整集不进训练集，专用于效果对比

操作：

```bash
python3 scripts/list_events.py 2025 2026   # 浏览年份/话数/梗概，挑出 eventId
```

把选好的 eventId 填进 `extract_dataset.py` 顶部 `EVENT_IDS`。

#### 第 3 步：运行提取

改 `extract_dataset.py` 配置区（`CHARACTER_ID` / `SPEAKER_NAME`（建议用 assetName）/ `EVENT_IDS`）后运行：

```bash
python3 scripts/extract_dataset.py
```

输出（实测 eventId=155：273 条原始语音 → 过滤后 166 句 / 13.4 分钟）：

```
local/dataset/kanade/
├── audio/          # 16kHz 单声道 wav，文件名 <scenarioId>_<VoiceId>.wav
└── kanade.list     # 格式: wav绝对路径|kanade|JA|台词
```

脚本内置清洗规则：

| 规则 | 处理 | 默认 |
|---|---|---|
| 句长 2–12s | ffprobe 实测时长过滤 | 开 |
| （）内心独白 | 轻声语气，混训易拉低整体能量（约占 11%），整句剔除 | 剔 |
| `♪ ♡ ☆ ・` 等符号 | 直接删除 | 删 |
| Body 内换行 `\n` | 直接拼接 | — |
| 纯标点句（「…………」） | 整句剔除 | 剔 |
| 台词含 `「」` 引号 | 删除引号保留内容 | 删 |

含数字/英文字母的台词约占 2%（曲名、团体名等），GPT-SoVITS 日文前端可处理大部分，个别读法别扭的手动改写或剔除即可，无需数字归一化工具。最后把 `dataset/<name>/` 整目录拷到训练机全英文路径（如 `D:/gptsovits_data/`）。

#### 第 4 步：人工抽听（唯一不能自动化的质检）

随机抽 5%：重点听回忆闪回段（可能带混响）、电话滤波残留、突发喊叫/哭腔/喘息句，**宁删勿留**。其余筛选标准（单一音色、音量一致）游戏剧情语音天然满足。

#### 第 5 步（可选）：用 LLM 再剔除一轮纯语气句

`scripts/llm_filter.py` 把 `.list` 里的台词分批交给 DeepSeek，删掉"纯语气/语气词占大部分"的句子（「うん」「ああ……」「そうだね」这类）；开头或结尾带语气词、但去掉语气成分后还有实义的句子保留，宁可误留，不可误删。训练集和验收集都会过一遍。本次训练的数据在提取之后跑过这一步（§2.6）。

- 默认 dry-run，只出报告不改文件；加 `--apply` 才会更新 Linux/Windows 两版 .list 并删除对应 wav
- 判定结果缓存在 `local/dataset/llm_filter_cache.json`，重跑不重复计费
- API key 和 base URL 从 `local/.env` 读取（`DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`）

### 1.4 中文数据（可选，视第一版效果决定）

- 0.5–1 小时任意干净说话人中文语音 + 准确转写
- speaker 名与日文角色不同（如 `zh_speaker`）
- 作用：补中文音素覆盖；音色仍由推理时参考音频决定

### 1.5 硬件资源核算

- 显存：v2 全量微调 batch 8 约占 6–10GB，16G 宽裕
- 内存：训练机建议 32G+；特征提取阶段会占较多内存
- 磁盘：数据 + 特征 + 多个 ckpt 存档，预留 30GB+

---

## 2. 训练流程（v2，4060Ti 16G）

### 2.1 全流程

```
extract_dataset.py 生成 wav + .list（见 1.3）
  → WebUI「开启推理/0-shot」确认环境正常（可选）
  → 训练页填实验名、选版本 v2、上传 .list
  → 语音降噪（游戏干声可跳）/ 音频切分（自建清单时跳过）
  → 1-GPT 语义提取（HuBERT）
  → 1-GPT 文本提取（BERT）
  → 1A 文本/语义诊断（很快，出绿色通过即可）
  → 1B GPT 训练
  → 1C 一键训练（SoVITS，含 1A 特征复用）
  → 推理页加载 ckpt，试听选优
```

数据已经按 1.3 制备好时，降噪、音频切分和打标纠错都可以跳过，清单直接进特征提取。

训练可以在 WebUI 里按上面的顺序点，也可以用仓库根的 `kanade_pipeline.py`：它把 1A 特征提取、1Bb GPT 训练、1Ba SoVITS 训练分别写成 `extract`、`gpt`、`sovits` 三个子命令（`check` 用来检查训练前置文件），参数就是 2.2 里的"本次实际取值"。脚本顶部写死了训练机上的路径（`F:\Project\gptsovits`、`runtime\Scripts\python.exe`），换机器要先改。

交给 AI 助手代跑时，把下面几条写成硬约束：

- 不得改动数据集目录和 `pretrained_models/` 里的任何文件
- 报错先贴完整日志再处理；显存不足只降 batch_size，其他参数不动
- 数据已经制备好，跳过降噪、切分、打标；验收集严禁参与训练
- 每一步的日志没有报错再进行下一步；完成后报告最终选定的 GPT 与 SoVITS ckpt 文件名

其中"跳过降噪/切分/打标"和"验收集禁入"是数据制备好之后助手最容易多此一举的地方。

### 2.2 关键参数

| 参数 | 取值 | 说明 |
|---|---|---|
| 实验名 | 英文（如 `kanade_v2`，与 SPEAKER_NAME 一致） | 避免路径问题 |
| 版本 | v2 | CPU 部署首选 |
| batch_size | 8（SoVITS 数据多可试 12） | 16G 显存下安全值 |
| SoVITS total_epoch | 6–8 | 上限 25，**不要拉满** |
| GPT total_epoch | 6–10 | 数据少取高值 |
| SoVITS save_every_epoch | 2 | 多存档试听选优 |
| 文本模块学习率权重 | 默认 0.4 | 不动 |
| 学习率 | 默认 | 不动 |
| 闭源数据加速 | 开 | 省一半时间，效果无损 |
| 多卡 | 单卡即可 | — |

本次实际取值：batch 8，SoVITS 8 epoch，GPT 10 epoch，两者都每 2 epoch 存档；学习率等其余参数默认，闭源数据加速开启。显存不够就把 batch 降到 4，别的参数不动。

### 2.3 训练时间预估（4060Ti，参考值）

| 数据量 | 特征提取 | SoVITS 训练 | GPT 训练 |
|---|---|---|---|
| 30min–1h | 20–40 min | 40–90 min | 60–120 min |
| 1–3h | 40–90 min | 1.5–3 h | 1.5–3 h |

特征提取和两个训练串行执行，总时长 2–5 小时左右。

### 2.4 选 ckpt 原则

1. 每次存档后用 3–5 句**训练集外**文本试听（日文、中文各几句）
2. 挑相似度高、念字准、无电音发闷的，不一定是最后一个 epoch
3. GPT 和 SoVITS 的 ckpt 可以交叉搭配测试（不同 epoch 组合）

试听时把其余条件都固定住，目录之间的差异才全部来自 ckpt：

- seed 固定（本次为 42），同一目录重放结果一致
- 参考音频固定：取自验收集、未参与训练，3–6 秒。本次用 `event_84_02_voice_ev_shuffle_28_02_43_17.wav`（4.09s，平静语气，台词「あ、望月さんかな。鍵開けなくちゃ」）
- 日文、中文各一句固定测试句：

```
日文：今日は少し疲れたけれど、みんなと話せてとても嬉しいよ。
中文：今天虽然有点累，但是能和大家一起聊天，我觉得非常开心。
```

这两句取自冒烟测试（3.1）的合成文本（各取第一句），微调后的试听可以和本机底模的输出对比，听出微调带来的音色变化。中文句是跨语种合成：日文参考音频，中文文本。

推荐顺序：

1. 先听底模直推的 `baseline/` 和参考音频，明确"微调前 vs 真人"的差距基准
2. 固定一端听另一端，例如先听 gpte4_*（sovits 2/4/6/8），再听 gpte6_*、gpte8_*
3. 挑选标准：音色相似度 > 念字准（尤其中文跨语种句）> 无电音/发闷
4. e10 若出现过拟合迹象（发闷、电音、吞字），退回 e6/e8；GPT 与 SoVITS 可用不同 epoch 混搭

目录名就是所用 ckpt：`gpte{N}_sovitse{M}` 表示 GPT 用 `GPT_weights_v2/kanade_v2-e{N}.ckpt`，SoVITS 用 `SoVITS_weights_v2/kanade_v2_e{M}_s*.pth`（`s` 后缀是 global step，与 epoch 唯一对应）；`baseline/` 是 v2 官方底模直推、未微调的对照。

### 2.5 轮数不足与过拟合的表现

| | 训练不足 | 过拟合 |
|---|---|---|
| **GPT epoch ↑** | 韵律平淡、不跟参考音频的情绪、节奏像底模的「泛说话人」；念字偶有犹豫 | 韵律锁死成训练集的说话套路；**跨语种（中文）明显劣化**；吞字/复读/跳句；采样不稳 |
| **SoVITS epoch ↑** | 音色不像，仍是底模的「泛说话人」声音 | **电音、发闷、毛刺**，音质劣化且救不回来 |

两边的节奏不同。音色相似度由 SoVITS 先收敛：少量 epoch 就快速变像，之后收益递减，直到开始劣化音质。GPT 进步更慢，过拟合也更隐蔽：训练指标还在涨（e10 时 top_3_acc≈0.564，曲线仍在上升、没有发散），不代表听感还在变好。它过拟合时先丢的是训练分布之外的能力，恰好就是中文跨语种句。经验上 e4–e8 区间最常被选中。

试听 21 组时用控制变量法归因：

- 固定 sovits、换 gpt：听到的差异来自韵律、节奏、情绪、念字、稳定性
- 固定 gpt、换 sovits：听到的差异来自音色像不像、电音发闷、整体音质

| 症状 | 归因 | 动作 |
|---|---|---|
| 音色不像真人 | SoVITS 不足 | sovitse 往上调 |
| 电音、发闷 | SoVITS 过拟合 | sovitse 下调 |
| 韵律死板/不跟参考情绪 | GPT 不足 | gpte 往上调 |
| 吞字、复读、中文念字跑偏 | GPT 过拟合 | gpte 下调 |

### 2.6 本次训练记录

- 环境：Windows 训练机（RTX 4060Ti 16G），GPT-SoVITS main 分支（2026-11-12），v2 全参微调
- 数据：日服 event 剧情语音 1274 句（角色 kanade，约 85 分钟），提取后用 `scripts/llm_filter.py` 过滤过纯语气句（§1.3 第 5 步）
- 参数：batch 8，GPT 10 epoch / SoVITS 8 epoch，每 2 epoch 存档
- 存档：GPT 5 个（`kanade_v2-e2`、`e4`、`e6`、`e8`、`e10`），SoVITS 4 个（`kanade_v2_e2_s324`、`e4_s648`、`e6_s972`、`e8_s1296`）
- 评估：底模基线加 5×4 种 GPT × SoVITS 交叉组合，共 21 组，中日双测试句，seed=42。对比音频和文件↔ckpt 对应表（`manifest.tsv`）在 `local/eval_out/`，特征提取、两次训练和批量推理的完整日志在 `local/train_logs/`
- 批量试听由 `kanade_infer.py` 生成：参考音频从验收集挑一句 3–6s，所有存档两两交叉组合，再加底模基线；`--quick` 只测 e4 和最新一档（GPT 的 e10、SoVITS 的 e8）。脚本默认 cuda 加半精度，CPU 机器要把 `base` 字典改成 `"device": "cpu", "is_half": False`；里面的路径也是训练机上的，换机器要改
- 中间产物：Windows 侧的 `logs/kanade_v2/`（2.86GB 特征与训练中间产物）只有续训才用得到，交付时没有带；要迁移续训需另行打包

---

## 3. 部署方案（16G 内存纯 CPU 机器）

### 3.1 部署前必做：实测 CPU 推理速度

训练前就用官方预训练底模在目标机器上跑一次推理，实测 RTF（合成耗时 ÷ 音频时长）：

- v2 在普通桌面 CPU 上 RTF 约 1–3（10s 音频合成 10–30s）→ 可接受就定 v2
- RTF > 5 或批量需求大 → 考虑 v4 前需重新实测（v4 SoVITS 更大更慢）

**本机实测（2026-11-14，12 核 / 16G 内存 Linux，v2 底模 CPU 单精度）**：
日/中文各两句合成，稳态 **RTF ≈ 1.8**（9.3s 音频合成 16.5s），峰值内存 **4.73GB**，
跨语种（日文参考音频 + 中文文本）正常出声，输出见 `/tmp/smoke_*.wav`，冒烟脚本
`smoke_test.py`（仓库根目录）。结论：**v2 CPU 部署可行，版本就此定为 v2**。

Linux 部署机环境要点（本次踩坑记录，Windows 训练机可忽略）：
- venv 用 Python 3.12（3.14 缺 wheel）；`jieba_fast`/`opencc`/`python_mecab_ko` 源码编译需 `python3.12-dev`
- torch 装普通版即可（CPU 推理无差）；torchaudio ≥2.11 需补装 `torchcodec`
- 首次运行需联网下载数据：pyopenjtalk 日文词典（GitHub，走代理）、fast_langdetect 模型（fbaipublicfiles，需直连）
- `fast_langdetect` 报 "Cache directory not found" 时手动建 `GPT_SoVITS/pretrained_models/fast_langdetect/` 再跑

**这一步决定版本选择，务必先测再训。**

### 3.2 部署清单

| 文件 | 说明 |
|---|---|
| GPT-SoVITS 源码（或整合包） | CPU 接口 |
| 训练出的 ckpt | 选中的最优组合：GPT 在 `GPT_weights_v2/<name>-e{N}.ckpt`，SoVITS 在 `SoVITS_weights_v2/<name>_e{M}_s{step}.pth` |
| `pretrained_models/` 全部前端模型 | BERT/HuBERT 等，共约 3GB |
| 参考音频池 | 20–50 句按情绪分类（见 3.4） |

把 `GPT_weights_v2/`、`SoVITS_weights_v2/` 两个目录拷到 GPT-SoVITS 源码根目录（与自带的同名目录合并即可），WebUI 和推理页的下拉列表会自动出现。本仓库的 WebUI 启动时不再预建 `GPT_weights*`、`SoVITS_weights*` 目录，训练保存权重时才创建；手动拷贝权重时把目录建好即可。

### 3.3 启动与配置

```bash
python api.py -a 0.0.0.0 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml
```

关键配置（`tts_infer.yaml` 或启动参数）：

- **`is_half=False`**：CPU 下强制单精度，必设（有显卡的机器不需要）
- 端口、并发按需调整；首次启动需联网下载前端模型，或提前拷贝 `pretrained_models/`

内存占用：v2 双模型 + BERT + HuBERT 约 3–5GB，16G 足够，可留足系统余量。

部署机在内网、开不了入站端口时，可以改用仓库里的反向 WebSocket 推理节点 `ws_node.py`：由它主动拨号到公网网关。启动脚本是 `scripts/start_ws_node.sh`，协议见 `TTS_WebSocket协议.md`。

### 3.4 参考音频池（推理质量的关键）

GPT-SoVITS 不用情绪标签，情绪靠参考音频驱动：

1. 从素材里挑 20–50 句典型句子，按情绪分类（平静/高兴/愤怒/低语……）
2. 推理时按目标情绪选参考，参考建议 3–6 秒、与目标文本同语种更稳
3. 中文输出两种参考策略都试：日文参考（音色更像）vs 中文参考（韵律更自然）

### 3.5 速度不够时的加速选项

- 用 `20240821v2` tag 里的 `tools/onnx_export.py` 导出 ONNX（主分支已删除该脚本），CPU 推理有明显加速
- api_v2 支持流式切分，长文本拆句合成可降低感知延迟

---

## 4. 避坑清单

1. **路径含中文/日文/空格特殊字符** → 日文训练直接报错；仓库、数据、实验名全英文
2. **素材带混响没检查** → 音质劣化且训练参数救不回来；游戏语音的混响主要来自回忆闪回/电话场景，抽听重点，宁可少不可脏
3. **epoch 拉满** → 过拟合：音质发闷、念错、电音；官方源码注释自嘲"训太多=作死"
4. **底模版本不匹配**（v2 底模训 v3/v4）→ 白训
5. **按 Character2dId 而非 characterId 提取 / 未剔幼年配音** → 只拿到角色部分立绘的语音，或幼年音色混入稀释音色；统一用 characterId 聚合并保留显示名过滤
6. **CPU 部署忘设 `is_half=False`** → 报错或输出全是噪点
7. **参考音频太长** → 合成拖沓且易带参考句尾音；控制在 3–6 秒
8. **先训完才发现 CPU 跑不动** → 一定先按 3.1 实测再开训
9. **旧年份（2020–2021）event 全量混入** → 音色带年代差、定位模糊；优先近 2–3 年素材
10. **把要保留的文件放进 `TEMP/`** → `webui.py` 启动时会清空这个目录（只留 `jieba.cache`）；数据、日志、私密配置放 `local/`
11. **数据已经制备好，仍去做降噪/切分/打标，或把验收集混进训练** → 自建清单直接进特征提取；验收集只用于效果对比

---

## 5. 一页纸执行清单

```
□ 1. 目标 CPU 机实测底模推理速度（定版本）
□ 2. 定角色 characterId（对照 §1.3 表）；list_events.py 按年份+梗概挑 event，留 1–2 个整集作验收集
□ 3. extract_dataset.py 提取（16k wav + .list），整目录拷至训练机全英文路径
□ 4. 人工抽听 5%（回忆混响/电话音/喊叫哭腔，宁删勿留）；可选：llm_filter.py 剔除纯语气句
□ 5. 训练机装环境 + 底模（版本对齐）
□ 6. WebUI 上传清单 → 语义/文本提取 → 诊断
□ 7. GPT 训练（batch 8，6–10 epoch，每 2 存档）
□ 8. SoVITS 训练（batch 8，6–8 epoch，每 2 存档）
□ 9. 试听选优 ckpt（训练集外文本，中日各几句；固定条件与归因方法见 §2.4–2.5）
□ 10. 测中文合成；口音重 → 混入 0.5–1h 中文重训
□ 11. 部署：api.py + is_half=False + 参考音频池
□ 12. 用预留整集验收集做最终对比
```
