#!/usr/bin/env python3
"""v2 底模 CPU 冒烟测试：模型加载 + 日/中文各一句合成 + RTF 与峰值内存。

运行（在 GPT-SoVITS 仓库根目录下，venv 已在本目录内）:
  .venv/bin/python smoke_test.py
参考音频取自 local/dataset/kanade_val（3-7s 一句）。
"""

import resource
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "GPT_SoVITS"))  # AR/BigVGAN/module 等在此目录下

# 1) 生成 CPU/单精度配置
with open("GPT_SoVITS/configs/tts_infer.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["custom"].update({"device": "cpu", "is_half": False})
Path("/tmp/tts_infer_cpu.yaml").write_text(yaml.dump(cfg, allow_unicode=True))

# 2) 从验收集挑一条 3-7s 参考音频
ref_wav, ref_text = None, None
for line in (ROOT / "local/dataset/kanade_val/kanade_val.list").read_text(encoding="utf-8").splitlines():
    wav, _, _, txt = line.split("|", 3)
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", wav],
        capture_output=True,
        text=True,
        check=False,
    )
    if 3.0 <= float(r.stdout) <= 7.0:
        ref_wav, ref_text = wav, txt
        break
    assert ref_wav is not None and ref_text is not None, "kanade_val.list 里没有 3~7 秒的验证音频"
print(f"参考音频: {Path(ref_wav).name}  文本: {ref_text}")

# 3) 加载模型
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

t0 = time.time()
tts = TTS(TTS_Config("/tmp/tts_infer_cpu.yaml"))
print(f"模型加载耗时: {time.time() - t0:.1f}s")

# 4) 合成（先跑日文预热，再各测两轮取第二轮为稳态 RTF）
cases = [
    (
        "ja",
        "今日は少し疲れたけれど、みんなと話せてとても嬉しいよ。来週のライブ、絶対に成功させようね。",
    ),
    ("zh", "今天虽然有点累，但是能和大家一起聊天，我觉得非常开心。下周的演出，我们一定要成功啊。"),
]
for lang, text in cases:
    inputs = {
        "text": text,
        "text_lang": lang,
        "ref_audio_path": ref_wav,
        "prompt_text": ref_text,
        "prompt_lang": "ja",
        "top_k": 15,
        "top_p": 1.0,
        "temperature": 1.0,
        "text_split_method": "cut0",
        "batch_size": 1,
        "parallel_infer": False,
        "speed_factor": 1.0,
    }
    for round_no in (1, 2):
        t1 = time.time()
        sr, chunks = None, []
        for sr, chunk in tts.run(inputs):
            chunks.append(chunk)
        dt = time.time() - t1
        import numpy as np

        assert sr is not None  # tts.run 至少会 yield 一次 (采样率, 音频)
        audio = np.concatenate(chunks)
        dur = len(audio) / sr
        out = f"/tmp/smoke_{lang}_r{round_no}.wav"
        sf.write(out, audio, sr)
        print(f"[{lang} 第{round_no}轮] 合成 {dt:5.1f}s | 音频 {dur:4.1f}s | RTF {dt / dur:.2f} | {out}")

print(f"峰值内存: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024:.2f} GB")
