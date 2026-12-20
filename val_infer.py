#!/usr/bin/env python3
"""随机抽 10 条 kanade_val 文本，用 gpte2_sovitse4 在本机 CPU 推理，
输出 原始/合成 成对 wav 供人工对比。

运行（cwd 必须在 GPT-SoVITS 仓库根目录）:
  .venv/bin/python val_infer.py --gpt e2 --sovits e4 --ref 07
可选参数:
  --n 10 --gpt e2 --sovits e4 --seed 42 --sample-seed 20261114
  --ref: 参考音频，填 val 的 wav 文件名或 1-10（=本次抽样第 N 条）；默认与 eval_out 矩阵同一条；
         非默认参考时输出目录加 _refNN 后缀；抽样永远只排除默认参考 → 同 sample_seed 恒定同一批，
         参考本身那条自动跳过不合成
输出: local/val_cmp_gpte2_sovitse4[_refNN]/  (NN_org.wav / NN_gen.wav / manifest.tsv / REF_*.wav)
"""

import argparse
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent  # GPT-SoVITS 仓库根
LOCAL = ROOT / "local"  # 数据/素材根目录（已被 .gitignore 忽略）
sys.path.insert(0, str(ROOT / "GPT_SoVITS"))

DEFAULT_REF = "event_84_02_voice_ev_shuffle_28_02_43_17.wav"

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--gpt", default="e2")
ap.add_argument("--sovits", default="e4")
ap.add_argument("--seed", type=int, default=42)  # 采样 seed（与 eval_out 一致）
ap.add_argument("--sample-seed", type=int, default=20261114)  # 抽样 seed（可复现）
ap.add_argument("--ref", default=DEFAULT_REF, help="参考 wav 文件名，或 1-10 指抽样中第 N 条")
args = ap.parse_args()

GPT_CKPT = ROOT / f"GPT_weights_v2/kanade_v2-{args.gpt}.ckpt"
_sovits_ckpts = list((ROOT / "SoVITS_weights_v2").glob(f"kanade_v2_{args.sovits}_s*.pth"))
if not _sovits_ckpts:
    sys.exit(f"[FAIL] 找不到 SoVITS 权重 kanade_v2_{args.sovits}_s*.pth")
SOVITS_CKPT = min(_sovits_ckpts)
TAG = f"gpte{args.gpt[1:]}_sovits{args.sovits}"

# ---------- 读验证集清单 ----------
lines = [
    l for l in (LOCAL / "dataset/kanade_val/kanade_val.list").read_text(encoding="utf-8").splitlines() if l.strip()
]
entries = []
for l in lines:
    wav, spk, lang, text = l.split("|", 3)
    entries.append((wav, lang, text))

# ---------- 随机抽样（永远只排除默认参考 → 同 sample_seed 恒定同一批 10 条） ----------
random.seed(args.sample_seed)
cands = [e for e in entries if Path(e[0]).name != DEFAULT_REF]
sample = random.sample(cands, args.n)
print(f"[SAMPLE] 从 {len(cands)} 条中抽 {args.n} 条 (sample_seed={args.sample_seed})")

# ---------- 解析参考音频（从清单里取权威转写） ----------
if args.ref.isdigit():  # "07" = 本次抽样第 7 条
    ridx = int(args.ref)
    REF_WAV, _, REF_TEXT = sample[ridx - 1]
    ref_tag = f"_ref{ridx:02d}"
else:
    REF_WAV, _, REF_TEXT = next(e for e in entries if Path(e[0]).name == args.ref)
    ref_tag = ""
OUT = LOCAL / f"val_cmp_{TAG}{ref_tag}"
OUT.mkdir(exist_ok=True)
shutil.copy(REF_WAV, OUT / f"REF_{Path(REF_WAV).name}")
print(f"[CKPT] GPT={GPT_CKPT.name}  SoVITS={SOVITS_CKPT.name}\n[OUT] {OUT}")
print(f"[REF] {Path(REF_WAV).name}\n[REF-TEXT] {REF_TEXT}")

# ---------- 加载模型 ----------
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

cfg = {
    "device": "cpu",
    "is_half": False,
    "version": "v2",
    "bert_base_path": str(ROOT / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"),
    "cnhuhbert_base_path": str(ROOT / "GPT_SoVITS/pretrained_models/chinese-hubert-base"),
    "t2s_weights_path": str(GPT_CKPT),
    "vits_weights_path": str(SOVITS_CKPT),
}
t0 = time.time()
tts = TTS(TTS_Config({"custom": cfg}))
print(f"模型加载耗时: {time.time() - t0:.1f}s")

# ---------- 逐条合成 ----------
rows = []
for i, (wav, lang, text) in enumerate(sample, 1):
    if Path(wav).name == Path(REF_WAV).name:
        print(f"[{i:02d}] 跳过：该条即参考音频本身")
        rows.append((i, text + "  ※本条为参考音频，未合成", "-", "-", 0.0, 0.0, 0.0, 0.0))
        continue
    org = OUT / f"{i:02d}_org.wav"
    gen = OUT / f"{i:02d}_gen.wav"
    shutil.copy(wav, org)

    inputs = {
        "text": text,
        "text_lang": lang.lower(),
        "ref_audio_path": REF_WAV,
        "prompt_text": REF_TEXT,
        "prompt_lang": "ja",
        "top_k": 15,
        "top_p": 1.0,
        "temperature": 1.0,
        "text_split_method": "cut0",
        "batch_size": 1,
        "parallel_infer": False,
        "speed_factor": 1.0,
        "seed": args.seed,
    }
    t1 = time.time()
    chunks, sr = [], None
    for sr, chunk in tts.run(inputs):
        chunks.append(chunk)
    assert sr is not None  # tts.run 至少会 yield 一次 (采样率, 音频)
    audio = np.concatenate(chunks)
    sf.write(gen, audio, sr)
    dt = time.time() - t1
    dur_org = len(sf.read(org)[0]) / sf.read(org)[1]
    dur_gen = len(audio) / sr
    rows.append((i, text, org.name, gen.name, dur_org, dur_gen, dt, dt / dur_gen))
    print(f"[{i:02d}] 合成{dt:5.1f}s | 原{dur_org:4.1f}s vs 合成{dur_gen:4.1f}s | {text[:24]}")

# ---------- manifest ----------
with open(OUT / "manifest.tsv", "w", encoding="utf-8") as f:
    f.write("idx\ttext\torg\tgen\tdur_org\tdur_gen\tsynth_s\trtf\n")
    for i, text, org, gen, do, dg, dt, rtf in rows:
        f.write(f"{i}\t{text}\t{org}\t{gen}\t{do:.2f}\t{dg:.2f}\t{dt:.1f}\t{rtf:.2f}\n")
print(f"\n完成: {len(rows)} 对音频 + manifest.tsv → {OUT}")
