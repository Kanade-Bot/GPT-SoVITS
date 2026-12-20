r"""
kanade_v2 存档选型推理脚本：
- 参考音频从 dataset/kanade_val/ 挑一句 3-6s（不参与训练）
- 固定测试句：日文 / 中文 各一
- GPT_weights_v2 与 SoVITS_weights_v2 下所有 kanade_v2 存档交叉组合 + 底模基线
输出: F:/Project/gptsovits/eval_out/<tag>/...wav
用法: .venv\Scripts\python.exe kanade_infer.py [--quick]   # --quick 只测 e4/e8 与最新
"""

import argparse
import contextlib
import glob
import os
import re
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["no_proxy"] = "localhost, 127.0.0.1, ::1"
NOW_DIR = os.getcwd()
assert os.path.basename(NOW_DIR) == "GPT-SoVITS-main"

VAL_LIST = r"F:\Project\gptsovits\dataset\kanade_val\kanade_val_win.list"
OUT_ROOT = r"F:\Project\gptsovits\eval_out"

TESTS = [
    {"key": "ja", "text": "今日は少し疲れたけれど、みんなと話せてとても嬉しいよ。", "lang": "ja"},
    {"key": "zh", "text": "今天虽然有点累，但是能和大家一起聊天，我觉得非常开心。", "lang": "zh"},
]


def wav_duration(path):
    """音频时长（秒）；文件读不出来时返回 None。"""
    import soundfile as sf

    with contextlib.suppress(Exception):
        return sf.info(path).duration
    return None


def pick_ref():
    with open(VAL_LIST, encoding="utf8") as f:
        lines = [l.strip() for l in f if l.strip()]
    cands = []
    for line in lines:
        parts = line.split("|")
        if len(parts) != 4:
            continue
        wav, _spk, _lang, text = parts
        if not os.path.exists(wav):
            continue
        dur = wav_duration(wav)
        if dur is None or not (3.0 <= dur <= 6.0):
            continue
        if len(text) < 12:  # 太短没有韵律信息
            continue
        if any(ch in text for ch in "！？♪☆…"):
            continue
        cands.append((wav, text, dur))
    if not cands:
        sys.exit("kanade_val 中找不到 3-6s 的合适参考音频")
    wav, text, dur = cands[0]
    return wav, text, dur


def epoch_of_gpt(p):
    m = re.search(r"-e(\d+)\.ckpt$", os.path.basename(p))
    return int(m.group(1)) if m else -1


def epoch_of_sovits(p):
    m = re.search(r"_e(\d+)_s\d+\.pth$", os.path.basename(p))
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gpt", default=None)
    ap.add_argument("--sovits", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    sys.path.insert(0, NOW_DIR)
    sys.path.insert(0, os.path.join(NOW_DIR, "GPT_SoVITS"))
    sys.path.insert(0, os.path.join(NOW_DIR, "tools"))
    sys.path.insert(0, os.path.join(NOW_DIR, "tools", "asr"))
    sys.path.insert(0, os.path.join(NOW_DIR, "GPT_SoVITS", "BigVGAN"))
    import numpy as np
    import soundfile as sf

    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    ref_wav, ref_text, ref_dur = pick_ref()
    print(f"[REF] {ref_wav}\n[REF-TEXT] {ref_text}\n[REF-DUR] {ref_dur:.2f}s")

    base = {
        "device": "cuda",
        "is_half": True,
        "version": "v2",
        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
    }

    if args.gpt and args.sovits:  # 单组合模式
        combos = [(args.tag or "custom", args.gpt, args.sovits)]
    else:
        gpts = sorted(glob.glob("GPT_weights_v2/kanade_v2-e*.ckpt"), key=epoch_of_gpt)
        sovits = sorted(glob.glob("SoVITS_weights_v2/kanade_v2_e*_s*.pth"), key=epoch_of_sovits)
        print("[GPT ckpts]", [os.path.basename(x) for x in gpts])
        print("[SoVITS ckpts]", [os.path.basename(x) for x in sovits])
        if args.quick:
            gpts = [x for x in gpts if epoch_of_gpt(x) in (4, max(epoch_of_gpt(y) for y in gpts))]
            sovits = [x for x in sovits if epoch_of_sovits(x) in (4, max(epoch_of_sovits(y) for y in sovits))]
        combos = [
            ("baseline", "", ""),
        ]
        combos += [(f"gpte{epoch_of_gpt(g)}_sovitse{epoch_of_sovits(s)}", g, s) for g in gpts for s in sovits]

    cfg_dict = dict(base)
    first = combos[0]
    if first[1]:
        cfg_dict["t2s_weights_path"] = first[1]
        cfg_dict["vits_weights_path"] = first[2]
    else:
        cfg_dict["t2s_weights_path"] = (
            "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
        )
        cfg_dict["vits_weights_path"] = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
    tts = TTS(TTS_Config({"custom": cfg_dict}))

    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(os.path.join(OUT_ROOT, "manifest.tsv"), "w", encoding="utf8") as mf:
        mf.write("file\tgpt\tsovits\ttext_lang\tseed\tref_audio\n")
        for tag, gpt, sovits in combos:
            if tag != "baseline":
                tts.init_t2s_weights(gpt)
                tts.init_vits_weights(sovits)
            out_dir = os.path.join(OUT_ROOT, tag)
            os.makedirs(out_dir, exist_ok=True)
            for t in TESTS:
                out_wav = os.path.join(out_dir, f"{t['key']}.wav")
                inputs = {
                    "text": t["text"],
                    "text_lang": t["lang"],
                    "ref_audio_path": ref_wav,
                    "prompt_text": ref_text,
                    "prompt_lang": "ja",
                    "top_k": 15,
                    "top_p": 1.0,
                    "temperature": 1.0,
                    "text_split_method": "cut1",
                    "batch_size": 1,
                    "speed_factor": 1.0,
                    "seed": 42,
                    "repetition_penalty": 1.35,
                    "parallel_infer": False,
                }
                sr, audio = None, None
                for sr, audio in tts.run(inputs):  # 非流式模式 yield 一次完整结果
                    pass
                assert audio is not None and sr is not None, f"tts.run 未返回音频: {tag}/{t['key']}"
                audio32 = audio.astype(np.float32) / 32768.0  # TTS 返回 int16 量级(±32768)，归一化到 ±1.0
                sf.write(out_wav, audio32, sr, subtype="PCM_16")
                dur = len(audio32) / sr
                print(
                    f"[DONE] {tag}/{t['key']}.wav  {dur:.2f}s  gpt={os.path.basename(gpt) or 'base'} sovits={os.path.basename(sovits) or 'base'}",
                    flush=True,
                )
                mf.write(
                    f"{tag}/{t['key']}.wav\t{os.path.basename(gpt) or 'base'}\t{os.path.basename(sovits) or 'base'}\t{t['lang']}\t42\t{ref_wav}\n"
                )
                mf.flush()
    # 参考音频副本
    import shutil

    shutil.copy(ref_wav, os.path.join(OUT_ROOT, "REF_" + os.path.basename(ref_wav)))
    print("=== 全部推理完成 →", OUT_ROOT)


if __name__ == "__main__":
    main()
