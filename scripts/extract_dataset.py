#!/usr/bin/env python3
"""从日服 event 剧情提取指定角色的 GPT-SoVITS 训练集。

数据映射（已在本工作区验证）:
  eventStories.json
      eventId -> assetbundleName + eventStoryEpisodes[].scenarioId
  Data/jp-assets/event_story/<assetbundleName>/scenario/<scenarioId>.json
      -> TalkData[] 每条: TalkCharacters[0].Character2dId / WindowDisplayName
                         / Body(台词) / Voices[0].VoiceId
  Data/jp-assets/sound/scenario/voice/<scenarioId>/<VoiceId>.mp3

角色用 character2ds.json 的 characterId 聚合（同一角色的全部立绘/皮肤），
虚拟歌手（21-26）各组合皮肤同属一个 characterId，可直接使用。

仅依赖 Python3 标准库与 ffmpeg / ffprobe（在 PATH 中）。
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parent.parent / "local"
)  # 数据/素材根目录（仓库根下 local/，已被 .gitignore 忽略）
VOICE_DIR = ROOT / "Data/jp-assets/sound/scenario/voice"

# ========================= 配置区（按需修改） =========================
CHARACTER_ID = 17  # character2ds.json 的 characterId，见方案 §1.3 对照表
SPEAKER_NAME = "kanade"  # 训练用说话人名（建议 = assetName，全英文）
# 训练集：2025-26 重要戏份(除170留出) + 2025-26 中等戏份 + 2023-24 主线/主役
# 验收集（不进训练集）：84 / 139 / 145，见 dataset/kanade_val/
EVENT_IDS = [
    89,
    96,
    112,
    116,
    123,  # 2023-2024
    155,
    161,
    165,
    184,
    189,
    192,
    197,
    199,
    202,
    206,
    210,
    223,  # 2025-2026
]  # eventId 白名单，用 list_events.py 挑选后填入
OUT_DIR = ROOT / "dataset" / SPEAKER_NAME

MIN_SEC, MAX_SEC = 2.0, 12.0  # 句长过滤（秒）
DROP_PAREN_MONOLOGUE = True  # 剔除含（）的内心独白句（轻声语气，易拉低整体音量）
DROP_REMOTE_VOICE = True  # 剔除电话/留言配音（显示名含 の声/のメッセージ）
CHILD_PREFIXES = ("幼い", "小学生の", "中学生の")  # 幼年/学生时代配音剔除
EXTRA_DROP_NAMES = ()  # 追加剔除的显示名（如个别马甲角色），如 ('こさめ',)
# Windows 版清单：训练机上 dataset/ 目录的存放位置；留空 "" 则不生成
# 假设拷贝结构 F:/Project/gptsovits/dataset/<speaker>/audio/...
WINDOWS_LIST_PREFIX = (
    "F:/Project/gptsovits"  # =====================================================================
)

STRIP_CHARS = "♪♡☆★・『』“”―—"  # 直接删除的符号（含引号/破折号，GPT-SoVITS 符号表外）


def clean_text(body: str):
    """清洗台词文本；返回 None 表示该句剔除。"""
    t = body.replace("\r", "")
    if DROP_PAREN_MONOLOGUE and ("（" in t or "(" in t):
        return None
    t = t.replace("\n", "").replace("「", "").replace("」", "")
    for c in STRIP_CHARS:
        t = t.replace(c, "")
    t = re.sub(r"\s+", "", t)
    if not re.search(r"[ぁ-んァ-ヶ一-龠a-zA-Z0-9]", t):  # 纯标点/省略号
        return None
    return t


def ffprobe_dur(p: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip())


def main() -> None:
    # characterId -> 全部 character2dId（排除 mob 杂项立绘）
    with open(ROOT / "character2ds.json", encoding="utf-8") as f:
        c2ds = json.load(f)
    c2ids = {
        c["id"]
        for c in c2ds
        if c["characterId"] == CHARACTER_ID and c["characterType"] == "game_character"
    }
    if not c2ids:
        sys.exit(f"characterId={CHARACTER_ID} 不存在，见方案 §1.3 对照表")

    with open(ROOT / "eventStories.json", encoding="utf-8") as f:
        stories = {ev["eventId"]: ev for ev in json.load(f)}
    missing = [e for e in EVENT_IDS if e not in stories]
    if missing:
        sys.exit(f"eventId 不在 eventStories.json: {missing}")

    audio_dir = OUT_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rows, total_sec, skipped = [], 0.0, {}

    def skip(key: str) -> None:
        skipped[key] = skipped.get(key, 0) + 1

    for eid in EVENT_IDS:
        ev = stories[eid]
        for ep in ev["eventStoryEpisodes"]:
            sid = ep["scenarioId"]
            sj = (
                ROOT
                / "Data/jp-assets/event_story"
                / ev["assetbundleName"]
                / "scenario"
                / f"{sid}.json"
            )
            if not sj.exists():
                skip(f"scenario缺失:{sid}")
                continue
            with open(sj, encoding="utf-8") as f:
                talk = json.load(f).get("TalkData", [])
            for t in talk:
                vs = t.get("Voices") or []
                if not vs:
                    continue
                v = vs[0]
                if v["Character2dId"] not in c2ids:
                    continue
                name = t.get("WindowDisplayName", "")
                if any(p in name for p in CHILD_PREFIXES):
                    skip(f"幼年/学生时代:{name}")
                    continue
                if DROP_REMOTE_VOICE and ("の声" in name or "のメッセージ" in name):
                    skip(f"电话/留言:{name}")
                    continue
                if name in EXTRA_DROP_NAMES:
                    skip(f"手动剔除:{name}")
                    continue
                text = clean_text(t.get("Body", ""))
                if text is None:
                    skip("独白/纯标点")
                    continue
                mp3 = VOICE_DIR / sid / f"{v['VoiceId']}.mp3"
                if not mp3.exists():
                    skip(f"mp3缺失:{sid}")
                    continue
                dur = ffprobe_dur(mp3)
                if not (MIN_SEC <= dur <= MAX_SEC):
                    skip("句长过滤")
                    continue
                wav = audio_dir / f"{sid}_{v['VoiceId']}.wav"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(mp3),
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        str(wav),
                    ],
                    check=True,
                )
                rows.append(f"{wav}|{SPEAKER_NAME}|JA|{text}")
                total_sec += dur

    list_path = OUT_DIR / f"{SPEAKER_NAME}.list"
    with open(list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + ("\n" if rows else ""))

    if WINDOWS_LIST_PREFIX:
        win_rows = [r.replace(str(ROOT), WINDOWS_LIST_PREFIX) for r in rows]
        win_path = OUT_DIR / f"{SPEAKER_NAME}_win.list"
        with open(win_path, "w", encoding="utf-8") as f:
            f.write("\n".join(win_rows) + ("\n" if win_rows else ""))
        print(f"Win 清单: {win_path}")
        print(f"  (对应拷贝结构 {WINDOWS_LIST_PREFIX}/dataset/<speaker>/audio/...)")

    print(f"完成: {len(rows)} 句, 共 {total_sec / 60:.1f} 分钟")
    print(f"清单: {list_path}")
    print(f"音频: {audio_dir} (16kHz 单声道 wav)")
    if skipped:
        print("剔除统计:")
        for k, n in sorted(skipped.items(), key=lambda x: -x[1]):
            print(f"  {k}: {n}")


if __name__ == "__main__":
    main()
