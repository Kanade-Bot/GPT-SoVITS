#!/usr/bin/env python3
"""列出 eventStories.json 中的活动，辅助挑选训练用 event。

用法:
  python3 list_events.py                  # 全部 222 个
  python3 list_events.py 2024 2025 2026   # 按年份过滤（assetbundleName 尾缀年份）

输出: eventId / 年份 / 话数 / assetbundleName / 剧情概要(日文 outline)。
把想要的 eventId 填进 extract_dataset.py 的 EVENT_IDS 白名单。
"""

import json
import sys
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parent.parent / "local"
)  # 数据/素材根目录（仓库根下 local/，已被 .gitignore 忽略）


def main() -> None:
    years = [a for a in sys.argv[1:] if not a.startswith("-")]
    with open(ROOT / "eventStories.json", encoding="utf-8") as f:
        stories = json.load(f)

    rows = []
    for ev in stories:
        year = ev["assetbundleName"].rsplit("_", 1)[-1]
        if years and year not in years:
            continue
        outline = ev.get("outline", "").replace("\r", "").replace("\n", " ")
        rows.append(
            (ev["eventId"], year, len(ev["eventStoryEpisodes"]), ev["assetbundleName"], outline)
        )

    print(f"{'eventId':>7} {'年份':>4} {'话数':>4}  assetbundleName / 概要")
    for eid, year, n, bundle, outline in rows:
        print(f"{eid:>7} {year:>4} {n:>4}  {bundle}  {outline[:70]}")
    print(f"\n共 {len(rows)} 个 event")
    if not rows:
        sys.exit("没有匹配的年份，可用值示例: 2020 2021 ... 2026")


if __name__ == "__main__":
    main()
