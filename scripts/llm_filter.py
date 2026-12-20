#!/usr/bin/env python3
"""用 LLM 判定并移除纯语气/语气词台词（训练数据清洗）。

用法:
  python3 llm_filter.py            # dry-run: 只请求并报告，不改文件
  python3 llm_filter.py --apply    # 实际移除: 更新 4 份 .list 并删除对应 wav

判定对象: dataset/<name>/<name>.list 中的台词列。
LLM 结果缓存于 dataset/llm_filter_cache.json，重跑不重复计费。
仅标准库; 并发 8 路; 依赖 .env 的 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL。
"""

import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parent.parent / "local"
)  # 数据/素材根目录（仓库根下 local/，已被 .gitignore 忽略；.env 亦从此读取）
DATASETS = ["kanade", "kanade_val"]
BATCH = 40
WORKERS = 8
CACHE_PATH = ROOT / "dataset" / "llm_filter_cache.json"

SYSTEM_PROMPT = """你是日语音频文本清洗助手。输入是编号的日语台词列表(来自游戏剧情配音)。
任务: 判断每句台词是否"纯语气/语气词占大部分"——即整句几乎没有信息量。

核心标准: 假想去掉应答词、感叹词、呻吟、笑声、犹豫词、省略号之后，
剩余部分是否还传达了具体信息(事实/状态/动作/请求/愿望/描述/称呼+陈述)。
**开头或结尾带语气词、甚至语气词占了句长一半，都不是删除理由；
只要剩余部分有实义，就保留。只有"去掉语气成分后什么都不剩"的句子才删。**

判为删(drop)的例子(剩余部分无实义):
  「うん」/「ああ……」/「そうだね」/「え？　えーっと……」/「ふふっ」
  「……っ、あの声……」(只剩指代,无内容) /「そ……そうなんでしょうか……」(纯附和疑问)
  「あ……ううん、なんでもない」(纯应答性否认) /「え？あ、えっと……」(纯犹豫)

判为留(keep)的例子(哪怕语气词很多):
  「うん、わかった」(传达接受) /「……みんなに、会いたいなぁ」(愿望)
  「え？　今何時！？」(询问时间) /「うん……そうだね。やってみたいな」(愿望)
  「あ……もう25時か。えっと、ミュート外して……」(时间事实+动作)
  「あ……ミク。そんなところにいたんだ」(称呼+发现) /「ううん……大丈夫」(安抚他人)
  「……どうしよう」(求助) /「えっと……ここ、かな」(判断+指认)

只返回 JSON 对象: {"drop": [要删除的句子编号列表]}，编号为整数，其余句子视为保留。
宁可误留，不可误删。"""


def load_env() -> tuple[str, str]:
    env = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env["DEEPSEEK_API_KEY"], env["DEEPSEEK_BASE_URL"].rstrip("/")


def call_llm(api_key: str, base_url: str, sentences: list[str], max_tokens: int = 8192) -> list[int]:
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps([{"i": i, "t": s} for i, s in enumerate(sentences)], ensure_ascii=False),
            },
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.load(r)
    drop = json.loads(resp["choices"][0]["message"]["content"]).get("drop", [])
    valid = set(range(len(sentences)))
    return sorted({int(i) for i in drop} & valid)


def call_with_retry(api_key: str, base_url: str, sentences: list[str]) -> list[int]:
    for attempt in range(3):
        try:
            return call_llm(api_key, base_url, sentences)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            raise
        except (json.JSONDecodeError, KeyError, ValueError):
            if attempt < 2:
                time.sleep(2)
                continue
            raise
    raise AssertionError("unreachable: 每次尝试要么返回要么抛出")


def main() -> None:
    apply = "--apply" in sys.argv
    api_key, base_url = load_env()
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}

    all_jobs = []  # (dataset, batch_key, sentences)
    for name in DATASETS:
        lines = (ROOT / "dataset" / name / f"{name}.list").read_text(encoding="utf-8").splitlines()
        texts = [l.split("|")[3] for l in lines]
        for start in range(0, len(texts), BATCH):
            chunk = texts[start : start + BATCH]
            key = hashlib.sha256("\x00".join(chunk).encode()).hexdigest()[:24]
            all_jobs.append((name, key, chunk))

    todo = [(n, k, c) for n, k, c in all_jobs if k not in cache]
    print(f"批次总数 {len(all_jobs)}，需请求 {len(todo)}（缓存命中 {len(all_jobs) - len(todo)}）")

    def work(job):
        _, key, chunk = job
        return key, call_with_retry(api_key, base_url, chunk)

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(work, j) for j in todo]):
                key, drop = fut.result()
                cache[key] = drop
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"LLM 判定完成并写入缓存: {CACHE_PATH}")

    # 汇总每个数据集的 drop 文本集合（按原文匹配，重复句子一并处理）
    drop_texts: dict[str, set[str]] = {n: set() for n in DATASETS}
    for name, key, chunk in all_jobs:
        for i in cache.get(key, []):
            if 0 <= i < len(chunk):
                drop_texts[name].add(chunk[i])

    for name in DATASETS:
        ds = ROOT / "dataset" / name
        lines = (ds / f"{name}.list").read_text(encoding="utf-8").splitlines()
        keep = [l for l in lines if l.split("|")[3] not in drop_texts[name]]
        removed = len(lines) - len(keep)
        print(f"\n[{name}] 总 {len(lines)} 句 -> 删 {removed} 句，剩 {len(keep)} 句")
        samples = [l.split("|")[3] for l in lines if l.split("|")[3] in drop_texts[name]][:12]
        for s in samples:
            print(f"  删例: {s[:40]}")
        if not apply:
            print("  (dry-run，未改动文件)")
            continue
        # 更新 linux/win 两份清单
        (ds / f"{name}.list").write_text("\n".join(keep) + "\n", encoding="utf-8")
        prefix = str(ROOT)
        (ds / f"{name}_win.list").write_text(
            "\n".join(l.replace(prefix, "F:/Project/gptsovits") for l in keep) + "\n",
            encoding="utf-8",
        )
        # 删除对应 wav
        removed_wav = 0
        for l in lines:
            if l.split("|")[3] in drop_texts[name]:
                wav = Path(l.split("|")[0])
                if wav.exists():
                    wav.unlink()
                    removed_wav += 1
        print(f"  已更新 {name}.list / {name}_win.list，删除 wav {removed_wav} 个")


if __name__ == "__main__":
    main()
