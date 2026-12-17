# -*- coding: utf-8 -*-
"""
tts-ws/1.0 最小网关 mock —— 用于联调 ws_node.py（协议文档: TTS_WebSocket协议.md，同在仓库根目录）

流程：
  1. 监听 --port，接受路径 /tts-ws/v1 的连接，校验 Bearer token
  2. 等 node.hello → 回 gateway.welcome，打印节点能力/模型
  3. 依次执行 4 个用例：
     T1 非流式 mode0(ja/wav/seed42)      → 期待 1 条 final 音轨 + tts.done，落盘 wav
     T2 流式   mode2(ja/wav)             → 期待 stream(pcm)+final(wav) 双音轨 + tts.done
     T3 非法参数 text_lang="JA"（大写）   → 期待 tts.reject code=1004
     T4 取消   发请求 1s 后 tts.cancel    → 期待 tts.cancel.ack
  4. 汇总 PASS/FAIL，关闭连接（1000），退出码 0/1

用法（GPT-SoVITS 仓库根目录下）:
    .venv/bin/python ws_gateway_mock.py --port 8765 --token test-token-1 \
        --out local/ws_test_out
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import uuid

import websockets

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("gw_mock")

_HERE = os.path.dirname(os.path.abspath(__file__))  # 仓库根；数据在 local/ 下（已被 git 忽略）
REF = os.path.join(
    _HERE, "local", "dataset", "kanade_val", "audio", "event_84_02_voice_ev_shuffle_28_02_43_17.wav"
)
REF_TEXT = "あ、望月さんかな。鍵開けなくちゃ"


class ReqState:
    """网关侧跟踪一个在途请求：当前音轨缓冲与元数据"""

    def __init__(self, rid):
        self.rid = rid
        self.tracks = []  # [(meta, bytes)]
        self.cur_meta = None
        self.cur_buf = bytearray()
        self.done = None  # tts.done payload
        self.err = None  # (code, message)
        self.acked_cancel = False


class MockGateway:
    def __init__(self, args):
        self.args = args
        self.results = []  # (name, ok, detail)

    # ------------------------------------------------------------------ #
    async def handler(self, ws):
        path = ws.request.path  # websockets>=14 新 asyncio API
        headers = ws.request.headers
        if not path.startswith("/tts-ws/v1"):
            await ws.close(code=4404, reason="bad path")
            return
        auth = headers.get("Authorization", "")
        if auth != "Bearer %s" % self.args.token:
            await ws.close(code=4401, reason="unauthorized")
            return
        log.info("节点接入：%s", path)

        hello = json.loads(await ws.recv())
        assert hello["type"] == "node.hello", "期望 node.hello，收到 %s" % hello.get("type")
        caps = hello["payload"]["capabilities"]
        log.info(
            "node.hello: node_id=%s protocol=%s path=%s",
            hello["payload"]["node_id"],
            hello["payload"]["protocol"],
            path,
        )
        log.info("  capabilities: %s", json.dumps(caps, ensure_ascii=False))
        log.info("  models: %s", json.dumps(hello["payload"]["models"], ensure_ascii=False))

        await ws.send(
            json.dumps(
                {
                    "type": "gateway.welcome",
                    "ts": int(time.time() * 1000),
                    "payload": {
                        "session_id": uuid.uuid4().hex[:8],
                        "heartbeat_interval_s": 20,
                        "heartbeat_timeout_s": 60,
                    },
                }
            )
        )

        await self.t1_mode0(ws)
        await self.t2_mode2(ws)
        await self.t3_reject(ws)
        await self.t4_cancel(ws)

        ok = all(r[1] for r in self.results)
        for name, passed, detail in self.results:
            log.info("  %s %-28s %s", "✅" if passed else "❌", name, detail)
        log.info("%s：所有用例通过，关闭连接", "PASS" if ok else "FAIL")
        await ws.close(code=1000)
        self.stop.set_result(None)

    # ------------------------------------------------------------------ #
    async def roundtrip(self, ws, rid, payload, want, timeout=180):
        """发送 tts.request，收到 want 终态（'done'/'reject'/'cancel.ack'）前持续收帧"""
        st = ReqState(rid)
        await ws.send(
            json.dumps(
                {
                    "type": "tts.request",
                    "id": rid,
                    "ts": int(time.time() * 1000),
                    "payload": payload,
                }
            )
        )
        t0 = time.perf_counter()
        while True:
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError("请求 %s 等待 %s 超时" % (rid, want))
            raw = await ws.recv()
            if isinstance(raw, (bytes, bytearray)):
                id_len = raw[0]
                frid = raw[1 : 1 + id_len].decode()
                audio = raw[1 + id_len :]
                if frid == rid and st.cur_meta is not None:
                    st.cur_buf.extend(audio)
                continue
            msg = json.loads(raw)
            mtype, mid = msg.get("type"), msg.get("id")
            p = msg.get("payload") or {}
            log.info("    ← %s %s %s", mtype, mid or "", json.dumps(p, ensure_ascii=False)[:160])
            if mid != rid:
                continue  # node.status 等无关联消息
            if mtype == "tts.accept":
                continue
            if mtype == "tts.audio.begin":
                st.cur_meta = p
                st.cur_buf = bytearray()
            elif mtype == "tts.audio.end":
                st.tracks.append((st.cur_meta, bytes(st.cur_buf)))
                st.cur_meta = None
            elif mtype == "tts.done":
                st.done = p
                return st  # 非预期终态也立即返回，由调用方断言
            elif mtype == "tts.error" or mtype == "tts.reject":
                st.err = (p.get("code"), p.get("message"))
                return st
            elif mtype == "tts.cancel.ack":
                st.acked_cancel = True
                return st
            elif mtype == "node.bye":
                raise ConnectionError("node bye")

    async def t1_mode0(self, ws):
        rid = "t1-" + uuid.uuid4().hex[:6]
        st = await self.roundtrip(
            ws,
            rid,
            {
                "text": "これで……ちゃんとできてるかな……",
                "text_lang": "ja",
                "ref_audio_path": REF,
                "prompt_text": REF_TEXT,
                "prompt_lang": "ja",
                "text_split_method": "cut0",
                "media_type": "wav",
                "streaming_mode": 0,
                "seed": 42,
                "batch_size": 1,
                "parallel_infer": False,
            },
            want="done",
        )
        ok = st.done is not None and len(st.tracks) == 1 and st.tracks[0][0]["role"] == "final"
        if ok:
            meta, blob = st.tracks[0]
            path = os.path.join(self.args.out, "t1_mode0_final.wav")
            with open(path, "wb") as f:
                f.write(blob)
            ok = blob[:4] == b"RIFF" and meta["sample_rate"] in (24000, 32000)
            self.results.append(
                (
                    "T1 mode0 非流式",
                    ok,
                    "final轨 %dB sr=%s dur=%ss rtf=%s → %s"
                    % (len(blob), meta["sample_rate"], st.done["duration_s"], st.done["rtf"], path),
                )
            )
        else:
            self.results.append(
                (
                    "T1 mode0 非流式",
                    False,
                    "tracks=%s err=%s" % ([(m and m.get("role")) for m, _ in st.tracks], st.err),
                )
            )

    async def t2_mode2(self, ws):
        rid = "t2-" + uuid.uuid4().hex[:6]
        st = await self.roundtrip(
            ws,
            rid,
            {
                "text": "えっと、ラベンダーだって。甘くていい香りだよ",
                "text_lang": "ja",
                "ref_audio_path": REF,
                "prompt_text": REF_TEXT,
                "prompt_lang": "ja",
                "text_split_method": "cut0",
                "media_type": "wav",
                "streaming_mode": 2,
                "seed": 42,
                "batch_size": 1,
                "parallel_infer": False,
            },
            want="done",
        )
        roles = [m["role"] for m, _ in st.tracks]
        ok = st.done is not None and roles == ["stream", "final"]
        if ok:
            (smeta, sbytes), (fmeta, fblob) = st.tracks
            spath = os.path.join(self.args.out, "t2_stream.pcm")
            fpath = os.path.join(self.args.out, "t2_final.wav")
            with open(spath, "wb") as f:
                f.write(sbytes)
            with open(fpath, "wb") as f:
                f.write(fblob)
            ok = (
                smeta["format"] == "pcm"
                and fblob[:4] == b"RIFF"
                and smeta["sample_rate"] == fmeta["sample_rate"]
            )
            self.results.append(
                (
                    "T2 mode2 流式",
                    ok,
                    "stream %dB + final %dB sr=%s dur=%ss rtf=%s"
                    % (
                        len(sbytes),
                        len(fblob),
                        fmeta["sample_rate"],
                        st.done["duration_s"],
                        st.done["rtf"],
                    ),
                )
            )
        else:
            self.results.append(("T2 mode2 流式", False, "tracks=%s err=%s" % (roles, st.err)))

    async def t3_reject(self, ws):
        rid = "t3-" + uuid.uuid4().hex[:6]
        st = await self.roundtrip(
            ws,
            rid,
            {
                "text": "テスト",
                "text_lang": "JA",
                "ref_audio_path": REF,
                "prompt_lang": "ja",
            },
            want="reject",
            timeout=15,
        )
        ok = st.err is not None and st.err[0] == 1004
        self.results.append(
            ("T3 大写语言拒绝", ok, "code=%s msg=%s" % st.err if st.err else "no err")
        )

    async def t4_cancel(self, ws):
        rid = "t4-" + uuid.uuid4().hex[:6]

        async def send_cancel():
            await asyncio.sleep(1.0)
            await ws.send(
                json.dumps(
                    {
                        "type": "tts.cancel",
                        "id": rid,
                        "ts": int(time.time() * 1000),
                        "payload": {"reason": "gateway test"},
                    }
                )
            )

        cancel_task = asyncio.create_task(send_cancel())
        st = await self.roundtrip(
            ws,
            rid,
            {
                "text": "うん。ありがとう、まふゆ。日用品の買い出しにつきあってくれて",
                "text_lang": "ja",
                "ref_audio_path": REF,
                "prompt_text": REF_TEXT,
                "prompt_lang": "ja",
                "text_split_method": "cut0",
                "media_type": "wav",
                "streaming_mode": 0,
                "seed": 42,
                "batch_size": 1,
                "parallel_infer": False,
            },
            want="cancel.ack",
            timeout=60,
        )
        await cancel_task
        ok = st.acked_cancel
        # 取消后节点不应再发 done；再等 1s 确认静默（best effort）
        try:
            extra = await asyncio.wait_for(ws.recv(), timeout=1.0)
            msg = json.loads(extra if isinstance(extra, str) else extra.decode())
            if msg.get("type") == "tts.done" and msg.get("id") == rid:
                ok = False
        except asyncio.TimeoutError:
            pass
        except websockets.ConnectionClosed:
            pass
        self.results.append(("T4 取消 ack", ok, "cancel.ack=%s" % st.acked_cancel))

    # ------------------------------------------------------------------ #
    async def main(self):
        os.makedirs(self.args.out, exist_ok=True)
        self.stop = asyncio.get_running_loop().create_future()
        async with websockets.serve(self.handler, "127.0.0.1", self.args.port, max_size=2**20):
            log.info("mock 网关监听 ws://127.0.0.1:%d/tts-ws/v1", self.args.port)
            try:
                await asyncio.wait_for(self.stop, timeout=self.args.timeout)
            except asyncio.TimeoutError:
                log.error("总超时，未完成全部用例")
                self.results.append(("总超时", False, ""))
                return 1
        return 0 if all(r[1] for r in self.results) else 1


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default="test-token-1")
    ap.add_argument("--out", default=os.path.join(_HERE, "local", "ws_test_out"))
    ap.add_argument("--timeout", type=float, default=600, help="总超时（秒）")
    return ap.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(MockGateway(parse_args()).main()))
