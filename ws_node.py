# -*- coding: utf-8 -*-
"""
tts-ws/1.0 推理节点（WebSocket Client，反向拨号到公网网关）
协议文档: TTS_WebSocket协议.md（同在仓库根目录）

角色：部署 TTS 模型的机器。主动出站连接网关（wss://…/tts-ws/v1），注册能力，
接收 tts.request，本地推理，把音频以「音轨」形式（audio.begin → 二进制帧 →
audio.end）回传，最后发 tts.done / tts.error。运行的模型由本机配置决定
（tts_infer.yaml 的 custom 段，可用 --gpt/--sovits 覆盖），请求不能指定模型。

用法（在 GPT-SoVITS 仓库根目录下）:
    .venv/bin/python ws_node.py \
        --gateway wss://gw.example.com:443/tts-ws/v1 \
        --token <Bearer token> \
        [--node-id kanade-tts-01] \
        [--tts-config GPT_SoVITS/configs/tts_infer.yaml] \
        [--gpt GPT_weights_v2/kanade_v2-e4.ckpt] [--sovits SoVITS_weights_v2/…pth] \
        [--allow-path DIR]… [--max-text-chars 1000] [--disconnect-exit]

设计要点（与本机 CPU 部署匹配）:
- max_concurrency = 1：串行推理（api_v2 同样是全局锁），超发由网关排队
- 推理在默认线程池里拉取生成器（shield 保护，取消不撕裂线程），参照 api_v2 的
  cleanup_stream 模式
- 取消：协作式。收到 tts.cancel → 置标志 + tts_pipeline.stop()，在段边界生效
  （cut0 单段会跑完整段），立即回 tts.cancel.ack
- 断线：在途请求作废；指数退避 1s→30s（±20% 抖动）重连，重连后重新注册
"""

import os

# 统一工作目录到脚本所在目录（GPT-SoVITS 仓库根），使相对路径/模块导入不依赖启动 cwd
_here = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != _here:
    os.chdir(_here)

from tools.portable_runtime import FFMPEG_EXE, activate as activate_portable_runtime

activate_portable_runtime(change_cwd=True)

import argparse
import asyncio
import json
import logging
import os
import random
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from io import BytesIO

import numpy as np
import soundfile as sf
import websockets

now_dir = os.getcwd()
sys.path.append(now_dir)
sys.path.append("%s/GPT_SoVITS" % (now_dir))

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
from GPT_SoVITS.TTS_infer_pack.text_segmentation_method import (
    get_method_names as get_cut_method_names,
)

try:  # gpt_streaming 组合校验（与 api_v2 同源）
    from GPT_SoVITS.TTS_infer_pack.streaming import validate_streaming_options
except Exception:  # pragma: no cover
    validate_streaming_options = None

PROTOCOL = "tts-ws/1.0"
MEDIA_TYPES = ("wav", "raw", "ogg", "aac")
SUPPORTED_STREAMING = (0, 1, 2, 3)
GPT_STREAMING_VERSIONS = {"v2ProPlus", "v5turbo", "v5dev"}  # api_v2 文档约定
AUDIO_CHUNK = 65536  # 单个二进制帧音频载荷上限（协议建议 16–64KiB）
STREAM_END = object()  # 生成器耗尽哨兵（勿用 None，None 可能是合法产出）

log = logging.getLogger("ws_node")


# --------------------------------------------------------------------------- #
# 音频打包（行为对齐 api_v2.pack_*，供 final/fragment 轨容器化使用）
# --------------------------------------------------------------------------- #
def pack_raw(data: np.ndarray, rate: int) -> bytes:
    return data.tobytes()


def pack_wav(data: np.ndarray, rate: int) -> bytes:
    buf = BytesIO()
    sf.write(buf, data, rate, format="wav")
    return buf.getvalue()


def pack_ogg(data: np.ndarray, rate: int) -> bytes:
    # api_v2 为规避 libsndfile 大数组栈溢出改用大栈线程；本部署音频普遍 <30s，
    # 直接写。若未来超长音频触发崩溃，照搬 api_v2.pack_ogg 的大栈线程方案。
    buf = BytesIO()
    sf.write(buf, data, rate, format="ogg")
    return buf.getvalue()


def pack_aac(data: np.ndarray, rate: int) -> bytes:
    process = subprocess.Popen(
        [
            str(FFMPEG_EXE),
            "-f",
            "s16le",
            "-ar",
            str(rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-vn",
            "-f",
            "adts",
            "pipe:1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out, _ = process.communicate(input=data.tobytes())
    return out


def pack_audio(data: np.ndarray, rate: int, media_type: str) -> bytes:
    if media_type == "ogg":
        return pack_ogg(data, rate)
    if media_type == "aac":
        return pack_aac(data, rate)
    if media_type == "wav":
        return pack_wav(data, rate)
    return pack_raw(data, rate)  # raw → 协议音轨 format "pcm"


class ProtocolError(Exception):
    """带错误码的协议/校验异常 → tts.reject / tts.error"""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class Job:
    """一次 tts.request 的执行上下文"""

    __slots__ = ("ws", "rid", "req", "level", "media_type", "cancel", "enqueued_at")

    def __init__(self, ws, rid: str, req: dict, level: int):
        self.ws = ws  # 受理时的连接对象（断线后发送会失败，静默处理）
        self.rid = rid
        self.req = req
        self.level = level  # 归一化后的 streaming_mode: 0..3
        self.media_type = req["media_type"]
        self.cancel = False
        self.enqueued_at = time.time()


class WsNode:
    def __init__(self, args):
        self.args = args
        self.tts_config = TTS_Config(args.tts_config)
        self.tts = TTS(self.tts_config)  # 阻塞加载模型（cpu 上约 20–40s）
        if args.gpt:
            self.tts.init_t2s_weights(args.gpt)
        if args.sovits:
            self.tts.init_vits_weights(args.sovits)

        self.languages = list(self.tts_config.languages)
        self.cut_methods = list(get_cut_method_names())
        version = getattr(self.tts_config, "version", "v2")
        self.native_sr = 24000 if version == "v3" else 32000
        self.gpt_streaming_ok = version in GPT_STREAMING_VERSIONS

        self.allow_roots = [os.path.realpath(p) for p in args.allow_path]
        if not self.allow_roots:
            log.warning("未配置 --allow-path：ref_audio_path 不做白名单校验（仅建议内网使用）")

        self.queue: asyncio.Queue = asyncio.Queue()
        self.running: Job | None = None
        self.done_ids = deque(maxlen=256)
        self.done_set = set()
        self._stopping = False
        self._main_task: asyncio.Task | None = None
        self._ws = None  # 当前连接（仅用于 node.status 等"非请求"消息）

    # ------------------------------------------------------------------ #
    # 基础收发
    # ------------------------------------------------------------------ #
    @staticmethod
    def now_ms() -> int:
        return int(time.time() * 1000)

    @staticmethod
    def _frame(rid: str, payload: bytes) -> bytes:
        """二进制帧: [1B id_len][request_id UTF-8][音频字节]"""
        rid_b = rid.encode("utf-8")
        return bytes([len(rid_b)]) + rid_b + payload

    async def _send_json(self, ws, type_: str, rid: str | None = None, payload: dict | None = None):
        msg = {"type": type_, "ts": self.now_ms()}
        if rid is not None:
            msg["id"] = rid
        msg["payload"] = payload or {}
        await ws.send(json.dumps(msg, ensure_ascii=False))

    async def _send_bytes(self, ws, rid: str, data: bytes):
        for i in range(0, len(data), AUDIO_CHUNK):
            await ws.send(self._frame(rid, data[i : i + AUDIO_CHUNK]))

    async def _send_error(self, ws, type_: str, rid: str | None, code: int, message: str, **extra):
        payload = {"code": code, "message": message}
        payload.update(extra)
        await self._send_json(ws, type_, rid, payload)

    # ------------------------------------------------------------------ #
    # 注册 / 主循环 / 重连
    # ------------------------------------------------------------------ #
    def _capabilities(self) -> dict:
        return {
            "version": getattr(self.tts_config, "version", "v2"),
            "languages": self.languages,
            "cut_methods": self.cut_methods,
            "media_types": list(MEDIA_TYPES),
            "streaming_modes": list(SUPPORTED_STREAMING),
            "gpt_streaming": self.gpt_streaming_ok,
            "max_concurrency": 1,
            "max_text_chars": self.args.max_text_chars,
            "native_sample_rate": self.native_sr,
        }

    def _hello_payload(self) -> dict:
        cfg = self.tts.configs
        return {
            "node_id": self.args.node_id,
            "protocol": PROTOCOL,
            "capabilities": self._capabilities(),
            "models": {
                "gpt": getattr(cfg, "t2s_weights_path", ""),
                "sovits": getattr(cfg, "vits_weights_path", ""),
                "device": str(getattr(cfg, "device", "")),
                "is_half": bool(getattr(cfg, "is_half", False)),
            },
        }

    def _connect(self):
        headers = []
        if self.args.token:
            headers.append(("Authorization", "Bearer %s" % self.args.token))
        # websockets>=14 统一 asyncio API：headers 参数名为 additional_headers
        # （12.x legacy 会把未知 kwargs 静默转发到 loop.create_connection()，
        #  错误延迟到 await 才抛——已在 requirements.smoke.txt 锁定 >=14）
        return websockets.connect(
            self.args.gateway,
            additional_headers=headers,
            max_size=2**20,  # 网关→节点文本帧上限 1MiB
            open_timeout=10,
            ping_interval=20,  # 节点主动 WS Ping 探活（库自动回 Pong）
            ping_timeout=20,
            close_timeout=5,
        )

    async def run(self):
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, lambda: asyncio.create_task(self.shutdown(sig.name)))
            except NotImplementedError:  # pragma: no cover (win)
                pass

        worker = loop.create_task(self._worker())
        backoff = self.args.reconnect_min
        while not self._stopping:
            try:
                # 注：connect() 返回的 Connect 对象本身支持 async with（12 legacy
                # 与 >=13 皆可）；legacy 的 protocol 对象不支持二次 async with，
                # 因此这里不要写成 "async with await ..."
                async with self._connect() as ws:
                    log.info("已连接网关 %s", self.args.gateway)
                    backoff = self.args.reconnect_min
                    self._ws = ws
                    await self._register(ws)
                    await self._serve(ws)
                    # _serve 正常返回 = 对端正常关闭连接
                    if self.args.disconnect_exit:
                        log.info("对端关闭连接且 --disconnect-exit，退出")
                        break
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("连接异常: %s: %s", type(e).__name__, e)
            finally:
                self._ws = None
                self._abort_inflight("connection lost")

            if self._stopping:
                break
            delay = backoff * (1 + random.uniform(-0.2, 0.2))
            backoff = min(backoff * 2, self.args.reconnect_max)
            log.info("%.1fs 后重连", delay)
            await asyncio.sleep(delay)

        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass
        log.info("节点已退出")

    async def shutdown(self, reason: str):
        if self._stopping:
            return
        self._stopping = True
        log.info("收到 %s，准备下线", reason)
        ws = self._ws
        if ws is not None:
            try:
                await asyncio.wait_for(
                    self._send_json(ws, "node.bye", payload={"reason": reason}), timeout=3
                )
            except Exception:
                pass
        if self._main_task is not None:
            self._main_task.cancel()

    async def _register(self, ws):
        await self._send_json(ws, "node.hello", payload=self._hello_payload())
        raw = await asyncio.wait_for(ws.recv(), timeout=5)
        msg = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
        if msg.get("type") != "gateway.welcome":
            raise ConnectionError("注册失败：期望 gateway.welcome，收到 %r" % msg.get("type"))
        p = msg.get("payload") or {}
        log.info(
            "注册成功 session=%s 心跳 %ss/%ss",
            p.get("session_id"),
            p.get("heartbeat_interval_s"),
            p.get("heartbeat_timeout_s"),
        )
        await self._send_json(ws, "node.status", payload={"state": "idle", "queue_len": 0})

    async def _serve(self, ws):
        async for raw in ws:
            if isinstance(raw, (bytes, bytearray)):
                # 协议 §3.2：二进制帧仅 推理节点→网关 方向
                await self._send_error(
                    ws, "tts.error", None, 1002, "binary frame not expected by node"
                )
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as e:
                await self._send_error(ws, "tts.error", None, 1002, "bad json: %s" % e)
                continue
            mtype = msg.get("type")
            rid = msg.get("id")
            if mtype == "tts.request":
                await self._on_request(ws, msg)
            elif mtype == "tts.cancel":
                await self._on_cancel(ws, rid)
            else:
                await self._send_error(ws, "tts.error", rid, 1003, "unknown type: %r" % mtype)

    # ------------------------------------------------------------------ #
    # 请求受理：校验 → accept / reject
    # ------------------------------------------------------------------ #
    def _check_path(self, path: str, what: str) -> str:
        if not isinstance(path, str) or not path:
            raise ProtocolError(1004, "%s is required" % what)
        real = os.path.realpath(path)
        if not os.path.isfile(real):
            raise ProtocolError(2001, "%s not found: %s" % (what, path))
        if self.allow_roots and not any(
            real == r or real.startswith(r + os.sep) for r in self.allow_roots
        ):
            raise ProtocolError(2001, "%s outside allowed roots: %s" % (what, path))
        return real

    def _validate(self, rid, p: dict) -> tuple[dict, int]:
        """返回 (规范化 req, streaming_level 0..3)；违规抛 ProtocolError"""
        if not isinstance(rid, str) or not (1 <= len(rid.encode("utf-8")) <= 64):
            raise ProtocolError(1002, "request id must be 1..64 bytes utf-8")

        text = p.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ProtocolError(2008, "text is required")
        if len(text) > self.args.max_text_chars:
            raise ProtocolError(
                2003, "text too long (%d > %d)" % (len(text), self.args.max_text_chars)
            )

        for key in ("text_lang", "prompt_lang"):
            v = p.get(key)
            if not isinstance(v, str) or not v:
                raise ProtocolError(1004, "%s is required" % key)
            if v != v.lower():
                # 协议 §5.1：语言代码一律小写，大写直接拒绝（不静默规范化）
                raise ProtocolError(1004, "%s must be lowercase (got %r)" % (key, v))
            if v not in self.languages:
                raise ProtocolError(2002, "%s %r not supported" % (key, v))

        ref_real = self._check_path(p.get("ref_audio_path"), "ref_audio_path")
        aux = p.get("aux_ref_audio_paths") or []
        if not isinstance(aux, list):
            raise ProtocolError(1004, "aux_ref_audio_paths must be a list")
        aux_real = [self._check_path(x, "aux_ref_audio_paths[]") for x in aux]

        media_type = p.get("media_type", "wav")
        if media_type not in MEDIA_TYPES:
            raise ProtocolError(1004, "media_type %r not supported" % media_type)

        cut = p.get("text_split_method", "cut5")
        if cut not in self.cut_methods:
            raise ProtocolError(1004, "text_split_method %r not supported" % cut)

        raw_level = p.get("streaming_mode", False)
        if raw_level is True:
            raw_level = 1
        elif raw_level is False:
            raw_level = 0
        if raw_level not in SUPPORTED_STREAMING:
            raise ProtocolError(1004, "streaming_mode must be 0/1/2/3/true/false")
        level = int(raw_level)

        gpt_streaming = bool(p.get("gpt_streaming", False))
        if gpt_streaming:
            if not self.gpt_streaming_ok:
                raise ProtocolError(2005, "gpt_streaming unsupported on model version")
            if level not in (2, 3):
                raise ProtocolError(2005, "gpt_streaming requires streaming_mode 2 or 3")
            if int(p.get("batch_size", 1)) != 1:
                raise ProtocolError(2005, "gpt_streaming requires batch_size=1")
            if media_type not in ("raw", "wav"):
                raise ProtocolError(2005, "gpt_streaming requires media_type raw/wav")
            if validate_streaming_options is not None:
                try:
                    validate_streaming_options(
                        {**p, "streaming_mode": level},
                        getattr(self.tts_config, "version", "v2"),
                        api_mode=True,
                    )
                except (TypeError, ValueError) as e:
                    raise ProtocolError(2005, "gpt_streaming combo invalid: %s" % e)

        # streaming_mode → 内部三开关（与 api_v2.tts_handle 完全一致）
        streaming = return_fragment = fixed_length_chunk = False
        if level == 1:
            return_fragment = True
        elif level in (2, 3):
            streaming = True
            fixed_length_chunk = level == 3

        req = {
            "text": text,
            "text_lang": p["text_lang"],
            "ref_audio_path": ref_real,
            "aux_ref_audio_paths": aux_real,
            "prompt_text": p.get("prompt_text") or "",
            "prompt_lang": p["prompt_lang"],
            "top_k": int(p.get("top_k", 15)),
            "top_p": float(p.get("top_p", 1.0)),
            "temperature": float(p.get("temperature", 1.0)),
            "text_split_method": cut,
            "batch_size": int(p.get("batch_size", 1)),
            "batch_threshold": float(p.get("batch_threshold", 0.75)),
            "split_bucket": bool(p.get("split_bucket", True)),
            "speed_factor": float(p.get("speed_factor", 1.0)),
            "fragment_interval": float(p.get("fragment_interval", 0.3)),
            "seed": int(p.get("seed", -1)),
            "media_type": media_type,
            "streaming_mode": streaming,
            "return_fragment": return_fragment,
            "fixed_length_chunk": fixed_length_chunk,
            "parallel_infer": bool(p.get("parallel_infer", True)),
            "use_cuda_graph": bool(p.get("use_cuda_graph", True)),
            "repetition_penalty": float(p.get("repetition_penalty", 1.35)),
            "sample_steps": p.get("sample_steps"),
            "cfg_rate": p.get("cfg_rate"),
            "cache_dit": p.get("cache_dit", "off"),
            "dbcache_fn": p.get("dbcache_fn"),
            "dbcache_threshold": p.get("dbcache_threshold"),
            "dbcache_warmup": p.get("dbcache_warmup"),
            "dbcache_downsample": p.get("dbcache_downsample"),
            "super_sampling": bool(p.get("super_sampling", False)),
            "overlap_length": int(p.get("overlap_length", 2)),
            "min_chunk_length": int(p.get("min_chunk_length", 16)),
            "gpt_streaming": gpt_streaming,
            "streaming_chunk_seconds": float(p.get("streaming_chunk_seconds", 2.0)),
            "streaming_window_mode": str(p.get("streaming_window_mode", "fixed")),
            "streaming_lookahead_seconds": float(p.get("streaming_lookahead_seconds", 0.12)),
            "streaming_overlap_seconds": float(p.get("streaming_overlap_seconds", 0.04)),
            "gpt_streaming_lookahead_seconds": float(p.get("gpt_streaming_lookahead_seconds", 0.5)),
            "use_flash_attention": bool(p.get("use_flash_attention", True)),
        }
        return req, level

    async def _on_request(self, ws, msg: dict):
        rid = msg.get("id")
        p = msg.get("payload") or {}
        if rid in self.done_set:
            await self._send_error(ws, "tts.reject", rid, 1005, "duplicate request id")
            return
        try:
            req, level = self._validate(rid, p)
        except ProtocolError as e:
            await self._send_error(ws, "tts.reject", rid, e.code, e.message)
            log.info("[ %s ] 拒绝 %d: %s", rid, e.code, e.message)
            return

        job = Job(ws, rid, req, level)
        await self._send_json(ws, "tts.accept", rid, {"queue_position": self.queue.qsize()})
        log.info(
            "[ %s ] 受理 level=%d media=%s lang=%s seed=%s text=%d字",
            rid,
            level,
            req["media_type"],
            req["text_lang"],
            req["seed"],
            len(req["text"]),
        )
        self.queue.put_nowait(job)

    async def _on_cancel(self, ws, rid):
        if self.running is not None and self.running.rid == rid:
            job = self.running
            job.cancel = True
            self.tts.stop()  # 协作式：在当前文本段边界生效
            log.info("[ %s ] 取消（推理中，段边界生效）", rid)
            await self._send_json(ws, "tts.cancel.ack", rid)
            return
        # 队列里未开始的：打标记，worker 取出时直接跳过
        for qjob in list(self.queue._queue):  # noqa: SLF001
            if qjob.rid == rid:
                qjob.cancel = True
                log.info("[ %s ] 取消（排队中）", rid)
                await self._send_json(ws, "tts.cancel.ack", rid)
                return
        log.info("[ %s ] cancel：请求不存在（可能已完成）", rid)

    def _abort_inflight(self, reason: str):
        """断线：作废在途与排队请求（cancel.ack 已无处可发，静默）"""
        if self.running is not None:
            self.running.cancel = True
            self.tts.stop()
        while True:
            try:
                job = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            job.cancel = True
        if self.running is not None or reason:
            pass  # 日志在调用侧统一打

    # ------------------------------------------------------------------ #
    # 串行推理 worker
    # ------------------------------------------------------------------ #
    async def _worker(self):
        loop = asyncio.get_running_loop()
        while True:
            job = await self.queue.get()
            if job.cancel:
                self._remember_done(job.rid)
                continue
            self.running = job
            try:
                await self._execute(loop, job)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("[ %s ] worker 异常", job.rid)
            finally:
                self.running = None
                self._remember_done(job.rid)
                ws = self._ws
                if ws is not None:
                    try:
                        await self._send_json(
                            ws,
                            "node.status",
                            payload={"state": "idle", "queue_len": self.queue.qsize()},
                        )
                    except Exception:
                        pass

    def _remember_done(self, rid: str):
        self.done_ids.append(rid)
        self.done_set = set(self.done_ids)  # deque(maxlen) 自动淘汰

    async def _next_chunk(self, loop, gen):
        """在线程池里拉取生成器；shield 保证取消时不撕裂正在跑的推理步"""
        fut = loop.run_in_executor(None, lambda: next(gen, STREAM_END))
        return await asyncio.shield(fut)

    async def _close_gen(self, loop, gen):
        def _close():
            try:
                gen.close()
            except Exception:
                pass

        try:
            await asyncio.shield(loop.run_in_executor(None, _close))
        except Exception:
            pass

    async def _track(
        self,
        job: Job,
        track_no: int,
        role: str,
        fmt: str,
        sr: int,
        data: bytes,
        duration_s: float,
        ws,
    ):
        await self._send_json(
            ws,
            "tts.audio.begin",
            job.rid,
            {
                "track": track_no,
                "role": role,
                "format": fmt,
                "sample_rate": sr,
                "channels": 1,
                "bits": 16,
                "expected_bytes": len(data),
            },
        )
        await self._send_bytes(ws, job.rid, data)
        await self._send_json(
            ws,
            "tts.audio.end",
            job.rid,
            {
                "track": track_no,
                "bytes": len(data),
                "duration_s": round(duration_s, 3),
            },
        )

    async def _execute(self, loop, job: Job):
        ws = job.ws
        rid = job.rid
        t0 = time.perf_counter()
        gen = None
        try:
            gen = await loop.run_in_executor(None, lambda: self.tts.run(job.req))

            if job.level == 0:
                # 非流式：生成器只吐一条 (sr, full_audio)
                last = None
                while True:
                    item = await self._next_chunk(loop, gen)
                    if item is STREAM_END:
                        break
                    if job.cancel:
                        break
                    last = item
                if job.cancel:
                    log.info("[ %s ] 已取消，丢弃结果", rid)
                    return
                if last is None:
                    raise ProtocolError(2004, "TTS produced no audio")
                sr, audio = last
                blob = pack_audio(audio, sr, job.media_type)
                fmt = "pcm" if job.media_type == "raw" else job.media_type
                await self._track(job, 1, "final", fmt, sr, blob, len(audio) / sr, ws)
                infer_t = time.perf_counter() - t0
                await self._send_json(
                    ws,
                    "tts.done",
                    rid,
                    {
                        "duration_s": round(len(audio) / sr, 3),
                        "audio_bytes": len(blob),
                        "sample_rate": sr,
                        "tracks": 1,
                        "rtf": round(infer_t / (len(audio) / sr + 1e-6), 3),
                        "seed_used": job.req["seed"],
                    },
                )
                log.info(
                    "[ %s ] 完成 mode0 %.2fs音频 rtf=%.2f",
                    rid,
                    len(audio) / sr,
                    infer_t / (len(audio) / sr + 1e-6),
                )

            elif job.level == 1:
                # 分段：每个 yield 是一段完整结果（fragment 轨）
                track_no = 0
                total = 0
                frags = 0
                sr_ref = None
                while True:
                    item = await self._next_chunk(loop, gen)
                    if item is STREAM_END:
                        break
                    if job.cancel:
                        break
                    sr, audio = item
                    if sr_ref is None:
                        sr_ref = sr
                    elif sr != sr_ref:
                        continue  # 异常路径的哨兵静音，丢弃
                    track_no += 1
                    frags += 1
                    total += len(audio)
                    blob = pack_audio(audio, sr, job.media_type)
                    fmt = "pcm" if job.media_type == "raw" else job.media_type
                    await self._track(job, track_no, "fragment", fmt, sr, blob, len(audio) / sr, ws)
                if job.cancel:
                    log.info("[ %s ] 已取消", rid)
                    return
                if frags == 0:
                    raise ProtocolError(2004, "TTS produced no audio")
                infer_t = time.perf_counter() - t0
                await self._send_json(
                    ws,
                    "tts.done",
                    rid,
                    {
                        "duration_s": round(total / sr_ref, 3),
                        "audio_bytes": None,
                        "sample_rate": sr_ref,
                        "tracks": frags,
                        "rtf": round(infer_t / (total / sr_ref + 1e-6), 3),
                        "seed_used": job.req["seed"],
                    },
                )
                log.info("[ %s ] 完成 mode1 %d段 %.2fs", rid, frags, total / sr_ref)

            else:
                # 流式 2/3：先 stream 轨（PCM 边推边发），再由节点拼接出 final 轨
                # 注：本 fork 流式 chunk 采样率 = output_sr（v2=32000），错误哨兵是
                # 16000 静音 → 用 sr 一致性过滤
                sr_stream = None
                parts: list[np.ndarray] = []
                stream_bytes = 0
                stream_open = False
                track_no = 0
                try:
                    while True:
                        item = await self._next_chunk(loop, gen)
                        if item is STREAM_END:
                            break
                        if job.cancel:
                            break
                        sr, audio = item
                        if sr_stream is None:
                            sr_stream = sr
                            track_no += 1
                            stream_open = True
                            await self._send_json(
                                ws,
                                "tts.audio.begin",
                                rid,
                                {
                                    "track": track_no,
                                    "role": "stream",
                                    "format": "pcm",
                                    "sample_rate": sr,
                                    "channels": 1,
                                    "bits": 16,
                                    "expected_bytes": None,
                                },
                            )
                        elif sr != sr_stream:
                            continue  # 错误哨兵（16k 静音），丢弃
                        await self._send_bytes(ws, rid, audio.tobytes())
                        stream_bytes += audio.nbytes
                        parts.append(audio)
                finally:
                    if stream_open:
                        await self._send_json(
                            ws,
                            "tts.audio.end",
                            rid,
                            {
                                "track": track_no,
                                "bytes": stream_bytes,
                                "duration_s": round(stream_bytes / 2 / (sr_stream or 32000), 3),
                            },
                        )
                if job.cancel:
                    log.info("[ %s ] 已取消", rid)
                    return
                if not parts:
                    raise ProtocolError(2004, "TTS produced no audio")
                full = np.concatenate(parts)
                sr_final = sr_stream
                blob = pack_audio(full, sr_final, job.media_type)
                fmt = "pcm" if job.media_type == "raw" else job.media_type
                track_no += 1
                await self._track(
                    job, track_no, "final", fmt, sr_final, blob, len(full) / sr_final, ws
                )
                infer_t = time.perf_counter() - t0
                await self._send_json(
                    ws,
                    "tts.done",
                    rid,
                    {
                        "duration_s": round(len(full) / sr_final, 3),
                        "audio_bytes": len(blob),
                        "sample_rate": sr_final,
                        "tracks": track_no,
                        "rtf": round(infer_t / (len(full) / sr_final + 1e-6), 3),
                        "seed_used": job.req["seed"],
                    },
                )
                log.info(
                    "[ %s ] 完成 mode%d stream %.2fs + final，rtf=%.2f",
                    rid,
                    job.level,
                    len(full) / sr_final,
                    infer_t / (len(full) / sr_final + 1e-6),
                )

        except asyncio.CancelledError:
            raise
        except ProtocolError as e:
            log.warning("[ %s ] 失败 %d: %s", rid, e.code, e.message)
            try:
                await self._send_error(ws, "tts.error", rid, e.code, e.message)
            except Exception:
                pass
        except Exception as e:
            log.exception("[ %s ] 推理异常", rid)
            try:
                await self._send_error(ws, "tts.error", rid, 2004, "%s: %s" % (type(e).__name__, e))
            except Exception:
                pass
        finally:
            if gen is not None:
                await self._close_gen(loop, gen)


def parse_args():
    ap = argparse.ArgumentParser(description="tts-ws/1.0 推理节点（反向 WebSocket Client）")
    ap.add_argument("--gateway", required=True, help="wss://host:port/tts-ws/v1")
    ap.add_argument(
        "--token",
        default=os.environ.get("TTS_WS_TOKEN", ""),
        help="Bearer token，缺省读 TTS_WS_TOKEN",
    )
    ap.add_argument("--node-id", default=socket.gethostname())
    ap.add_argument("--tts-config", default="GPT_SoVITS/configs/tts_infer.yaml")
    ap.add_argument("--gpt", default="", help="覆盖 t2s 权重（相对/绝对路径）")
    ap.add_argument("--sovits", default="", help="覆盖 vits 权重")
    ap.add_argument("--max-text-chars", type=int, default=1000)
    ap.add_argument(
        "--allow-path", action="append", default=[], help="ref 音频白名单根目录，可重复；缺省不校验"
    )
    ap.add_argument("--reconnect-min", type=float, default=1.0)
    ap.add_argument("--reconnect-max", type=float, default=30.0)
    ap.add_argument("--disconnect-exit", action="store_true", help="对端正常关闭后退出（联调用）")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    node = WsNode(args)

    async def _amain():
        node._main_task = asyncio.current_task()
        await node.run()

    try:
        asyncio.run(_amain())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass


if __name__ == "__main__":
    main()
