#!/usr/bin/env python3
"""MiniCPM-o 5.5 duplex realtime 最小端到端验证(Thinker+Talker+TTS 全链路)。

用法(需在服务启动后运行,PYTHONPATH 注入方式与启动一致):
    PYTHONPATH=/home/openmind/vllm_patch:$PYTHONPATH \
        python /home/openmind/vllm_patch/test_duplex_smoke.py

判定:audio_bytes > 0 即全链路通(收到 TTS 合成音频)。
依赖:输入测试音频来自 vllm-omni 仓库 tests/assets(需已解压 inputs.tar.xz)。
"""
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = "/home/openmind/vllm_minicpm/vllm-omni"
sys.path.insert(0, REPO_ROOT)

from vllm_omni.clients.duplex import (  # noqa: E402
    DuplexClient,
    EventCollector,
    SessionConfig,
    read_pcm16_wav,
)

WAV = Path("/home/openmind/vllm_minicpm/vllm-omni/tests/assets/minicpmo_4_5/duplex_recognition/input_16k.wav")
URL = "ws://127.0.0.1:8000/v1/realtime"
MODEL = "/home/openmind/models/MiniCPM"


async def run() -> int:
    pcm16 = read_pcm16_wav(WAV)
    print(f"input wav: {len(pcm16)} samples", file=sys.stderr)
    collector = EventCollector()
    config = SessionConfig(modalities=("text", "audio"))
    client = DuplexClient(
        URL,
        model=MODEL,
        config=config,
        reconnect=None,
        heartbeat_interval_s=None,
        handshake_timeout_s=60.0,
    )
    async with client:
        consume = asyncio.create_task(collector.consume(client))
        await client.append_audio(pcm16, is_speech=True)
        await client.commit(create_response=True)
        for _ in range(240):
            types = [e.get("type") for e in collector.events]
            if "response.done" in types or "response.completed" in types:
                break
            if collector.count("error") > 0 or collector.count("session.closed") > 0:
                break
            await asyncio.sleep(1)
        try:
            await client.close(timeout_s=30.0)
        except Exception as exc:  # noqa: BLE001
            print(f"close_warn={exc}", file=sys.stderr)
        try:
            await asyncio.wait_for(consume, timeout=5.0)
        except (TimeoutError, asyncio.CancelledError):
            consume.cancel()

    events = [e.get("type") for e in collector.events]
    result = {
        "n_events": len(events),
        "audio_bytes": len(collector.audio_bytes()),
        "text": collector.response_text(collector.response_ids[0]) if collector.response_ids else "",
        "errors": [json.dumps(e, ensure_ascii=False)[:400] for e in collector.errors()],
        "event_types": events[:50],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["audio_bytes"] > 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
