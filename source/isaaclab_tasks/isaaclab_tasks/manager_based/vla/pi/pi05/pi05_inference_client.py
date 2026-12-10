"""Isaac Lab Python에서 OpenPI websocket server를 호출하는 최소 client.

OpenPI venv와 Isaac Sim venv를 한 process에 섞지 않는다. numpy를 공식
``openpi-client``와 동일한 msgpack 규약으로 직렬화하므로 server 쪽 학습 dependency가
Isaac 환경에 설치될 필요가 없다.
"""

from __future__ import annotations

import functools
from typing import Any

import msgpack
import numpy as np
from websockets.sync.client import connect


def _pack_array(value: Any):
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported numpy dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


def _unpack_array(value: dict):
    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"], dtype=np.dtype(value[b"dtype"]), shape=value[b"shape"]
        )
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


packb = functools.partial(msgpack.packb, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


class Pi05WebsocketClient:
    """OpenPI server 연결 하나를 episode 평가가 끝날 때까지 재사용한다."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000):
        self.uri = f"ws://{host}:{port}"
        self.socket = connect(self.uri, compression=None, max_size=None)
        # server는 연결 직후 policy metadata를 한 번 보낸다.
        self.metadata = unpackb(self.socket.recv())

    def infer(self, observation: dict) -> dict:
        self.socket.send(packb(observation))
        response = self.socket.recv()
        if isinstance(response, str):
            raise RuntimeError(f"PI0.5 server error:\n{response}")
        return unpackb(response)

    def close(self) -> None:
        self.socket.close()

