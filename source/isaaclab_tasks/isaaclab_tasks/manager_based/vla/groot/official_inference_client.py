"""Isaac Lab process에서 공식 GR00T N1.5 ZMQ server에 접속하는 최소 client.

공식 GR00T venv와 Isaac Lab venv는 dependency version이 달라 같은 Python
process에 import하지 않는다. 이 파일은 NVIDIA ``gr00t.eval.service``의 wire
format만 그대로 구현하여 numpy observation/action을 localhost로 전달한다.
"""

from __future__ import annotations

import io
from typing import Any

import msgpack
import numpy as np
import zmq


class MsgSerializer:
    """공식 service와 같은 msgpack+npy 직렬화 규약."""

    @staticmethod
    def encode(value: Any):
        if isinstance(value, np.ndarray):
            buffer = io.BytesIO()
            np.save(buffer, value, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buffer.getvalue()}
        raise TypeError(f"Unsupported ZMQ payload type: {type(value)}")

    @staticmethod
    def decode(value: dict):
        if "__ndarray_class__" in value:
            return np.load(io.BytesIO(value["as_npy"]), allow_pickle=False)
        return value

    @classmethod
    def dumps(cls, value: dict) -> bytes:
        return msgpack.packb(value, default=cls.encode)

    @classmethod
    def loads(cls, value: bytes) -> dict:
        return msgpack.unpackb(value, object_hook=cls.decode)


class OfficialGrootClient:
    """get_action과 episode별 diffusion seed endpoint를 호출한다."""

    def __init__(self, host: str = "localhost", port: int = 5555, timeout_ms: int = 120_000):
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.context = zmq.Context()
        self.socket = self._new_socket()

    def _new_socket(self):
        socket = self.context.socket(zmq.REQ)
        # process 종료 시 미전송 packet 때문에 interpreter가 매달리지 않게 한다.
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.connect(f"tcp://{self.host}:{self.port}")
        return socket

    def call(self, endpoint: str, data: dict | None = None) -> dict:
        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        try:
            self.socket.send(MsgSerializer.dumps(request))
            response = MsgSerializer.loads(self.socket.recv())
        except zmq.error.ZMQError:
            # REQ socket은 timeout 뒤 같은 socket을 재사용할 수 없으므로 교체한다.
            self.socket.close()
            self.socket = self._new_socket()
            raise
        # 공식 ``kill`` endpoint처럼 반환값이 없는 handler는 msgpack nil(None)을
        # 보낸다. 정상 종료 응답이므로 빈 dict로 통일한다.
        if response is None:
            response = {}
        if "error" in response:
            raise RuntimeError(f"Official GR00T server error: {response['error']}")
        return response

    def ping(self) -> bool:
        try:
            return self.call("ping").get("status") == "ok"
        except zmq.error.ZMQError:
            return False

    def set_policy_seed(self, seed: int) -> None:
        response = self.call("set_policy_seed", {"seed": int(seed)})
        if int(response.get("seed", -1)) != int(seed):
            raise RuntimeError(f"Server did not accept policy seed {seed}: {response}")

    def get_action(self, observation: dict[str, np.ndarray | list[str]]) -> dict[str, np.ndarray]:
        return self.call("get_action", observation)

    def get_metadata(self) -> dict:
        """Return the server-declared checkpoint and action contract."""
        return self.call("get_metadata")

    def close(self) -> None:
        self.socket.close()
        self.context.term()
