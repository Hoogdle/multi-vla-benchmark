"""PI0.5 motor transport with the same four-agent memory and action contract."""
import importlib.util
from pathlib import Path
from . import shared
from coverobjects_shared.four_agent_policy import FourAgentPolicy


def client_factory(**kwargs):
    path = Path(__file__).resolve().parent.parent / "pi05_inference_client.py"
    spec = importlib.util.spec_from_file_location("coverobjects_pi_wire", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Pi05WebsocketClient(**kwargs)


class FourAgentPi05Policy(FourAgentPolicy):
    def __init__(self, ports, **kwargs):
        super().__init__(ports, backend="pi05", client_factory=client_factory, **kwargs)
