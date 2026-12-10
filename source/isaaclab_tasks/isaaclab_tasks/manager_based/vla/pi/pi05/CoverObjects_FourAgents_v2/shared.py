"""Load dependency-light shared contracts without importing Isaac Sim task registration."""
import importlib.util
from pathlib import Path
import sys

PACKAGE = "coverobjects_shared"
if PACKAGE not in sys.modules:
    path = Path(__file__).resolve().parents[3] / "groot" / "CoverObjects_FourAgents_v2" / "__init__.py"
    spec = importlib.util.spec_from_file_location(PACKAGE, path, submodule_search_locations=[str(path.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)

from coverobjects_shared import paths, task_contract
