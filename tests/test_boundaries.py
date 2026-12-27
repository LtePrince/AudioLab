"""Keep the offline stages and tensor consumers independently importable."""

import ast
import subprocess
import sys
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SRC = ROOT / "src" / "audiolab"


def _imports(file: Path):
    package = ".".join(file.parent.relative_to(SRC.parent).parts)
    for node in ast.walk(ast.parse(file.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        if isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{module}.{a.name}" for a in node.names)


def test_graph():
    shared = {"types", "utils"}
    offline = {"preprocessing", "corpus"}
    for file in SRC.rglob("*.py"):
        layer = file.relative_to(SRC).parts[0]
        for name in _imports(file):
            top, _, module = name.partition(".")
            assert top not in {"script", "scripts"}, file
            if layer in offline:
                assert top not in {"torch", "torchaudio"}, file
            if top != "audiolab":
                continue
            dependency = module.split(".")[0]
            if layer in shared | offline:
                assert dependency in shared | {layer}, (file, name)
            else:
                assert dependency not in offline, (file, name)
            if dependency in shared and layer != dependency:
                # Cross-package imports stop at the public subpackage and its exported symbol.
                assert len(module.split(".")) <= 3, (file, name)
            if layer in {"model", "inference"}:
                assert dependency != "training", (file, name)


@pytest.mark.parametrize("namespace", ["types", "utils"])
def test_shared_packages_export_public_names(namespace):
    root = SRC / namespace
    assert {p.name for p in root.glob("*.py")} == {"__init__.py"}
    for init in root.glob("*/__init__.py"):
        package = import_module(f"audiolab.{namespace}.{init.parent.name}")
        assert package.__all__
        for name in package.__all__:
            assert hasattr(package, name), (package, name)


@pytest.mark.parametrize("stage", ["preprocessing", "corpus"])
def test_offline_import_in_isolation(stage):
    other = "corpus" if stage == "preprocessing" else "preprocessing"
    code = f"""import sys
import audiolab.{stage}
for name in ('torch', 'torchaudio', 'audiolab.model', 'audiolab.runtime', 'audiolab.training',
             'audiolab.{other}', 'script'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_offline_types_and_utilities_load_without_tensor_dependencies():
    code = """import sys
from audiolab.utils.files import file_hash
assert 'audiolab.utils.datasets' not in sys.modules
assert 'audiolab.types' not in sys.modules

from audiolab.types.charts import PhigrosChart, FourKeyChart, FreeXChart, Event
from audiolab.types.datasets import RawManifest, ProjectedManifest, Corpus, EventVocabulary
from audiolab.utils.charts import read_pgr, write_four_key_pgr, match_times
from audiolab.utils.datasets import raw_collection, read_manifest, open_index, load_vocabulary
from audiolab.utils.constants import NOTE_KINDS
from audiolab.utils.log import get_logger

for name in ('torch', 'torchaudio', 'audiolab.types.models', 'audiolab.types.training',
             'audiolab.runtime', 'audiolab.model', 'audiolab.training', 'script'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_import_in_isolation():
    code = """import sys
from audiolab.model.tokenizer import EventTokenizer
assert 'torch' not in sys.modules
from audiolab.runtime.predict import Predictor
for name in ('audiolab.training', 'audiolab.types.training', 'audiolab.corpus',
             'audiolab.preprocessing', 'script'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)
