"""Exercise notebook bootstrap paths without installing into the test runtime."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/fast_TACK_models_tutorial.ipynb"


def run_setup(monkeypatch, tmp_path, *, colab, token=None, secret_error=False):
    notebook = json.loads(NOTEBOOK.read_text())
    setup = next(c for c in notebook["cells"] if c["cell_type"] == "code")
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("TACKAI_CACHE", str(tmp_path / "context"))
    if token:
        monkeypatch.setenv("HF_TOKEN", token)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: (
        object() if colab else None) if name == "google.colab" else find_spec(name))
    # A Colab notebook has neither a checkout nor the HPC /opt/repo bind.
    is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda p: False if p.name == "fusion" else is_dir(p))
    monkeypatch.setattr(subprocess, "check_call", lambda args: calls.append(args))
    fake = ModuleType("google.colab")
    userdata = ModuleType("google.colab.userdata")
    userdata.SecretNotFoundError = type("SecretNotFoundError", (Exception,), {})
    userdata.NotebookAccessError = type("NotebookAccessError", (Exception,), {})
    userdata.TimeoutException = type("TimeoutException", (Exception,), {})
    def get_secret(key):
        assert key == "HF_TOKEN"
        if secret_error:
            raise userdata.NotebookAccessError(key)
        return "test-secret-never-print"
    userdata.get = get_secret
    fake.userdata = userdata
    monkeypatch.setitem(sys.modules, "google.colab", fake)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", userdata)
    namespace = {}
    exec(compile("".join(setup["source"]), str(NOTEBOOK), "exec"), namespace)
    return namespace, calls


def test_colab_bootstrap_without_checkout(monkeypatch, tmp_path, capsys):
    namespace, calls = run_setup(monkeypatch, tmp_path, colab=True)
    assert namespace["REPO_ROOT"] is None
    assert len(calls) == 1 and calls[0][:3] == [sys.executable, "-m", "pip"]
    assert any(arg.endswith("@" + namespace["TACK_REVISION"]) for arg in calls[0])
    assert os.environ["HF_TOKEN"] == "test-secret-never-print"
    assert "test-secret-never-print" not in capsys.readouterr().out
    assert namespace["DATASET_REPO"] == "ailab-bio/AutoTPDplus"


def test_local_setup_never_installs_packages(monkeypatch, tmp_path):
    namespace, calls = run_setup(monkeypatch, tmp_path, colab=False, token="env-secret")
    assert calls == [] and not namespace["IN_COLAB"]
    assert os.environ["HF_TOKEN"] == "env-secret"


def test_colab_preserves_environment_token(monkeypatch, tmp_path):
    run_setup(monkeypatch, tmp_path, colab=True, token="env-secret", secret_error=True)
    assert os.environ["HF_TOKEN"] == "env-secret"


def test_colab_missing_secret_uses_public_downloads(monkeypatch, tmp_path):
    namespace, _ = run_setup(monkeypatch, tmp_path, colab=True, secret_error=True)
    assert namespace["HF_AUTH"] is False
    assert not os.environ.get("HF_TOKEN")
