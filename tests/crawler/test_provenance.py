import subprocess

from flockform.crawler import provenance


def test_build_provenance_formats():
    assert provenance.build_provenance("0.4.0", "abc1234") == "flockform 0.4.0+abc1234"
    assert provenance.build_provenance("0.4.0", None) == "flockform 0.4.0"
    assert provenance.build_provenance(None, "def5678") == "flockform unknown+def5678"
    assert provenance.build_provenance(None, None) == "flockform unknown"


def test_code_provenance_never_raises_when_git_is_unavailable(monkeypatch):
    def fail(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", fail)
    text = provenance.code_provenance()
    assert text.startswith("flockform ")
    assert "+" not in text


def test_git_short_sha_handles_timeout_and_failure(monkeypatch, tmp_path):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 5)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert provenance._git_short_sha(tmp_path) is None
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 128, "", "fatal"))
    assert provenance._git_short_sha(tmp_path) is None
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "abc1234\n", ""))
    assert provenance._git_short_sha(tmp_path) == "abc1234"
