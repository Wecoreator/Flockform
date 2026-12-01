"""Device selection: "auto" falls back to the CPU, an explicit CUDA request never does."""
import pytest

torch = pytest.importorskip("torch")

from flockform.ingestion.stages.device import resolve_device


def cuda(monkeypatch, available, count=1):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count if available else 0)


def test_auto_prefers_cuda_and_falls_back_to_cpu(monkeypatch):
    cuda(monkeypatch, True)
    assert resolve_device("auto") == "cuda"
    cuda(monkeypatch, False)
    assert resolve_device("auto") == "cpu"


def test_cpu_is_always_available(monkeypatch):
    for available in (True, False):
        cuda(monkeypatch, available)
        assert resolve_device("cpu") == "cpu"


def test_explicit_cuda_is_honoured_when_present(monkeypatch):
    cuda(monkeypatch, True, count=2)
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("cuda:1") == "cuda:1"
    assert resolve_device(" CUDA:0 ") == "cuda:0"


def test_explicit_cuda_without_cuda_is_an_error_not_a_fallback(monkeypatch):
    cuda(monkeypatch, False)
    for name in ("cuda", "cuda:0"):
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device(name)


def test_missing_cuda_index_is_an_error(monkeypatch):
    cuda(monkeypatch, True, count=1)
    with pytest.raises(RuntimeError, match="only 1 CUDA device"):
        resolve_device("cuda:3")


@pytest.mark.parametrize("name", ["gpu", "cuda:", "mps", ""])
def test_unknown_device_names_are_rejected(name):
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device(name)


def test_stages_resolve_through_the_shared_helper(monkeypatch):
    # BiRefNet used to fall back to the CPU silently for an explicit "cuda"; it now raises like the others.
    from flockform.ingestion.stages.birefnet import BiRefNetConfig, BiRefNetSegmenter
    from flockform.ingestion.stages.proposals import load_groundingdino
    cuda(monkeypatch, False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        BiRefNetSegmenter(BiRefNetConfig(device="cuda"))
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        load_groundingdino("unused/model", False, None, "cuda:0")
