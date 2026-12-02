import re

from deploy_modules import DEPLOY, load_deploy_module

install = load_deploy_module("install")


def test_hardware_dependencies_come_from_selected_torch_wheel():
    requirements = "\n".join(
        [
            "torch==2.14.1",
            "torchvision==0.29.1",
            'cuda-toolkit[cublas]==13.0; sys_platform == "linux"',
            "cuda-bindings==13.0",
            "nvidia-cudnn-cu13==9.0",
            "triton==3.0",
            "numpy==2.0",
            "requests==2.32",
            "nvidia-ml-py==13.0",
        ]
    )
    assert install.application_requirements(requirements) == "numpy==2.0\nrequests==2.32\nnvidia-ml-py==13.0"


def test_torch_pins_are_read_from_constraints():
    assert install.torch_pins("numpy==2.0\ntorch==2.14.1\ntorchvision==0.29.1\n") == {
        "torch": "2.14.1",
        "torchvision": "0.29.1",
    }


def test_shipped_constraints_pin_torch_but_not_the_local_project_or_hardware_wheels():
    text = (DEPLOY / "constraints.txt").read_text(encoding="utf-8")
    assert set(install.torch_pins(text)) == {"torch", "torchvision"}
    pins = [line.lower() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    assert not any(re.match(r"(flockform|graffiti|-e|nvidia-(?!ml-py)|cuda-|triton)", line) for line in pins)
    assert any(line.startswith("nvidia-ml-py==") for line in pins)
