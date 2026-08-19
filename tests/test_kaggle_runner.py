import sys

from kaggle.train_kaggle import PROFILES, optional_uninstall_command


def test_optional_uninstall_command_targets_torchao():
    assert optional_uninstall_command("torchao") == [
        sys.executable,
        "-m",
        "pip",
        "uninstall",
        "-y",
        "-q",
        "torchao",
    ]


def test_smoke3b_profile_uses_smoke_outputs():
    assert PROFILES["smoke3b"]["sft"].endswith("_smoke.yaml")
    assert PROFILES["smoke3b"]["model_dir"].endswith("_smoke")
