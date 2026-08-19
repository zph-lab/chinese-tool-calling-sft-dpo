from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "smoke3b": {
        "sft": "configs/sft_qwen25_3b_qlora_kaggle_smoke.yaml",
        "dpo": "configs/dpo_qwen25_3b_qlora_kaggle_smoke.yaml",
        "model_dir": "outputs/dpo_qwen25_3b_qlora_smoke",
        "sft_model_dir": "outputs/sft_qwen25_3b_qlora_smoke",
    },
    "p100": {
        "sft": "configs/sft_qwen25_3b_qlora_kaggle.yaml",
        "dpo": "configs/dpo_qwen25_3b_qlora_kaggle.yaml",
        "model_dir": "outputs/dpo_qwen25_3b_qlora",
        "sft_model_dir": "outputs/sft_qwen25_3b_qlora",
    },
    "t4x2": {
        "sft": "configs/sft_qwen25_7b_qlora_kaggle_t4x2.yaml",
        "dpo": "configs/dpo_qwen25_7b_qlora_kaggle_t4x2.yaml",
        "model_dir": "outputs/dpo_qwen25_7b_qlora_t4x2",
        "sft_model_dir": "outputs/sft_qwen25_7b_qlora_t4x2",
    },
}


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def optional_uninstall_command(package: str) -> list[str]:
    return [sys.executable, "-m", "pip", "uninstall", "-y", "-q", package]


def uninstall_incompatible_optional_packages() -> None:
    # Kaggle may preinstall old optional integrations that PEFT tries to import.
    run(optional_uninstall_command("torchao"))


def print_dependency_versions() -> None:
    packages = ["torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes", "torchao"]
    for package in packages:
        try:
            module = __import__(package)
        except Exception as exc:
            print(f"{package}: unavailable ({exc})", flush=True)
            continue
        print(f"{package}: {getattr(module, '__version__', 'unknown')}", flush=True)


def load_kaggle_hf_token() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        return
    try:
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as exc:
        print(f"Warning: could not load Kaggle secret HF_TOKEN: {exc}", flush=True)
        return
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="p100")
    parser.add_argument("--sample-first", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-dpo", action="store_true")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--dpo-max-pairs", type=int)
    parser.add_argument("--infer-max-samples", type=int)
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    load_kaggle_hf_token()

    if not args.skip_install:
        run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
        uninstall_incompatible_optional_packages()
    print_dependency_versions()

    if args.sample_first:
        print("[kaggle] step: sample smoke test", flush=True)
        run([sys.executable, "scripts/prepare_data.py", "--use-sample", "--output-dir", "data/processed"])
        run([sys.executable, "-m", "pytest"])

    print("[kaggle] step: prepare dataset", flush=True)
    prepare_cmd = [
        sys.executable,
        "scripts/prepare_data.py",
        "--dataset",
        "Salesforce/xlam-function-calling-60k",
        "--output-dir",
        "data/processed",
        "--max-samples",
        str(args.max_samples),
    ]
    if args.no_augment:
        prepare_cmd.append("--no-augment")
    run(prepare_cmd)
    print("[kaggle] step: build dpo pairs", flush=True)
    dpo_train_cmd = [
        sys.executable,
        "scripts/build_dpo_pairs.py",
        "--input",
        "data/processed/train.jsonl",
        "--output",
        "data/processed/dpo_train.jsonl",
    ]
    dpo_dev_cmd = [
        sys.executable,
        "scripts/build_dpo_pairs.py",
        "--input",
        "data/processed/dev.jsonl",
        "--output",
        "data/processed/dpo_dev.jsonl",
    ]
    if args.dpo_max_pairs:
        dpo_train_cmd.extend(["--max-pairs", str(args.dpo_max_pairs)])
        dpo_dev_cmd.extend(["--max-pairs", str(max(1, args.dpo_max_pairs // 5))])
    run(dpo_train_cmd)
    run(dpo_dev_cmd)
    print("[kaggle] step: train sft", flush=True)
    run([sys.executable, "scripts/train_sft.py", "--config", profile["sft"]])

    if not args.skip_dpo:
        print("[kaggle] step: train dpo", flush=True)
        run([sys.executable, "scripts/train_dpo.py", "--config", profile["dpo"]])

    model_dir = profile["model_dir"] if not args.skip_dpo else profile["sft_model_dir"]
    pred_file = "outputs/predictions_kaggle.jsonl"
    if args.skip_infer:
        print("[kaggle] step: skip inference/evaluation", flush=True)
        return
    print("[kaggle] step: inference", flush=True)
    infer_cmd = [
        sys.executable,
        "scripts/infer.py",
        "--model",
        model_dir,
        "--input",
        "data/processed/test.jsonl",
        "--output",
        pred_file,
    ]
    if args.infer_max_samples:
        infer_cmd.extend(["--max-samples", str(args.infer_max_samples)])
    run(infer_cmd)
    print("[kaggle] step: evaluation", flush=True)
    run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--predictions",
            pred_file,
            "--references",
            "data/processed/test.jsonl",
            "--output",
            "outputs/kaggle_metrics.json",
        ]
    )


if __name__ == "__main__":
    main()
