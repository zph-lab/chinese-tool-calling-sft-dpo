# Kaggle Runbook

This is the exact Kaggle workflow verified during the project setup. It assumes the local machine has no NVIDIA GPU and Kaggle is used for actual training.

## 1. Kaggle Notebook Settings

In the Kaggle notebook settings:

- Accelerator: `GPU T4 x2` for the stable 3B route.
- Internet: `On`.
- Do not choose `TPU v5e-8`; this repository uses PyTorch + bitsandbytes QLoRA.

Confirm GPU:

```python
!nvidia-smi
```

Expected stable setup:

```text
Tesla T4
```

## 2. Hugging Face Access

`Salesforce/xlam-function-calling-60k` is gated.

On Hugging Face:

1. Open `https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k`.
2. Fill `Affiliation` with `Independent Researcher` for a personal project.
3. Click `Agree and access repository`.
4. Create a read token at `https://huggingface.co/settings/tokens`.

On Kaggle:

1. Add a secret named `HF_TOKEN`.
2. Load and test it:

```python
from kaggle_secrets import UserSecretsClient
from datasets import load_dataset
import os

hf_token = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["HF_TOKEN"] = hf_token
os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

ds = load_dataset(
    "Salesforce/xlam-function-calling-60k",
    split="train[:1]",
    token=hf_token,
)

print(ds[0].keys())
```

Success looks like:

```text
dict_keys(['id', 'query', 'answers', 'tools'])
```

## 3. Upload Project

On Windows, do not right-click zip the folder. Kaggle rejects zip entries with Windows `\` separators.

Package locally:

```powershell
python scripts/package_kaggle.py
```

Upload this file to Kaggle:

```text
dist/SFT-LORA-RLHF-kaggle-posix.zip
```

Kaggle may auto-extract the upload into a dataset folder. In the verified run, the real path was:

```text
/kaggle/input/datasets/tutunumberone/sftdata
```

Find the real path:

```python
!find /kaggle/input -maxdepth 4 -type d -print
```

## 4. Copy To Writable Working Directory

`/kaggle/input` is read-only. Copy the extracted project into `/kaggle/working`.

```python
%cd /kaggle/working
!rm -rf SFT-LORA-RLHF
!cp -r /kaggle/input/datasets/tutunumberone/sftdata /kaggle/working/SFT-LORA-RLHF
%cd /kaggle/working/SFT-LORA-RLHF
!ls
```

Expected files:

```text
AGENTS.md  README.md  configs  data  kaggle  reports  scripts  src  tests
```

Verify the updated xLAM adapter is present:

```python
!grep -n "normalize_tools" scripts/build_dpo_pairs.py
```

Expected output includes:

```text
from toolft.schema import extract_tool_calls, normalize_tools
tools = normalize_tools(row.get("tools") or [])
```

If this output is missing, Kaggle is still using an old upload. Re-upload the newest `dist/SFT-LORA-RLHF-kaggle-posix.zip`, delete `/kaggle/working/SFT-LORA-RLHF`, and copy again.

## 5. Run Fast SFT + DPO Smoke Training

Clean stale generated data:

```python
!rm -rf data/processed outputs
```

Run the fastest complete route after uploading a new package:

```python
!python kaggle/train_kaggle.py --profile smoke3b --sample-first --max-samples 800 --no-augment --dpo-max-pairs 1200 --infer-max-samples 50
```

This performs a complete SFT + DPO + inference + evaluation pass, but it is for
pipeline validation rather than model quality. It avoids the common time
multipliers by skipping synthetic augmentation, capping DPO pairs, using shorter
sequence lengths, and evaluating only 50 predictions.

Check metrics:

```python
!cat outputs/kaggle_metrics.json
```

## 6. Run Stable P100 Training

Run SFT only:

```python
!python kaggle/train_kaggle.py --profile p100 --sample-first --max-samples 2000 --skip-dpo
```

This performs:

- dependency installation
- sample data preparation
- unit tests
- xLAM data preparation
- DPO pair construction
- Qwen2.5-3B QLoRA SFT
- inference
- evaluation

Check metrics:

```python
!cat outputs/kaggle_metrics.json
```

## 7. Run DPO After SFT Is Stable

```python
!python kaggle/train_kaggle.py --profile p100 --max-samples 2000
```

If DPO runs out of memory, keep the SFT result and document DPO as the next-stage extension.

## 8. Optional T4 x2 Route

Use this only after the 3B route is stable.

Kaggle settings:

- Accelerator: `GPU T4 x2`
- Internet: `On`

Run 7B SFT only:

```python
!python kaggle/train_kaggle.py --profile t4x2 --max-samples 5000 --skip-dpo
```

## Troubleshooting

- `SyntaxError` on `find` or `cp`: shell commands in Kaggle Python cells need `!`.
- No output from `find`: increase `maxdepth`; Kaggle may nest uploads under `/kaggle/input/datasets/...`.
- `cannot stat /kaggle/input/sftdata`: find the real dataset path first.
- `Dataset ... is gated`: token exists but the HF account has not agreed to the xLAM dataset terms.
- `string indices must be integers`: old project upload is still being used, or stale `/kaggle/working/SFT-LORA-RLHF` was not deleted before copying.
- `Trainer.__init__() got an unexpected keyword argument 'tokenizer'`: do not use `--skip-install`; confirm the printed versions include `trl==0.9.6` and `transformers<4.46.0`.
- `Found an incompatible version of torchao`: do not use `--skip-install`; the runner removes Kaggle's old optional `torchao` package before training and inference.
- `bf16` or precision errors on P100/T4: use the Kaggle configs, which set `fp16: true` and `bf16: false`.
