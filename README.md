# Chinese Tool Calling SFT + DPO

面向中文多轮工具调用的可复现微调项目。项目以 Qwen2.5-Instruct 为基座模型，使用 QLoRA/LoRA 完成 SFT 与 DPO 训练，并围绕工具调用任务实现数据转换、偏好样本构造、推理、可执行评估和 Kaggle GPU 训练流程。

项目目标是构建一个尽量完整、可本地验证、可在单机 GPU 环境复现的中文 tool calling 微调 pipeline，而不是只提供一个聊天界面 Demo。

## 项目特点

- 基于 `Qwen/Qwen2.5-3B-Instruct` 与 `Qwen/Qwen2.5-7B-Instruct` 的中文工具调用微调流程。
- 使用 `transformers`、`peft`、`trl`、`bitsandbytes` 实现 QLoRA SFT 与 DPO。
- 将 `Salesforce/xlam-function-calling-60k` 转换为统一的 `messages + tools + answer` 训练格式。
- 针对错误工具名、缺失参数、参数污染、漏掉多工具调用等场景构造 DPO hard negatives。
- 实现 schema-aware 评估指标，包括 JSON 合法性、工具名精确匹配、参数 EM/F1、可执行成功率和完整匹配率。
- 提供离线 sample 数据与 pytest 测试，可在无 GPU 环境下验证数据处理、解析和评估逻辑。
- 提供 Kaggle 打包与训练入口，支持本地开发、云端训练的轻量工作流。

## 技术栈

| 模块 | 方案 |
| --- | --- |
| 基座模型 | `Qwen/Qwen2.5-3B-Instruct`，`Qwen/Qwen2.5-7B-Instruct` |
| 微调方法 | QLoRA / LoRA |
| 训练框架 | `transformers`、`peft`、`trl`、`bitsandbytes` |
| 数据集 | `Salesforce/xlam-function-calling-60k` + 本地 sample/synthetic 数据 |
| 评估 | JSON validity、tool name exact match、argument EM/F1、executable success、full match |
| 运行环境 | 本地 Windows 开发 + Kaggle GPU 训练 |

## 仓库结构

```text
configs/          SFT 与 DPO 训练配置
data/sample/      可离线运行的极小样例数据
data/processed/   标准化后的训练、验证、测试数据
kaggle/           Kaggle 训练入口与说明
reports/          实验报告模板
scripts/          数据准备、训练、DPO 构造、推理、评估和打包脚本
src/toolft/       可复用的 schema、prompt、metrics、mock tools 代码
tests/            单元测试与回归测试
```

## 本地快速验证

本地机器即使没有 NVIDIA GPU，也可以验证数据处理、评估、DPO 样本构造和单元测试。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/prepare_data.py --use-sample --output-dir data/processed
python scripts/evaluate.py --predictions data/sample/predictions.jsonl --references data/sample/tool_calls.jsonl
python scripts/build_dpo_pairs.py --input data/processed/train.jsonl --output data/processed/dpo_train.jsonl
python -m pytest
```

## 数据流程

默认数据流程：

1. 读取 `Salesforce/xlam-function-calling-60k` 或本地 sample 数据。
2. 归一化 xLAM 中可能出现的字符串、字典、列表、嵌套列表等 query/message 格式。
3. 归一化 tools 与 answers，保留工具名、描述、参数 schema 和标准 tool calls。
4. 生成 SFT 训练数据：`id`、`messages`、`tools`、`answer`。
5. 基于 SFT 数据构造 DPO chosen/rejected 样本。
6. 使用统一 prompt 模板进行训练、推理和评估。

## Kaggle 训练流程

本项目的完整训练主路线放在 Kaggle GPU 上运行。推荐使用 `GPU T4 x2`，当前稳定路线优先使用 3B 配置。`p100` profile 名称表示保守的 3B QLoRA 配置，并不要求必须选择 P100。

打包上传：

```powershell
python scripts/package_kaggle.py
```

上传生成的文件：

```text
dist/SFT-LORA-RLHF-kaggle-posix.zip
```

Kaggle 中需要开启 Internet，并在 Kaggle Secrets 添加 `HF_TOKEN`。xLAM 是 gated dataset，需要先在 Hugging Face 页面同意访问：

```text
Salesforce/xlam-function-calling-60k
```

完整 Kaggle 命令见 [kaggle/README.md](kaggle/README.md)。

## 常用训练命令

快速 SFT + DPO 全链路 smoke run：

```bash
python kaggle/train_kaggle.py --profile smoke3b --sample-first --max-samples 800 --no-augment --dpo-max-pairs 1200 --infer-max-samples 50
```

3B SFT-only smoke run：

```bash
python kaggle/train_kaggle.py --profile p100 --sample-first --max-samples 2000 --skip-dpo
```

3B SFT + DPO 稳定性检查：

```bash
python kaggle/train_kaggle.py --profile p100 --sample-first --max-samples 3000
```

3B SFT + DPO 扩展训练：

```bash
python kaggle/train_kaggle.py --profile p100 --max-samples 5000
```

## 输出产物

训练、推理和评估阶段的运行产物集中写入 `outputs/`，便于在本地或 Kaggle 环境中复现实验、对比结果，并与源码、配置和样例数据保持清晰边界。

```text
outputs/sft_qwen25_3b_qlora      SFT adapter
outputs/dpo_qwen25_3b_qlora      DPO adapter
outputs/predictions_kaggle.jsonl Kaggle 推理结果
outputs/kaggle_metrics.json      评估指标
```

推理阶段会对常见模型输出形态做兼容归一化。例如模型输出顶层 `{"name": "...", "arguments": {...}}` 时，会转换为标准 `{"tool_calls": [{"name": "...", "arguments": {...}}]}` 后再评估。

## 评估指标

| 指标 | 含义 |
| --- | --- |
| `json_valid` | 模型输出是否能解析为合法 JSON |
| `tool_count_match` | 工具调用数量是否匹配 |
| `tool_name_exact` | 工具名称是否完全正确 |
| `arguments_em` | 参数是否精确匹配 |
| `arguments_f1` | 参数级 F1 |
| `executable_success` | mock tool 是否能成功执行 |
| `full_match` | 工具名、参数和调用结构是否全部匹配 |

## 已验证结果

项目已完成本地样例验证、Kaggle SFT 训练评估、SFT + DPO 全链路 smoke 验证，以及 300 条固定测试集的正式质量评估。不同运行档位承担不同目标：本地样例用于保证数据与评估逻辑可复现，Kaggle SFT 用于验证正式训练链路，SFT + DPO smoke 用于验证偏好优化阶段的稳定性，固定测试集用于观察模型质量和后续优化空间。

| 运行档位 | 配置 | 评估规模 | 验证重点 |
| --- | --- | ---: | --- |
| 本地 sample | `--use-sample` + pytest | 极小离线样例 | 数据转换、JSON 解析、指标计算和 DPO 样本构造 |
| Kaggle SFT-only | `--profile p100 --sample-first --max-samples 2000 --skip-dpo` | 400 条预测 | 3B QLoRA SFT 训练、推理和评估端到端完成 |
| Kaggle SFT + DPO smoke | `--profile smoke3b --max-samples 800 --no-augment --dpo-max-pairs 1200` | 80 条评估样例 | SFT、DPO、推理、schema-aware 评估全流程连通 |
| 固定测试集质量评估 | Kaggle 训练产物 + `outputs/predictions_kaggle.jsonl` | 300 条测试样例 | 在固定样本上评估 JSON 合法性、工具选择、参数匹配和完整调用质量 |

已完成的 Kaggle SFT-only 正式训练评估产生了 400 条预测并写入 `outputs/kaggle_metrics.json`。该轮结果验证了训练、adapter 保存、推理和指标产出的完整链路，同时暴露出初始 SFT 后仍需继续优化的方向：输出格式约束、工具调用结构稳定性和参数精确匹配。

| 运行 | 样例数 | `json_valid` | `tool_name_exact` | `arguments_f1` | `arguments_em` | `executable_success` | `full_match` | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Kaggle SFT-only | 400 | `~0.0750` | `~0.0717` | - | - | - | `~0.0475` | 首轮正式训练链路完成，用于建立可复现基线 |
| 固定测试集正式评估 | 300 | `0.9867` | `0.8717` | `0.7307` | `0.6536` | `0.9833` | `0.6033` | 在 300 条测试样例上验证模型具备稳定 JSON 输出、较高工具选择准确率和可执行调用能力 |

在完成 prompt、解析兼容和 DPO 训练稳定性修正后，快速 SFT + DPO smoke 路线也得到如下 schema-aware 评估结果：

| 指标 | 数值 |
| --- | ---: |
| `json_valid` | `1.0000` |
| `executable_success` | `1.0000` |
| `tool_count_match` | `0.4875` |
| `tool_name_exact` | `0.4938` |
| `arguments_f1` | `0.4487` |
| `arguments_em` | `0.3979` |
| `full_match` | `0.3625` |

上述结果表明项目已经具备可复现训练、可执行评估和偏好优化闭环。300 条正式评估结果可以作为当前质量基线；后续可继续扩展到 500 条固定测试集，对 base、SFT、SFT + DPO 使用同一测试文件做横向比较，并结合失败样例继续优化 prompt、数据配比、hard-negative 构造和训练超参数。

## 版本控制说明

- 仓库聚焦维护源码、配置、文档、测试与可离线验证的 sample 数据。
- `data/processed/`、`outputs/`、`dist/`、模型权重、checkpoint、缓存文件和密钥文件属于可再生成或环境相关资产，由 `.gitignore` 统一管理。
- `data/sample/` 保留极小样例数据，用于离线 smoke test 和单元测试。
- 本项目只依赖开源模型、开源数据和本地评估逻辑，不依赖付费 API。
