# Gemma3-270M SVG Logo LoRA Project

本仓库是课程作业 PartB 的可复现实验提交，目标是使用 ms-swift 对 Gemma3-270M 进行 LoRA 微调，使模型在给定详细 logo prompt 后生成 SVG logo，并使用自定义程序化 reward 评估 base model 与 fine-tuned model 的差异。

## 主要文件

- `reward.py`: 程序化 SVG logo reward，包含合法性、几何结构、视觉结构、prompt 对齐、反退化五个子项。
- `adapter/`: 当前最佳 LoRA adapter，来自 fresh 2048 训练。
- `train_config.yaml`: ms-swift 训练配置。
- `eval_self.py`: base / LoRA 自评脚本。
- `check_svg_completion.py`: 检查输出是否为完整可解析 SVG 的脚本。
- `results.json`: 当前验证集评估结果。
- `report.md`: 中文实验报告。
- `latex_report/partb_svg_lora_report.pdf`: LaTeX 编译的完整中文 PDF 报告。
- `logo-detailed-prompt/`: 本实验使用的 train / valid jsonl 数据。

## 当前结果

在 17 条 valid prompt 上：

| Model | Complete SVG | Total | Validity | Geometry | Visual | Prompt | Degeneration |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0/17 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| Fresh 2048 LoRA | 3/17 | 0.193670 | 0.407059 | 0.160331 | 0.167647 | 0.078606 | 0.070588 |

## 复现实验

需要提前准备本地基座模型目录 `gemma-3-270m/` 和 ms-swift 源码目录 `ms-swift/`。这两个目录体积较大，未提交到仓库。

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e ./ms-swift
```

训练：

```bash
swift sft train_config.yaml --output_dir ./swift_output_fresh2048
```

评估：

```bash
python eval_self.py \
  --model gemma-3-270m \
  --adapter adapter \
  --results-json results.json \
  --max-new-tokens 2048 \
  --temperature 0 \
  --top-p 1.0 \
  --repetition-penalty 1.15 \
  --prompt-format swift \
  --dtype float32
```

完整 SVG 检查：

```bash
python check_svg_completion.py \
  --jsonl logo-detailed-prompt/valid.jsonl \
  --model gemma-3-270m \
  --adapter adapter \
  --output-json svg_completion_check.json \
  --max-new-tokens 2048 \
  --temperature 0 \
  --top-p 1.0 \
  --repetition-penalty 1.15 \
  --prompt-format swift \
  --dtype float32
```

## 说明

当前 adapter 相比 base model 有可测量提升，但仍只有 3/17 条 valid prompt 生成完整可解析 SVG。主要失败原因是 XML 标签不匹配、属性非法、输出重复和提前/延迟闭合。详细分析见 `report.md` 和 `latex_report/partb_svg_lora_report.pdf`。
