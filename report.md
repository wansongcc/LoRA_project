# PartB SVG Logo Reward + LoRA 微调中文报告

## 1. 任务概述

本项目使用 `logo-detailed-prompt` 数据集对 `Gemma3-270M` 进行 LoRA 微调，目标是让小模型在给定详细 logo prompt 后输出 SVG logo。评估使用自定义 `reward.py`，它不是审美评委，而是一个程序化代理指标，用来检查 SVG 是否有效、是否有可见结构、是否和 prompt 有弱匹配，以及是否存在退化输出。

本次训练已经完成，最终 adapter 已保存到 `adapter/`。自评结果保存在 `results.json`。

## 2. Reward 函数打分项

总分范围为 0 到 1，权重如下：

```text
final_reward =
    0.25 * validity
  + 0.20 * geometry
  + 0.20 * visual_structure
  + 0.20 * prompt_alignment
  + 0.15 * anti_degeneration
```

各项含义：

- `validity`：检查是否包含 SVG、XML 是否可解析、根节点是否为 SVG、是否有 viewBox 或尺寸、是否包含图形元素、是否避开危险标签。
- `geometry`：检查 viewBox、宽高比、坐标范围、近似 bounding box、filled path 是否合理闭合。
- `visual_structure`：检查图形元素数量、颜色数量、fill/stroke 可见性、结构多样性和重复元素。
- `prompt_alignment`：用关键词启发式检查 prompt 中的颜色、形状和风格是否在 SVG 中有所体现。
- `anti_degeneration`：惩罚过短、过长、重复、不可见、外链、base64、危险标签、极端坐标、单一 primitive 模板等退化输出。

## 3. 训练设置

| 配置项 | 值 |
|---|---|
| 基座模型 | `./gemma-3-270m` |
| 训练框架 | `ms-swift` SFT |
| 训练集 | `logo-detailed-prompt/train.jsonl`，219 条 |
| 验证集 | `logo-detailed-prompt/valid.jsonl`，17 条 |
| 微调方法 | LoRA |
| LoRA rank | 8 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| target modules | `all-linear` |
| epoch | 8 |
| batch size | 1 |
| gradient accumulation | 8 |
| learning rate | `1e-4`，cosine schedule |
| max length | 1536 |
| dtype | `float32` |
| eval/save interval | 20 steps |
| best checkpoint | `checkpoint-220` |

最初在 Tesla T4 上使用 `float16` 会出现 `loss=0`、`eval_loss=nan`。经过 1-step smoke test 后改为 `float32`，训练恢复正常。最终验证 loss 从 step 20 的约 `0.9350` 降到 step 220 的约 `0.7013`。

## 4. 原模型和微调模型在不同打分项上的结果

自评设置：`valid.jsonl`，`temperature=0.2`，`top_p=0.9`，`max_new_tokens=512`。

| 模型 | 总分 | Validity | Geometry | Visual | Prompt alignment | Anti-degeneration |
|---|---:|---:|---:|---:|---:|---:|
| Base Gemma3-270M | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| LoRA 微调模型 | 0.0700 | 0.2800 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 差值 LoRA - Base | 0.0700 | 0.2800 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 验证集参考 SVG | 0.8851 | 1.0000 | 0.8712 | 0.9176 | 0.9170 | 0.6265 |


结论：

- base model 在 17 条验证 prompt 上没有生成可提取的 SVG，因此所有 reward 子项均为 0。
- LoRA 模型的总分从 0 提升到 0.0700，主要来自 `validity` 从 0 提升到 0.2800。
- LoRA 模型已经学会以 `<svg ...>`、`viewBox`、`defs`、`circle`、`path` 等 SVG 结构开头。
- 但 LoRA 输出经常出现重复元素，并且 XML 没有闭合，所以 `geometry`、`visual_structure`、`prompt_alignment`、`anti_degeneration` 仍为 0。
- 参考 SVG 的平均分为 0.8851，说明 reward 对完整、结构化、可见、与 prompt 部分匹配的 SVG 会给高分。

## 5. 同一个 Prompt 下的输出示例

示例 index：`0`。

Prompt：

```text
A soft rounded-square badge in warm cream sits behind everything as the base shape, giving a friendly frame like a piece of paper; a thick wobbly crayon-style circle outline in coral traces just inside the badge edge, drawn slightly irregular as if hand-drawn by a child; behind the main icon, a small cluster of five short crayon-stroke rays in yellow and teal radiate from the top-left corner suggesting a sun and creative spark; centered in the badge, a stylized paintbrush tilted diagonally with a chunky wooden handle in mustard yellow and a soft teal ferrule; from the brush tip flows a bouncy ribbon-like swirl of paint in coral, teal, and yellow that curls into a small circular blob at the bottom right, like a dollop of paint pooling; a tiny five-point sparkle in white sits near the top right of the swirl to add whimsy and shine; the whole composition is centered and balanced with slightly imperfect, rounded, hand-crafted linework to feel approachable and fun for children.
```

### 5.1 Base Gemma3-270M 输出

Base score：`0.0000`。

错误：`missing_svg`。

Base 没有生成 SVG，而是输出了自然语言/重复文本片段，因此无法渲染为图像：

```text
A small, rounded-square badge in a soft, warm cream sits behind everything as the base shape, giving a friendly frame like a piece of paper; a thick wobbly crayon-style circle outline in coral traces just inside the badge edge, drawn slightly irregular as if hand-drawn by a child; behind the main icon, a small cluster of five short crayon-stroke rays in yellow and teal radiate from the top-left corner suggesting a sun and creative spark; centered in the badge, a stylized paintbrush tilted diagonally with a chunky wooden handle in mustard yellow and a soft teal ferrule; from the brush tip flows a bouncy ribbon-like swirl of paint in coral, teal, and yellow that curls into a small circular blob at the bottom right, like a dollop of paint pooling; a tiny five-point sparkle in white sits near the top right of the swirl to add whimsy and shine; the whole composition is centered and balanced with slightly imperfect, rounded, hand-crafted linework to feel approachable and fun for children.

The logo is a 100% vector file, so you can use it as a vector illustration, or as a vector file for a logo.

You can use it as a logo for a website, a logo for a business, or a logo for a product.

You
```

### 5.2 LoRA 微调模型输出

LoRA score：`0.0700`。

子项分数：validity `0.2800`，geometry `0.0000`，visual `0.0000`，prompt `0.0000`，degeneration `0.0000`。

错误：`xml_parse_error:unclosed token: line 1, column 610`。

LoRA 输出已经以 SVG 开头，但 XML 未闭合，不能作为严格合法 SVG 编译。片段如下：

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><rect x="-9999" y="-9999" width="19998" height="19998" fill="#FBF7E8"/><defs><radialGradient id="badgeGrad" cx="50%" cy="45%" r="60%"><stop offset="0%" stop-color="#FBF7E8"/><stop offset="100%" stop-color="#FBF7E8"/></radialGradient><linearGradient id="badgeBrush" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#FBF7E8"/><stop offset="100%" stop-color="#FBF7E8"/></linearGradient></defs><circle cx="128" cy="128" r="108" fill="url(#badgeGrad)"/><circle cx="128" cy="128" r="96" fill="none" stroke="#FBF7E8" stroke-width="2"/><g><path d="M128 196 C128 178 128 162 128 148 C128 120 128 100 128 96 C118 96 100 88 100 78 C108 78 118 88 128 108 C128 108 128 108 128 108 C128 108 128 128 128 108 C128 108 128 108 128 108 C128 108 128 128 128 108 C128 108 128 128 128 108 C128 108 128 128 128 108
```

### 5.3 参考 SVG 输出

Reference score：`0.8960`。

参考输出是完整 SVG，可正常渲染。完整可视化见 `svg_render_examples.html`。

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><defs><linearGradient id="handle" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#e8a93a"/><stop offset="1" stop-color="#d1922a"/></linearGradient></defs><rect x="20" y="20" width="216" height="216" rx="38" fill="#f7ecd8"/><g stroke="#e8925f" stroke-width="8" stroke-linecap="round" fill="none"><path d="M40 65 Q35 30 65 40"/><path d="M35 90 Q28 60 60 63"/></g><g stroke="#f0c542" stroke-width="7" stroke-linecap="round" fill="none"><path d="M50 45 Q42 20 68 25"/><path d="M70 35 Q65 12 90 20"/></g><g stroke="#4fb3a9" stroke-width="7" stroke-linecap="round" fill="none"><path d="M30 70 Q15 55 25 32"/></g><path d="M128 30 C95 32 68 48 55 78 C42 108 45 148 68 178 C91 208 130 220 165 210 C200 200 220 168 216 133 C213 100 198 68 172 48 C160 39 145 32 128 30 Z" fill="none" stroke="#e8724c" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/><g><rect x="0" y="0" width="22" height="70" rx="9" fill="url(#handle)" transform="translate(108,58) rotate(38)"/><rect x="-3" y="58" width="28" height="22" rx="7" fill="#5fbdb2" transform="translate(108,58) rotate(38)"/><path d="M140 118 Q150 128 146 140 Q142 152 130 150" fill="none" stroke="#3fa89d" stroke-width="10" stroke-linecap="round"/></g><path d="M140 118 C150 132 175 128 182 148 C189 168 172 185 152 182 C165 175 168 160 155 150 C148 158 150 172 162 178 C150 190 132 186 128 170 C124 156 136 148 148 152" fill="none" stroke="#e8724c" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/><path d="M148 152 C158 158 168 170 160 182 C152 194 134 192 
```

## 6. SVG 编译/显示说明

我生成了 `svg_render_examples.html`，用于在浏览器中显示同一个 prompt 下的三列输出：

- Base：无 SVG，显示文本输出。
- LoRA：尝试按浏览器 HTML/SVG 解析显示，同时标注 XML 解析失败原因。由于输出未闭合，严格 XML 编译失败。
- Reference：完整 SVG，正常渲染显示。

这比只贴代码更直观，也能说明当前 LoRA 的真实提升和失败位置：它学到了 SVG 入口格式，但还没有稳定学会输出闭合、非重复、可渲染的完整 logo。

## 7. 失败原因分析

微调后的模型提升主要来自 SVG 语法表面结构，而不是完整图形构图能力。原因包括：

- `Gemma3-270M` 容量较小，详细 prompt 到 SVG 是高难度序列生成任务。
- 训练样本只有 219 条，模型容易学习局部模板和重复模式。
- SVG target 较长，模型必须同时控制 XML 结构、路径坐标、颜色、闭合标签和语义元素。
- 自评生成上限为 512 token，部分输出可能被截断；但单样本 greedy 1024 测试仍出现重复和未闭合，说明问题不只是 token 上限。

## 8. 局限性

- reward 不能判断真正的美学质量。
- prompt alignment 只是关键词启发式，不理解复杂视觉语义。
- path 几何检查是近似的，不是真实渲染器。
- LoRA 当前只证明了相对 base 的低层格式提升，还没有达到稳定生成完整 SVG logo 的水平。
- 私有测试集和 Sonnet 视觉评审可能与该 reward 不完全一致。


## 9. 关于上下文窗口不足和继续训练方案

后续诊断确认，当前 LoRA 输出不能闭合 SVG 的主要原因之一是上下文/长度设置不足：训练时使用 `max_length=1536`，会截断一部分较长的 assistant SVG；评估时 `max_new_tokens=512` 也容易把 SVG 输出截断在中间。模型因此学到了“以 `<svg>` 开头”的表面格式，但没有稳定学会输出结尾的 `</svg>`。

对数据集做 tokenizer 统计后得到：

| split | max_length=1536 会截断 | max_length=2048 会截断 | max_length=3072 会截断 |
|---|---:|---:|---:|
| train | 48 / 219 | 18 / 219 | 4 / 219 |
| valid | 5 / 17 | 1 / 17 | 0 / 17 |

因此后续继续训练已改为：

- `max_length: 2048`
- `truncation_strategy: left`，优先保留 assistant SVG 尾部和闭合标签
- 使用过滤训练集 `logo-detailed-prompt/train_2048_notrunc.jsonl`，保留 201 条不会超过 2048 token 的样本，丢弃 18 条超长样本
- 从现有 `adapter/` 继续训练，而不是从头训练
- 评估时使用 `--max-new-tokens 2048 --temperature 0 --top-p 1.0 --repetition-penalty 1.15 --prompt-format swift`

当前已有验证集结果显示：17 个 valid prompt 的 LoRA 输出全部不是完整 XML/SVG，统计文件为 `svg_completion_check_from_results.json`。它们都能找到 `<svg` 开头，但 XML parser 报 `unclosed token`，说明问题集中在生成重复和未闭合。

已新增脚本：

```bash
./train_continue_2048.sh
```

用于单卡在 GPU 显存足够时从当前 adapter 继续训练。

```bash
./train_swift_multigpu.sh
```

用于多卡 DeepSpeed ZeRO-2 继续训练。多卡不会改变模型本身的最大位置编码，但可以分摊显存，使 `max_length=2048` 更容易运行。

```bash
python check_svg_completion.py --jsonl logo-detailed-prompt/valid.jsonl --max-new-tokens 2048 --temperature 0 --top-p 1.0 --repetition-penalty 1.15 --prompt-format swift
```

用于重新生成并统计每个 prompt 是否输出完整可解析 SVG。

当前无法立即启动继续训练，因为 4 张 T4 都被非本任务的 `VLLM::EngineCore` 进程占用约 13GB/卡。等待 GPU 释放后，应优先运行 `train_continue_2048.sh`；如果单卡 2048 仍 OOM，再运行 `train_swift_multigpu.sh`。

## 8. 2026-07-07/08 继续训练与完整 SVG 检查

迁移到当前设备后，首先发现 `.venv` 中安装的是 CPU 版 PyTorch，`torch.cuda.is_available()` 为 `False`。已在虚拟环境中重新安装 `torch-2.11.0+cu128`，验证 CUDA 可用、4 张 Tesla T4 可见，且 `torch.distributed.fsdp.FSDPModule` 可导入。

本轮先从旧 adapter 继续训练，配置为 `max_length=2048`、`truncation_strategy=left`、使用 `logo-detailed-prompt/train_2048_notrunc.jsonl` 过滤数据，训练 4 epoch。该续训版本最佳 checkpoint 为 `swift_output_continue2048/v0-20260707-051931/checkpoint-80`，验证 loss 约 `0.6996`。但是在 valid 17 条 prompt 上做完整 SVG 检查时，只有 `1/17` 条可被 XML parser 正确解析，平均 reward 为 `0.104879`。主要失败原因是 `mismatched tag`、`unclosed token`、`duplicate attribute`，并且存在重复 path/元素循环。

随后尝试在解码阶段加入 `no_repeat_ngram_size` 参数。该方法能缩短输出，但不能修复 XML 结构错误；前 5 条完整率为 `0/5`。因此问题不是单纯 max_new_tokens 不够，而是模型已经学到不稳定的 SVG 语法模式。

最后从 base model 重新训练 fresh LoRA，不加载旧 adapter，仍使用 2048 上下文和过滤后的训练集。fresh 版本最佳 checkpoint 为 `swift_output_fresh2048/v0-20260707-055524/checkpoint-104`，验证 loss 约 `0.8281`。虽然 loss 高于旧 adapter 续训版本，但程序化 reward 和完整率更好：valid 17 条中 `3/17` 条输出完整 SVG，平均 reward 为 `0.193670`。因此当前提交的 `adapter/` 已替换为 fresh2048 checkpoint。

| Model / Adapter | Complete SVG | Total Reward | Validity | Geometry | Visual | Prompt | Degeneration |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous continued adapter | 1/17 | 0.104879 | 0.322353 | 0.049099 | 0.037941 | 0.008824 | 0.034118 |
| Fresh 2048 adapter | 3/17 | 0.193670 | 0.407059 | 0.160331 | 0.167647 | 0.078606 | 0.070588 |

结论：继续训练能降低 teacher-forcing eval loss，但不一定提升可解析 SVG 完整率。旧 adapter 受早期 `max_length=1536` 截断训练影响，容易输出重复、坏闭合和非法属性。fresh 2048 训练虽然语义能力仍弱，但更少继承旧坏模式，因此当前更适合作为提交 adapter。仍有 `14/17` 条 valid prompt 不能生成完整 SVG，说明 270M base 模型在长 SVG 序列生成、XML 闭合和局部结构一致性上仍是主要瓶颈。

