#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU fallback for longer SVG context. This does not increase the model's
# architectural context length; it shards optimizer/gradient state so max_length=2048
# is less likely to OOM on small T4 cards.
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/ms-swift"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES

if command -v torchrun >/dev/null 2>&1; then
  torchrun --nproc_per_node "${NPROC_PER_NODE}" ms-swift/swift/cli/sft.py train_config.yaml --adapters adapter --output_dir ./swift_output/gemma3_270m_svg_lora_continue2048 --deepspeed zero2
else
  python -m torch.distributed.run --nproc_per_node "${NPROC_PER_NODE}" ms-swift/swift/cli/sft.py train_config.yaml --adapters adapter --output_dir ./swift_output/gemma3_270m_svg_lora_continue2048 --deepspeed zero2
fi

python3 - <<'PY_COPY'
from pathlib import Path
import json, shutil
root = Path('swift_output/gemma3_270m_svg_lora_continue2048')
runs = sorted([p for p in root.glob('v*') if p.is_dir()])
if not runs:
    raise SystemExit('No swift_output runs found')
run = runs[-1]
best = None
for state_file in sorted(run.glob('checkpoint-*/trainer_state.json'), reverse=True):
    try:
        data = json.loads(state_file.read_text())
    except Exception:
        continue
    best = data.get('best_model_checkpoint')
    if best:
        break
ckpt = Path(best.replace('/workspace/', '')) if best else None
if not ckpt or not (ckpt / 'adapter_model.safetensors').exists():
    ckpts = sorted([p for p in run.glob('checkpoint-*') if (p / 'adapter_model.safetensors').exists()], key=lambda p: int(p.name.split('-')[-1]))
    ckpt = ckpts[-1]
out = Path('adapter')
out.mkdir(exist_ok=True)
for name in ['adapter_config.json', 'adapter_model.safetensors', 'additional_config.json', 'args.json', 'README.md']:
    src = ckpt / name
    if src.exists():
        shutil.copy2(src, out / name)
cfg = out / 'adapter_config.json'
if cfg.exists():
    obj = json.loads(cfg.read_text())
    obj['base_model_name_or_path'] = './gemma-3-270m'
    cfg.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
print(f'Copied adapter from {ckpt}')
PY_COPY
