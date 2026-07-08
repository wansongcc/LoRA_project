#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/ms-swift"
PYTHON_BIN="${PYTHON_BIN:-python}"
if [[ -x "$(pwd)/.venv/bin/python" ]]; then
  PYTHON_BIN="$(pwd)/.venv/bin/python"
fi

if command -v swift >/dev/null 2>&1; then
  swift sft train_config.yaml
else
  "${PYTHON_BIN}" -m swift.cli.main sft train_config.yaml
fi

best_ckpt=$("${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import json
root = Path('swift_output/gemma3_270m_svg_lora')
runs = sorted([p for p in root.glob('v*') if p.is_dir()])
if not runs:
    raise SystemExit(0)
run = runs[-1]
state_files = sorted(run.glob('checkpoint-*/trainer_state.json'))
best = None
for state_file in reversed(state_files):
    try:
        data = json.loads(state_file.read_text())
    except Exception:
        continue
    best = data.get('best_model_checkpoint')
    if best:
        break
if best:
    best = best.replace('/workspace/', '')
    ckpt = Path(best)
else:
    ckpts = sorted([p for p in run.glob('checkpoint-*') if (p / 'adapter_model.safetensors').exists()], key=lambda p: int(p.name.split('-')[-1]))
    ckpt = ckpts[-1] if ckpts else None
if ckpt and (ckpt / 'adapter_model.safetensors').exists():
    print(ckpt)
PY
)
if [[ -z "${best_ckpt}" ]]; then
  echo "No adapter_model.safetensors found under swift_output/gemma3_270m_svg_lora" >&2
  exit 1
fi
rm -rf adapter
mkdir -p adapter
cp "${best_ckpt}/adapter_config.json" adapter/
cp "${best_ckpt}/adapter_model.safetensors" adapter/
for optional_file in additional_config.json args.json README.md; do
  if [[ -f "${best_ckpt}/${optional_file}" ]]; then
    cp "${best_ckpt}/${optional_file}" adapter/
  fi
done
"${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import json
p = Path('adapter/adapter_config.json')
if p.exists():
    data = json.loads(p.read_text())
    data['base_model_name_or_path'] = './gemma-3-270m'
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
PY
echo "Copied adapter from ${best_ckpt}"
