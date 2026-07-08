#!/usr/bin/env python3
"""Self-evaluation helper for SVG logo generation.

This script is deliberately usable in two settings:
1. Full ML environment: generate outputs from Gemma and an optional LoRA adapter.
2. Minimal environment: score existing prediction JSONL files, or emit an honest
   results.json explaining why model generation could not run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
if (ROOT / "reward.py").exists():
    sys.path.insert(0, str(ROOT))
else:
    sys.path.insert(0, str(ROOT.parent))

import reward as svg_reward  # noqa: E402

METRIC_KEYS = ["score", "validity", "geometry", "visual", "prompt", "degeneration"]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def extract_record(row: Dict[str, Any]) -> Dict[str, str]:
    messages = row.get("messages") or []
    system = ""
    prompt = ""
    target = ""
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "system" and not system:
            system = content
        elif role == "user" and not prompt:
            prompt = content
        elif role == "assistant":
            target = content
    if not prompt:
        prompt = row.get("prompt") or row.get("query") or row.get("instruction") or ""
    if not target:
        target = row.get("response") or row.get("output") or row.get("target") or row.get("completion") or ""
    return {"system": system, "prompt": prompt, "target": target}


def load_records(path: Path, limit: Optional[int] = None) -> List[Dict[str, str]]:
    records = [extract_record(row) for row in read_jsonl(path)]
    if limit is not None:
        records = records[:limit]
    return records


def read_prediction_outputs(path: Path) -> List[str]:
    outputs: List[str] = []
    for row in read_jsonl(path):
        if isinstance(row, str):
            outputs.append(row)
            continue
        for key in ("output", "completion", "response", "prediction", "text", "svg"):
            if key in row:
                outputs.append(str(row[key]))
                break
        else:
            messages = row.get("messages") or []
            assistant = ""
            for msg in messages:
                if msg.get("role") == "assistant":
                    assistant = msg.get("content", "")
            outputs.append(assistant)
    return outputs


def average_details(details: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    if not details:
        return {f"average_{key}": None for key in METRIC_KEYS}
    avg: Dict[str, Optional[float]] = {}
    for key in METRIC_KEYS:
        avg[f"average_{key}"] = round(sum(float(d[key]) for d in details) / len(details), 6)
    return avg


def score_outputs(name: str, records: Sequence[Dict[str, str]], outputs: Sequence[str]) -> Dict[str, Any]:
    if len(outputs) != len(records):
        raise ValueError(f"{name}: got {len(outputs)} outputs for {len(records)} records")
    per_example: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []
    for idx, (record, output) in enumerate(zip(records, outputs)):
        detail = svg_reward.reward_with_details(record["prompt"], output)
        details.append(detail)
        per_example.append(
            {
                "index": idx,
                "prompt": record["prompt"],
                "score": detail["score"],
                "validity": detail["validity"],
                "geometry": detail["geometry"],
                "visual": detail["visual"],
                "prompt_alignment": detail["prompt"],
                "degeneration": detail["degeneration"],
                "output": output,
                "svg_excerpt": svg_reward.extract_svg(output)[:1200],
                "errors": detail.get("errors", []),
            }
        )
    result = {
        "available": True,
        "name": name,
        "num_examples": len(records),
        **average_details(details),
        "per_example": per_example,
    }
    return result


def unavailable(name: str, error: str) -> Dict[str, Any]:
    return {
        "available": False,
        "name": name,
        "error": error,
        **{f"average_{key}": None for key in METRIC_KEYS},
        "per_example": [],
    }


def delta(base: Dict[str, Any], finetuned: Dict[str, Any]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for key in METRIC_KEYS:
        b = base.get(f"average_{key}")
        f = finetuned.get(f"average_{key}")
        out[key] = None if b is None or f is None else round(float(f) - float(b), 6)
    return out


def build_messages(record: Dict[str, str]) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if record.get("system"):
        messages.append({"role": "system", "content": record["system"]})
    messages.append({"role": "user", "content": record["prompt"]})
    return messages


def load_transformers_model(model_path: Path, adapter_path: Optional[Path], dtype: str):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # pragma: no cover - depends on local ML env
        raise RuntimeError(f"Missing model runtime dependency: {exc}") from exc

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    torch_dtype = getattr(torch, dtype) if dtype != "auto" and hasattr(torch, dtype) else "auto"
    kwargs: Dict[str, Any] = {"trust_remote_code": True, "torch_dtype": torch_dtype}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)

    if adapter_path is not None:
        if not adapter_path.exists():
            raise RuntimeError(f"Adapter path does not exist: {adapter_path}")
        try:
            from peft import PeftModel
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Missing peft for adapter loading: {exc}") from exc
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, tokenizer


def generate_outputs(
    records: Sequence[Dict[str, str]],
    model_path: Path,
    adapter_path: Optional[Path],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    dtype: str,
    prompt_format: str = "swift",
    repetition_penalty: float = 1.15,
    no_repeat_ngram_size: int = 0,
) -> List[str]:
    try:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Missing torch/transformers for generation: {exc}") from exc

    class StopAfterSvgClose(StoppingCriteria):
        def __init__(self, tokenizer: Any, prompt_len: int) -> None:
            self.tokenizer = tokenizer
            self.prompt_len = prompt_len

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            generated_ids = input_ids[0][self.prompt_len:]
            if generated_ids.numel() == 0:
                return False
            tail = generated_ids[-120:]
            text = self.tokenizer.decode(tail, skip_special_tokens=False)
            return "</svg>" in text

    model, tokenizer = load_transformers_model(model_path, adapter_path, dtype)
    outputs: List[str] = []
    device = next(model.parameters()).device
    run_name = "finetuned" if adapter_path is not None else "base"
    total = len(records)
    for idx, record in enumerate(records, 1):
        print(f"[eval] {run_name} {idx}/{total}: generating", file=sys.stderr, flush=True)
        system = (record.get("system") or "").strip()
        if prompt_format == "swift":
            prefix = f"{system}\n\n" if system else ""
            text_prompt = f"{prefix}### Human:\n{record['prompt']}\n\n### Assistant:\n"
            encoded = tokenizer(text_prompt, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            prompt_len = encoded["input_ids"].shape[-1]
        elif prompt_format == "plain":
            prefix = f"{system}\n\n" if system else ""
            text_prompt = f"{prefix}{record['prompt']}\n"
            encoded = tokenizer(text_prompt, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            prompt_len = encoded["input_ids"].shape[-1]
        else:
            messages = build_messages(record)
            try:
                input_ids = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                if isinstance(input_ids, dict):
                    encoded = {k: v.to(device) for k, v in input_ids.items()}
                    prompt_len = encoded["input_ids"].shape[-1]
                else:
                    encoded = {"input_ids": input_ids.to(device)}
                    prompt_len = encoded["input_ids"].shape[-1]
            except Exception:
                prefix = f"{system}\n\n" if system else ""
                text_prompt = f"{prefix}User: {record['prompt']}\nAssistant:"
                encoded = tokenizer(text_prompt, return_tensors="pt")
                encoded = {k: v.to(device) for k, v in encoded.items()}
                prompt_len = encoded["input_ids"].shape[-1]

        stopping_criteria = StoppingCriteriaList([StopAfterSvgClose(tokenizer, prompt_len)])
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-6),
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                stopping_criteria=stopping_criteria,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
        text = tokenizer.decode(generated[0][prompt_len:], skip_special_tokens=True)
        extracted = svg_reward.extract_svg(text)
        outputs.append(extracted or text.strip())
        print(
            f"[eval] {run_name} {idx}/{total}: chars={len(text)} svg={bool(extracted)}",
            file=sys.stderr,
            flush=True,
        )
    return outputs


def reference_result(records: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    return score_outputs("reference_targets", records, [record["target"] for record in records])


def compact_examples(base: Dict[str, Any], finetuned: Dict[str, Any], reference: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    examples: List[Dict[str, Any]] = []
    ref_examples = reference.get("per_example", [])
    base_examples = base.get("per_example", [])
    ft_examples = finetuned.get("per_example", [])
    count = min(limit, len(ref_examples))
    for idx in range(count):
        item: Dict[str, Any] = {
            "index": idx,
            "prompt": ref_examples[idx]["prompt"],
            "reference_score": ref_examples[idx]["score"],
            "reference_svg_excerpt": ref_examples[idx]["svg_excerpt"],
        }
        if idx < len(base_examples):
            item["base_score"] = base_examples[idx]["score"]
            item["base_svg_excerpt"] = base_examples[idx]["svg_excerpt"]
        if idx < len(ft_examples):
            item["finetuned_score"] = ft_examples[idx]["score"]
            item["finetuned_svg_excerpt"] = ft_examples[idx]["svg_excerpt"]
        examples.append(item)
    return examples


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate SVG logo outputs with reward.py")
    parser.add_argument("--valid-jsonl", default="logo-detailed-prompt/valid.jsonl")
    parser.add_argument("--results-json", default="results.json")
    parser.add_argument("--model", default="gemma-3-270m")
    parser.add_argument("--adapter", default="adapter")
    parser.add_argument("--base-predictions", default=None, help="JSONL file containing base model outputs")
    parser.add_argument("--finetuned-predictions", default=None, help="JSONL file containing fine-tuned model outputs")
    parser.add_argument("--skip-generation", action="store_true", help="Do not try to load/generate from models")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if generation/evaluation is unavailable")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--example-limit", type=int, default=3)
    parser.add_argument("--prompt-format", default="swift", choices=["swift", "chat", "plain"], help="Prompt format used for generation")
    args = parser.parse_args(argv)

    valid_path = Path(args.valid_jsonl)
    records = load_records(valid_path, args.limit)
    model_path = Path(args.model)
    adapter_path = Path(args.adapter) if args.adapter else None

    if args.base_predictions:
        base = score_outputs("base", records, read_prediction_outputs(Path(args.base_predictions)))
    elif args.skip_generation:
        base = unavailable("base", "generation skipped and no --base-predictions were provided")
    else:
        try:
            base_outputs = generate_outputs(
                records, model_path, None, args.max_new_tokens, args.temperature, args.top_p, args.dtype, args.prompt_format, args.repetition_penalty
            )
            base = score_outputs("base", records, base_outputs)
        except Exception as exc:
            base = unavailable("base", str(exc))

    if args.finetuned_predictions:
        finetuned = score_outputs("finetuned", records, read_prediction_outputs(Path(args.finetuned_predictions)))
    elif args.skip_generation:
        finetuned = unavailable("finetuned", "generation skipped and no --finetuned-predictions were provided")
    else:
        try:
            finetuned_outputs = generate_outputs(
                records, model_path, adapter_path, args.max_new_tokens, args.temperature, args.top_p, args.dtype, args.prompt_format, args.repetition_penalty
            )
            finetuned = score_outputs("finetuned", records, finetuned_outputs)
        except Exception as exc:
            finetuned = unavailable("finetuned", str(exc))

    reference = reference_result(records)
    result = {
        "metadata": {
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dataset": str(valid_path),
            "num_examples": len(records),
            "model": str(model_path),
            "adapter": str(adapter_path) if adapter_path else None,
            "decode": {
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "prompt_format": args.prompt_format,
                "repetition_penalty": args.repetition_penalty,
            },
            "reward_weights": {
                "validity": 0.25,
                "geometry": 0.20,
                "visual": 0.20,
                "prompt": 0.20,
                "degeneration": 0.15,
            },
        },
        "base": base,
        "finetuned": finetuned,
        "delta": delta(base, finetuned),
        "reference": reference,
        "examples": compact_examples(base, finetuned, reference, args.example_limit),
    }

    Path(args.results_json).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "results_json": args.results_json,
        "base_available": base["available"],
        "finetuned_available": finetuned["available"],
        "reference_average_score": reference["average_score"],
        "base_error": base.get("error"),
        "finetuned_error": finetuned.get("error"),
    }, ensure_ascii=False, indent=2))

    if args.strict and (not base["available"] or not finetuned["available"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
