#!/usr/bin/env python3
"""Evaluate whether model outputs are complete parseable SVGs for every prompt."""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import eval_self
import reward as svg_reward


def is_complete_svg(text: str) -> tuple[bool, str]:
    svg = svg_reward.extract_svg(text)
    if not svg:
        return False, 'missing_svg'
    try:
        ET.fromstring(svg)
    except Exception as exc:
        return False, f'xml_parse_error:{exc}'
    return True, 'ok'


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--jsonl', default='logo-detailed-prompt/valid.jsonl')
    parser.add_argument('--model', default='gemma-3-270m')
    parser.add_argument('--adapter', default='adapter')
    parser.add_argument('--output-json', default='svg_completion_check.json')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--repetition-penalty', type=float, default=1.15)
    parser.add_argument('--no-repeat-ngram-size', type=int, default=0)
    parser.add_argument('--dtype', default='float32', choices=['auto', 'float16', 'bfloat16', 'float32'])
    parser.add_argument('--prompt-format', default='swift', choices=['swift', 'chat', 'plain'])
    args = parser.parse_args()

    records = eval_self.load_records(Path(args.jsonl), args.limit)
    outputs = eval_self.generate_outputs(
        records,
        Path(args.model),
        Path(args.adapter),
        args.max_new_tokens,
        args.temperature,
        args.top_p,
        args.dtype,
        args.prompt_format,
        args.repetition_penalty,
        args.no_repeat_ngram_size,
    )

    rows = []
    for idx, (record, output) in enumerate(zip(records, outputs)):
        ok, reason = is_complete_svg(output)
        detail = svg_reward.reward_with_details(record['prompt'], output)
        rows.append(
            {
                'index': idx,
                'complete_svg': ok,
                'reason': reason,
                'score': detail['score'],
                'validity': detail['validity'],
                'geometry': detail['geometry'],
                'visual': detail['visual'],
                'prompt': detail['prompt'],
                'degeneration': detail['degeneration'],
                'output_chars': len(output),
                'output': output,
            }
        )

    result = {
        'dataset': args.jsonl,
        'num_examples': len(rows),
        'complete_svg_count': sum(1 for row in rows if row['complete_svg']),
        'incomplete_svg_count': sum(1 for row in rows if not row['complete_svg']),
        'settings': vars(args),
        'examples': rows,
    }
    Path(args.output_json).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(
        json.dumps(
            {
                'dataset': result['dataset'],
                'num_examples': result['num_examples'],
                'complete_svg_count': result['complete_svg_count'],
                'incomplete_svg_count': result['incomplete_svg_count'],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
