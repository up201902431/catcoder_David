import argparse
import json
from pathlib import Path

from datasets import load_from_disk

from util import build_prompt


METHODS = {
    'catcoder': ('extended_context', 'rag_data'),
    'repocoder': ('', 'repocoder_data'),
    'infile': ('infile_context', ''),
    'vanilla': ('', ''),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Prepare Java RQ1 prompts without calling an LLM.'
    )
    parser.add_argument(
        '--output-dir',
        default='generated_prompts/rq1',
        help='Directory where one JSONL prompt file per method is written.',
    )
    args = parser.parse_args()

    dataset = load_from_disk('./dataset/javaeval')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for method, (context_field, rag_field) in METHODS.items():
        output_path = output_dir / f'{method}.jsonl'
        with output_path.open('w', encoding='utf-8') as output:
            for idx, data in enumerate(dataset):
                prompt_data = {
                    'focal_fn_signature': data['focal_fn_signature'],
                    'docstring': data['docstring'],
                    'focal_ctx': (
                        data[context_field] if context_field else ''
                    ),
                    'rag_data': data[rag_field] if rag_field else '',
                }
                record = {
                    'task_index': idx,
                    'task_id': data['task_id'],
                    'project': data['package'],
                    'bug_id': data['bug_id'],
                    'method': method,
                    'prompt': build_prompt(prompt_data, inference=True),
                }
                output.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(f'{method}: {len(dataset)} prompts -> {output_path}')


if __name__ == '__main__':
    main()
