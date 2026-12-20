import argparse
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import statistics
import tempfile
import time

from datasets import load_from_disk

from evaluation import JavaEvalCatCoder
from inference import DeepSeekModel
from metrics import CratePassK, pass_at_k
from util import PROJ2PACKAGE, build_prompt, fix_fragmented_code, remove_markdown, truncate_generation


ROOT = Path(__file__).resolve().parents[2]
JAVA_DIR = Path(__file__).resolve().parent
DATASET_DIR = JAVA_DIR / 'dataset' / 'javaeval'
JAVADOCS_DIR = ROOT / 'javadocs'
PILOT_RESULTS_DIR = JAVA_DIR / 'results' / 'javaeval_javadoc_prefixed_pilot'
FULL_RESULTS_DIR = JAVA_DIR / 'results' / 'javaeval_javadoc_prefixed_full'
BASELINE_CACHE = JAVA_DIR / 'results' / 'javaeval_xc' / (
    'deepseek-chat_temp0.6_topp0.7_n10.json'
)
BASELINE_METRICS = JAVA_DIR / 'results' / 'javaeval_xc' / (
    'deepseek-chat_temp0.6_topp0.7_n10_task_metrics.json'
)
SAMPLES = 10
K_VALUES = [1, 3, 5]


class JavadocDescriptionParser(HTMLParser):
    def __init__(self, section_id):
        super().__init__(convert_charrefs=True)
        self.section_id = section_id
        self.section_depth = 0
        self.block_depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if not self.section_depth:
            if tag == 'section' and attributes.get('id') == self.section_id:
                self.section_depth = 1
            return

        if tag == 'section':
            self.section_depth += 1
        if tag == 'div':
            if self.block_depth:
                self.block_depth += 1
            elif 'block' in attributes.get('class', '').split():
                self.block_depth = 1
        if self.block_depth and tag in {'br', 'dd', 'li', 'p'}:
            self.parts.append(' ')

    def handle_endtag(self, tag):
        if not self.section_depth:
            return
        if tag == 'div' and self.block_depth:
            self.block_depth -= 1
        if tag == 'section':
            self.section_depth -= 1

    def handle_data(self, data):
        if self.block_depth:
            self.parts.append(data)

    @property
    def description(self):
        return re.sub(r'\s+', ' ', ''.join(self.parts)).strip()


def extract_description(path, section_id):
    parser = JavadocDescriptionParser(section_id)
    parser.feed(path.read_text(encoding='utf-8', errors='replace'))
    return parser.description


def class_javadoc_path(row):
    project = row['package']
    package_path = PROJ2PACKAGE[project].replace('.', '/')
    source_path = row['path'].replace('\\', '/')
    marker = package_path + '/'
    if marker not in source_path:
        raise ValueError(
            f'Cannot map Java source path to package for {row["task_id"]}: '
            f'{source_path}'
        )
    relative_class_path = source_path.split(marker, 1)[1]
    return (
        JAVADOCS_DIR
        / f'{project}-{row["bug_id"]}-prefixed'
        / 'javadoc'
        / package_path
        / Path(relative_class_path).with_suffix('.html')
    )


def package_javadoc_path(row):
    project = row['package']
    package_path = PROJ2PACKAGE[project].replace('.', '/')
    source_path = row['path'].replace('\\', '/')
    marker = package_path + '/'
    if marker not in source_path:
        raise ValueError(
            f'Cannot map Java source path to package for {row["task_id"]}: '
            f'{source_path}'
        )
    relative_class_path = Path(source_path.split(marker, 1)[1])
    return (
        JAVADOCS_DIR
        / f'{project}-{row["bug_id"]}-prefixed'
        / 'javadoc'
        / package_path
        / relative_class_path.parent
        / 'package-summary.html'
    )


def describe_task_javadoc(row):
    class_page = class_javadoc_path(row)
    if class_page.is_file():
        description = extract_description(class_page, 'class-description')
        if description:
            return 'class', class_page, description

    package_page = package_javadoc_path(row)
    if package_page.is_file():
        description = extract_description(package_page, 'package-description')
        if description:
            return 'package', package_page, description

    return 'unavailable', None, ''


def class_fqn(row):
    package_path = PROJ2PACKAGE[row['package']].replace('.', '/')
    source_path = row['path'].replace('\\', '/')
    marker = package_path + '/'
    if marker not in source_path:
        raise ValueError(
            f'Cannot map Java source path to package for {row["task_id"]}: '
            f'{source_path}'
        )
    relative_class_path = Path(source_path.split(marker, 1)[1])
    return '.'.join(
        [PROJ2PACKAGE[row['package']], *relative_class_path.with_suffix('').parts]
    )


def select_tasks(dataset):
    first_task_by_project = {}
    first_documented_task_by_project = {}
    for index, row in enumerate(dataset):
        project = row['package']
        first_task_by_project.setdefault(project, (index, row))
        page = class_javadoc_path(row)
        if page.is_file():
            first_documented_task_by_project.setdefault(project, (index, row, page))

    selected = []
    for project, (index, row) in first_task_by_project.items():
        documented = first_documented_task_by_project.get(project)
        if documented:
            index, row, page = documented
            description = extract_description(page, 'class-description')
            if description:
                source_kind = 'class'
            else:
                page = package_javadoc_path(row)
                description = extract_description(page, 'package-description')
                source_kind = 'package'
        else:
            page = package_javadoc_path(row)
            description = extract_description(page, 'package-description')
            source_kind = 'package'

        if not page.is_file() or not description:
            raise RuntimeError(
                f'No usable class or package Javadoc found for project {project}'
            )

        selected.append({
            'task_index': index,
            'task_id': row['task_id'],
            'project': project,
            'bug_id': row['bug_id'],
            'path': row['path'],
            'focal_fn_name': row['focal_fn_name'],
            'class_name': Path(row['path']).stem,
            'class_fqn': class_fqn(row),
            'javadoc_kind': source_kind,
            'javadoc_path': str(page.relative_to(ROOT)),
            'javadoc': description,
        })

    return sorted(selected, key=lambda task: task['task_index'])


def select_all_tasks(dataset):
    selected = []
    for index, row in enumerate(dataset):
        source_kind, page, description = describe_task_javadoc(row)
        project = row['package']
        selected.append({
            'task_index': index,
            'task_id': row['task_id'],
            'project': project,
            'bug_id': row['bug_id'],
            'path': row['path'],
            'focal_fn_name': row['focal_fn_name'],
            'class_name': Path(row['path']).stem,
            'class_fqn': class_fqn(row),
            'javadoc_kind': source_kind,
            'javadoc_path': str(page.relative_to(ROOT)) if page else None,
            'javadoc': description,
        })
    return selected


def make_prompt(row, task):
    prompt_data = JavaEvalCatCoder._from_hf_data(None, row)
    prompt = build_prompt(prompt_data, inference=True)
    if not task['javadoc']:
        return prompt
    marker = '\n[CODE]\n'
    position = prompt.rfind(marker)
    if position < 0:
        raise ValueError(f'Cannot locate code section in prompt for {task["task_id"]}')
    javadoc = (
        f'\n[JAVADOC]\nClass: {task["class_fqn"]}\n'
        f'{task["javadoc"]}\n[/JAVADOC]\n[CODE]\n'
    )
    return prompt[:position] + javadoc + prompt[position + len(marker):]


def write_json_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=path.parent,
            prefix=f'.{path.name}.',
            suffix='.tmp',
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False)
        os.replace(temp_path, path)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare_prompt_file(dataset, selected, results_dir):
    prompt_path = results_dir / 'prompts.jsonl'
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=results_dir,
            prefix='.prompts.',
            suffix='.tmp',
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            for task in selected:
                row = dataset[task['task_index']]
                record = {
                    key: value for key, value in task.items() if key != 'javadoc'
                }
                record['javadoc'] = task['javadoc']
                record['prompt'] = make_prompt(row, task)
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        os.replace(temp_path, prompt_path)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
    return prompt_path


def postprocess_generation(raw_code, row):
    code = truncate_generation(raw_code)
    code = remove_markdown(code)
    code = fix_fragmented_code(code).strip()
    if not code.startswith(('public', 'private', 'protected', 'static', '@')):
        code = row['focal_fn_signature'] + ' ' + code
    return code


def validate_inputs(dataset, selected):
    baseline = load_json(BASELINE_CACHE)
    baseline_metrics = load_json(BASELINE_METRICS)
    if (
        baseline.get('benchmark') != 'javaeval_xc'
        or baseline.get('n') != SAMPLES
        or baseline.get('complete') is not True
        or len(baseline.get('fn_codes', [])) != len(dataset)
    ):
        raise ValueError(f'Unexpected or incomplete baseline cache: {BASELINE_CACHE}')
    if (
        baseline_metrics.get('benchmark') != 'javaeval_xc'
        or baseline_metrics.get('n') != SAMPLES
        or len(baseline_metrics.get('task_results', [])) != len(dataset)
    ):
        raise ValueError(f'Unexpected baseline task metrics: {BASELINE_METRICS}')
    for task in selected:
        index = task['task_index']
        if len(baseline['fn_codes'][index]) != SAMPLES:
            raise ValueError(f'Baseline task {task["task_id"]} has incomplete samples')
    return baseline, baseline_metrics


def summarize(task_results):
    return {
        f'pass@{k}': float(statistics.mean(
            pass_at_k(SAMPLES, row['passed'], k) for row in task_results
        ))
        for k in K_VALUES
    } | {
        f'compile@{k}': float(statistics.mean(
            pass_at_k(SAMPLES, row['compiled'], k) for row in task_results
        ))
        for k in K_VALUES
    }


def seed_pilot_results(
    selected, generated, metric_state, results_dir, baseline, baseline_metrics
):
    pilot_generated_path = PILOT_RESULTS_DIR / 'generated.json'
    pilot_metrics_path = PILOT_RESULTS_DIR / 'task_metrics.json'
    pilot_prompts_path = PILOT_RESULTS_DIR / 'prompts.jsonl'
    full_prompts = {
        record['task_index']: record['prompt']
        for record in (
            json.loads(line)
            for line in (results_dir / 'prompts.jsonl')
            .read_text(encoding='utf-8')
            .splitlines()
        )
    }

    selected_by_index = {task['task_index']: task for task in selected}
    pilot_paths = (
        pilot_generated_path, pilot_metrics_path, pilot_prompts_path
    )
    existing_pilot_paths = [path.is_file() for path in pilot_paths]
    if any(existing_pilot_paths) and not all(existing_pilot_paths):
        raise FileNotFoundError('The local Javadoc pilot checkpoint is incomplete.')

    reused_pilot_count = 0
    if all(existing_pilot_paths):
        pilot_generated = load_json(pilot_generated_path)
        pilot_metrics = load_json(pilot_metrics_path)
        pilot_prompts = {
            record['task_index']: record['prompt']
            for record in (
                json.loads(line)
                for line in pilot_prompts_path.read_text(encoding='utf-8').splitlines()
            )
        }
        for index in pilot_generated['task_indices']:
            if index not in selected_by_index or index not in pilot_prompts:
                raise ValueError(f'Pilot task {index} is missing from the full run.')
            if pilot_prompts[index] != full_prompts[index]:
                raise ValueError(
                    f'Javadoc prompt differs for previously evaluated task {index}; '
                    'cannot reuse its pilot result.'
                )
            task = selected_by_index[index]
            pilot_task = pilot_generated['tasks'][str(index)]
            if pilot_task['task_id'] != task['task_id']:
                raise ValueError(f'Pilot task ID mismatch at dataset index {index}.')
            codes = pilot_task['codes']
            if len(codes) != SAMPLES:
                raise ValueError(f'Pilot task {task["task_id"]} has incomplete samples.')
            current = generated['tasks'][str(index)]
            if current['codes'] and current['codes'] != codes:
                raise ValueError(
                    f'Existing full-run codes conflict for task {task["task_id"]}.'
                )
            current['codes'] = codes

            result = pilot_metrics['task_results'].get(str(index))
            if result is None:
                raise ValueError(f'Pilot metrics missing for task {task["task_id"]}.')
            existing_result = metric_state['task_results'].get(str(index))
            if existing_result is not None and existing_result != result:
                raise ValueError(
                    f'Existing full-run metrics conflict for task {task["task_id"]}.'
                )
            metric_state['task_results'][str(index)] = result
            reused_pilot_count += 1

    for task in selected:
        if task['javadoc']:
            continue
        index = task['task_index']
        baseline_codes = baseline['fn_codes'][index]
        if len(baseline_codes) != SAMPLES:
            raise ValueError(f'Baseline task {task["task_id"]} has incomplete samples.')
        current = generated['tasks'][str(index)]
        if current['codes'] and current['codes'] != baseline_codes:
            raise ValueError(
                f'Existing full-run codes conflict for undocumented task {task["task_id"]}.'
            )
        current['codes'] = baseline_codes

        baseline_result = baseline_metrics['task_results'][index]
        result = {
            'task_id': task['task_id'],
            'project': task['project'],
            'passed': int(baseline_result['passed']),
            'compiled': int(baseline_result['compiled']),
        }
        existing_result = metric_state['task_results'].get(str(index))
        if existing_result is not None and existing_result != result:
            raise ValueError(
                f'Existing full-run metrics conflict for undocumented task {task["task_id"]}.'
            )
        metric_state['task_results'][str(index)] = result

    write_json_atomic(results_dir / 'generated.json', generated)
    write_json_atomic(results_dir / 'task_metrics.json', metric_state)
    seeded_indices = set(
        int(index) for index in metric_state['task_results']
    )
    unavailable_indices = unavailable_task_indices(selected)
    seeded_indices.update(unavailable_indices)
    print(
        f'Reused {reused_pilot_count} pilot tasks and '
        f'{len(unavailable_indices)} unchanged baseline tasks; '
        f'{len(selected) - len(metric_state["task_results"])} tasks remain to test.',
        flush=True,
    )


def unavailable_task_indices(selected):
    return [
        task['task_index'] for task in selected if not task['javadoc']
    ]


def main():
    parser = argparse.ArgumentParser(
        description='Compare CatCoder with available class-level Javadocs.'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=2,
        help='Concurrent Defects4J validation workers.',
    )
    parser.add_argument(
        '--prepare-only',
        action='store_true',
        help='Write the selected prompts and validate inputs without calling the LLM.',
    )
    parser.add_argument(
        '--all-tasks',
        action='store_true',
        help='Run all benchmark tasks, reusing the completed 14-task pilot.',
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')

    results_dir = FULL_RESULTS_DIR if args.all_tasks else PILOT_RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_from_disk(str(DATASET_DIR))
    selected = select_all_tasks(dataset) if args.all_tasks else select_tasks(dataset)
    baseline, baseline_metrics = validate_inputs(dataset, selected)
    prompt_path = prepare_prompt_file(dataset, selected, results_dir)
    print(
        f'Prepared {len(selected)} prompts across '
        f'{len({t["project"] for t in selected})} projects: {prompt_path}',
        flush=True,
    )
    unavailable = []
    for task in selected:
        if not task['javadoc']:
            unavailable.append(task['task_id'])
        print(
            f'{task["project"]}: {task["task_id"]}, '
            f'{task["javadoc_kind"]} Javadoc '
            f'({len(task["javadoc"])} chars)',
            flush=True,
        )
    if unavailable:
        print(
            f'No usable class/package Javadoc for {len(unavailable)} tasks; '
            'those prompts will use the unchanged CatCoder context.',
            flush=True,
        )
    if args.prepare_only:
        return

    generated_path = results_dir / 'generated.json'
    expected_metadata = {
        'benchmark': (
            'javaeval_xc_javadoc_full' if args.all_tasks
            else 'javaeval_xc_javadoc_pilot'
        ),
        'method': (
            'catcoder+available-class-javadoc' if args.all_tasks
            else 'catcoder+class-javadoc'
        ),
        'model': 'deepseek-chat_temp0.6_topp0.7',
        'n': SAMPLES,
        'k': K_VALUES,
        'task_indices': [task['task_index'] for task in selected],
    }
    if generated_path.exists():
        generated = load_json(generated_path)
        if any(generated.get(key) != value for key, value in expected_metadata.items()):
            raise ValueError(f'Generated-code checkpoint metadata mismatch: {generated_path}')
    else:
        generated = {
            **expected_metadata,
            'tasks': {
                str(task['task_index']): {
                    'task_id': task['task_id'],
                    'project': task['project'],
                    'codes': [],
                }
                for task in selected
            },
        }
        write_json_atomic(generated_path, generated)

    metrics_path = results_dir / 'task_metrics.json'
    if metrics_path.exists():
        metric_state = load_json(metrics_path)
        if metric_state.get('task_indices') != expected_metadata['task_indices']:
            raise ValueError(f'Task metric checkpoint mismatch: {metrics_path}')
    else:
        metric_state = {
            'benchmark': expected_metadata['benchmark'],
            'n': SAMPLES,
            'k': K_VALUES,
            'task_indices': expected_metadata['task_indices'],
            'task_results': {},
        }
        write_json_atomic(metrics_path, metric_state)

    if args.all_tasks:
        seed_pilot_results(
            selected,
            generated,
            metric_state,
            results_dir,
            baseline,
            baseline_metrics,
        )

    model = DeepSeekModel('deepseek-chat')
    for task in selected:
        index = task['task_index']
        task_state = generated['tasks'][str(index)]
        if task_state['task_id'] != task['task_id']:
            raise ValueError(f'Task mismatch in generated-code checkpoint at index {index}')
        if len(task_state['codes']) > SAMPLES:
            raise ValueError(f'Too many cached samples for {task["task_id"]}')
        prompt = make_prompt(dataset[index], task)
        while len(task_state['codes']) < SAMPLES:
            sample_index = len(task_state['codes'])
            started_at = time.monotonic()
            print(
                f'Generating {task["project"]} {task["task_id"]} '
                f'sample {sample_index + 1}/{SAMPLES}...',
                flush=True,
            )
            code = postprocess_generation(model.infer(prompt), dataset[index])
            task_state['codes'].append(code)
            write_json_atomic(generated_path, generated)
            print(
                f'Generated sample in {time.monotonic() - started_at:.1f}s; '
                f'checkpoint saved.',
                flush=True,
            )

    selected_rows = [dataset[task['task_index']] for task in selected]
    selected_codes = [
        generated['tasks'][str(task['task_index'])]['codes'] for task in selected
    ]
    metric = CratePassK(SAMPLES, K_VALUES, selected_codes, selected_rows, workers=args.workers)
    for task_position, task in enumerate(selected):
        index = task['task_index']
        task_key = str(index)
        if task_key in metric_state['task_results']:
            continue
        print(
            f'Testing {task["project"]} {task["task_id"]} '
            f'({task_position + 1}/{len(selected)})...',
            flush=True,
        )
        compiled, passed = metric._compile_pass_cnt(
            selected_rows[task_position], selected_codes[task_position]
        )
        metric_state['task_results'][task_key] = {
            'task_id': task['task_id'],
            'project': task['project'],
            'passed': int(passed),
            'compiled': int(compiled),
        }
        write_json_atomic(metrics_path, metric_state)
        print(
            f'{passed}/{SAMPLES} passed, {compiled}/{SAMPLES} compiled; '
            'task metrics checkpointed.',
            flush=True,
        )

    javadoc_rows = [
        metric_state['task_results'][str(task['task_index'])]
        for task in selected
    ]
    baseline_rows = []
    for task in selected:
        original = baseline_metrics['task_results'][task['task_index']]
        baseline_rows.append({
            'task_id': task['task_id'],
            'project': task['project'],
            'passed': original['passed'],
            'compiled': original['compiled'],
        })
    baseline_summary = summarize(baseline_rows)
    javadoc_summary = summarize(javadoc_rows)
    report = {
        **expected_metadata,
        'tasks': [
            {
                **{key: value for key, value in task.items() if key != 'javadoc'},
                'baseline': baseline_rows[i],
                'javadoc_result': javadoc_rows[i],
            }
            for i, task in enumerate(selected)
        ],
        'baseline': baseline_summary,
        'with_javadoc': javadoc_summary,
        'delta': {
            key: javadoc_summary[key] - baseline_summary[key]
            for key in baseline_summary
        },
        'javadoc_coverage': {
            'with_class_javadoc': sum(
                task['javadoc_kind'] == 'class' for task in selected
            ),
            'with_package_javadoc': sum(
                task['javadoc_kind'] == 'package' for task in selected
            ),
            'without_usable_javadoc': unavailable,
        },
        'note': (
            'The full run combines the 14-task pilot with the remaining tasks. '
            'Tasks without usable class or package Javadocs use unchanged CatCoder prompts.'
            if args.all_tasks else
            'Pilot over one selected task per project; not a full-benchmark result.'
        ),
    }
    report_path = results_dir / 'summary.json'
    write_json_atomic(report_path, report)
    print(f'Baseline ({len(selected)} tasks): {baseline_summary}', flush=True)
    print(f'With available class Javadocs: {javadoc_summary}', flush=True)
    print(f'Delta: {report["delta"]}', flush=True)
    print(f'Pilot report saved to {report_path}', flush=True)


if __name__ == '__main__':
    main()
