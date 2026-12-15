import argparse
import os

from evaluation import (
    JavaEvalCatCoder,
    JavaEvalInFile,
    JavaEvalRepoCoder,
    JavaEvalVanilla,
)
from inference import DeepSeekModel, VllmClientModel


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run the Java RQ1 pass@k evaluation.'
    )
    parser.add_argument('--provider', choices=['vllm', 'deepseek'], default='vllm')
    parser.add_argument(
        '--method',
        choices=['catcoder', 'repocoder', 'infile', 'vanilla', 'all'],
        default='all',
    )
    parser.add_argument('--model-id')
    parser.add_argument('--port', type=int, default=3000)
    parser.add_argument('--n', type=int, default=10)
    parser.add_argument('--k', nargs='+', type=int, default=[1, 3, 5])
    parser.add_argument(
        '--workers',
        type=int,
        default=2,
        help='Concurrent Defects4J compile/test workers.',
    )
    parser.add_argument(
        '--limit',
        type=int,
        help='Evaluate only the first N Java tasks (useful for a small smoke run).',
    )
    parser.add_argument('--cache', action='store_true')
    args = parser.parse_args()

    if args.n < 1 or any(k < 1 or k > args.n for k in args.k):
        parser.error('--n must be positive and each --k value must be in [1, n]')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.workers < 1:
        parser.error('--workers must be positive')

    methods = {
        'catcoder': JavaEvalCatCoder,
        'infile': JavaEvalInFile,
        'repocoder': JavaEvalRepoCoder,
        'vanilla': JavaEvalVanilla,
    }
    selected = list(methods) if args.method == 'all' else [args.method]

    model_id = args.model_id or (
        'deepseek-chat' if args.provider == 'deepseek' else 'codellama-13b'
    )
    if args.provider == 'deepseek':
        model = DeepSeekModel(model_id)
    else:
        model = VllmClientModel(model_id, port=args.port)
    for method in selected:
        print(
            f'Running Java RQ1 pass@{args.k}: {method} with n={args.n}',
            flush=True,
        )
        benchmark = methods[method](
            model, n=args.n, cache=args.cache, workers=args.workers
        )
        benchmark.k = args.k
        if args.limit is not None:
            benchmark.data = benchmark.data.select(
                range(min(args.limit, len(benchmark.data)))
            )
            benchmark.name = f'{benchmark.name}_limit{args.limit}'
            os.makedirs(f'results/{benchmark.name}', exist_ok=True)
        benchmark.evaluate()


if __name__ == '__main__':
    main()
