import os
import json
import tempfile
import time

from datasets import load_from_disk

from metrics import CratePassK
from inference import Model, OpenAIModel, VllmClientModel
from util import (
    build_prompt, 
    remove_markdown, 
    fix_fragmented_code, 
    truncate_generation,
)

class Benchmark:
    def __init__(self, model: Model, name: str, n=10, k=[1,3,5], cache=False):
        self.name = name
        self.model = model
        self.n = n
        self.k = k
        self.cache = cache
        self.data = load_from_disk(f'./dataset/{self.name}')
        self.postprocs = [truncate_generation, remove_markdown, fix_fragmented_code]
        os.makedirs(f'results/{self.name}', exist_ok=True)
    
    @property
    def cache_file(self):
        return f'results/{self.name}/{self.model.info}_n{self.n}.json'
    
    def _from_hf_data(self, data):
        raise NotImplementedError()

    def _postprocess_code(self, code):
        for fn in self.postprocs:
            code = fn(code)
        return code

    def _model(self, prompt):
        return self._postprocess_code(self.model.infer(prompt))
    
    def _codegen(self, data, *_, **__):
        codes = []
        
        task_id = data.get('task_id', 'unknown')
        for sample_idx in range(self.n):
            print(
                f'Generating sample {sample_idx + 1}/{self.n} for {task_id}...',
                flush=True,
            )
            started_at = time.monotonic()
            codegen_prompt = build_prompt(self._from_hf_data(data), True)
            code = self._model(codegen_prompt).strip()
            if not code.startswith('public') and \
                not code.startswith('private') and \
                    not code.startswith('protected') and \
                        not code.startswith('static') and \
                            not code.startswith('@'):
                code = data['focal_fn_signature'] + ' ' + code
            codes.append(code)
            print(
                f'Generated sample {sample_idx + 1}/{self.n} for {task_id} '
                f'in {time.monotonic() - started_at:.1f}s.',
                flush=True,
            )
        
        return codes

    def _batched_codegen(self):
        fn_codes = []
        total_tasks = len(self.data)

        if self.cache and os.path.exists(self.cache_file):
            print(f'Loading completed benchmark cache: {self.cache_file}', flush=True)
            with open(self.cache_file, 'r') as f:
                d = json.load(f)
                if d.get('benchmark') != self.name:
                    raise ValueError(f'Cache benchmark mismatch in {self.cache_file}')
                if d.get('n') != self.n:
                    raise ValueError(f'Cache sample count mismatch in {self.cache_file}')
                fn_codes = d['fn_codes']
            if len(fn_codes) > total_tasks:
                raise ValueError(f'Cache has more tasks than the dataset: {self.cache_file}')
            if any(len(task_codes) != self.n for task_codes in fn_codes):
                raise ValueError(f'Cache contains an incomplete task: {self.cache_file}')
            print(
                f'Resuming after {len(fn_codes)}/{total_tasks} cached tasks.',
                flush=True,
            )

        for idx in range(len(fn_codes), total_tasks):
            data = self.data[idx]
            print(
                f'Generating task {idx + 1}/{total_tasks} '
                f'({data.get("task_id", idx)})...',
                flush=True,
            )
            results = self._codegen(data)
            if len(results) != self.n:
                raise RuntimeError(
                    f'Generated {len(results)} samples for task {idx}; expected {self.n}.'
                )
            fn_codes.append(results)
            if self.cache:
                self._write_cache(fn_codes, complete=False)
                print(
                    f'Checkpoint saved: {len(fn_codes)}/{total_tasks} tasks.',
                    flush=True,
                )
        
        return fn_codes
    
    def _evaluate(self):
        raise NotImplementedError()
    
    def _dump_cache(self, metric, fn_codes):
        self._write_cache(fn_codes, complete=True, metric=metric)
        print(f'Results dumped to {self.cache_file}.', flush=True)

    def _write_cache(self, fn_codes, *, complete, metric=None):
        data = {
            'benchmark': self.name,
            'n': self.n,
            'k': self.k,
            'complete': complete,
            'fn_codes': fn_codes,
        }
        if metric is not None:
            data['lastest_eval'] = metric.to_dict()

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w',
                encoding='utf-8',
                dir=os.path.dirname(self.cache_file),
                prefix='.checkpoint-',
                suffix='.tmp',
                delete=False,
            ) as f:
                temp_path = f.name
                json.dump(data, f)
            os.replace(temp_path, self.cache_file)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    def evaluate(self):
        self._dump_cache(*self._evaluate())

class JavaEval(Benchmark):
    def __init__(self, model: Model, n=10, cache=False, workers=2):
        super().__init__(model, 'javaeval', n=n, cache=cache)
        self.workers = workers
    
    def _evaluate(self):
        print(f'Running {self.name} benchmark with n={self.n} ...', flush=True)
        fn_codes = self._batched_codegen()
        metric = CratePassK(
            self.n, self.k, fn_codes, self.data, workers=self.workers
        )
        print('Starting compilation and test pass evaluation...', flush=True)
        print(metric, flush=True)
        return metric, fn_codes

class JavaEvalCatCoder(JavaEval):
    def __init__(self, model: Model, n=10, cache=False, workers=2):
        super().__init__(model, n, cache, workers)
        self.name = 'javaeval_xc'
        os.makedirs(f'results/{self.name}', exist_ok=True)

    def _from_hf_data(self, data):
        return {
            'focal_fn_signature': data['focal_fn_signature'],
            'docstring': data['docstring'],
            'focal_ctx': data['extended_context'],
            'rag_data': data['rag_data'],
        }

class JavaEvalInFile(JavaEval):
    def __init__(self, model: Model, n=10, cache=False, workers=2):
        super().__init__(model, n, cache, workers)
        self.name = 'javaeval_if'
        os.makedirs(f'results/{self.name}', exist_ok=True)

    def _from_hf_data(self, data):
        return {
            'focal_fn_signature': data['focal_fn_signature'],
            'docstring': data['docstring'],
            'focal_ctx': data['infile_context'],
            'rag_data': '',
        }

class JavaEvalRepoCoder(JavaEval):
    def __init__(self, model: Model, n=10, cache=False, workers=2):
        super().__init__(model, n, cache, workers)
        self.name = 'javaeval_repo'
        os.makedirs(f'results/{self.name}', exist_ok=True)

    def _from_hf_data(self, data):
        return {
            'focal_fn_signature': data['focal_fn_signature'],
            'docstring': data['docstring'],
            'focal_ctx': '',
            'rag_data': data['repocoder_data'],
        }
    
class JavaEvalVanilla(JavaEval):
    def __init__(self, model: Model, n=10, cache=False, workers=2):
        super().__init__(model, n, cache, workers)
        self.name = 'javaeval_basic'
        os.makedirs(f'results/{self.name}', exist_ok=True)

    def _from_hf_data(self, data):
        return {
            'focal_fn_signature': data['focal_fn_signature'],
            'docstring': data['docstring'],
            'focal_ctx': '',
            'rag_data': '',
        }
    
class JavaEvalWithoutContext(JavaEval):
    def __init__(self, model: Model, n=10, cache=False, workers=2):
        super().__init__(model, n, cache, workers)
        self.name = 'javaeval-tc'
        os.makedirs(f'results/{self.name}', exist_ok=True)

    def _from_hf_data(self, data):
        return {
            'focal_fn_signature': data['focal_fn_signature'],
            'docstring': data['docstring'],
            'focal_ctx': '',
            'rag_data': data['rag_data'],
        }

class JavaEvalWithoutRetrieval(JavaEval):
    def __init__(self, model: Model, n=10, cache=False, workers=2):
        super().__init__(model, n, cache, workers)
        self.name = 'javaeval-cr'
        os.makedirs(f'results/{self.name}', exist_ok=True)

    def _from_hf_data(self, data):
        return {
            'focal_fn_signature': data['focal_fn_signature'],
            'docstring': data['docstring'],
            'focal_ctx': data['extended_context'],
            'rag_data': '',
        }

if __name__ == '__main__':
    model_id = os.environ.get('CATCODER_MODEL_ID', 'codellama-13b')
    port = int(os.environ.get('CATCODER_VLLM_PORT', '3000'))
    n = int(os.environ.get('CATCODER_N', '10'))
    method = os.environ.get('CATCODER_METHOD', 'catcoder').lower()
    model = VllmClientModel(model_id, port=port)
    benchmarks = {
        'catcoder': JavaEvalCatCoder,
        'infile': JavaEvalInFile,
        'repocoder': JavaEvalRepoCoder,
        'vanilla': JavaEvalVanilla,
        'without-context': JavaEvalWithoutContext,
        'without-retrieval': JavaEvalWithoutRetrieval,
    }
    if method not in benchmarks:
        raise ValueError(f'Unknown CATCODER_METHOD={method}')
    benchmark = benchmarks[method](model, n=n, cache=False)
    benchmark.evaluate()