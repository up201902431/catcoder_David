# CATCODER: Repository-Level Code Generation with Relevant Code and Type Context

## Structure

- The `catcoder` directory contains the source code of our approach CatCoder, benchmark datasets and evaluation scripts
- The `results` directory contains evaluation results used in the paper, including the metric values and detailed generated code

## Basic Requirements

- Linux
- Python 3.10+
- NVIDIA GPUs (with enough VRAM for LLMs)
- Install Defects4J and its dependencies (please refer to the instructions at https://defects4j.org/)
- Install Rust, Cargo and rust-analyzer (by running `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh` and then `rustup component add rust-analyzer`)

## Installation

- A clean `conda` environment is recommended, so that the following operations only affect a specific environment.
- cd into `catcoder/rust` and unzip `crates.zip` to the current directory.
    - In the unzipped folder, there are several repositories. Users are advised to run `cargo test` in each repo before evaluation. This would download dependencies (which can be slow in some regions, depending on the network condition) and build reusable binary objects. Thus, this can speedup future testing procedures and prevent unexpected test failures or timeouts.
- To run evaluation code, install the dependencies by running `pip install -r requirements.txt` in `catcoder`.
- To use CatCoder's code for further research, it has to be configured in addition to the previous steps:
    - cd into `catcoder/tools/java`, and run `python setup.py install`.
    - cd into `catcoder/tools/intellirust`, and run `./configure && cargo cmd install`.

## Usage

- To run the experiments in the paper, and evaluate CatCoder (and other methods/LLMs) on the benchmarks:
    - cd into `catcoder/{java|rust}`, modify the `__main__` block (specify the method and the model for evaluation) in `evaluation.py`, and then run `python evaluation.py`. (The context data of all methods, including the baselines, has already been generated and stored in the benchmark datasets)
- For further research:
    - The benchmark datasets are located at `catcoder/{java|rust}/datasets`.
    - `catcoder/tools`, `catcoder/{java|rust}/retrieve_relevant_code.py` and `catcoder/{java|rust}/extract_type_context.py` contain the implementation of CatCoder.

## Java RQ1 setup

The Java benchmark is already included in `catcoder/java/dataset/javaeval`.

```bash
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
export PATH="$JAVA_HOME/bin:/home/azureuser/tools/defects4j/framework/bin:$PATH"
export TZ=America/Los_Angeles

cd catcoder_David/catcoder/java
../.venv/bin/python run_rq1_java.py --provider deepseek --method all
```

Set `DEEPSEEK_API_KEY` in the shell before running the command. The key is not
stored in the repository. You can optionally set `DEEPSEEK_BASE_URL` to override
the default `https://api.deepseek.com`.

The runner defaults to 10 samples per task and reports `compile@1/3/5` and
`pass@1/3/5` for all 199 Java tasks. Use `--n 1 --k 1` for a small smoke run,
plus `--limit 1` to restrict that run to one task. Pass `--method catcoder` to
run a single method. The default model ID is
`deepseek-chat`; override it with `--model-id` if the DeepSeek console specifies
a different ID.

Progress is flushed as each sample is generated and each task is compiled and
tested, so the detached process log can be followed with `tail -f`.
With `--cache`, completed generations are checkpointed after each task and
reused after interruption; Defects4J validation uses two workers by default.

To prepare the prompts for all four RQ1 methods without calling an LLM:

```bash
cd catcoder_David/catcoder/java
../.venv/bin/python prepare_rq1_prompts.py
```

This writes 199 prompts per method as JSONL files under
`catcoder/java/generated_prompts/rq1/`. The benchmark's precomputed retrieval
and type-context fields are used to match the released RQ1 setup.

To compare CatCoder with target-class Javadoc descriptions on one task per
Java project, using 10 samples per task:

```bash
cd catcoder_David/catcoder/java
../.venv/bin/python run_javadoc_pilot.py --prepare-only
../.venv/bin/python run_javadoc_pilot.py
```

The pilot reuses the completed CatCoder results as its baseline, checkpoints
generated samples and task-level test results, and writes its report under
`catcoder/java/results/javaeval_javadoc_prefixed_pilot/`. It requires local
Javadocs generated from target-removed repositories at
`javadocs/<project>-<bug>-prefixed/javadoc/` and a configured DeepSeek API key.
The previous results under `javaeval_javadoc_pilot/` remain unchanged.

To extend the comparison to all 199 tasks after the pilot:

```bash
../.venv/bin/python run_javadoc_pilot.py --all-tasks --prepare-only
../.venv/bin/python run_javadoc_pilot.py --all-tasks
```

When the 14-task prefixed-Javadoc pilot checkpoint is present, the full run
reuses it, plus original CatCoder outputs and metrics for tasks without usable
Javadocs. If the pilot checkpoint is absent, documented tasks are generated in
the full run. Progress and the report are written under
`catcoder/java/results/javaeval_javadoc_prefixed_full/`; the earlier
`javaeval_javadoc_full/` results are not overwritten.
