# CATCODER: Repository-Level Code Generation with Relevant Code and Type Context

## Structure

- The `catcoder` directory contains the source code of our approach CatCoder, benchmark datasets and evaluation scripts
- The `results` directory contains evaluation results used in the paper, including the metric values and detailed generated code

## Basic Requirements

- Python 3.10+
- Linux and an NVIDIA GPU with sufficient VRAM are required for local vLLM inference.
- Windows can be used for OpenAI API inference with the pre-generated datasets; no local LLM GPU is required.
- Install Defects4J and its dependencies (please refer to the instructions at https://defects4j.org/).
- Install Rust, Cargo and rust-analyzer (by running `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh` and then `rustup component add rust-analyzer`).

## Installation

- A clean `conda` environment is recommended, so that the following operations only affect a specific environment.
- cd into `catcoder/rust` and unzip `crates.zip` to the current directory.
    - In the unzipped folder, there are several repositories. Users are advised to run `cargo test` in each repo before evaluation. This would download dependencies (which can be slow in some regions, depending on the network condition) and build reusable binary objects. Thus, this can speedup future testing procedures and prevent unexpected test failures or timeouts.
- To run evaluation code, install the dependencies by running `pip install -r requirements.txt` in `catcoder`.
- To use CatCoder's code for further research, it has to be configured in addition to the previous steps:
    - cd into `catcoder/tools/java`, and run `python setup.py install`.
    - cd into `catcoder/tools/intellirust`, and run `./configure && cargo cmd install`.

## Windows Setup with the OpenAI API

From PowerShell in the repository root, create a Python environment and install the dependencies:

```powershell
cd catcoder
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `catcoder/.env`. `OPENAI_BASE_URL` is prefilled for the official OpenAI API; change it if using an OpenAI-compatible provider. Do not commit `.env`.

The evaluation scripts default to a local vLLM server. To use the API, in the chosen language's `evaluation.py`, change its `__main__` model line to `model = OpenAIModel("YOUR_MODEL_ID")`. The scripts already import `OpenAIModel`; its argument can be an API model ID. Running an evaluation sends prompts to the configured provider and may incur charges.

After editing the model line, run the benchmark from its language directory with the environment's Python, for example:

```powershell
cd .\java
& ..\.venv\Scripts\python.exe evaluation.py
```

The default dependency list omits vLLM so it can be installed on Windows. For local vLLM inference on a supported Linux/NVIDIA setup, install `requirements-vllm.txt` instead.

## Usage

- To run the experiments in the paper, and evaluate CatCoder (and other methods/LLMs) on the benchmarks:
    - cd into `catcoder/{java|rust}`, modify the `__main__` block (specify the method and the model for evaluation) in `evaluation.py`, and then run `python evaluation.py`. (The context data of all methods, including the baselines, has already been generated and stored in the benchmark datasets)
- For further research:
    - The benchmark datasets are located at `catcoder/{java|rust}/datasets`.
    - `catcoder/tools`, `catcoder/{java|rust}/retrieve_relevant_code.py` and `catcoder/{java|rust}/extract_type_context.py` contain the implementation of CatCoder.
