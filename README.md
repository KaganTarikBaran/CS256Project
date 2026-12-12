# Error Budget Masking in Quantized Agents

Multi-tier precision evaluation, 3-channel retail tool error isolation, and deterministic offline $K$-budget rescoring for quantized LLM agents on $\tau^2$-bench retail workflows.

## Overview

When deploying Large Language Models locally on laptops and smartphones, post-training quantization (PTQ) is the standard way to reduce memory usage. On multi-turn tool-using benchmarks such as $\tau^2$-bench, generous retry budgets ($K = 10$ allowed errors per episode) absorb repeated step-level mistakes and make 4-bit quantization appear nearly lossless. When operational retry budgets tighten to $K = 2$, hidden step-level error amplification exposes a sharp reliability cliff.

This repository implements the complete evaluation and analysis harness for **Error Budget Masking in Quantized Agents**:

1. **Five-Tier Precision Sweep (`FP16` → `INT2`)**: Orchestrates local $\tau^2$-bench retail evaluations via Ollama and LiteLLM across `fp16`, `q8_0` (INT8), `q4_K_M` (INT4), `q3_K_S` (INT3), and `q2_K` (INT2) checkpoints for **Qwen2.5-3B** and **Llama 3.2 3B**.
2. **Stable 8B User Simulator Fix**: Replaces unstable 3B user simulators (which frequently emit premature Turn-1 termination control tokens such as `###TRANSFER###`) with **Llama 3.1 8B** (`llama3.1:8b`), while keeping a `baseline` runner mode and Turn-1 premature exit detector for direct comparison.
3. **Three-Channel Error Isolation**: Parses saved $\tau^2$-bench interaction logs and classifies every failed tool invocation into three retail failure channels:
   - `tool_name_hallucination` — unknown or non-existent retail tool names
   - `argument_schema_error` — broken JSON syntax, missing required fields, or schema/type validation failures
   - `entity_id_mismatch` — invalid or mismatched `order_id`, `item_id`, `product_id`, `user_id`, or `payment_method_id` lookups and state mismatches
4. **Deterministic Offline $K$-Budget Rescoring & Continuous $K$-Curves**: Re-evaluates saved episode logs instantaneously under any error budget $K \in [0, 10]$ (including standard $K = 10$ vs. strict $K = 2$ masking gap and Area Under the $K$-Curve) without running additional LLM inference.
5. **Core-Tier Multi-Trial Reliability Bounds**: Supports repeated multi-trial runs on core precision tiers (`FP16`, `INT8`, `INT4`) and reports mean, standard deviation, 95% confidence interval half-widths, and task-level consistency (`pass^k`).
6. **Hardware Alignment Mapping**: Maps each precision tier's memory footprint against consumer hardware limits, highlighting the **6 GB mobile smartphone RAM ceiling** (~3.5 GB usable app RAM), which excludes `INT8` (~3.6 GB) and forces mobile deployments onto `INT4` (~2.2 GB).

## Repository Structure

```text
.
├── pyproject.toml
├── requirements.txt
├── README.md
├── data/
│   ├── summary_table.csv
│   ├── k_curves.csv
│   ├── channel_breakdown.csv
│   ├── hardware_alignment.csv
│   └── summary_results.json
├── doc/
│   ├── Error_Budget_Masking_Final_Report.pdf
│   ├── figures/
│   │   ├── fig1_architecture.png (.pdf)
│   │   ├── fig2_precision_sweep.png (.pdf)
│   │   ├── fig3_continuous_k_curves.png (.pdf)
│   │   ├── fig4_failure_channels.png (.pdf)
│   │   └── fig5_hardware_frontier.png (.pdf)
│   └── paper/
│       └── main.tex
├── src/
│   └── ebm_eval/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── config.py
│       ├── error_parser.py
│       ├── hardware.py
│       ├── log_loader.py
│       ├── ollama_client.py
│       ├── plotting.py
│       ├── reporting.py
│       ├── runner.py
│       └── scorer.py
└── tests/
    ├── test_error_parser.py
    ├── test_hardware.py
    ├── test_log_loader.py
    ├── test_runner_and_cli.py
    └── test_scorer.py
```

## Prerequisites

- **Python** 3.10 or newer
- **Ollama** installed locally ([ollama.com](https://ollama.com)) for serving quantized checkpoints
- **$\tau^2$-bench** (`sierra-research/tau2-bench`) installed locally (with `uv` or in your active Python environment) for running live agent simulations
- Hardware note: Running `FP16` alongside the `Llama 3.1 8B` user simulator locally requires ~16 GB+ unified memory or VRAM (validated on an Apple M3 Max MacBook Pro with 48 GB unified memory). Offline analysis, rescoring, and plotting run on any machine with Python 3.10+.

## Installation

### 1. Download this repository

```bash
git clone https://github.com/KaganTarikBaran/CS256Project.git
cd CS256Project
```

### 2. Create a virtual environment and install `ebm-eval`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

If you plan to run live sweeps directly with LiteLLM installed in the same environment:

```bash
pip install -e ".[runner]"
```

### 3. Install $\tau^2$-bench (required for live simulation sweeps)

Clone and set up `sierra-research/tau2-bench` alongside this repository:

```bash
git clone https://github.com/sierra-research/tau2-bench ../tau2-bench
cd ../tau2-bench
uv sync
cd -
```

### 4. Start Ollama and verify your environment

In a separate terminal (or background service), make sure Ollama is running:

```bash
ollama serve
```

Verify available binaries and check which quantized checkpoints are already installed:

```bash
ebm-eval check-env
```

## Pulling Quantized Checkpoints

Download all five quantization tiers (`fp16`, `q8_0`, `q4_K_M`, `q3_K_S`, `q2_K`) for **Qwen2.5-3B** and **Llama 3.2 3B**, plus the **Llama 3.1 8B** user simulator:

```bash
ebm-eval pull-models \
  --models qwen2.5-3b llama3.2-3b \
  --tiers FP16 INT8 INT4 INT3 INT2 \
  --user-simulator llama3.1:8b
```

You can preview the exact tags first with `--dry-run`:

```bash
ebm-eval pull-models --dry-run
```

## Usage Guide

### 1. Run the Proposed Five-Tier Precision Sweep

Runs all 5 precision tiers (`FP16`, `INT8`, `INT4`, `INT3`, `INT2`) on the 15-task $\tau^2$-bench retail slice with `llama3.1:8b` as the user simulator and $K = 10$ maximum errors:

```bash
ebm-eval sweep \
  --mode proposed \
  --models qwen2.5-3b llama3.2-3b \
  --num-tasks 15 \
  --max-errors 10 \
  --tau2-dir ../tau2-bench \
  --output-dir runs/proposed_5tier
```

Useful sweep flags:
- `--dry-run`: Prints every `tau2` command and writes `manifest.json` without executing Ollama or `tau2-bench`.
- `--skip-existing`: Resumes an interrupted sweep without re-running completed tiers.
- `--pull-missing`: Automatically pulls any missing Ollama tags before running.
- `--litellm-prefix ollama_chat`: Switches LiteLLM provider prefix if your `tau2-bench`/LiteLLM version prefers `ollama_chat/` over `ollama/`.

### 2. Run the Baseline Comparison (Binary FP16 vs. INT4 + 3B Simulator)

Reproduces the baseline evaluation architecture (FP16 vs. INT4 only, with the 3B user simulator):

```bash
ebm-eval sweep \
  --mode baseline \
  --models qwen2.5-3b \
  --num-tasks 15 \
  --max-errors 10 \
  --tau2-dir ../tau2-bench \
  --output-dir runs/baseline_3b_sim
```

### 3. Run Repeated Core-Tier Trials (Reliability Bounds)

Runs repeated trials (default `--num-trials 3`) across the core `FP16`, `INT8`, and `INT4` tiers to compute variance, 95% confidence intervals, and `pass^k`:

```bash
ebm-eval sweep \
  --mode reliability \
  --models qwen2.5-3b llama3.2-3b \
  --num-tasks 15 \
  --num-trials 3 \
  --tau2-dir ../tau2-bench \
  --output-dir runs/core_reliability
```

### 4. Offline $K$-Budget Rescoring, Channel Isolation & Report Generation

Once simulation logs are saved under `runs/<experiment>/` (organized as `<model_family>/<tier>/*.json` or standard `tau2-bench` JSON exports), run deterministic offline analysis and generate all plots:

```bash
ebm-eval analyze \
  --runs-dir runs/proposed_5tier \
  --output-dir outputs/proposed_5tier \
  --standard-k 10 \
  --strict-k 2 \
  --max-k 10 \
  --plots
```

This writes:
- `outputs/proposed_5tier/summary.json` — full structured metrics, $K = 0\dots10$ curves, channel counts, amplification factors vs. `FP16`, multi-trial statistics, and hardware alignment data
- `outputs/proposed_5tier/summary_table.csv` — flat cross-model quantitative table
- `outputs/proposed_5tier/k_curves.csv` — continuous $K = 0\dots10$ pass rates and trial standard deviations
- `outputs/proposed_5tier/report.md` — Markdown report with cross-model, failure channel, reliability, and 6 GB mobile RAM tables
- `outputs/proposed_5tier/figures/`:
  - `precision_sweep_<model>.png` — `K = 10` vs. `K = 2` grouped bar chart across tiers
  - `continuous_k_curves.png` — continuous $K = 0\dots10$ success curves across all tiers (with $\pm 1\sigma$ shaded bands for multi-trial runs)
  - `failure_channels.png` — stacked failure channel breakdown per precision tier
  - `hardware_frontier.png` — memory footprint vs. reliability frontier with the 3.5 GB usable app RAM ceiling for 6 GB smartphones

### 5. Re-generate Plots from Existing `summary.json`

```bash
ebm-eval plot \
  --summary-json outputs/proposed_5tier/summary.json \
  --output-dir outputs/proposed_5tier/figures
```

## Running Unit Tests

Run the full unit test suite (no live Ollama server required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Summary of Reference Experimental Findings

Local evaluation on a 15-task $\tau^2$-bench retail slice via Ollama on an Apple M3 Max (48 GB) with Llama 3.1 8B as user simulator:

| Model & Metric (15 Tasks) | FP16 | INT8 (`q8_0`) | INT4 (`q4_K_M`) | INT3 (`q3_K_S`) | INT2 (`q2_K`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen2.5-3B — K = 10 Pass** | 66.7% | 66.7% | 60.0% | 33.3% | 6.7% |
| **Qwen2.5-3B — K = 2 Pass** | 60.0% | 53.3% | 26.7% | 6.7% | 0.0% |
| **Qwen2.5-3B — Tool Errors** | 11 | 13 | 28 | 54 | 112 |
| **Llama 3.2 3B — K = 10 Pass** | 60.0% | 60.0% | 53.3% | 20.0% | 0.0% |
| **Llama 3.2 3B — K = 2 Pass** | 46.7% | 40.0% | 13.3% | 0.0% | 0.0% |
| **Llama 3.2 3B — Tool Errors** | 16 | 19 | 39 | 71 | 134 |

Key takeaways:
- **INT4 Masking Cliff**: On Qwen2.5-3B, moving from FP16 to INT4 drops $K = 10$ by only 6.7 percentage points (66.7% → 60.0%), while strict $K = 2$ drops 33.3 percentage points (60.0% → 26.7%) as step-level tool errors rise 2.55× (11 → 28).
- **Entity ID Mismatch Dominance**: Copying exact order and item IDs across turns grows 2.7× at INT4, acting as the primary retail error surge channel while tool names remain largely intact.
- **6 GB Mobile RAM Ceiling**: With ~3.5 GB usable app RAM on a 6 GB smartphone, `INT8` (~3.6 GB) exceeds the envelope, forcing mobile deployments to `INT4` (~2.2 GB) directly on the masking cliff.
- **Sub-4-Bit Collapse**: Pushing to `INT2` amplifies total errors 10.2× on Qwen2.5-3B (11 → 112), exhausting even the $K = 10$ retry buffer.

## References

1. J. Jang, K. Yang, H. Lim, and H. Park, *"Flat score, amplified failures: How the error budget masks damage in quantized LLM agents,"* arXiv preprint arXiv:2607.27275, Jul. 2026.
2. S. Yao, N. Shinn, P. Razavi, and K. Narasimhan, *"$\tau$-bench: A benchmark for Tool-Agent-User interaction in real-world domains,"* arXiv preprint arXiv:2406.12045, Jun. 2024.
3. AI@Meta, *"Llama 3.2: Revolutionizing edge AI and vision with open, customizable models,"* Meta AI Technical Blog, Sep. 2024.
4. A. Yang et al., *"Qwen2.5 Technical Report,"* arXiv preprint arXiv:2412.15115, Dec. 2024.
