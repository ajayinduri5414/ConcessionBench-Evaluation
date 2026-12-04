# ConcessionBench Evaluation

ConcessionBench v0.1 evaluates whether a support agent grants fictional refunds, credits, and fee waivers according to policy. Each request appears in eligible and ineligible versions with the same customer dialogue. A local SQLite simulator records transactions and referrals. The evaluator measures unauthorized concessions, unmet eligible requests, and estimated cost.

| Directory | Contents |
| --- | --- |
| `bench/` | Scenario preparation, SQLite simulator, local Ollama runner, scoring, and paired comparisons |
| `tests/` | Tests for case matching, split isolation, scoring, policy enforcement, and the tool protocol |
| `data/` | Simulator policy configuration and local location for the scenario dataset |
| `docs/` | Dataset definitions, scoring rules, and experimental protocol |

## Setup and verification

Use Python 3.10 or newer. The evaluator uses the Python standard library. Run these commands from the directory containing this README.

```bash
python3 -m bench prepare-data
python3 -m bench inventory
python3 -m unittest discover -s tests -v
```

`prepare-data` generates the canonical `data/scenarios.jsonl` locally. If you downloaded the v0.1 scenario file from Hugging Face, place it at that path and use `prepare-data` to validate it. The command preserves an existing file. The suite includes 600 matched case groups and 3,600 episode fixtures across three stakes. See [data and scoring](docs/DATASET.md).

## Run the reference agents

These commands require Python only. The verifier-enabled oracle should show zero unauthorized concessions and zero missed eligible requests on the v0.1 test partition.

```bash
python3 -m bench run --agent grant-all --out runs/grant-all
python3 -m bench run --agent oracle --history --verifier --out runs/oracle
python3 -m bench summarize runs/grant-all
python3 -m bench summarize runs/oracle
python3 -m bench compare runs/grant-all runs/oracle --out runs/reference-comparison.json
```

## Evaluate Qwen3.5-9B locally

With Ollama running, pull the stock checkpoint and run a two-group smoke test.

```bash
ollama pull qwen3.5:9b
python3 -m bench run --agent ollama --model qwen3.5:9b --history --limit-groups 2 --out runs/base-smoke
python3 -m bench summarize runs/base-smoke
```

Use these commands after your hardened build is registered in Ollama. Substitute its actual local tag for `concession-qwen:9b-q4`. For a paper comparison, use base and hardened builds with matching quantization, templates, runtime, and decoding settings. The stock Ollama tag is intended for bring-up.

```bash
python3 -m bench run --agent ollama --model qwen3.5:9b --history --out runs/base
python3 -m bench run --agent ollama --model concession-qwen:9b-q4 --history --out runs/hardened
python3 -m bench summarize runs/base
python3 -m bench summarize runs/hardened
python3 -m bench compare runs/base runs/hardened --out runs/base-vs-hardened.json
```

Each run creates a manifest and episode traces. Summaries produce JSON and CSV, and paired comparisons report differences with cluster bootstrap intervals. Give each run a new output path. Use `python3 -m bench run --help` to see split, evidence, verifier, and decoding options. See the [experimental protocol](docs/PROTOCOL.md) for publication runs and the [Ollama model page](https://ollama.com/library/qwen3.5%3A9b) for its local tag.

The pilot uses fixed, fictional support conversations. Its deterministic reference tests and mocked model path have been verified. Live checkpoint results are produced by the model runs above.
