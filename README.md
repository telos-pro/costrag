# CostRAG anonymous supplementary artifact

This package contains the implementation, locked Python environment,
configurations, exact prompt-bearing code paths, dataset loaders, analysis
scripts, tests, the bundled MIT-licensed RAPTOR dependency, and SHA-256
evidence manifests for the WSDM 2027 submission.

It intentionally excludes API keys, downloaded benchmark content, caches, Git
history, and raw model outputs. Benchmark loaders obtain data from their
official sources. Row-level predictions and usage logs are retained for public
release where benchmark and provider terms permit.

## Install and check

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

No provider API key is needed for the tests. Two A-MEM adapter tests download
`all-MiniLM-L6-v2` from Hugging Face on first use; the remaining tests run
offline. Full experiment runs require the provider keys named in the
configuration and access to the corresponding benchmarks. The bundled RAPTOR
checkout is used by default; set `COSTRAG_RAPTOR_ROOT` only to override it.

## Evidence layout

- `configs/`: experiment configurations and fixed hyperparameters.
- `costrag/`: implementation, loaders, prompts, and instrumentation.
- `scripts/`: experiment and analysis entry points.
- `tests/`: offline checks for gates, retrieval, accounting, and loaders.
- `evidence/`: narrative manifest plus frozen SHA-256 manifests.
- `references/raptor/`: bundled third-party RAPTOR source and license.

The evidence manifest maps every paper result block to its frozen run path and
digest. Raw outputs are expected under `runs/` when re-running the analysis
scripts; they are not redistributed in this anonymous package.
