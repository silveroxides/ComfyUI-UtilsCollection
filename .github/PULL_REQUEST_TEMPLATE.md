## What changed

<!-- One or two plain sentences. What was wrong, and what does it do now? -->

## How it was checked

<!-- Tests you ran, or the workflow you tried. Say what you did not check. -->

## Who it affects

<!-- Do saved workflows give different results after this change? -->

## Checklist

- [ ] Formatted with `yapf -i --style pyproject.toml` on touched Python files
- [ ] `ruff check --fix --config pyproject.toml` run on touched Python files
- [ ] Docs updated if a node name, input, or output changed (`README.md`, `node_metadata.py`)
- [ ] No `.eval(` and no direct `safetensors` file reads or writes
- [ ] `pyproject.toml` version left alone unless a release is intended
