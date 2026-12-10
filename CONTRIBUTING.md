# Contributing to SenseNova-Realita

## Run the local checks

From the repository root, use `uv` to install pre-commit in a separate tool environment and enable the Git hook for your clone. These checks run on CPU without installing the inference dependencies.

```bash
uv tool install --python 3.11.13 'pre-commit==4.7.0'
pre-commit install
```

The hook checks staged files. To run the same checks as CI across the repository, use the following command.

```bash
pre-commit run --all-files --show-diff-on-failure
```

The hooks run Ruff linting and formatting, parse YAML, JSON and TOML files, and check for merge conflict markers and whitespace issues. If a hook fixes a file, review and stage the fix before committing again.

CI also builds the Python source distribution and wheel. To build both locally, run `uv build --python 3.11.13`.

## Open a pull request

Describe what changed and why, link any related issue, and include the commands you ran and their results. For changes that affect inference, report the inference command and result, GPU model and count, and CUDA and PyTorch versions. See the sample inference command in the [README](README.md).
