# AI Engineering Journey

A hands-on learning repository focused on machine learning, applied AI and production AI engineering. It documents my transition from software development into AI engineering as I prepare for postgraduate study at the University of Canterbury.

## Focus

- Scientific Python and mathematical implementations
- Classical machine learning and rigorous evaluation
- Deep learning, NLP, transformers and large language models
- Retrieval, context engineering, agents and MCP
- Reproducibility, testing, deployment, monitoring and system design

Content is added progressively as concepts are implemented and assessed. This repository is practical evidence of learning, not a curriculum tracker.

## Repository layout

```text
modules/
  m01_scientific_python/
    notebooks/
    implementations/
    exercises/
    experiments/
    assessments/
    tests/
requirements.txt
```

## Local setup (Apple Silicon macOS)

Use a native ARM64 terminal and Python 3.12. Install Homebrew from https://brew.sh/ if needed, then run:

```bash
brew install python@3.12 git
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ai-engineering-journey --display-name 'Python (AI Engineering Journey)'
python -m jupyterlab
```

Select the registered kernel in JupyterLab. Run `python -m pytest` from the repository root once tests exist. Initial dependencies are intentionally unpinned; record resolved versions for reproducible experiments and introduce a lock file when needed.

## Naming conventions

Use lowercase snake_case, module and lesson identifiers, and descriptive topics. Examples (planned, not yet implemented):

- Notebook: `m01_l01a_ml_introduction.ipynb`
- Implementation: `m01_l01b_array_operations.py`
- Exercise: `m01_l01a_identify_ml_tasks.md`
- Experiment: `m01_l01b_vectorisation_benchmark.py`
- Assessment: `m01_l01a_concept_assessment.md`
- Test: `test_array_operations.py`

## Engineering standards

Keep notebooks runnable from a clean kernel. Extract reusable logic into Python modules and test it. Document experiment hypotheses, inputs, seeds where applicable, metrics, results and limitations. Never commit credentials, private data, large datasets or model weights. Use permitted data and record provenance. Keep notebook outputs small and meaningful.

Use descriptive commits, such as `Implement vectorised array operations` or `Add tests for missing-value handling`.

## Status

Initial repository scaffold. Implementations and results will be added as learning progresses. Larger portfolio systems may live in separate repositories.
