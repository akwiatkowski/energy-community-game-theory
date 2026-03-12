.PHONY: test test-v sync lab dashboard notebook notebook-02 notebook-03 notebook-04 notebook-05 notebooks clean

# Run all tests
test:
	mise exec -- uv run --extra dev pytest tests/

# Run all tests with verbose output
test-v:
	mise exec -- uv run --extra dev pytest tests/ -v

# Sync dependencies (install/update)
sync:
	mise exec -- uv sync

# Launch Jupyter Lab for interactive notebook editing
lab:
	mise exec -- uv run --extra dev jupyter lab notebooks/

# Launch Mesa SolaraViz dashboard
dashboard:
	mise exec -- uv run solara run energy_community_game_theory/app.py

# Execute individual notebooks in-place (saves outputs)
notebook-02:
	mise exec -- uv run --extra dev jupyter nbconvert \
		--to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=300 \
		notebooks/02_single_run.ipynb

notebook-03:
	mise exec -- uv run --extra dev jupyter nbconvert \
		--to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=600 \
		notebooks/03_strategy_evolution.ipynb

notebook-04:
	mise exec -- uv run --extra dev jupyter nbconvert \
		--to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=600 \
		notebooks/04_policy_experiments.ipynb

notebook-05:
	mise exec -- uv run --extra dev jupyter nbconvert \
		--to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=900 \
		notebooks/05_welfare_analysis.ipynb

# Execute all notebooks sequentially
notebooks: notebook-02 notebook-03 notebook-04 notebook-05

# Alias: execute notebook 02 only (backwards compatible)
notebook: notebook-02

# Remove cached/generated files
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
