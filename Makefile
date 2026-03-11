.PHONY: test test-v sync notebook clean

# Run all tests
test:
	mise exec -- uv run --extra dev pytest tests/

# Run all tests with verbose output
test-v:
	mise exec -- uv run --extra dev pytest tests/ -v

# Sync dependencies (install/update)
sync:
	mise exec -- uv sync

# Execute the single-run notebook in-place (saves outputs)
notebook:
	mise exec -- uv run --extra dev jupyter nbconvert \
		--to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=300 \
		notebooks/02_single_run.ipynb

# Remove cached/generated files
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
