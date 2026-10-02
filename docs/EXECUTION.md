# Execution

Install the exact package requirements in a dedicated Python environment. The public suite requires statsmodels; an actual model fit is included, so a missing dependency fails rather than silently passing.

The Bash runner replaces inherited PYTHONPATH, changes into the package directory, uses Python safe-path mode and suppresses bytecode caches. On Windows, from the repository root with the environment activated:

```powershell
$env:PYTHONPATH="$PWD/code/analysis;$PWD/code/sensitivity;$PWD/synthetic_data;$PWD/code"
$env:PYTHONDONTWRITEBYTECODE="1"
python -P -m unittest discover -s tests -p "test*.py" -v
python -P -m unittest discover -s tests/analysis -p "test*.py" -v
python -P -m unittest discover -s tests/sensitivity -p "test*.py" -v
python -P code/verify_aggregates.py
python -P code/run_synthetic_demo.py
```

`python -P code/create_figures.py` regenerates Figures 1, 4 and 5 from the included definitions and aggregate tables. Figures 2 and 3 are supplied as frozen images; their values are checked against the tables. The script contains no operational-data reader.

`python -P synthetic_data/generate_fixture.py` regenerates the small CSV deterministically. The full policy smoke example constructs 22,707 entirely synthetic rows in memory: nine training days and 98 evaluation days. Its 20,799 evaluation rows meet the unchanged function gate. It does not mimic the empirical distribution or regenerate empirical results. A short bootstrap is used only for synthetic execution tests. The ordinary wild-bootstrap tests compare reference and optimized implementations; synthetic logit testing includes vehicle indicators and 98 day clusters.

No example writes empirical outputs. Do not place operational rows or per-trip predictions in this repository. Local numerical functions may return row-level values to a caller supplying its own data; publication of such values is outside the public package's scope.
