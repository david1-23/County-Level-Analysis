# County Level Analysis (template)

Cleans a table of county indicators, produces summary tables and charts, and runs one simple regression with robust standard errors. It also writes a note on what the result can and cannot show.

**Status: the code is finished and tested, but the bundled data is DEMO (invented).** `make_demo_data.py` creates numbers that exist only to test the code.

## How to run
```
pip install -r requirements.txt
python make_demo_data.py
python analyse_county.py
pytest
```
Outputs go to `outputs/`: a summary table, two charts, the regression coefficients, the full regression summary and `limits_note.md`.

## What the analysis can and cannot show
- It describes how county averages move together. It does not show cause.
- Omitted factors (confounding), the ecological fallacy, a small sample and survey sampling error all limit the result. 

## Files
| File | Purpose |
|---|---|
| `make_demo_data.py` | Invented demo data so the code can run |
| `analyse_county.py` | Cleaning, summaries, charts, regression |
| `test_analyse_county.py` | pytest tests |
