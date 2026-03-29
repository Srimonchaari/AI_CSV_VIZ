# CSV Visualization Repo

A local Streamlit app for uploading a CSV and exploring it with useful charts.

## What it does

- Upload any CSV from your Mac
- Auto-detect numeric, categorical, datetime, and text columns
- Show quick data quality checks
- Build common charts without coding
- Includes text-specific analysis for datasets like AI vs human text

## Included charts

- KPI summary cards
- Missing data heatmap
- Numeric distributions
- Correlation heatmap
- Categorical bar charts
- Box plots by category
- Time trends
- Text label breakdown
- Average text length by class/model
- Top words by group
- 2D text embedding scatter plot

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Use your own CSV

1. Start the app
2. Click **Browse files** in the sidebar
3. Upload your CSV

## Example dataset

A sample file is included at:

`data/sample_ai_vs_human_text.csv`

## Notes

- This is meant for local use
- No database needed
- No Prometheus needed
- Best fit: exploratory analysis and dashboards for CSV files
