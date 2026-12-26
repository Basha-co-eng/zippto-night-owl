# Zippto Night Owl analysis

Does 00:00-04:00 IST delivery burn cash or build a habit?

## Run
    pip install -r requirements.txt
    python pipeline.py path/to/dataset.zip
    streamlit run app.py

## Files
- `pipeline.py`: cleaning, unit economics, 12 answers (SQL via DuckDB), experiment, bonus
- `app.py`: Streamlit dashboard
- `outputs/`: answer table and result tables
- `data/dashboard.parquet`: cleaned orders used by the dashboard

## Key choices
- Duplicates are removed by `order_id`; UTC stamps are converted to IST before the night/day split.
- Net revenue = 22% of (GMV - discount) + delivery fee, as in the cost sheet. Margin with refunds deducted is shown separately.
- Night store cost covers all night-enabled stores for all 56 nights, including nights with no orders.
