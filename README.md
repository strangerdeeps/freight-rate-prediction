# Freight Rate Prediction

## Run
Put the assessment CSVs in `data/` (train_test, validation,
validation_predictions_template, december_chart_inputs) and the provided `score.py` here.

    python -m pip install -r requirements.txt
    python train.py
    python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

`train.py` prints the time-based validation, then writes `validation_predictions.csv`
and fills `data/december_chart_inputs.csv`.

## Approach
- Target: log(rate / distance).
- Ridge (distance, equipment, weight, coordinates, market, time) plus boosted trees on its residuals.
- Expanding-window validation: always train on the past, test the next two months.
- I made negative weights positive and removed bad prices from training only.
- I left out `quote_signal`: its relation to rate changes by month and carries no signal in Nov-Dec.

## Assumption
The December chart file has no coordinates or market_index. Coordinates come from the
city names in the training data; market_index is the daily median of the unlabeled
validation features.
