# Spotter Load Rate Prediction

## Project Overview

This project uses machine learning to predict freight load rates based on historical load information provided by Spotter.

The objective is to estimate the expected posted rate using details such as pickup location, delivery location, distance, equipment type, weight, market index and quote signal.

## Technologies Used

- Python 3.13
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Models

I evaluated two regression models:

1. Random Forest Regressor
2. Hist Gradient Boosting Regressor

Hist Gradient Boosting was selected because it performed better on the chronological validation dataset.

## Model Evaluation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | $152.43 | $671.60 | 0.8070 |
| Hist Gradient Boosting | $128.28 | $654.14 | 0.8169 |

The evaluation used January–September 2025 data for training and October 2025 data for validation.

These are holdout evaluation results, not the final hidden validation results.

## Data Preparation

- Checked missing values and duplicate records.
- Treated invalid negative weight values as missing.
- Used median imputation for numerical features.
- Used most-frequent imputation for categorical features.
- Applied one-hot encoding to categorical variables.
- Extracted month and day from the date column.

## Project Structure

```text
spotter-load-rate-prediction/
│
├── data/
│   ├── train-test.csv
│   ├── validation.csv
│   ├── validation-predictions-template.csv
│   ├── validation_predictions.csv
│   ├── december-chart-inputs.csv
│   └── score.py
│
├── scorer_results/
│   └── candidate_december.png
│
├── train_model.py
├── explore_data.py
├── inspect_inputs.py
├── requirements.txt
├── README.md
└── Spotter_ML_Assessment_Report_Revised.pdf
```

## Installation

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

## Run the Project

Run the training and prediction script:

```bash
python train_model.py
```

This generates predictions for the validation dataset and the December chart inputs.

## Run the Assessment Scorer

```bash
python data/score.py --predictions data/validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

## Prediction Outputs

- Generated predictions for all 12,000 validation records.
- Generated predictions for all 31 December 2025 fixed-route records.
- Saved validation predictions in `data/validation_predictions.csv`.
- Generated the December prediction chart in `scorer_results/candidate_december.png`.

## Scorer Validation

The local assessment scorer successfully validated:

- 12,000 final validation predictions.
- 31 fixed December predictions.

The final hidden validation metrics are calculated by Spotter after submission.

## Conclusion

Hist Gradient Boosting was selected based on its performance during the chronological holdout evaluation. The final model was trained using all available labelled training records and used to generate the required validation and December predictions.
