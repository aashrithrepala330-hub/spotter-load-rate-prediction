# Spotter Load Rate Prediction

## Project Overview
This project uses Machine Learning to predict freight load rates based on historical load information provided by Spotter.

The objective is to build a regression model that predicts the expected posted rate using features such as pickup location, delivery location, distance, equipment type, weight, market index, and quote signal.

## Technologies Used
- Python 3.13
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Model
Two regression algorithms were evaluated:

1. Random Forest Regressor
2. Hist Gradient Boosting Regressor

Hist Gradient Boosting was selected because it achieved better performance on the chronological validation dataset.

### Model Evaluation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | $152.43 | $671.60 | 0.8070 |
| Hist Gradient Boosting | $128.28 | $654.14 | 0.8169 |

The evaluation used January–September 2025 for training and October 2025 for validation.

## Data Preparation
- Checked missing values and duplicate records.
- Converted invalid negative weight values into missing values.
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
│   └── december-chart-inputs.csv
│
├── scorer_results/
│   └── candidate_december.png
│
├── train_model.py
├── explore_data.py
├── inspect_inputs.py
├── score.py
├── requirements.txt
├── validation_predictions.csv
└── README.md
```

## Installation

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

## Run the Project

Train the model and generate predictions:

```bash
python train_model.py
```

Run the assessment scorer:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

## Prediction Outputs

- Generated predictions for all 12,000 validation records.
- Generated predictions for all 31 December 2025 fixed-route records.
- Saved the validation predictions in `validation_predictions.csv`.
- Generated the December prediction chart in `scorer_results/candidate_december.png`.

## Scorer Validation

The assessment scorer successfully validated:
- 12,000 final validation predictions.
- 31 December fixed-route predictions.

Final hidden validation metrics are calculated by Spotter after submission.

## Conclusion

The Hist Gradient Boosting Regressor was selected based on its performance in the chronological holdout evaluation. The final model was trained on all available labelled training records and used to generate the required validation and December predictions.
