# IIT Dharwad ML & DL Assignments

Solutions for the IIT Dharwad Christmas Holidays Machine Learning and Deep Learning Assignments (deadline: 30 December 2026, 11:59 PM; total: 100 marks).

## Project layout

- `assignment_brief/`: original assignment PDF instructions.
- `dataset/`: four CSV files (`customer_churn.csv`, `digits_8x8.csv`, `sentiment_sentences.csv`, `daily_min_temperatures.csv`) and the original dataset README.
- `notebooks/`: three executed Jupyter notebooks:
  - `01_customer_churn_analysis.ipynb` (35 marks)
  - `02_digit_recognition_ann_cnn.ipynb` (35 marks)
  - `03_sequence_modelling_rnn_lstm_gru.ipynb` (30 marks)
- `submission/`: `summary_report.pdf` (2 pages) and the final zip archive `PMVikasID_Mohammad_Alhan_Bellary_Assignments.zip` (excluded from Git via `.gitignore`).

## Key results

| Assignment | Task / target | Best model | Measured result |
| --- | --- | --- | --- |
| 1. Customer churn | `monthly_charge` regression | Poly deg 3 (`plan` + `data_usage_gb`) | MAE 31.54, RMSE 40.10, R² 0.9651 |
| 1. Customer churn | Churn classification | Logistic Regression | Accuracy 0.8167, Recall 0.6146, F1 0.6821, ROC-AUC 0.8699 |
| 1. Customer churn | Customer segmentation | K-means (`k = 3`, labels excluded) | Premium high-bill (45% churn), newer lower-tier (38%), long-tenure lower-tier (18%) |
| 2. Handwritten digits | CNN test accuracy (≥ 95%) | Compact PyTorch CNN (89,930 params) | 99.26% test accuracy (2 errors / 270), loss 0.0191 |
| 2. Handwritten digits | NumPy 1-hidden-layer ANN | ReLU + softmax, manual SGD | 96.67% test accuracy in 0.33 s |
| 2. Handwritten digits | PyTorch ANN activation comparison (SGD) | ReLU / Tanh / Sigmoid | 97.04% / 96.67% / 76.67% test accuracy |
| 3A. Sentiment analysis | Test accuracy (≥ 70%, 21 dupes removed) | Bidirectional LSTM / GRU / Simple RNN | 79.70% (F1 0.8007) / 79.03% (F1 0.7920) / 77.35% (F1 0.7754) |
| 3B. Temperature forecast | Lower MAE than persistence baseline | GRU / LSTM (30-day lookback) | MAE 1.7267 °C / 1.7297 °C vs baseline 1.9527 °C |

## Reproducibility and leakage checks

- Every notebook sets `SEED = 42` for Python `random`, NumPy, PyTorch, and scikit-learn splits/models.
- All notebooks read data via relative paths (`../dataset/...`) so they run unchanged locally or in Google Colab.
- Splits happen before fitting any preprocessing: imputers, scalers, encoders, and vocabularies fit on training splits only.
- In `sentiment_sentences.csv`, 21 case-insensitive duplicate rows (18 exact) are removed before the 80:20 stratified split so identical reviews cannot appear in both train and test.
- In `daily_min_temperatures.csv`, rows stay in chronological order without shuffling before splitting at `1989-01-01` (train: 1981–1988; test: 1989–1990). Two known leap-year Dec 31 calendar omissions (before 1985-01-01 and 1989-01-01) are logged explicitly.
- All notebooks were executed top to bottom using `nbconvert` with zero errors and all charts saved inline.

## Running locally or in Google Colab

**Local (Python 3.13):**

```bash
pip install numpy pandas scikit-learn matplotlib torch nbformat nbconvert ipykernel reportlab
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_customer_churn_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_digit_recognition_ann_cnn.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_sequence_modelling_rnn_lstm_gru.ipynb
```

**Google Colab:** upload each notebook together with the `dataset/` folder placed one directory above it (matching `../dataset/...`), or update the single `Path('../dataset/...')` line at the top of each notebook to match your Colab directory.

## Packaging before submission

`submission/PMVikasID_Mohammad_Alhan_Bellary_Assignments.zip` holds the three executed notebooks and `summary_report.pdf`. Rename the `PMVikasID_` prefix to your actual ID before uploading to Google Drive and submitting the viewer link.
