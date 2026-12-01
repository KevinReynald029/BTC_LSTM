# Bitcoin (BTC-USD) Next-Day Price Prediction using LSTM

Deep Learning assignment: implementation of RNN / LSTM on a real case.

**Author:** Kevin Reynald
**Tools:** Python, TensorFlow/Keras, scikit-learn, pandas, yfinance, Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KevinReynald029/btc-lstm-price-prediction/blob/main/BTC_Price_Prediction_LSTM.ipynb)

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

Many real-world data have an order that carries meaning, such as text, speech, sensor readings, and financial prices. This is called **sequential data**. Standard feedforward networks process each input independently, so they cannot use the order of the observations.

**Recurrent Neural Networks (RNN)** solve this by keeping a hidden state that is passed from one time step to the next:

```
h_t = tanh(W_xh · x_t + W_hh · h_(t-1) + b_h)
```

A plain RNN is difficult to train on long sequences because of the **vanishing gradient problem**. **Long Short-Term Memory (LSTM)** adds a cell state and three gates (forget, input, output) so that information can be kept across many time steps:

```
c_t = f_t ⊙ c_(t-1) + i_t ⊙ c̃_t
h_t = o_t ⊙ tanh(c_t)
```

This project applies an LSTM to a real case, Bitcoin price prediction, and compares it with a SimpleRNN and a naive baseline to check whether the deep model really adds value.

## 2. Case Description

**Problem:** predict the **closing price of Bitcoin on the next day** from the market data of the previous 60 days.

| Item | Description |
|---|---|
| Task type | Time-series regression (many-to-one) |
| Input | Window of the last 60 days: Close, High, Low, Volume |
| Output | Close price of the next day (USD) |
| Loss function | Mean Squared Error (MSE) |
| Models | LSTM (main), SimpleRNN (comparison), Naive baseline ("tomorrow = today") |

**Why this case is relevant:** Bitcoin is a very volatile asset and its price is a typical sequential data problem. It is also a good test case for honest evaluation, because the naive baseline is a strong competitor for financial prices.

> This project is for learning purposes only and is **not** financial advice.

## 3. Data Description

| Item | Description |
|---|---|
| Source | Yahoo Finance, ticker `BTC-USD` |
| Collection | Downloaded directly in Colab with the `yfinance` library (no manual upload) |
| Period | 2018-01-01 to 2026-12-01 |
| Frequency | Daily |
| Records | 3,256 rows |
| Features used | Close, High, Low, Volume (Close is also the target) |

**Summary statistics (Close price):** mean about 40,982 USD, minimum 3,237 USD, maximum 124,753 USD, standard deviation about 32,558 USD. The wide range shows that the price level changed a lot over the years.

**Preprocessing**

1. **Chronological split:** first 80% of the days for training, last 20% for testing (roughly early 2025 to December 2026). The data is never shuffled, to avoid using future information.
2. **Normalization:** `MinMaxScaler` fitted **only on the training part** to avoid data leakage.
3. **Windowing:** each sample is 60 consecutive days (input) and the Close price of the following day (target).

| Set | X shape | y shape |
|---|---|---|
| Train | (2544, 60, 4) | (2544,) |
| Test | (652, 60, 4) | (652,) |

Note: the last row (2026-12-01) may be a day that was still running when the data was downloaded, so its Close price may not be final.

## 4. Performance Analysis

### 4.1 Model and training setup

| Parameter | Value |
|---|---|
| Architecture | LSTM(64, return_sequences) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(1) |
| Total parameters | 30,113 |
| Window size | 60 days |
| Optimizer / learning rate | Adam / 0.001 |
| Loss | MSE |
| Batch size | 32 |
| Max epochs | 100 with EarlyStopping (patience 10, best weights restored) |
| Validation | Last 10% of the training windows (time order kept) |

The SimpleRNN uses the same architecture, with `SimpleRNN` layers instead of `LSTM`.

### 4.2 Training curves

![Training curves](images/training_curve.png)

Both models converge to a similar loss (about 0.001 in scaled units) without serious overfitting. The LSTM stopped at epoch 45 (best epoch 35), and the SimpleRNN stopped at epoch 49. The SimpleRNN starts with a much higher loss but catches up quickly.

### 4.3 Test set results

| Model | RMSE (USD) | MAE (USD) | MAPE (%) |
|---|---|---|---|
| LSTM | 3,621.39 | 2,930.56 | 3.50 |
| SimpleRNN | 2,651.01 | 2,116.61 | 2.51 |
| **Naive baseline** | **1,929.85** | **1,358.31** | **1.59** |

### 4.4 Prediction vs actual

![Prediction vs actual](images/prediction_vs_actual.png)

### 4.5 LSTM prediction error

![LSTM prediction error](images/lstm_error.png)

### 4.6 Analysis

- **The naive baseline is the best model**, followed by the SimpleRNN and then the LSTM. This is common for financial prices, because the daily price is close to a random walk, so yesterday's price is already a very strong prediction for today.
- The predicted curves follow the shape of the actual price, but they are **shifted by about one day**: the models react after the price moves. They mostly learn "tomorrow is similar to today", which is exactly what the baseline does.
- Most LSTM errors are below zero (error = actual − predicted), so the LSTM has a **systematic over-prediction bias** of a few thousand USD, especially in falling markets. This explains why the LSTM is worse than the SimpleRNN here.
- With a 60-day window, **no clear vanishing gradient effect** appears in the training curves, so the LSTM gates did not give a practical advantage over the SimpleRNN in this experiment.
- The next-day forecast of the LSTM (61,132 USD vs last close 60,503 USD) is only about 1% above the last price. It follows the last price and must not be treated as a trading signal.

### 4.7 Limitations and future work

- Only past prices and volume are used; news, regulation, and market sentiment are not included.
- A single train/test split is used; walk-forward validation would be more reliable.
- Ideas to improve: predict the daily **return** instead of the price level, add technical indicators (RSI, MACD, moving averages), try GRU or Bidirectional LSTM, tune the window size and hyperparameters.

## 5. Coding

The full, runnable code is in [`BTC_Price_Prediction_LSTM.ipynb`](BTC_Price_Prediction_LSTM.ipynb). Open it in Google Colab with the badge at the top and choose **Runtime → Run all**.

### Project structure

```
btc-lstm-price-prediction/
├── README.md                          # this documentation
├── BTC_Price_Prediction_LSTM.ipynb    # full notebook (code + explanation)
├── requirements.txt                   # Python libraries
└── images/                            # result plots used in this README
```

### Key code

**Download data**

```python
import yfinance as yf

df = yf.download("BTC-USD", start="2018-01-01", progress=False, auto_adjust=True)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df[["Close", "High", "Low", "Volume"]].dropna()
```

**Preprocessing and windowing**

```python
WINDOW = 60
train_end = int(len(df) * 0.8)

scaler = MinMaxScaler()
scaler.fit(df.iloc[:train_end])          # fit on training data only
scaled = scaler.transform(df)

def make_windows(data, window, target_col):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i])
        y.append(data[i, target_col])
    return np.array(X), np.array(y)

X_all, y_all = make_windows(scaled, WINDOW, target_col=0)   # 0 = Close
split = train_end - WINDOW
X_train, y_train = X_all[:split], y_all[:split]
X_test,  y_test  = X_all[split:], y_all[split:]
```

**Model**

```python
def build_model(cell, units=(64, 32), dropout=0.2):
    model = Sequential([
        cell(units[0], return_sequences=True, input_shape=(WINDOW, 4)),
        Dropout(dropout),
        cell(units[1]),
        Dropout(dropout),
        Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model

lstm_model = build_model(LSTM)
```

**Training**

```python
early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
history = lstm_model.fit(X_train, y_train, epochs=100, batch_size=32,
                         validation_split=0.1, shuffle=False,
                         callbacks=[early_stop])
```

**Evaluation (with naive baseline)**

```python
def metrics(y_true, y_pred):
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return rmse, mae, mape

pred_naive = close_all[test_days - 1]    # yesterday's close
```

### Run locally

```bash
pip install -r requirements.txt
jupyter notebook BTC_Price_Prediction_LSTM.ipynb
```

## Disclaimer

This repository is made for an academic assignment. The predictions are not financial advice.
