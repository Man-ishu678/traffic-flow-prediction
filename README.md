# Traffic Congestion Prediction

A **Deep Learning** project that predicts traffic congestion (Low vs Medium/High) from synthetic traffic and weather data using feedforward neural networks. The notebook compares different gradient descent strategies: **Full Batch**, **Mini Batch**, and **Stochastic** GD.

---

## Overview

This project uses a synthetic traffic dataset with congestion labels to build binary classification models. Features include traffic flow, average speed, occupancy, weather (temperature, humidity, wind, precipitation, visibility), and road condition. The target is **Traffic_Congestion** (Low = 0, Medium/High = 1).

---

## Project Structure

```
Project - Traffic Prediction/
├── TrafficPred.ipynb                          # Main Jupyter notebook
├── synthetic_traffic_data_with_congestion.csv  # Dataset
└── README.md                                   # This file
```

---

## Dataset

- **File:** `synthetic_traffic_data_with_congestion.csv`
- **Rows:** 3,000
- **Columns:**
  - **Time** — Timestamp
  - **Traffic_Flow** — Traffic volume
  - **Average_Speed** — Vehicle speed
  - **Occupancy** — Road occupancy
  - **Temperature**, **Humidity**, **Wind_Speed**, **Precipitation**, **Visibility**
  - **Road_Condition** — Categorical (e.g. Dry, Wet, Snowy)
  - **Traffic_Congestion** — Target: Low, Medium, High

---

## Data Preprocessing

1. **Missing values**
   - Numeric: filled with column mean (`SimpleImputer`)
   - Categorical (Road_Condition): filled with most frequent value
2. **Target encoding**
   - Traffic_Congestion: Low → 0, Medium/High → 1
3. **Time features**
   - `Time` → `Hour`, `Day`; then `Time` dropped
4. **Categorical**
   - `Road_Condition` one-hot encoded (`pd.get_dummies`, drop_first=True)
5. **Split & scale**
   - Train/test 80/20, stratified on target
   - Features standardized with `StandardScaler` (fit on train, transform train & test)

---

## Model Architecture

Feedforward neural network (Keras `Sequential`):

| Layer              | Config                          |
|--------------------|----------------------------------|
| Dense               | 64 units, ReLU, `input_shape`   |
| BatchNormalization  | —                                |
| Dense               | 32 units, ReLU                  |
| BatchNormalization  | —                                |
| Dense               | 16 units, ReLU                  |
| Dense               | 1 unit, Sigmoid (output)        |

- **Loss:** binary cross-entropy  
- **Metrics:** accuracy  

Training variants differ only by **optimizer** and **batch size**:

- **Full Batch GD:** SGD or Adam, `batch_size = len(X_train)`
- **Mini Batch GD:** SGD or Adam, `batch_size = 32`
- **Stochastic GD:** SGD, `batch_size = 1`

---

## Training & Evaluation

- **Epochs:** 50  
- **Validation:** 20% of training data  
- **Evaluation:** Test set accuracy and loss curves (Full vs Mini vs Stochastic).

Reported test accuracies (from notebook):

- **Mini Batch GD:** ~92.83%
- **Full Batch GD:** ~75.33%
- **Stochastic GD:** ~49.50%

Mini Batch GD gives the best accuracy and most stable training.

---

## Dependencies

- **Python:** 3.x
- **Libraries:**
  - `numpy`, `pandas`
  - `scikit-learn` (imputation, split, scaling)
  - `tensorflow` (Keras)
  - `matplotlib` (plots)

Install example:

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib
```

---

## How to Run

1. Clone or download the project and ensure the CSV is in the same directory as the notebook.
2. In the notebook, set the data path if needed:
   ```python
   df = pd.read_csv("synthetic_traffic_data_with_congestion.csv")
   ```
3. Open `TrafficPred.ipynb` in Jupyter or VS Code and run all cells top to bottom.

---


