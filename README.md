# Student Score ML Predictor

A web application that predicts a student's **Performance Index** from
five input features using a **multiple linear regression model
implemented from scratch with NumPy**.

The model is trained using batch gradient descent. After training, the
learned weights, bias, feature means, and standard deviations are saved
in `model.npz`, so the web application does **not retrain the model for
every prediction**.

## Features

The model uses:

- Hours Studied
- Previous Scores
- Extracurricular Activities
- Sleep Hours
- Sample Question Papers Practiced

## Model

The project implements multiple linear regression manually using NumPy.

Prediction:

```text
ŷ = Xw + b
```

Gradient descent updates:

```text
w = w - α * dw
b = b - α * db
```

Feature scaling uses the training-set statistics:

```text
x_scaled = (x - mean) / standard_deviation
```

The same training `mean` and `std` are saved and used when making
predictions.

## Model Performance

On the held-out test set:

- **MSE:** 4.0756
- **RMSE:** 2.0188
- **R²:** 0.98896

The test R² of approximately **0.989** means the model explains about
98.9% of the variation in the target variable on the unseen test set.

> This is a regression model, so R² should not be described as
> classification accuracy.

## Project Structure

```text
Student-Score-ML-Model/
│
├── main.py                 # Flask web application
├── ml_model.py             # Model training and evaluation
├── model.npz               # Saved weights, bias, mean, and std
├── Student_Performance.csv # Training dataset
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Web interface
└── README.md
```

### Training vs prediction

`ml_model.py` is responsible for training the model:

```text
CSV
 ↓
Preprocessing
 ↓
Train / CV / Test split
 ↓
Feature scaling
 ↓
Gradient descent
 ↓
Learn w and b
 ↓
Save model.npz
```

`main.py` only performs inference:

```text
Load model.npz
 ↓
Receive user input
 ↓
Scale input using saved mean/std
 ↓
Calculate Xw + b
 ↓
Return predicted score
```

This means the model is trained once and can then make many predictions
without running gradient descent again.

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Student-Score-ML-Model
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Windows CMD:

```cmd
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The project requires:

- Flask
- NumPy
- Pandas
- Gunicorn (used for production deployment)

## Run Locally

If `model.npz` is already present:

```bash
python main.py
```

Open:

```text
http://127.0.0.1:5000
```

### Retrain the model

If you change the training data, features, preprocessing, or model
configuration, retrain the model:

```bash
python ml_model.py
```

This recreates:

```text
model.npz
```

After retraining, start the web application again:

```bash
python main.py
```

## Technologies

- Python
- NumPy
- Pandas
- Flask
- HTML
- Bootstrap
- Git / GitHub
- Gunicorn
- Render

## Learning Goals

This project was built to understand the complete workflow of a basic
machine learning system:

1. Load and preprocess data
2. Convert data to NumPy arrays
3. Shuffle and split data
4. Perform feature scaling
5. Implement multiple linear regression
6. Implement gradient descent from scratch
7. Learn weights and bias
8. Evaluate using MSE, RMSE, and R²
9. Save trained model parameters
10. Deploy the trained model through a Flask web application
