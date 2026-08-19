import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

model_data = np.load('model.npz')
w = model_data['w']
b = model_data['b']
mean = model_data['mean']
std = model_data['std']

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    hours = float(request.form['Hours Studied'])
    scores = float(request.form['Previous Scores'])
    extracurricular = 1.0 if request.form['extracurricular'] == 'Yes' else 0.0
    Sleep_Hours = float(request.form['Sleep Hours'])
    SQPS = float(request.form['Sample Question Papers Practiced'])

    X = np.array([hours, scores, extracurricular, Sleep_Hours, SQPS])

    X_scaled = (X-mean)/std

    Predicted = np.dot(X_scaled, w) + b

    prediction_value = round(float(Predicted), 2)

    return render_template('index.html', prediction=prediction_value)

if __name__ == '__main__':
    app.run(debug=True)