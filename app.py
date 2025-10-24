# app.py
from flask import Flask, render_template, request
import pickle
import numpy as np
import joblib
app = Flask(__name__)

# Load the trained model
model=joblib.load('models/linear_regressor.pkl')
scaler=joblib.load('models/scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        weight = float(request.form['weight'])
        data=[[weight]]
        result=model.predict(data)
        return render_template('result.html', height=result)
    except Exception as e:
        return render_template('result.html', height=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
