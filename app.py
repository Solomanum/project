from flask import Flask, render_template, request, flash, redirect, url_for
import numpy as np
import pandas as pd
from implementation import random_forest_train, randorm_forest_test, random_forest_predict
from time import time
import logging

app = Flask(__name__)
app.secret_key = 'super-secret-key-2026'

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Feature names
FEATURE_NAMES = [
    "Radius Mean", "Texture Mean", "Perimeter Mean", "Area Mean", "Smoothness Mean",
    "Compactness Mean", "Concavity Mean", "Concave Points Mean", "Symmetry Mean", "Fractal Dimension Mean",
    "Radius SE", "Texture SE", "Perimeter SE", "Area SE", "Smoothness SE",
    "Compactness SE", "Concavity SE", "Concave Points SE", "Symmetry SE", "Fractal Dimension SE",
    "Radius Worst", "Texture Worst", "Perimeter Worst", "Area Worst", "Smoothness Worst",
    "Compactness Worst", "Concavity Worst", "Concave Points Worst", "Symmetry Worst", "Fractal Dimension Worst"
]

clf = None  # Global model

@app.route('/')
def index():
    return render_template('home.html', features=FEATURE_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = []
        for i in range(1, 31):
            value_str = request.form.get(f'value{i}')
            if not value_str:
                flash(f'Missing {FEATURE_NAMES[i-1]}', 'error')
                return redirect(url_for('index'))
            value = float(value_str)
            if value < 0:
                flash(f'{FEATURE_NAMES[i-1]} cannot be negative', 'error')
                return redirect(url_for('index'))
            data.append(value)

        data_np = np.array(data).reshape(1, -1)
        
        start_time = time()
        prediction, probabilities, elapsed_time = random_forest_predict(clf, data_np)
        elapsed_time = time() - start_time
        
        output = 'Malignant' if prediction[0] == 1 else 'Benign'
        prob_benign = probabilities[0][0] * 100 if len(probabilities[0]) > 1 else 50.0
        prob_malignant = 100 - prob_benign
        confidence = max(prob_benign, prob_malignant)

        return render_template('result.html', 
                             output=output, 
                             accuracy=f'{confidence:.1f}%',
                             time=f'{elapsed_time:.2f}',
                             prob_malignant=round(prob_malignant, 1),
                             prob_benign=round(prob_benign, 1))

    except Exception as e:
        flash(f'Error: {str(e)}', 'error')
        return redirect(url_for('index'))

if __name__ == '__main__':
    print("🔄 Loading model...")
    clf = random_forest_train()  # NO 'global' needed here!
    randorm_forest_test(clf)
    print("✅ Ready! http://127.0.0.1:5000")
    app.run(debug=True)


