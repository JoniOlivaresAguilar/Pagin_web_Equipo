from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.DEBUG)

# Cargar modelo, scaler y selector
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
selector = joblib.load('selector.pkl')

app.logger.debug('Modelo cargado correctamente.')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        AT = float(request.form['AT'])
        V  = float(request.form['V'])
        AP = float(request.form['AP'])
        RH = float(request.form['RH'])

        # Aplicar mismo pipeline: scaler -> selector -> modelo
        X_input = np.array([[AT, V, AP, RH]])
        X_scaled = scaler.transform(X_input)
        X_sel = selector.transform(X_scaled)

        prediction = model.predict(X_sel)[0]
        app.logger.debug(f'Predicción: {prediction}')

        return jsonify({'prediction': round(float(prediction), 4), 'error': None})
    except Exception as e:
        app.logger.error(f'Error: {str(e)}')
        return jsonify({'prediction': None, 'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
