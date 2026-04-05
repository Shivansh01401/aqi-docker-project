from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('aqi_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = np.array([[
            data['pm25'],
            data['pm10'],
            data['no'],
            data['no2'],
            data['nox'],
            data['nh3'],
            data['co'],
            data['so2'],
            data['o3'],
            data['benzene'],
            data['toluene'],
            data['xylene']
        ]])
        prediction = model.predict(features)[0]
        return jsonify({'aqi': round(float(prediction), 2)})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)