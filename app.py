from flask import Flask, render_template, request
import pandas as pd
import pickle

# Load saved dictionary
data = pickle.load(open('houseprice_model.pkl', 'rb'))

model = data['model']
columns = data['columns']

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    input_data = {}

    for col in columns:

        value = request.form.get(col)

        if value is None or value == '':
            value = 0

        input_data[col] = float(value)

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)

    output = round(prediction[0], 2)

    return render_template(
        'index.html',
        prediction_text=f'Predicted Price: ₹ {output}'
    )

if __name__ == '__main__':
    app.run(debug=True)