from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open('../model/sentiment_model.pkl', 'rb'))
vectorizer = pickle.load(open('../model/tfidf_vectorizer.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        review = request.form['review']
        review_vector = vectorizer.transform([review])
        prediction = model.predict(review_vector)[0]
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
