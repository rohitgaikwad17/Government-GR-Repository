from flask import Flask, request, jsonify
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Sample government resolutions data
data = [
    {"id": 1, "title": "Education Policy 2025", "content": "New education reforms announced.", "category": "Education"},
    {"id": 2, "title": "Tax Reforms", "content": "Government lowers tax rates.", "category": "Finance"},
    {"id": 3, "title": "Healthcare Budget", "content": "Increased funding for hospitals.", "category": "Healthcare"}
]

df = pd.DataFrame(data)

# Train ML Model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["content"])
y = df["category"]
model = LogisticRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

@app.route("/resolutions", methods=["GET"])
def get_resolutions():
    return jsonify(data)

@app.route("/predict", methods=["POST"])
def predict_category():
    request_data = request.json
    text = request_data.get("text", "")

    # Load ML Model
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")

    X_test = vectorizer.transform([text])
    prediction = model.predict(X_test)[0]

    return jsonify({"predicted_category": prediction})

if __name__ == "__main__":
    app.run(debug=True , port = 5501)
