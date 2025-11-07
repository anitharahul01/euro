from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)
model = joblib.load("model.pkl")


@app.route("/")
def home():
    return render_template("index.html", result=None, message=None)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        english = int(request.form.get("english", 0))
        group = int(request.form.get("group", 0))
        gender = int(request.form.get("gender", 0))
        danceability = float(request.form.get("danceability", 0))
        energy = float(request.form.get("energy", 0))

        features = np.array([[danceability, energy, gender, group, english]])
        prediction = model.predict(features)[0]
        result = f"🎯 Predicted Eurovision Points: {round(prediction, 2)}"
    except Exception as e:
        result = f"❌ Error: {str(e)}"

    return render_template("index.html", result=result, message=None)


@app.route("/voting_history", methods=["POST"])
def voting_history():
    try:
        selected_country = request.form.get("country")
        voting_df = pd.read_excel("Voting Final.xlsx")

        country_votes = voting_df[voting_df["From country"] == selected_country]
        best_friend = country_votes.groupby("To country")["Points"].sum().idxmax()
        total_points = country_votes.groupby("To country")["Points"].sum().max()

        message = f"🇪🇺 {best_friend} has historically given the most points ({total_points}) to {selected_country}."
    except Exception as e:
        message = f"❌ Error: {str(e)}"

    return render_template("index.html", result=None, message=message)


if __name__ == "__main__":
    app.run(debug=True)
