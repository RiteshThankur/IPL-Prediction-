import joblib
import numpy as np
import pandas as pd
import os


model_path = os.path.join("model_artifacts", "rf_winner_model.joblib")
encoders_path = os.path.join("model_artifacts", "label_encoders.joblib")

if not os.path.exists(model_path) or not os.path.exists(encoders_path):
    raise FileNotFoundError("Model or encoders not found. Please train the model first.")

model = joblib.load(model_path)
label_encoders = joblib.load(encoders_path) 


example_input = {
    "season": 2022,
    "team1": "MI",
    "team2": "CSK",
    "venue": "Wankhede Stadium",
    "run_difference": 0  # For pre-match mode, set to 0
}


try:
    team1_encoded = label_encoders["team1"].transform([example_input["team1"]])[0]
    team2_encoded = label_encoders["team2"].transform([example_input["team2"]])[0]
    venue_encoded = label_encoders["venue"].transform([example_input["venue"]])[0]
except ValueError as e:
    print(f"❌ Error: {e}")
    print("Make sure the team/venue names exist in the training data.")
    exit()

# Prepare feature array for prediction
features = np.array([
    example_input["season"],
    team1_encoded,
    team2_encoded,
    venue_encoded,
    example_input["run_difference"]
]).reshape(1, -1)

# Predict winner

pred_encoded = model.predict(features)[0]
pred_winner = label_encoders["winner"].inverse_transform([pred_encoded])[0]
pred_probabilities = model.predict_proba(features)[0]

print("\n🏏 IPL Match Prediction 🏏")
print(f"Season: {example_input['season']}")
print(f"Team 1: {example_input['team1']}")
print(f"Team 2: {example_input['team2']}")
print(f"Venue: {example_input['venue']}")
print(f"Run Difference: {example_input['run_difference']}")
print("\n📢 Predicted Winner:", pred_winner)

# Show win probability for each team
print("\n📊 Win Probabilities:")
for team, prob in zip(label_encoders["winner"].classes_, pred_probabilities):
    print(f"{team}: {prob:.2f}")
