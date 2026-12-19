import pandas as pd
import pickle
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Chargement des données de test
X_test = pd.read_csv("data/processed_data/X_test_scaled.csv")
y_test = pd.read_csv("data/processed_data/y_test.csv").values.ravel()

# Chargement du modèle entraîné
with open("models/gbr_model.pkl", "rb") as file:
    model = pickle.load(file)

# Prédiction sur les données de test
y_pred = model.predict(X_test)

# Calcul des métriques
scores = {
    "mse": mean_squared_error(y_test, y_pred),
    "rmse": mean_squared_error(y_test, y_pred) ** 0.5,
    "mae": mean_absolute_error(y_test, y_pred),
    "r2": r2_score(y_test, y_pred)
}

# Sauvegarde des métriques
with open("metrics/scores.json", "w") as file:
    json.dump(scores, file, indent=4)

# Sauvegarde des valeurs réelles et prédites
predictions = pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred
})

predictions.to_csv("data/prediction.csv", index=False)

# Affichage des métriques
print(scores)