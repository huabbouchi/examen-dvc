import pandas as pd
import pickle
import yaml
from sklearn.ensemble import GradientBoostingRegressor

# Chargement des données d'entraînement
X_train = pd.read_csv("data/processed_data/X_train_scaled.csv")
y_train = pd.read_csv("data/processed_data/y_train.csv").values.ravel()

# Chargement des meilleurs hyperparamètres
with open("models/best_params.pkl", "rb") as file:
    best_params = pickle.load(file)

# Chargement du random_state
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)["gridsearch"]

# Initialisation du modèle
model = GradientBoostingRegressor(
    **best_params,
    random_state=params["random_state"]
)

# Entraînement du modèle
model.fit(X_train, y_train)

# Sauvegarde du modèle entraîné
with open("models/gbr_model.pkl", "wb") as file:
    pickle.dump(model, file)