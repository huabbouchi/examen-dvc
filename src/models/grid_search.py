import pandas as pd
import yaml
import pickle
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

# Chargement des paramètres
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)["gridsearch"]

# Chargement des données d'entraînement
X_train = pd.read_csv("data/processed_data/X_train_scaled.csv")
y_train = pd.read_csv("data/processed_data/y_train.csv").values.ravel()

# Initialisation du modèle
model = GradientBoostingRegressor(
    random_state=params["random_state"]
)

# Définition des hyperparamètres à explorer
param_grid = {
    "n_estimators": params["n_estimators"],
    "learning_rate": params["learning_rate"],
    "max_depth": params["max_depth"]
}

# Recherche des meilleurs hyperparamètres
grid_search = GridSearchCV(
    model,
    param_grid,
    cv=params["cv"],
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# Sauvegarde des meilleurs hyperparamètres
with open("models/best_params.pkl", "wb") as file:
    pickle.dump(grid_search.best_params_, file)

# Affichage des meilleurs hyperparamètres
print("Meilleurs paramètres :", grid_search.best_params_)