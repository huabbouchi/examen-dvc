import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

# Chargement des paramètres
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)["split"]

# Chargement des données brutes
df = pd.read_csv("data/raw_data/raw.csv")

# Séparation des variables explicatives et de la cible
#X = df.drop(columns=["silica_concentrate"])
# Exclusion de la date et de la variable cible
X = df.drop(columns=["date", "silica_concentrate"])
y = df["silica_concentrate"]

# Séparation des données en ensembles train et test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=params["test_size"],
    random_state=params["random_state"]
)

# Sauvegarde des données
X_train.to_csv("data/processed_data/X_train.csv", index=False)
X_test.to_csv("data/processed_data/X_test.csv", index=False)
y_train.to_csv("data/processed_data/y_train.csv", index=False)
y_test.to_csv("data/processed_data/y_test.csv", index=False)