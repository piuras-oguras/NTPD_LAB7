import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

from evidently import Report
from evidently import Dataset
from evidently import DataDefinition
from evidently import BinaryClassification
from evidently.presets import DataDriftPreset
from evidently.presets import ClassificationPreset


# Zadanie 1
# generowanie danych historycznych (zbiór referencyjny)
X_train, y_train = make_classification(n_samples=1000, n_features=5, random_state=42)
df_train = pd.DataFrame(X_train, columns=[f"feature_{i}" for i in range(5)])
df_train["target"] = y_train

# generowanie danych produkcyjnych (nowsze dane)
X_prod, y_prod = make_classification(n_samples=300, n_features=5, random_state=999)
df_prod = pd.DataFrame(X_prod, columns=[f"feature_{i}" for i in range(5)])
df_prod["target"] = y_prod

# trenowanie modelu klasyfikacyjnego
model = RandomForestClassifier(random_state=42)
model.fit(df_train.drop("target", axis=1), df_train["target"])

# predykcja danych produkcyjnych
df_prod["prediction"] = model.predict(df_prod.drop("target", axis=1))

# analiza danych
print("Dane treningowe")
print(df_train.head())
print("Liczba rekordów:", len(df_train))
print("Typy danych:")
print(df_train.dtypes)

print()

print("Dane produkcyjne")
print(df_prod.head())
print("Liczba rekordów:", len(df_prod))
print("Typy danych:")
print(df_prod.dtypes)

# Zadanie 2
reference_data = df_train.drop(columns=["target"]) # dane referencyjne
current_data = df_prod.drop(columns=["target", "prediction"]) # dane aktualne

data_drift_report = Report([DataDriftPreset()]) # tworzenie raportu driftu danych

# analiza driftu
result = data_drift_report.run(current_data=current_data, reference_data=reference_data)

# zapis raportu do pliku HTML
result.save_html("data_drift_report.html")


# Zadanie 3

# dodanie predykcji dla danych treningowych
df_train["prediction"] = model.predict(df_train.drop("target", axis=1))

reference_data = df_train.copy()
current_data = df_prod.copy()

# konfiguracja klasyfikacji
data_definition = DataDefinition(classification=[BinaryClassification(target="target", prediction_labels="prediction", pos_label=1)])

# konwersja danych do odpowiedniego formatu
reference_dataset = Dataset.from_pandas(reference_data, data_definition=data_definition)
current_dataset = Dataset.from_pandas(current_data, data_definition=data_definition)

# tworzenie raportu jakości klasyfikacji
classification_report = Report([ClassificationPreset()])

# uruchomienie analizy jakości modelu
result = classification_report.run(current_dataset, reference_dataset)

# zapis raportu do pliku HTML
result.save_html("classification_report.html")