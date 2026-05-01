# Sprawozdanie nr 7
![PBS WTIiE logo CMYK poziom PL-01.png](https://pbs.edu.pl/upload/media/default/0001/01/b6cecfbda538ed95961609f41725eeecb1c0aaff.svg) <br>
**Nazwa ćwiczenia:** Monitoring modelu ML w produkcji <br>
**Przedmiot:** Nowoczesne techniki przetwarzania danych [LAB]<br>
**Student grupa:** Szymon Piórkowski, gr. I<br>
**Data ćwiczeń:** 22.04.2026 r. <br>
**Data oddania sprawozdania:** 1.05.2026 r. <br>

## 1. Cel ćwiczenia

Celem ćwiczenia jest zbieranie i przetwarzanie danych z produkcji w celu ciągłego śledzenia jakości modelu. Wykrywanie „driftu” danych oraz „driftu” etykiet przy pomocy biblioteki Evidently AI.

## 2. Przebieg ćwiczenia

### **Część właściwa zadania**

### Zadanie 1: Zbieranie danych z produkcji i przygotowanie modelu do monitorowania 
1. Przygotuj (lub wygeneruj sztucznie) zbiór danych reprezentujący: Dane z okresu trenowania/walidacji (zbiór historyczny); Dane z okresu produkcyjnego (nowsze próbki); 

Wygenerowano sztuczne dane reprezentujące dwa środowiska pracy modelu: zbiór historyczny (referencyjny), na którym model jest trenowany oraz zbiór produkcyjny, który symuluje nowe dane napływające do systemu. 

```python
# generowanie danych historycznych (zbiór referencyjny)
X_train, y_train = make_classification(n_samples=1300, n_features=5, random_state=42)
df_train = pd.DataFrame(X_train, columns=[f"feature_{i}" for i in range(5)])
df_train["target"] = y_train

# generowanie danych produkcyjnych (nowsze dane)
X_prod, y_prod = make_classification(n_samples=300, n_features=5, random_state=999)
df_prod = pd.DataFrame(X_prod, columns=[f"feature_{i}" for i in range(5)])
df_prod["target"] = y_prod
```

2. Załóż, że masz już wytrenowany model ML (klasyfikacyjny lub regresyjny). Upewnij się, że: Masz zapisane predykcje modelu dla danych produkcyjnych; Masz (opcjonalnie) zebrane prawdziwe etykiety/targety (jeśli dostępne); 

Wytrenowano model klasyfikacyjny Random Forest na danych historycznych. Po wytrenowaniu modelu wykonano predykcję dla danych produkcyjnych. 

```python
# trenowanie modelu klasyfikacyjnego
model = RandomForestClassifier(random_state=42)
model.fit(df_train.drop("target", axis=1), df_train["target"])

# predykcja danych produkcyjnych
df_prod["prediction"] = model.predict(df_prod.drop("target", axis=1))
```

3. Wczytaj dane do środowiska Pythona, zrób wstępną analizę (liczbę rekordów, typy zmiennych itp.); 

Wyświetlono przykładowe rekordy, liczbę obserwacji oraz typy zmiennych dla obu zbiorów danych.

```python
# analiza danych
print("Dane treningowe")
print(df_train.head())
print("Liczba rekordów:", len(df_train))
print("Typy danych:")
print(df_train.dtypes)

print("Dane produkcyjne")
print(df_prod.head())
print("Liczba rekordów:", len(df_prod))
print("Typy danych:")
print(df_prod.dtypes)
```

![Zrzut ekranu 2026-05-01 152512.png](Zrzuty%20ekranu/Zrzut%20ekranu%202026-05-01%20152512.png)





### Zadanie 2: Wykrywanie driftu danych z biblioteką Evidently AI

1. Zainstaluj i zaimportuj bibliotekę Evidently;

Zainstalowano bibliotekę Evidently AI, która umożliwia analizę driftu danych oraz jakości modelu.


```PowerShell
pip install evidently
```

2. Wygeneruj raport dotyczący Data Drift między: 
• Zbiorem historycznym (referencyjnym); 
• Zbiorem produkcyjnym (aktualnym); 

Przygotowano dane do analizy driftu poprzez wydzielenie zbioru referencyjnego oraz aktualnego usuwając kolumny, które nie powinny być brane pod uwagę. Utworzono raport porównujący dane historyczne i produkcyjne. Raport został zapisany w pliku HTML.

```python
reference_data = df_train.drop(columns=["target"]) # dane referencyjne
current_data = df_prod.drop(columns=["target", "prediction"]) # dane aktualne

data_drift_report = Report([DataDriftPreset()]) # tworzenie raportu driftu danych

# analiza driftu
result = data_drift_report.run(current_data=current_data, reference_data=reference_data)

# zapis raportu do pliku HTML
result.save_html("data_drift_report.html")
```


3. Sprawdź, czy wystąpił drift w dystrybucji cech (feature drift); 

Na podstawie raportu można wywnioskować, że drift danych został wykryty. Spośród 5 analizowanych cech, aż 3 wykazują zmianę rozkładu, co stanowi 60% wszystkich kolumn. Oznacza to, że rozkład danych produkcyjnych różni się istotnie od rozkładu danych historycznych, na których model był trenowany. 

![Zrzut ekranu 2026-05-01 153108.png](Zrzuty%20ekranu/Zrzut%20ekranu%202026-05-01%20153108.png)



4. Wyświetl lub zapisz raport w formie interaktywnej (HTML) i zinterpretuj wyniki; 

Raport został zapisany w HTML. Wynika z niego, że drift został wykryty dla 3 z 5 cech, czyli dla 60% analizowanych kolumn. Drift wystąpił dla cech `feature_4`,`feature_1` oraz `feature_2`. Dla cech `feature_0` oraz `feature_3` drift nie został wykryty. Raport zawiera również szczegółowe informacje dla każdej cechy. Dla każdej z nich przedstawiono typ zmiennej, porównanie rozkładów danych w postaci histogramów, wynik testu statystycznego, wartość statystyki oraz informację o wykryciu lub brak driftu. Na podstawie histogramu można zauważyć, że dla części cech rozkłady danych produkcyjnych są wyraźnie przesunięte względem danych historycznych, co potwierdza wyniki testów statystycznych. W szczególności bardzo niskie wartości statystyki dla niektórych cech wskazują znaczące różnice między rozkładami. 


![Zrzut ekranu 2026-05-01 153342.png](Zrzuty%20ekranu/Zrzut%20ekranu%202026-05-01%20153342.png)

### Zadanie 3: Analiza jakości predykcji po wdrożeniu (Evidently AI) 

1. Za pomocą Evidently przeprowadź analizę jakości predykcji (np. dla klasyfikacji: accuracy, precision, recall; dla regresji: MSE, RMSE, MAE); 

Dodano predykcje również dla zbioru treningowego, aby było możliwe porównanie jakości modelu na danych historycznych i produkcyjnych. Zdefiniowno strukturę danych określająć kolumny zawierające wartości rzeczywiste oraz predykcje modelu. 

```python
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
```

2. Porównaj wyniki jakości modelu na zbiorze referencyjnym (historycznym) z wynikami na zbiorze produkcyjnym, gdzie mamy już zebrane prawdziwe etykiety (zakładamy, że część etykiet z produkcji jest już dostępna); 

Wygenerowano raport dotyczący jakości modelu zawierający metryki takie jak accuracy, precision, recall oraz macierz pomyłek. Dla zbioru referencyjnego model osiągnął maksymalne wartości wszystkich metryk, co oznacza idealne dopasowanie do danych treningowych. Dla zbioru produkcyjnego uzyskano znacznie niższe wyniki. Tak duża różnica pomiędzy wynikami wskazuje na wyraźnie pogorszenie jakości modelu po wdrożeniu.

![Zrzut ekranu 2026-05-01 161213.png](Zrzuty%20ekranu/Zrzut%20ekranu%202026-05-01%20161213.png)
![Zrzut ekranu 2026-05-01 161239.png](Zrzuty%20ekranu/Zrzut%20ekranu%202026-05-01%20161239.png)
![Zrzut ekranu 2026-05-01 161251.png](Zrzuty%20ekranu/Zrzut%20ekranu%202026-05-01%20161251.png)

3. Oceń, czy jakość spadła w sposób znaczący; 

Jakoś modelu spadła znacząco po wdrożeniu. Na zbiorze referencyjnym model osiągnął maksymalne wartości metryk. Natomiast na zbiorze produkcyjnym wartości spadły. Taki duży spadek metryk oznacza, że model przestał poprawnie klasyfikować dane produkcyjne i popełnia dużą liczbę błędów.


4. Przedstaw wnioski i sugerowane działania (np. retraining modelu, zebranie nowych danych, itp.); Jeśli zauważysz duże pogorszenie wyników, być może wystąpił concept drift i konieczne jest ponowne trenowanie modelu; Jeśli różnice są niewielkie – można uznać, że model nadal radzi sobie dobrze;

Jakość modelu na danych produkcyjnych uległa znaczącemu pogorszeniu. W połączeniu z wynikami analizy Data Drift, która wskazała istotne zmiany w rozkładzie cech, wskazuje to na problem z dopasowaniem modelu do nowych danych. Zaobserwowane pogorszenie jakości może świadczyć o zmianie zależności pomiędzy cechami wejściowymi a zmienną docelową. W efekcie model wytrenowany na danych historycznych nie jest w stanie poprawnie generalizować na nowych danych produkcyjnych.

Zaleca się ponowne trenowanie modelu z wykorzystaniem aktualnych danych produkcyjnych oraz rozszerzenie zbioru treningowego o nowe obserwacje. Wskazane jest wdrożenie regularnego monitoringu jakości modelu oraz driftu danych, aby możliwe było szybkie wykrywanie podobnych problemów w przyszłości. Warto również rozważyć zastosowanie bardziej odpornego modelu lub dodatkowego przetwarzania danych wejściowych w celu poprawy stabilności działania modelu.

## 3. Wnioski
* Wykorzystanie biblioteki Evidently AI pozwoliło w prosty sposób przeanalizować zmiany w danych oraz ocenić jakość modelu na nowych danych. 
* Przeprowadzona analiza pokazała jak istotne jest monitorowanie modeli po ich wdrożeniu. Mimo że model osiągnął doskonałe wyniki na danych treningowych, jego jakość na danych produkcyjnych znacząco spadła. Pokazuje, że sama wysoka skuteczność podczas trenowania nie gwarantuje poprawnego działania w rzeczywistym środowisku.
* Analiza Data Drift wykazała, że dla większości cech zmienił się rozkład danych. Oznacza to, że dane produkcyjne różnią się od tych na których model był trenowany. W efekcie model przestaje dobrze działać.
* Ćwiczenie pokazało proces monitorowania modelu uczenia maszynowego po jego wdrożeniu. Dzięki temu widać wyraźnie, że praca z modelem nie kończy się na etapie trenowania, tylko wymaga ciągłej kontroli w środowisku produkcyjnym. 
