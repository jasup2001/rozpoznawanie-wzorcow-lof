# Etap 2 - uruchomienie i interpretacja

Autorzy: Piotr Anweiler i Roman Huriev. Zgodnie z deklaracją zespołu wkład jest równy (50% / 50%). Prowadzący nie zgłosił uwag do etapu 1. Brak uwag nie zastępuje formalnego uzgodnienia zakresu adaptacji.

## Uruchomienie

Python 3.12, CPU. W katalogu repozytorium, PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-etap2.txt
.venv\Scripts\python.exe etap2.py --check-only
.venv\Scripts\python.exe etap2.py
```

Linux/macOS: odpowiednio `python3 -m venv .venv` i `.venv/bin/python`.

Wszystkie wyniki zapisują się domyślnie w `wyniki/etap-2`. Aby ponowić obliczenia bez nadpisania zachowanego uruchomienia:

```powershell
.venv\Scripts\python.exe etap2.py --out wyniki_lokalne/etap-2
```

Biblioteka scikit-learn służy do kontroli wyników. Badany LOF pochodzi z własnej implementacji NumPy w `eksperyment_lof.py`. Metoda odniesienia to odległość do k-tego sąsiada, nie drugi LOF i nie dokładny DB(pct,dmin) z publikacji.

Do odtworzenia PDF-ów z zachowanych wyników zainstaluj dodatkowo `requirements-materialy-etap2.txt` i uruchom `python przygotuj_materialy_etap2.py`. Potrzebny jest font Arial lub DejaVu Sans. Wykresy PNG powstają przy wykonaniu eksperymentu, a skrypt dokumentów jedynie włącza je do PDF. W `materialy/etap-2/kontrola_powtarzalnosci.json` zapisano kontrolę zgodności siedmiu plików CSV z drugim pełnym uruchomieniem.

## Zawartość wyników

- `podsumowanie.csv`: średnie i odchylenia standardowe z pięciu ziaren, osobno dla każdej metody, k i scenariusza.
- `metryki_powtorzenia.csv`: 100 wierszy, po jednym wyniku dla scenariusza, ziarna, k i metody.
- `surowe/*.npz`: dokładne współrzędne i etykiety dziesięciu zbiorów. Odczyt: `np.load(plik)['X']` i `['y']`.
- `surowe/oceny_punktow.csv`: wszystkie wyniki, pozycje w rankingu i wskazania top 20.
- `surowe/obliczenia_lof.csv`: k-distance, lista sąsiadów, średnia reach-dist, lrd, średnia lrd sąsiadów, LOF i skład sąsiedztwa.
- `rangi_anomalii_adaptacja.csv`: pozycje obu wyróżnionych punktów w adaptacji.
- `mechanizm_maskowania.csv`: udział anomalii w sąsiedztwie anomalii.
- `porownanie_z_etapem1.csv`: stara próba seed=42, przeliczona dla recall@20, z historycznym recall@30.
- `konfiguracja.json`: generator, parametry, przewidywania przed obliczeniami i reguły oceny.
- `weryfikacja.json`: ręczne i niezależne sprawdzenia.
- `srodowisko.json`: wersje, czas, platforma i skrót kodu uruchomienia.
- `manifest_sha256.json`: kontrolne skróty plików tego uruchomienia.
- `wykresy/`: dane i wskazania obu metod, przebieg metryk, mechanizm maskowania.

## Matematyka i kod

W funkcji `oblicz_lof`:

1. `D` - odległości euklidesowe. Przekątna równa nieskończoności wyklucza punkt własny.
2. `k_distance` - odległość do k-tego sąsiada, indeks `k-1`.
3. `sasiedzi` - wszystkie punkty nie dalej niż k-distance. Remisy mogą powiększyć sąsiedztwo.
4. `np.maximum(D[i, js], k_distance[js])` - reach-dist(p,o). Ważne: k-distance należy do sąsiada o.
5. `srednia_reach` i `lrd = 1 / srednia_reach` - średnia reach-dist i jej odwrotność.
6. `srednia_lrd_sasiadow / lrd` - wynik LOF.

Przykład A=0, B=1, C=3, P=10, k=2: reach(P,C)=7, reach(P,B)=9, lrd(P)=1/8. Gęstości C i B wynoszą 2/5 i 1/3. LOF(P)=((2/5+1/3)/2)/(1/8)=44/15=2.933333. Funkcja `verify` sprawdza te liczby, niezależny rachunek pętlowy, remisy, odporność na jednolite skalowanie i przesunięcie oraz zgodność ze scikit-learn na danych bez remisów.

AP liczymy jako sumę precision na kolejnych progach ważoną przyrostem recall. Remisy ocen są grupowane. Wynik jest kontrolowany przez `average_precision_score`. Recall@20 = liczba anomalii w top 20 / liczba wszystkich anomalii. Precision@20 = liczba anomalii w top 20 / 20. Przy 30 anomaliach maksimum recall@20 to 2/3. Przy dwóch anomaliach wybór top 20 wymusza co najmniej 18 fałszywych wskazań, dlatego w adaptacji szczególnie ważne są AP i rangi obu punktów.

## Co wykazał etap 2

W adaptacji przy k=20 LOF umieszcza punkt (3; 0,8) na pozycjach 2-5, a metoda odległościowa na pozycjach 44-64. Przy 30 anomaliach i k<=20 wszyscy sąsiedzi anomalii należą do tej grupy. Dla k=40 udział spada do 29/40=72,5%, a dla k=80 do 29/80=36,25%.

W maskowaniu LOF ma średnie AP: 0,100 dla k=10, 0,053 dla k=20 i 0,730 dla k=40. Zwiększanie k nie poprawia wyników monotonicznie. Przy k=40 prostszy ranking odległości osiąga AP=1 i wypada lepiej od LOF. Przy k=80 obie metody osiągają AP=1 w tych pięciu losowaniach. Nie jest to dowód ogólnej przewagi ani dobór najlepszego k do końcowego badania.

Wykresy mają etykiety generatora jako kolory i wskazania top 20 jako obwódki. Kolor nie jest predykcją modelu. Nie usuwamy skrajnych punktów tła: ich wysokie wyniki są częścią analizy błędów.

## Różnice i ograniczenia

Własne rozkłady normalne i współrzędne zastępują dokładny DS1. Odtwarzamy ideę rysunku 1, nie wartości z tabel autorów ani całą publikację. Ranking kNN-distance różni się od DB(pct,dmin) używanego w motywacji artykułu. Pięć ziaren 0-4 służy rozwojowi, a nie ocenie końcowej. Odchylenie standardowe obliczamy z poprawką ddof=1; nie jest przedziałem ufności. Etykiety syntetyczne mogą uznawać całą poprawną geometrycznie grupę za anomalie. Nie ma zbioru uczącego/testowego: to detekcja wewnątrz zbioru, nie predykcja nowych danych. Etykiet nie przekazujemy do LOF, nie dobieramy skal na podstawie etykiet. Zwykła macierz odległości wymaga O(n²) pamięci. Identyczne punkty są jawnie odrzucane.

## Protokół dalszego badania

Etap 3: m={5,15,30,60}, k={5,10,20,40,80}, środek grupy anomalii (4;0), kontrolnie (2;0), odchylenie 0,08. Tło 400 punktów N((0;0),0,55²I). Dwie metody i ten sam budżet 20. Każda konfiguracja na ziarnach 100-119. Te ziarna nie zostały użyte w etapie 2. Analiza pełnej siatki, bez wybierania wyłącznie najlepszych wyników. Istotne zmiany wymagają uzgodnienia z prowadzącym.

## Źródła i użyte biblioteki

- Breunig i in. (2000), *LOF: Identifying Density-Based Local Outliers*, sekcje 3-4 i 6. DOI: https://doi.org/10.1145/342009.335388. Definicje i scenariusz źródłowy. Kod autorów nie jest kopiowany.
- NumPy 2.3.5 (BSD-3-Clause) - generowanie danych i obliczenia.
- Matplotlib 3.10.7 (licencja Matplotlib oparta na PSF) - wykresy.
- scikit-learn 1.7.2 (BSD-3-Clause) - niezależna kontrola LOF i AP.
- SciPy 1.18.1 (BSD-3-Clause) - zależność scikit-learn.
- Dokumentacja: https://scikit-learn.org/1.7/modules/generated/sklearn.neighbors.LocalOutlierFactor.html oraz https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html.

Materiały i kod powstały ze wsparciem OpenAI Codex. Autorzy odpowiadają za własne sprawdzenie, rozumienie i interpretację. Notatka oraz informacja AI są w `materialy/etap-2`. Prezentacja etapu 2 nie została przygotowana na tym etapie prac.
