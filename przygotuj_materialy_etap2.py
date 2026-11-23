"""Generowanie PDF z zachowanych wyników. Wymaga reportlab==4.4.9.

python przygotuj_materialy_etap2.py
Nie uruchamia ponownie eksperymentów i nie zmienia ich konfiguracji.
"""
from pathlib import Path
import csv
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Image
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors

BASE=Path(__file__).resolve().parent
OUT=BASE/'materialy'/'etap-2';OUT.mkdir(parents=True,exist_ok=True)
DATA=BASE/'wyniki'/'etap-2'
# Fonty muszą zawierać polskie znaki (dołączone do ReportLab Vera nie wystarczają).
candidates=[('C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/arialbd.ttf'),
 ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
 ('/System/Library/Fonts/Supplemental/Arial.ttf','/System/Library/Fonts/Supplemental/Arial Bold.ttf')]
selected=next(((a,b) for a,b in candidates if Path(a).exists() and Path(b).exists()),None)
if selected is None:raise RuntimeError('Zainstaluj Arial lub DejaVu Sans z polskimi znakami.')
for name,file in zip(['Doc','DocB'],selected):
    pdfmetrics.registerFont(TTFont(name,file))
pdfmetrics.registerFontFamily('Doc',normal='Doc',bold='DocB',italic='Doc')
S={
 't':ParagraphStyle('t',fontName='DocB',fontSize=16,leading=20,spaceAfter=8,textColor=colors.HexColor('#163C51')),
 'h':ParagraphStyle('h',fontName='DocB',fontSize=11,leading=15,spaceBefore=10,spaceAfter=5,keepWithNext=True),
 'p':ParagraphStyle('p',fontName='Doc',fontSize=9.4,leading=13.3,spaceAfter=6),
 'small':ParagraphStyle('small',fontName='Doc',fontSize=8,leading=11,spaceAfter=5),
}
def P(s,style='p'):return Paragraph(s,S[style])
def foot(c,d):
 c.setFont('Doc',8);c.drawString(45,24,'Rozpoznawanie wzorców - etap 2');c.drawRightString(550,24,str(d.page))
def build(name,story):
 SimpleDocTemplate(str(OUT/name),pagesize=(595.28,841.89),leftMargin=45,rightMargin=45,topMargin=36,bottomMargin=40).build(story,onFirstPage=foot,onLaterPages=foot)

with (DATA/'podsumowanie.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
def get(s,k,m):return next(r for r in rows if (r['scenario'],r['k'],r['method'])==(s,str(k),m))
def fmt(r,key,percent=False):
 factor=100 if percent else 1
 return f"{float(r[key+'_mean'])*factor:.1f} ± {float(r[key+'_sd'])*factor:.1f}%" if percent else f"{float(r[key+'_mean']):.3f} ± {float(r[key+'_sd']):.3f}"
story=[P('Notatka z postępów - etap 2','t'),P('Piotr Anweiler, Roman Huriev • 23 listopada 2026','small'),
 P('Lokalne anomalie i maskowanie odstających obiektów w LOF','h'),
 P('Wykonano działającą procedurę LOF i porównanie z rankingiem odległości do k-tego sąsiada (kNN-distance). Uruchomiono 2 scenariusze × 5 ziaren × 5 wartości k × 2 metody, czyli 100 ocen. Wyniki są rozwojowe; ziarna końcowe 100-119 nie zostały użyte.'),
 P('1. Dane, protokół i konfiguracja','h'),
 P('<b>Adaptacja:</b> 400 punktów N((-3;0),0,8²I), 100 punktów N((3;0),0,2²I), anomalie (0;3) i (3;0,8). <b>Maskowanie:</b> 400 punktów N((0;0),0,55²I) i 30 anomalii N((4;0),0,08²I). Obie osie są niezależne. Dla obu scenariuszy k={5,10,20,40,80}, ziarna 0-4, odległość euklidesowa, bez skalowania (zgodne jednostki osi). Etykiety wykorzystano tylko do oceny i diagnostyki; nie jest to predykcja nowych obserwacji.'),
 P('AP ocenia ranking, grupując remisy ocen na progach. Recall@20 = liczba anomalii w top 20 / liczba anomalii. Większy wynik oznacza większą nietypowość w obu metodach. Remisy rankingu rozstrzyga numer punktu. Raportujemy średnią i próbne odchylenie standardowe (ddof=1), nie przedział ufności.'),
 P('2. Kontrola matematyki i kodu','h'),
 P('W oblicz_lof: D to odległości bez punktu własnego; k_distance wyznacza granicę sąsiedztwa; np.maximum(D[i,js], k_distance[js]) realizuje reach-dist; lrd to odwrotność średniej reach-dist; średnia lrd sąsiadów / lrd punktu daje LOF. Dla 0,1,3,10 i k=2: reach(P,C)=7, reach(P,B)=9, lrd(P)=1/8, LOF(P)=44/15=2,933333. Sprawdzono ręczne wartości i niezależną implementację pętlową, remisy oraz jednolite skalowanie i przesunięcie. Wszystkie 50 uruchomień LOF zgadza się ze scikit-learn w tolerancji 10⁻⁷. AP sprawdzono ręcznie (5/6) i z average_precision_score. Identyczne punkty są jawnie odrzucane.'),
 P('3. Wybrane wyniki (średnia ± odchylenie standardowe)','h')]
tab=[['Scenariusz','k','Metoda','AP','Recall@20']]
for scenario,k in [('adaptacja',20),('maskowanie',10),('maskowanie',20),('maskowanie',40)]:
 for method in ['LOF','kNN-distance']:
  r=get(scenario,k,method);tab.append([scenario,str(k),method,fmt(r,'AP'),fmt(r,'recall20',True)])
t=Table([[P(v,'small') for v in row] for row in tab],colWidths=[95,27,96,131,156])
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EFF2')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,0),(-1,0),.6,colors.grey)]))
story += [t,P('Przy 30 anomaliach maksymalny recall@20 wynosi 66,7%. Przy 2 anomaliach top 20 wymusza co najmniej 18 fałszywych wskazań; w adaptacji analizujemy też AP i rangi.','small'),PageBreak(),
 P('4. Przewidywania i interpretacja wyników','h'),
 P('Przed uruchomieniem zapisano przewidywanie: przy 30 anomaliach k=10 pozwoli porównywać punkty wewnątrz grupy, a k=40 włączy sąsiadów spoza niej. Potwierdza to diagnostyka: udział anomalii w sąsiedztwie anomalii wynosi 100% dla k=5,10,20, 72,5% dla k=40 i 36,25% dla k=80. Średnia z median LOF anomalii rośnie z 1,075 (k=10) do 2,076 (k=40). Recall@20 LOF wzrasta z 8,0% do 52,7%.'),
 P('Zależność nie jest monotoniczna: AP LOF spada z 0,100 dla k=10 do 0,053 dla k=20. Przy k=20 grupa tworzy bardziej jednorodne sąsiedztwo, a średnia z median LOF jest bliska 1 (1,001). W top 20 dominują wtedy skrajne punkty tła. Nie usuwano ich jako błędnych obserwacji. Przy k=40 ranking odległości ma AP=1 i przewyższa LOF; k-ty sąsiad anomalii leży już poza zwartą grupą. Dla k=80 obie metody mają AP=1 w tych pięciu losowaniach. Nie wynika z tego uniwersalna przewaga którejkolwiek metody.'),
 P('W adaptacji przy k=20 punkt (3;0,8), odstający od gęstej grupy, zajmuje rangi 2-5 według LOF i 44-64 według odległości. LOF wykrywa oba wyróżnione punkty w top 20 w pięciu losowaniach; metoda odniesienia tylko jeden. Dla k=80 średni recall LOF spada do 80%: dwa z pięciu losowań pomijają jeden punkt. Pokazuje to również ograniczenia zbyt szerokiego sąsiedztwa.'),
 P('5. Różnice względem publikacji, błędy i ograniczenia','h'),
 P('Adaptujemy ideę rysunku 1 oraz definicje z sekcji 4 publikacji [1]. Nie odtwarzamy dokładnego DS1 ani wyników liczbowych autorów: zmieniono rozkłady, współrzędne i ocenę. Nasz punkt odniesienia kNN-distance różni się od DB(pct,dmin) z motywacji artykułu. Dane są dwuwymiarowe i syntetyczne; cała oddalona grupa otrzymuje etykietę anomalii z założenia. Pięć ziaren nie wystarcza do ogólnych wniosków. Macierz odległości wymaga O(n²) pamięci; nie badano duplikatów ani danych rzeczywistych.'),
 P('Zmiana względem prezentacji etapu 1: wyniki porównawcze raportujemy konsekwentnie dla recall@20, zgodnie z planem badania końcowego. Starego recall@30 nie usunięto. Dla seed=42 nowy recall@20 wynosi 10% (k=10) i 50% (k=40), wobec historycznych 23,3% i 83,3% dla top 30. To inny budżet wskazań, nie poprawa ani pogorszenie tej samej miary.'),
 P('6. Protokół przed etapem 3 i wkład autorów','h'),
 P('Dalszy zakres: m={5,15,30,60}, k={5,10,20,40,80}, środek grupy (4;0) i kontrolnie (2;0), odchylenie 0,08, to samo tło 400 punktów. Każda konfiguracja na 20 ziarnach 100-119, obie metody, AP i recall@20. Przed końcową oceną zakres wymaga uzgodnienia; nie wybieramy najlepszego k na ziarnach końcowych. Po etapie 1 zespół nie otrzymał uwag. Wkład Piotra Anweilera i Romana Hurieva jest równy (50% / 50%) zgodnie z deklaracją zespołu. Oboje muszą samodzielnie sprawdzić i rozumieć kod oraz wnioski.'),
 P('OpenAI Codex wspierał implementację, weryfikację, uruchomienie obliczeń, tworzenie wykresów i redakcję notatki. Osobny dokument zawiera informację 2A do potwierdzenia przez autorów. Zachowano dane, konfigurację, oceny punktów, wyniki pośrednie i instrukcję. Prezentacja zostanie przygotowana osobno.'),
 P('[1] Breunig i in. (2000), LOF: Identifying Density-Based Local Outliers, SIGMOD, s. 93-104. DOI: 10.1145/342009.335388. Środowisko: Python 3.12.14, NumPy 2.3.5, Matplotlib 3.10.7, scikit-learn 1.7.2, SciPy 1.18.1. Dokładne konfiguracje i wyniki: wyniki/etap-2.','small')]
build('Notatka_postepy_etap2.pdf',story)

ai=[P('Informacja o wykorzystaniu narzędzi AI','t'),P('Wariant 1 - korzystano z AI w zakresie wymagającym ujawnienia','h'),
 P('Treść według zakresu formularza 2A. Projekt: „Lokalne anomalie i maskowanie odstających obiektów w LOF”, etap 2 - wstępne wyniki. Autorzy: Piotr Anweiler i Roman Huriev. Data przygotowania: 23 listopada 2026.'),
 P('Nazwa narzędzia','h'),P('OpenAI Codex.'),
 P('Cel i zakres wykorzystania','h'),P('Wsparcie implementacji i analizy kodu Python/NumPy, przygotowania niezależnych sprawdzeń, uruchomienia eksperymentów, obliczenia metryk, generowania wykresów oraz redakcji dokumentacji i wstępnych objaśnień wyników.'),
 P('Elementy przygotowane lub zmienione z wykorzystaniem AI','h'),P('Skrypt etap2.py, skrypt generujący dokumenty, konfiguracje badań, automatyczne kontrole zgodności, tabele wyników, wykresy, instrukcja uruchomienia, notatka z postępów i projekt protokołu etapu 3. Kod obliczający LOF z etapu 1 również przygotowano ze wsparciem Codex.'),
 P('Weryfikacja','h'),P('Automatycznie sprawdzono mały przykład ręczny i pętlowy, zgodność LOF ze scikit-learn oraz AP z implementacją biblioteczną. Te kontrole nie zastępują osobistego sprawdzenia materiału przez autorów.'),
 P('Oświadczenie do potwierdzenia przez każdego autora','h'),P('Po własnym sprawdzeniu autor potwierdza następujące oświadczenie z wzoru 2A: „Wyniki uzyskane przy użyciu AI zostały przeze mnie sprawdzone, a za ostateczną treść i poprawność przygotowanego materiału ponoszę odpowiedzialność.”'),
 Spacer(1,22),P('Piotr Anweiler - data i potwierdzenie: ................................................'),Spacer(1,15),P('Roman Huriev - data i potwierdzenie: ................................................'),Spacer(1,15),P('Wariant 2 (niekorzystanie z AI) nie dotyczy tego materiału.','small')]
build('Informacja_AI_2A_etap2.pdf',ai)

figures=[('adaptacja_seed0_k10.png','Adaptacja publikacji: obie metody, k=10'),
 ('adaptacja_seed0_k40.png','Adaptacja publikacji: obie metody, k=40'),
 ('adaptacja_metryki.png','Adaptacja publikacji: wyniki z 5 ziaren'),
 ('maskowanie_metryki.png','Maskowanie: wyniki z 5 ziaren'),
 ('maskowanie_seed0_k10.png','Maskowanie przy k=10'),('maskowanie_seed0_k40.png','Maskowanie przy k=40'),
 ('mechanizm_maskowania.png','Dlaczego zmienia się wykrywalność grupy')]
figstory=[]
for i,(file,title) in enumerate(figures):
 if i:figstory.append(PageBreak())
 figstory.append(P(title,'t'))
 if 'metryki' in file:caption='Punkty: średnie z ziaren 0-4. Wąsy: próbne odchylenie standardowe. Wyniki rozwojowe, bez ziaren końcowych.'
 elif 'mechanizm' in file:caption='Udział anomalii w sąsiedztwie anomalii, uśredniony po punktach i pięciu ziarnach. Przy k=40: 29/40, przy k=80: 29/80.'
 else:caption='Seed=0. Kolory oznaczają etykiety generatora, a czarne obwódki wskazania top 20 danej metody. To wyniki tego samego zbioru dla obu metod.'
 figstory.append(P(caption));im=Image(str(DATA/'wykresy'/file));im.drawHeight=im.imageHeight*505/im.imageWidth;im.drawWidth=505;figstory.append(Spacer(1,16));figstory.append(im)
build('Wykresy_etap2.pdf',figstory)
print(OUT)
