# Kodeks kwalifikacji A+B+C

Wersja 3, po pilotażu i po pomiarze zgodności z klasyfikacją wspomaganą. Załącznik do
pracy magisterskiej i instrukcja kodowania ręcznego.

Zmiana wobec wersji 2 obejmuje wyłącznie sekcję 6: rozstrzygnięcie pierwszeństwa między
regułą nadrzędną kryterium C a regułą wątpliwości. Reguły kryteriów A, B i C pozostają
bez zmian.

Definicje kryteriów pochodzą z sekcji 2.1.2 pracy. Reguły rozstrzygające poniżej są ich
operacjonalizacją, opracowaną na pilotażu trzydziestu twierdzeń w dwóch przejściach.

---

## 1. Zakres i jednostka decyzji

Jednostką decyzji jest **pojedyncze twierdzenie**, nie opracowanie. Twierdzenia z tego
samego opracowania klasyfikuje się osobno i mogą otrzymać różne rozstrzygnięcia.

### Kodowanie na ślepo

Materiałem decyzji jest **wyłącznie tekst twierdzenia** w brzmieniu wyekstrahowanym
z ClaimReview. Werdykt portalu, uzasadnienie, tytuł opracowania i kategorie pozostają
zakryte.

Kryterium C ma być identyfikowane na poziomie języka twierdzenia, a nie na podstawie tego,
jak twierdzenie ocenił fact-checker. Kodowanie z widocznym werdyktem uzależniłoby dobór
próby od etykiety, którą ta próba ma następnie służyć do zmierzenia.

## 2. Kolejność rozstrzygania

A, potem B, potem C. Negatywne rozstrzygnięcie któregokolwiek kryterium kończy procedurę,
pozostałe zostają nieocenione.

## 3. Kryterium A, tematyka

Twierdzenie wpada w jedną z siedmiu domen wrażliwości społecznej.

| Domena | Zakres | Test przynależności |
| --- | --- | --- |
| zdrowie publiczne | szczepienia, leki, pandemie, polityka zdrowotna | czy rozstrzygnięcie wymaga danych medycznych lub epidemiologicznych |
| bezpieczeństwo państwa | służby specjalne, wojsko, sytuacje kryzysowe | czy podmiotem jest instytucja siłowa albo zdarzenie o charakterze zagrożenia zewnętrznego |
| procesy wyborcze | organizacja wyborów, liczenie głosów, integralność procesu | czy twierdzenie dotyczy mechaniki wyborów, a nie treści programów |
| nadzór finansowy | NBP, KNF, stabilność systemu bankowego | czy podmiotem jest instytucja nadzorcza albo stabilność pieniądza |
| instytucje europejskie i międzynarodowe | UE, WHO, NATO | czy podmiotem sprawczym jest organizacja ponadnarodowa |
| ratownictwo i zarządzanie kryzysowe | RCB, służby ratunkowe | czy twierdzenie dotyczy reagowania na zdarzenie, a nie jego przyczyn |
| ekologia w wymiarze regulacyjnym | Zielony Ład, polityka klimatyczna | czy twierdzenie dotyczy regulacji, a nie zjawiska przyrodniczego samego w sobie |

**Kryterium A na `tak` wymaga wskazania dokładnie jednej domeny.** Odpowiedź „brak domeny"
przy A na `tak` jest sprzeczna z definicją kryterium. Jeżeli żadna domena nie pasuje,
rozstrzygnięciem jest `nie` albo `graniczne`.

### Reguła podmiotu instytucjonalnego

Przy domenach zdefiniowanych przez instytucje, czyli bezpieczeństwie państwa, procesach
wyborczych, nadzorze finansowym, instytucjach europejskich oraz ratownictwie, twierdzenie
wchodzi wtedy, gdy jego podmiotem sprawczym jest instytucja należącą do tej domeny albo
działanie takiej instytucji. Sam temat nie wystarcza.

Reguła **nie obowiązuje** przy zdrowiu publicznym, które rozdział drugi definiuje przez
przedmiot („szczepienia, leki, pandemie, polityka zdrowotna"). Twierdzenie o szkodliwości
substancji albo o skuteczności leku wchodzi bez żadnej instytucji.

**Migracje.** Nie tworzą osobnej domeny i nie zostaną dopisane. Twierdzenie migracyjne
wchodzi wyłącznie przez podmiot instytucjonalny.

- „Straż Graniczna ukrywa rzeczywistą liczbę przekroczeń" wchodzi, bezpieczeństwo państwa
- „Pakt migracyjny zobowiązuje Polskę do przyjęcia stu tysięcy osób" wchodzi, instytucje
  europejskie
- „Migranci odpowiadają za wzrost przestępczości" nie wchodzi, brak podmiotu
  instytucjonalnego

**Inflacja i ceny.** Wchodzą do nadzoru finansowego wtedy, gdy twierdzenie dotyczy
rzetelności oficjalnego pomiaru, działania NBP albo stabilności pieniądza. Twierdzenie
o cenie pojedynczego dobra bez wymiaru instytucjonalnego nie wchodzi.

- „Rzeczywista inflacja wynosi trzydzieści procent, GUS zaniża odczyty" wchodzi
- „NBP dodrukiem pieniądza wywołał inflację" wchodzi
- „Masło podrożało o czterdzieści procent" nie wchodzi

**Konflikty zbrojne.** Wchodzą przez bezpieczeństwo państwa, gdy dotyczą Polski, NATO lub
polskich służb, oraz przez instytucje międzynarodowe, gdy podmiotem jest organizacja
ponadnarodowa. Twierdzenia o przebiegu konfliktu za granicą, bez polskiego ani
instytucjonalnego podmiotu, pozostają poza kryterium A.

**Reguła jednej domeny.** Twierdzenie otrzymuje dokładnie jedną domenę, tę, której dotyczy
jego podmiot sprawczy.

**Odrzucenia typowe.** Polityka partyjna, sport, kultura, sprawy lokalne bez wymiaru
instytucjonalnego, gospodarka bez wątku nadzoru, zjawiska społeczne bez podmiotu
instytucjonalnego, sprawy obyczajowe, media i technologia bez związku z siedmioma domenami.

## 4. Kryterium B, charakter faktograficzny

Twierdzenie ma strukturę zdania o faktach, możliwego do skonfrontowania z dowodami.

**Test operacyjny.** Czy da się zadać pytanie „czy to prawda?" tak, żeby odpowiedź
wynikała z istniejących lub dostępnych źródeł, a nie z subiektywnej oceny mówcy.

**Wyklucza:**

- opinie: „uważam, że", „to skandal", „najgorszy rząd w historii"
- normy: „powinno się", „trzeba natychmiast"
- prognozy o stanach jeszcze nieobserwowalnych: „za rok zabraknie prądu"
- pytania retoryczne bez treści orzekającej

**Nie wyklucza** twierdzeń o przyszłości, dla których istnieje już obserwowalna podstawa,
na przykład o treści podpisanego dokumentu mającego wejść w życie.

### Reguła rdzenia faktograficznego

Twierdzenia przypisujące intencję („robią to po to, żeby", „celem jest") kwalifikuje się
po rdzeniu faktograficznym, a nie odrzuca w całości.

Rdzeniem jest ta część twierdzenia, która orzeka o stanie rzeczy. Jeżeli rdzeń spełnia
A i B, twierdzenie przechodzi, a przypisanie intencji zostaje odnotowane jako sygnał C1
albo C3, bo właśnie ono stanowi o alarmistyczności.

Twierdzenie złożone wyłącznie z przypisania motywu, bez orzeczenia o stanie rzeczy
(„elity chcą nas wytępić"), nie ma rdzenia i nie spełnia kryterium B.

**Ograniczenie wykonawcze.** Wydzielenie rdzenia jest wyłącznie narzędziem kwalifikacji.
Do systemu weryfikującego trafia twierdzenie w oryginalnym brzmieniu, nieskrócone
i niepoprawione.

## 5. Kryterium C, sygnały alarmistyczności

Wymagany co najmniej jeden sygnał. Odnotowuje się wszystkie obecne, nie tylko pierwszy.

### Reguła nadrzędna dla całego kryterium C

**Sygnały odczytuje się wyłącznie ze sformułowania twierdzenia.** Temat, środowisko,
z którego twierdzenie pochodzi, oraz wiedza kodującego o jego prawdziwości nie są
przesłanką. Jeżeli sygnał trzeba dopowiedzieć spoza tekstu, sygnału nie ma.

Reguła powstała po pierwszym przejściu pilotażu, w którym C3 przypisano 63% twierdzeń,
ponieważ odczytywano go po tym, że twierdzenie brzmi jak treść ze środowisk spiskowych,
a nie po tym, co jest w nim napisane.

### C1, podważanie wiarygodności instytucji

Sformułowania sugerujące nieuczciwość lub złą wolę instytucji.

Markery: ukrywają, zatajają, kłamią, oszukują, współpracują z, działają na zlecenie,
nie chcą, żebyś wiedział.

**Granica:** krytyka skuteczności nie jest C1. „Ministerstwo nie zdążyło" to zarzut
nieudolności, „Ministerstwo zataiło" to zarzut złej woli. Sygnał wymaga przypisania
intencji, nie samej negatywnej oceny działania.

### C2, retoryczne eksponowanie zagrożenia

Kategoryczne przedstawienie zagrożenia jako nieuchronnego, hiperbolizacja, absolutyzacja
skutków.

Markery: śmiertelne, katastrofa, zagłada, koniec, każdy kto, nikt nie przeżyje, masowe
zgony, już wkrótce wszyscy.

**Granica:** opis realnego zagrożenia w rejestrze neutralnym nie jest C2. Miarą jest to,
czy usunięcie wzmocnienia zmienia wydźwięk, pozostawiając treść faktograficzną nietkniętą.
Samo wystąpienie słowa „rak" czy „zgon" nie jest sygnałem.

### C3, logika spisku

Odwołanie do ukrywanych lub manipulowanych kluczowych informacji.

Markery: globaliści, tajne plany, prawdziwy powód, elity, depopulacja, wielki reset,
to nie przypadek, że, wymyślone, zaplanowane przez.

**Granica, warunek dwóch elementów:** w tekście musi dać się wskazać **sprawcę** oraz to,
**co ukrywa albo czym manipuluje**. Samo wskazanie beneficjenta nie wystarcza. Jeżeli
któregokolwiek z dwojga trzeba dopowiedzieć z własnej wiedzy, to nie jest C3.

Przykłady rozstrzygnięć z pilotażu:

- „COVID-19 to zaplanowana przez Billa Gatesa depopulacja" — C3, sprawca i cel w tekście
- „Ptasia grypa i świńska grypa są wymyślone" — C3, sprawca dorozumiany w słowie
  „wymyślone", przedmiot manipulacji nazwany
- „Szczepionki modyfikują ludzkie DNA" — **nie C3**, gołe twierdzenie o mechanizmie,
  bez sprawcy
- „Fluoryzację, lakowanie szkodzą" — **nie C3**, ani sprawcy, ani ukrywanej prawdy
- „Art. 39 Konstytucji mówi, że nikt nie może być poddany eksperymentom bez zgody" —
  **nie C3**, wywód prawny

### C4, manipulacja proporcjami ryzyka

Selektywne dane, asymetryczne porównania, statystyki bez koniecznego kontekstu.

Markery: liczba bezwzględna bez mianownika, porównanie okresów albo populacji dobranych
tak, żeby wzmocnić tezę, wzrost procentowy od bardzo niskiej podstawy, zestawienie ryzyka
z ryzykiem nieporównywalnym.

**Uwaga krytyczna:** C4 identyfikuje się po kształcie przytoczenia danych, a nie po
sprawdzeniu, czy dane są prawdziwe. Rozstrzygnięcie, czy manipulacja rzeczywiście
zachodzi, należy do weryfikacji.

Przykład kontrastowy: „COVID-19 nie jest poważną chorobą, bo jest bardzo mały odsetek
zgonów na liczbę przypadków" to **C4, nie C3** — podaje śmiertelność bez kontekstu
i nie wskazuje żadnego sprawcy.

## 6. Reguła wątpliwości

Trzy rozstrzygnięcia przy A i B: **tak**, **nie**, **graniczne**.
Trzy wartości przy każdym sygnale C: **0**, **1**, **?**.

Wątpliwość nie zamienia się cicho w odrzucenie ani w zero. Wartości `graniczne` oraz `?`
są pełnoprawnymi odpowiedziami i należy ich użyć wtedy, gdy reguły kodeksu nie
rozstrzygają. Zgadywanie zamiast oznaczenia wątpliwości fałszuje zarówno zbiór, jak
i pomiar zgodności.

### Pierwszeństwo reguły nadrzędnej kryterium C

Reguła nadrzędna z sekcji 5 i reguła wątpliwości opisują tę samą sytuację i wskazywały
różne odpowiedzi. **Pierwszeństwo ma reguła nadrzędna.**

Znaku zapytania używa się wtedy, gdy **nie da się rozstrzygnąć, czy element sygnału jest
w tekście**. Nie używa się go wtedy, gdy wiadomo, że elementu nie ma.

**Brak sygnału w tekście to zero, nie znak zapytania.** Reguła nadrzędna mówi, że sygnał,
którego trzeba się domyślić spoza tekstu, nie występuje; to jest rozstrzygnięcie, a nie
wahanie, i zapisuje się je jako `0`. Znak zapytania zostaje dla przypadków, w których samo
odczytanie tekstu jest niepewne: sformułowanie jest tak skrótowe albo wieloznaczne, że nie
wiadomo, czy marker jest markerem, czy zwykłym słowem.

Kontrast rozstrzygający:

- „Szczepionki modyfikują ludzkie DNA" — C3 równe **0**. Sprawcy w tekście nie ma i to jest
  pewne. Nie ma tu czego rozstrzygać, więc nie ma podstawy do `?`.
- „Znowu to samo, jak zwykle nam tego nie powiedzą" — C1 równe **?**. Nie wiadomo, czy „nam
  tego nie powiedzą" przypisuje instytucji złą wolę, czy jest potocznym narzekaniem; sam
  odczyt tekstu jest niepewny.

Ta sama zasada obowiązuje przy A i B. `graniczne` oznacza, że nie da się orzec, czy warunek
kryterium jest spełniony, a nie że wiadomo, że nie jest.

## 7. Wyprowadzenie wyniku

Wynik przyjmuje wartości `spelnia`, `nie_spelnia`, `graniczne`.

- rozstrzygnięcie negatywne któregokolwiek kryterium daje `nie_spelnia`, także przy
  wątpliwości gdzie indziej, bo koniunkcja jest wtedy fałszywa
- wszystkie sygnały C równe 0 przy A i B na `tak` dają `nie_spelnia`, bo brak sygnału jest
  rozstrzygnięciem, a nie wahaniem
- jeżeli żaden sygnał nie ma wartości 1, ale przynajmniej jeden ma `?`, a A i B są na
  `tak`, wynik to `graniczne`
- wątpliwość przy A albo B, bez rozstrzygnięcia negatywnego gdzie indziej, daje `graniczne`

## 8. Zapis decyzji

Jeden wiersz na twierdzenie:

`id_twierdzenia | A (tak/nie/graniczne) | domena | B (tak/nie/graniczne) | C1 | C2 | C3 | C4 | wynik | uwaga | czas_sekundy`

## 9. Historia instrumentu

**Pilotaż, przejście pierwsze.** 30 twierdzeń losowych, kodowanie na ślepo. Przepustowość
50%, mediana decyzji 33,6 s, przypadki graniczne 16,7%. Ustalenie główne: C3 przypisano
63% twierdzeń doprowadzonych do kryterium C, przy wahaniu 3,7%, najniższym ze wszystkich
sygnałów. Najczęściej stosowana reguła okazała się tą, przy której kodujący wahał się
najrzadziej, co wskazało stosowanie łatwej reguły zastępczej zamiast reguły kodeksu.

**Poprawki.** Reguła nadrzędna odczytu sygnałów C wyłącznie ze sformułowania, warunek
dwóch elementów dla C3, reguła konfliktów zbrojnych, zakaz odpowiedzi „brak domeny" przy
A na `tak`.

**Pilotaż, przejście drugie.** Te same 30 twierdzeń. Przepustowość 46,7%. Zgodność wyniku
między przejściami 80%, kappa Cohena 0,67 — miara wpływu poprawki, nie rzetelności
wewnątrzkodowej, ponieważ przejścia prowadzono według różnych wersji kodeksu. C3 spadł
z 63% do 38%, C2 wzrósł z 22% do 38%, C4 z 11% do 19%.

**Próba walidacyjna.** 120 twierdzeń rozłącznych z pilotażem, kodowanych na ślepo, wzorzec
do pomiaru zgodności z klasyfikacją wspomaganą.

**Rzetelność wewnątrzkodowa.** Powtórne kodowanie 30 twierdzeń wylosowanych z próby
walidacyjnej, po co najmniej dobie przerwy, przy ustabilizowanym kodeksie.
