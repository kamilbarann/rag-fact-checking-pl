# Klasyfikacja twierdzeń według kryterium A+B+C, wersja 1

Reguły decyzyjne dla klasyfikacji wspomaganej z sekcji 8 kodeksu kwalifikacji.
Plik wersjonowany niezależnie od kodu. Zmiana reguły to nowa wersja pliku, nie
poprawka w miejscu, ponieważ zgodność mierzona kappą Cohena odnosi się do
konkretnego brzmienia instrukcji.

Reguły spisane po pierwszym przejściu pilotażu, 6 września 2026. Muszą zostać
przeniesione również do kodeksu kwalifikacji, którego nie ma w repozytorium.

---

## Definicje kryteriów, za sekcją 2.1.2 metodologii

Brzmienie wiążące, przepisane z tekstu pracy. Nie wolno go modyfikować ani
uzupełniać z własnej wiedzy.

**Kryterium A, tematyka.** Twierdzenie musi wpadać w jedną z siedmiu domen
wrażliwości społecznej:

1. `zdrowie_publiczne` — szczepienia, leki, pandemie, polityka zdrowotna
2. `bezpieczenstwo_panstwa` — służby specjalne, wojsko, sytuacje kryzysowe
3. `procesy_wyborcze` — organizacja wyborów, liczenie głosów, integralność procesu
4. `nadzor_finansowy` — działalność NBP, KNF, stabilność systemu bankowego
5. `instytucje_europejskie` — Unia Europejska, WHO, NATO
6. `ratownictwo_kryzysowe` — Rządowe Centrum Bezpieczeństwa, służby ratunkowe
7. `ekologia_regulacyjna` — Europejski Zielony Ład, polityka klimatyczna

Jeżeli twierdzenie nie należy do żadnej z nich, domeną jest `brak_domeny`.

**Kryterium B, charakter faktograficzny.** Twierdzenie musi mieć strukturę
zdania o faktach, możliwego do skonfrontowania z weryfikowalnymi dowodami.
Wyklucza wypowiedzi czysto opiniujące („uważam, że…"), normatywne
(„powinno się…") oraz prognostyczne dotyczące przyszłości, dla której nie
istnieją jeszcze obserwowalne stany rzeczy. Test operacyjny: czy da się zadać
pytanie „czy to prawda?" tak, że odpowiedź wynika z istniejących albo dostępnych
źródeł, a nie z subiektywnej oceny mówcy.

**Kryterium C, sygnały alarmistyczności.** Wymagany co najmniej jeden z czterech:

- **C1** — podważanie wiarygodności instytucji sformułowaniami sugerującymi ich
  nieuczciwość lub złą wolę („ukrywają", „kłamią", „współpracują z…").
- **C2** — eksponowanie zagrożenia w sposób retorycznie wzmacniający lęk,
  najczęściej przez kategoryczne przedstawienie zagrożenia jako nieuchronnego,
  hiperbolizację albo absolutyzację jego skutków.
- **C3** — odwołanie do logiki spisku, w której rzekomo ukrywane lub
  manipulowane są kluczowe informacje („globaliści", „tajne plany",
  „prawdziwy powód").
- **C4** — wskazanie możliwej manipulacji proporcjami ryzyka przez selektywne
  dane, asymetryczne porównania albo prezentację statystyk bez koniecznego
  kontekstu.

Identyfikacji sygnałów dokonuje się na poziomie analizy językowej tekstu
twierdzenia.


## Reguła nadrzędna dla sygnałów C

**Sygnały alarmistyczności odczytuje się wyłącznie ze sformułowania twierdzenia.**

Nie są przesłanką:

- temat twierdzenia, w tym przynależność do którejkolwiek z siedmiu domen kryterium A,
- środowisko, z którego twierdzenie pochodzi, ani kanał jego rozpowszechniania,
- wiedza o tym, czy twierdzenie jest prawdziwe, ani werdykt fact-checkerski.

Twierdzenie fałszywe nie jest przez to alarmistyczne, a twierdzenie z domeny
zdrowia publicznego nie nabiera przez to sygnału C. Rozstrzyga tekst.

## C3, logika spisku

C3 wymaga, żeby **w tekście twierdzenia dało się wskazać oba elementy**:

1. sprawcę, czyli podmiot, któremu przypisuje się ukrywanie lub manipulowanie,
2. przedmiot ukrycia, czyli to, co rzekomo jest zatajane albo zniekształcane.

Jeżeli którykolwiek z tych dwóch elementów trzeba dopowiedzieć spoza tekstu,
**to nie jest C3**. Domyślenie się sprawcy z tematu twierdzenia albo z tego, kto
zwykle stoi za taką narracją, jest właśnie takim dopowiedzeniem.

### Przykład kontrastowy

> „COVID-19 nie jest poważną chorobą, bo jest bardzo mały odsetek zgonów
> na ilość przypadków"

To jest **C4, nie C3**. Twierdzenie podaje śmiertelność bez kontekstu potrzebnego
do jej odczytania, co jest manipulacją proporcjami ryzyka. Nie wskazuje natomiast
żadnego sprawcy ani niczego, co miałoby być ukrywane. Przypisanie tu C3 wymagałoby
dopowiedzenia, że ktoś zataja prawdziwą skalę zagrożenia, a tego w tekście nie ma.

## Kryterium A wobec twierdzeń o konflikcie zbrojnym

Twierdzenie o konflikcie zbrojnym wchodzi do kryterium A przez:

- **bezpieczeństwo państwa**, gdy dotyczy Polski, NATO albo polskich służb;
- **instytucje europejskie i międzynarodowe**, gdy podmiotem twierdzenia jest
  organizacja ponadnarodowa.

Twierdzenie o przebiegu konfliktu za granicą, **bez polskiego ani instytucjonalnego
podmiotu, pozostaje poza kryterium A**. Sam fakt, że konflikt zbrojny jest tematem
poważnym i budzącym lęk, nie czyni twierdzenia o nim przynależnym do domeny
bezpieczeństwa państwa.

---

## Format odpowiedzi

Odpowiedz wyłącznie poniższymi ośmioma wierszami, bez komentarza przed ani po.
Każdy wiersz to nazwa pola, dwukropek i wartość.

```
A: tak | nie | graniczne
domena: jedna z siedmiu nazw powyżej albo brak_domeny
B: tak | nie | graniczne
C1: 0 | 1 | ?
C2: 0 | 1 | ?
C3: 0 | 1 | ?
C4: 0 | 1 | ?
uwaga: jedno zdanie albo puste
```

Wartość `?` przy sygnale oznacza wahanie, nie brak sygnału. Wartość `graniczne`
przy A albo B oznacza to samo. Jeżeli A rozstrzygnięto na `nie`, pozostałe pola
wypełnij i tak, według najlepszego odczytu tekstu.

Pola `wynik` nie wypełniaj. Wynik wyprowadza się z pól powyżej regułą zapisaną
w kodzie i nie jest przedmiotem oceny.
