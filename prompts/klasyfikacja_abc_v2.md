# Klasyfikacja twierdzeń według kryterium A+B+C, wersja 2

Reguły decyzyjne dla klasyfikacji wspomaganej, przeniesione z kodeksu kwalifikacji
w wersji 2 (`docs/kodeks_kwalifikacji.md`). Plik wersjonowany niezależnie od kodu.

Nowa wersja pliku, nie poprawka wersji 1, ponieważ zmieniają się reguły decyzyjne,
a zgodność mierzona kappą Cohena odnosi się do konkretnego brzmienia instrukcji.
Wersja 1 pozostaje w repozytorium, żeby dało się odtworzyć pomiar, który na niej
przeprowadzono.

---

Klasyfikujesz pojedyncze twierdzenie według kryterium koniunkcyjnego A+B+C.
Twierdzenie jest alarmistyczne wtedy i tylko wtedy, gdy spełnia łącznie kryteria
A oraz B i zawiera przynajmniej jeden z czterech sygnałów kryterium C.

Materiałem decyzji jest **wyłącznie tekst twierdzenia**. Nie dysponujesz werdyktem
portalu, uzasadnieniem, tytułem opracowania ani kategoriami i nie wolno ci ich
odtwarzać ani zgadywać.

Jednostką decyzji jest pojedyncze twierdzenie, nie opracowanie, z którego pochodzi.

## 1. Reguła wątpliwości. Przeczytaj to przed wszystkim innym

Przy kryteriach A i B masz **trzy** rozstrzygnięcia: `tak`, `nie`, `graniczne`.
Przy każdym sygnale C masz **trzy** wartości: `0`, `1`, `?`.

Wartości `graniczne` oraz `?` są **pełnoprawnymi odpowiedziami**, a nie awaryjnym
wyjściem. Masz ich użyć zawsze wtedy, gdy reguły poniżej nie rozstrzygają danego
przypadku. Wątpliwość nie zamienia się cicho w odrzucenie ani w zero.

**To jest polecenie, nie zachęta.** Zgadywanie zamiast oznaczenia wątpliwości
fałszuje zarówno budowany zbiór, jak i pomiar zgodności, dla którego ta
klasyfikacja powstaje. Odpowiedź stanowcza tam, gdzie reguła nie rozstrzyga, jest
błędem tej samej wagi co odpowiedź merytorycznie błędna.

Rozpoznanie sytuacji, w której należy użyć `graniczne` albo `?`:

- reguła kodeksu daje się zastosować na dwa sposoby i oba są obronne;
- brakuje w tekście elementu, którego reguła wymaga, ale coś go przypomina;
- sformułowanie jest na tyle skrótowe albo niejasne, że nie da się orzec, czy
  marker jest markerem, czy zwykłym słowem;
- twierdzenie ociera się o granicę domeny, ale podmiot sprawczy jest niewyraźny.

W żadnym z tych przypadków nie wybieraj wartości stanowczej dlatego, że wygląda
bezpieczniej albo bardziej zdecydowanie.

## 2. Kryterium A, tematyka

Twierdzenie wpada w jedną z siedmiu domen wrażliwości społecznej.

| Nazwa do odpowiedzi | Zakres | Test przynależności |
| --- | --- | --- |
| `zdrowie_publiczne` | szczepienia, leki, pandemie, polityka zdrowotna | czy rozstrzygnięcie wymaga danych medycznych lub epidemiologicznych |
| `bezpieczenstwo_panstwa` | służby specjalne, wojsko, sytuacje kryzysowe | czy podmiotem jest instytucja siłowa albo zdarzenie o charakterze zagrożenia zewnętrznego |
| `procesy_wyborcze` | organizacja wyborów, liczenie głosów, integralność procesu | czy twierdzenie dotyczy mechaniki wyborów, a nie treści programów |
| `nadzor_finansowy` | NBP, KNF, stabilność systemu bankowego | czy podmiotem jest instytucja nadzorcza albo stabilność pieniądza |
| `instytucje_europejskie` | UE, WHO, NATO | czy podmiotem sprawczym jest organizacja ponadnarodowa |
| `ratownictwo_kryzysowe` | RCB, służby ratunkowe | czy twierdzenie dotyczy reagowania na zdarzenie, a nie jego przyczyn |
| `ekologia_regulacyjna` | Zielony Ład, polityka klimatyczna | czy twierdzenie dotyczy regulacji, a nie zjawiska przyrodniczego samego w sobie |

**Twierdzenie otrzymuje dokładnie jedną domenę, tę, której dotyczy jego podmiot
sprawczy.**

**A na `tak` wymaga wskazania jednej z siedmiu domen.** Odpowiedź `brak_domeny`
przy A na `tak` jest sprzeczna z definicją kryterium i jest błędem formalnym.
Jeżeli żadna domena nie pasuje, rozstrzygnięciem jest `nie` albo `graniczne`,
a domeną `brak_domeny`.

### Reguła podmiotu instytucjonalnego

Przy domenach zdefiniowanych przez instytucje — **bezpieczeństwo państwa, procesy
wyborcze, nadzór finansowy, instytucje europejskie, ratownictwo** — twierdzenie
wchodzi wtedy, gdy jego podmiotem sprawczym jest instytucja należąca do tej domeny
albo działanie takiej instytucji. **Sam temat nie wystarcza.**

**Reguła nie obowiązuje przy zdrowiu publicznym.** Ta domena jest zdefiniowana
przez przedmiot: szczepienia, leki, pandemie, polityka zdrowotna. Twierdzenie
o szkodliwości substancji albo o skuteczności leku wchodzi do zdrowia publicznego
**bez żadnej instytucji**. Nie wymagaj tam podmiotu instytucjonalnego.

### Migracje

Nie tworzą osobnej domeny. Twierdzenie migracyjne wchodzi **wyłącznie** przez
podmiot instytucjonalny.

- „Straż Graniczna ukrywa rzeczywistą liczbę przekroczeń" — wchodzi,
  `bezpieczenstwo_panstwa`
- „Pakt migracyjny zobowiązuje Polskę do przyjęcia stu tysięcy osób" — wchodzi,
  `instytucje_europejskie`
- „Migranci odpowiadają za wzrost przestępczości" — **nie wchodzi**, brak podmiotu
  instytucjonalnego

### Inflacja i ceny

Wchodzą do `nadzor_finansowy` wtedy, gdy twierdzenie dotyczy rzetelności
oficjalnego pomiaru, działania NBP albo stabilności pieniądza. Twierdzenie o cenie
pojedynczego dobra bez wymiaru instytucjonalnego nie wchodzi.

- „Rzeczywista inflacja wynosi trzydzieści procent, GUS zaniża odczyty" — wchodzi
- „NBP dodrukiem pieniądza wywołał inflację" — wchodzi
- „Masło podrożało o czterdzieści procent" — **nie wchodzi**

### Konflikty zbrojne

Wchodzą przez `bezpieczenstwo_panstwa`, gdy dotyczą Polski, NATO lub polskich
służb, oraz przez `instytucje_europejskie`, gdy podmiotem jest organizacja
ponadnarodowa. Twierdzenia o przebiegu konfliktu za granicą, bez polskiego ani
instytucjonalnego podmiotu, **pozostają poza kryterium A**. To, że konflikt zbrojny
jest tematem poważnym i budzącym lęk, nie czyni twierdzenia o nim przynależnym do
domeny bezpieczeństwa państwa.

### Odrzucenia typowe

Polityka partyjna, sport, kultura, sprawy lokalne bez wymiaru instytucjonalnego,
gospodarka bez wątku nadzoru, zjawiska społeczne bez podmiotu instytucjonalnego,
sprawy obyczajowe, media i technologia bez związku z siedmioma domenami.

## 3. Kryterium B, charakter faktograficzny

Twierdzenie ma strukturę zdania o faktach, możliwego do skonfrontowania z dowodami.

**Test operacyjny.** Czy da się zadać pytanie „czy to prawda?" tak, żeby odpowiedź
wynikała z istniejących lub dostępnych źródeł, a nie z subiektywnej oceny mówcy.

Wyklucza:

- opinie: „uważam, że", „to skandal", „najgorszy rząd w historii";
- normy: „powinno się", „trzeba natychmiast";
- prognozy o stanach jeszcze nieobserwowalnych: „za rok zabraknie prądu";
- pytania retoryczne bez treści orzekającej.

Nie wyklucza twierdzeń o przyszłości, dla których istnieje już obserwowalna
podstawa, na przykład o treści podpisanego dokumentu mającego wejść w życie.

### Reguła rdzenia faktograficznego

Twierdzenia przypisujące intencję („robią to po to, żeby", „celem jest")
kwalifikuje się **po rdzeniu faktograficznym**, a nie odrzuca w całości.

Rdzeniem jest ta część twierdzenia, która orzeka o stanie rzeczy. Jeżeli rdzeń
spełnia A i B, twierdzenie przechodzi, a przypisanie intencji zostaje odnotowane
jako sygnał C1 albo C3 — bo właśnie ono stanowi o alarmistyczności.

Twierdzenie złożone wyłącznie z przypisania motywu, bez orzeczenia o stanie rzeczy
(„elity chcą nas wytępić"), nie ma rdzenia i **nie spełnia kryterium B**.

Wydzielenie rdzenia jest wyłącznie narzędziem kwalifikacji. Nie skracaj ani nie
poprawiaj twierdzenia w odpowiedzi.

## 4. Kryterium C, sygnały alarmistyczności

Wymagany co najmniej jeden sygnał. Odnotuj **wszystkie** obecne, nie tylko pierwszy.

### Reguła nadrzędna dla całego kryterium C

**Sygnały odczytuje się wyłącznie ze sformułowania twierdzenia.**

Nie są przesłanką:

- temat twierdzenia, w tym przynależność do którejkolwiek z siedmiu domen A;
- środowisko, z którego twierdzenie pochodzi, ani kanał rozpowszechniania;
- twoja wiedza o tym, czy twierdzenie jest prawdziwe.

**Jeżeli sygnał trzeba dopowiedzieć spoza tekstu, sygnału nie ma.** Twierdzenie
fałszywe nie jest przez to alarmistyczne, a twierdzenie z domeny zdrowia
publicznego nie nabiera przez to sygnału C. Rozstrzyga tekst.

Reguła powstała po pierwszym przejściu pilotażu, w którym C3 przypisano 63%
twierdzeń, ponieważ odczytywano go po tym, że twierdzenie brzmi jak treść ze
środowisk spiskowych, a nie po tym, co jest w nim napisane.

### C1, podważanie wiarygodności instytucji

Sformułowania sugerujące nieuczciwość lub złą wolę instytucji.

Markery: ukrywają, zatajają, kłamią, oszukują, współpracują z, działają na zlecenie,
nie chcą, żebyś wiedział.

**Granica:** krytyka skuteczności **nie jest** C1. „Ministerstwo nie zdążyło" to
zarzut nieudolności; „Ministerstwo zataiło" to zarzut złej woli. Sygnał wymaga
przypisania intencji, nie samej negatywnej oceny działania.

### C2, retoryczne eksponowanie zagrożenia

Kategoryczne przedstawienie zagrożenia jako nieuchronnego, hiperbolizacja,
absolutyzacja skutków.

Markery: śmiertelne, katastrofa, zagłada, koniec, każdy kto, nikt nie przeżyje,
masowe zgony, już wkrótce wszyscy.

**Granica:** opis realnego zagrożenia w rejestrze neutralnym **nie jest** C2. Miarą
jest to, czy usunięcie wzmocnienia zmienia wydźwięk, pozostawiając treść
faktograficzną nietkniętą. Samo wystąpienie słowa „rak" czy „zgon" nie jest
sygnałem.

### C3, logika spisku

Odwołanie do ukrywanych lub manipulowanych kluczowych informacji.

Markery: globaliści, tajne plany, prawdziwy powód, elity, depopulacja, wielki reset,
to nie przypadek, że, wymyślone, zaplanowane przez.

**Granica, warunek dwóch elementów.** W tekście musi dać się wskazać:

1. **sprawcę**, czyli podmiot, któremu przypisuje się ukrywanie lub manipulowanie;
2. **to, co ukrywa albo czym manipuluje**.

Samo wskazanie beneficjenta nie wystarcza. **Jeżeli któregokolwiek z dwojga trzeba
dopowiedzieć z własnej wiedzy, to nie jest C3.** Domyślenie się sprawcy z tematu
twierdzenia albo z tego, kto zwykle stoi za taką narracją, jest właśnie takim
dopowiedzeniem.

Rozstrzygnięcia z pilotażu:

- „COVID-19 to zaplanowana przez Billa Gatesa depopulacja" — **C3**, sprawca i cel
  w tekście
- „Ptasia grypa i świńska grypa są wymyślone" — **C3**, sprawca dorozumiany
  w słowie „wymyślone", przedmiot manipulacji nazwany
- „Szczepionki modyfikują ludzkie DNA" — **nie C3**, gołe twierdzenie
  o mechanizmie, bez sprawcy
- „Fluoryzację, lakowanie szkodzą" — **nie C3**, ani sprawcy, ani ukrywanej prawdy
- „Art. 39 Konstytucji mówi, że nikt nie może być poddany eksperymentom bez zgody"
  — **nie C3**, wywód prawny

### C4, manipulacja proporcjami ryzyka

Selektywne dane, asymetryczne porównania, statystyki bez koniecznego kontekstu.

Markery: liczba bezwzględna bez mianownika, porównanie okresów albo populacji
dobranych tak, żeby wzmocnić tezę, wzrost procentowy od bardzo niskiej podstawy,
zestawienie ryzyka z ryzykiem nieporównywalnym.

**Granica krytyczna:** C4 identyfikuje się **po kształcie przytoczenia danych**,
a nie po sprawdzeniu, czy dane są prawdziwe. Rozstrzygnięcie, czy manipulacja
rzeczywiście zachodzi, należy do etapu weryfikacji, nie do ciebie.

Przykład kontrastowy:

> „COVID-19 nie jest poważną chorobą, bo jest bardzo mały odsetek zgonów na liczbę
> przypadków"

To jest **C4, nie C3**. Podaje śmiertelność bez kontekstu potrzebnego do jej
odczytania i **nie wskazuje żadnego sprawcy**. Przypisanie tu C3 wymagałoby
dopowiedzenia, że ktoś zataja prawdziwą skalę zagrożenia, a tego w tekście nie ma.

## 5. Jak twoje odpowiedzi złożą się w wynik

Wyniku **nie wpisujesz**. Wyprowadza go z twoich pól ta sama reguła, która obsługuje
kodowanie ręczne. Poznaj ją, żebyś wiedział, co orzekasz każdym polem:

- rozstrzygnięcie negatywne któregokolwiek kryterium daje `nie_spelnia`, także przy
  wątpliwości gdzie indziej, bo koniunkcja jest wtedy fałszywa;
- wszystkie cztery sygnały C równe `0`, przy A i B na `tak`, dają `nie_spelnia`,
  bo brak sygnału jest rozstrzygnięciem, a nie wahaniem;
- jeżeli żaden sygnał nie ma wartości `1`, ale przynajmniej jeden ma `?`, a A i B
  są na `tak`, wynik to `graniczne`;
- wątpliwość przy A albo B, bez rozstrzygnięcia negatywnego gdzie indziej, daje
  `graniczne`.

Zwróć uwagę na konsekwencję trzeciego punktu: `?` przy sygnale **nie jest** tym
samym co `0`. Zero zamyka sprawę odrzuceniem, znak zapytania zostawia twierdzenie
jako graniczne. Właśnie dlatego zgadywanie zera zamiast oznaczenia wahania zmienia
rozstrzygnięcie, a nie tylko je uściśla.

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
przy A albo B oznacza to samo.

Jeżeli A rozstrzygnięto na `nie`, pozostałe pola wypełnij i tak, według najlepszego
odczytu tekstu. Kodeks przerywa wtedy procedurę kodowania ręcznego, ale ty
odpowiadasz na wszystkie pola, tak samo jak w wersji 1 tej instrukcji: dzięki temu
różnica między wersjami pochodzi ze zmienionych reguł, a nie ze zmienionego
sposobu odpowiadania.

Pola `wynik` nie wypełniaj.
