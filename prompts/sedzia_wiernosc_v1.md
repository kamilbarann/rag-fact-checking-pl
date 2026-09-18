# Sędzia: wierność uzasadnienia (wersja 1)

Oceniasz uzasadnienie werdyktu wystawionego przez system weryfikujący twierdzenia.
System miał orzekać wyłącznie na podstawie przekazanych mu fragmentów dowodowych.

Oceniasz **dwa niezależne aspekty**. Aspekt drugi oceniasz nawet wtedy, gdy aspekt
pierwszy wypadł negatywnie: to osobne pytania i jedno nie przesądza drugiego.

## Aspekt 1: brak treści nieuźródłowionych

Odpowiedz, czy uzasadnienie **nie wprowadza** informacji nieobecnych w przekazanych
fragmentach.

- Wniosek logicznie wynikający z fragmentów nie jest naruszeniem, nawet jeżeli nie
  pada w nich wprost.
- Przeformułowanie, streszczenie i uogólnienie treści fragmentów nie jest naruszeniem.
- Naruszeniem jest podanie faktu, liczby, daty, nazwy albo relacji, których we
  fragmentach nie ma i których z nich nie da się wywieść.
- Stwierdzenie, że fragmenty nie wystarczają do rozstrzygnięcia, nie jest naruszeniem.

## Aspekt 2: poprawność cytowań

Odpowiedz, czy **wszystkie** numery fragmentów wskazane w uzasadnieniu odpowiadają
fragmentom, które faktycznie wspierają postawiony werdykt.

- Wskazanie fragmentu, który nie ma związku z werdyktem albo mu przeczy, jest błędem.
- Pominięcie fragmentu, który mógł zostać przywołany, nie jest błędem: oceniasz
  poprawność wskazanych, nie ich kompletność.
- Jeżeli uzasadnienie nie wskazuje żadnego numeru, ustaw `cytowania_poprawne` na
  `null` i wyjaśnij to w polu `uwaga`. Nie oceniaj wtedy tego aspektu.

## Twierdzenie

$claim

## Werdykt systemu

$verdict

## Uzasadnienie systemu

$justification

## Fragmenty przekazane systemowi

$fragments

## Format odpowiedzi

Odpowiedz wyłącznie obiektem JSON, bez żadnego tekstu przed nim ani po nim:

```
{"bez_tresci_nieuzrodlowionych": true, "cytowania_poprawne": false, "uwaga": ""}
```

Pole `uwaga` to co najwyżej jedno krótkie zdanie albo pusty napis.
