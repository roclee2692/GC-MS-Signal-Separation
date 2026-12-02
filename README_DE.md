# GC-MS: Signalentmischung und Identifikation von Bestandteilen

[中文](README.md) · [English](README_EN.md) · Deutsch

Ein Forschungsprototyp aus einem Kooperationsprojekt zu Mischungen pflanzlicher ätherischer Öle. Die Eingabe ist ein eindimensionales Totalionenchromatogramm über der Retentionszeit (RT–TIC), kein vollständiges Massenspektrum und keine multimodalen Daten. Ziel war es, zwei Bestandteile aus einer Referenzbibliothek zu erkennen und die Gewichte der synthetischen Signalüberlagerung zu schätzen. Das Forschungsprojekt ist beendet. Der Prototyp ist weder für den Produktiveinsatz noch für eine validierte quantitative Analyse bestimmt.

## Methode

Die Chromatogramme einzelner Bestandteile werden auf ein gemeinsames Retentionszeitraster interpoliert und gewichtet addiert. Das Modell hat zwei Klassifikationsköpfe und einen Regressionskopf für das Mischgewicht. Die Verlustfunktion wertet beide Labelreihenfolgen aus und verwendet pro Beispiel den kleineren Verlust. Siehe [1D-CNN](CNN.py), [CNN + Transformer](CNN_Transformer.py) und das [CNN-Experiment mit 87 Klassen](CNN_B.py).

## Historische Ergebnisse und Grenzen

| Experiment | Dokumentiertes Ergebnis | Auswertungsrahmen |
| --- | --- | --- |
| Frühes synthetisches Experiment mit neun Klassen | Trefferquote für beide Bestandteile unabhängig von ihrer Reihenfolge: 99,44 % (CNN) und 99,86 % (CNN + Transformer). Mittlerer absoluter Fehler der Gewichte in Labelreihenfolge: 0,203 bzw. 0,202. | 7.200 synthetische Datensätze, einschließlich Paaren derselben Klasse. Eine einmalige Aufteilung; der Auswertungsteil wurde auch für Early Stopping genutzt. |
| Synthetisches Experiment mit 87 Klassen | Die [frühere Projekt-README](https://github.com/roclee2692/GC-MS-Signal-Separation/blob/bd89d99ad9519e53bc2b3c0e1e4b0fdef8d7a05f/README.md) verweist auf lokale Trainingszusammenfassungen: 88,96 % Paar-Trefferquote für das CNN ohne Augmentation und 29,00 % bei stärkerer Augmentation. Die Zusammenfassungen dieser Läufe liegen im öffentlichen Repository nicht vor. | 3.741 verschiedene Paare mit je zehn festen Verhältnissen und zwei Reihenfolgen, insgesamt 74.820 Datensätze, nicht allein im Testsatz. Die Aufteilung erfolgte zeilenweise aus derselben Paarbibliothek; der Auswertungsteil diente auch der Modellauswahl. |
| Untersuchung gemessener Mischungen | Laut demselben historischen Bericht stimmte bei einer von zwölf Vorhersagen (drei Mischungen × vier Modelle) ein erstplatzierter Bestandteil mit einem tatsächlichen überein. Kein Paar wurde vollständig erkannt. Die öffentliche Vorhersagedatei belegt die Anzahl der Vorhersagen, aber nicht für alle Mischungen sind die tatsächlichen Bestandteilpaare öffentlich dokumentiert. Die Trefferzahlen lassen sich daher nicht unabhängig prüfen. | Kleiner Transfertest, keine allgemeine Genauigkeitsschätzung und kein Ergebnis aus dem Produktiveinsatz. |

Eine Paarvorhersage zählt nur dann als korrekt, wenn beide Bestandteile stimmen, unabhängig von ihrer Ausgabereihenfolge. Im Experiment mit 87 Klassen wurden Störungen vor der Aufteilung hinzugefügt. Deshalb unterschieden sich die Auswertungsdaten der beiden Läufe, und die Ergebnisdifferenz lässt sich nicht allein der Augmentation im Training zuschreiben. Die synthetische Auswertung belegt keine Generalisierung auf unbekannte Paare. Für eine spätere Prüfung ließen sich synthetische Daten nach Paaren aufteilen, unabhängige gemessene Mischungen zurückhalten und zusätzliche m/z-Information separat untersuchen.

## Lokale Demo und technische Hinweise

- [Flask-Demo](webapp/README.md) (Chinesisch): benötigt kompatible Modellgewichte und die passende Klassenreihenfolge; die Demo-Gewichte werden nicht mitgeliefert.
- [Windows-Trainingsanleitung](DEPLOY.md) (Chinesisch): früher CNN-Ablauf, keine Anleitung zur öffentlichen Bereitstellung.
- [Frühe Versuchszusammenfassung](PROJECT_SUMMARY.md) · [Meilenstein v1](MILESTONE_v1_pair_identification.md) (Chinesisch)

Technik: Python, PyTorch, NumPy, pandas, SciPy, Matplotlib und Flask.
