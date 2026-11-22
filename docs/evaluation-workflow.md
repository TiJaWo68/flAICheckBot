# Korrektur-Workflow, Facharbeiten & Bewertungsbögen

Dieses Dokument beschreibt den erweiterten Korrektur-Workflow für klassische Klassenarbeiten (Scans) sowie digitale Textabgaben wie Facharbeiten (`.docx`, `.txt`, `.md`).

## 1. Dashboard (OP-Liste & Arbeitsverlauf)

Nach dem Login zeigt das Dashboard unter `/`:

* **Offene Aufgaben:** Priorisierte Liste noch offener Arbeitsschritte (z. B. fehlende Schülerabgaben importieren, ausstehende KI-Bewertungen starten, offene Reviews abschließen) inklusive Start- und letztem Änderungszeitpunkt sowie direktem Link in die jeweilige Ansicht.
* **Verlauf (alle Arbeiten):** Chronologische Tabelle aller Klausuren und Arbeiten (neueste zuerst), sortierbar nach Status, Titel, Klasse, Testtyp und Zeitstempeln.

## 2. Abgabeformate: Scans & digitale Textdokumente

Pro Schülerarbeit werden zwei Eingabewege unterstützt:

* **Gescannte Arbeiten (`.pdf`, `.png`, `.jpg`, `.jpeg`):** Seitenweiser Import mit optionaler interaktiver Schwärzung personenbezogener Bereiche vor dem Versand an das multimodale KI-Modell.
* **Digitale Textabgaben (`.docx`, `.txt`, `.md`):** Direkte Textextraktion ohne OCR. Auch deutschsprachige Arbeiten oder selbstgewählte Themen in Fremdsprachenkursen werden in der tatsächlichen Sprache gegen die hinterlegten Aufgaben und Bewertungshinweise bewertet.

## 3. Bewertungsbögen (`.docx` & `.pdf`)

In der Testdefinition kann optional ein separater **Bewertungsbogen** hochgeladen werden:

* **`.docx`-Import:** Deterministisches Auslesen der schriftlichen Bewertungskriterien (Kategorien, Kriteriencodes wie `1.1`, Skalenstufen). Checklisten oder mündliche Bewertungsanteile werden ausgefiltert.
* **`.pdf`-Import:** KI-gestützte Extraktion der Bewertungskriterien in dieselbe strukturierte Kriterienliste.
* Die KI bewertet jedes Kriterium zusätzlich zu den Teilaufgaben-Punkten; alle Stufen können im Review-Dialog manuell angepasst werden.

## 4. KI-Bewertung, Umfangsprüfung & Neubewertung

* **Batch-Neubewertung:** Nach Änderungen an Aufgabenstellung oder Bewertungshinweisen lassen sich bereits bewertete Arbeiten über *Alle neu bewerten* erneut durch die KI analysieren.
* **Umfangsprüfung bei Textabgaben:** Neben der Gesamtwortzahl wird automatisch das Textvolumen des eigentlichen Hauptteils (ohne Deckblatt, Inhaltsverzeichnis, Einleitung, Fazit, Anhang und Literaturverzeichnis) geschätzt.
  * Liegt der Hauptteil innerhalb der geforderten Seiten-/Wortspanne, erfolgt kein Längenkommentar und kein Abzug.
  * Bei deutlicher Unter- oder Überschreitung nimmt die KI einen proportionalen Punktabzug vor und begründet dies in einem knappen Satz.

## 5. Korrektur-Review & PDF-Bericht

* **Review-Dialog:** Die linke Seite nutzt ein `TabSheet` mit *Transkription / Text* sowie (sofern vorhanden) dem *Scan*-Tab. OCR-Transkriptionen sind direkt editierbar; importierte `.docx`-Texte sind schreibgeschützt. Alle größeren Textfelder besitzen einen Icon-Button zum Maximieren.
* **PDF-Bericht:** Jeder Schüler erhält einen eigenen Seitenumbruch (inkl. ausgefüllter Bewertungsbogen-Seite vor der verbalen Rückmeldung, sofern ein Bewertungsbogen hinterlegt ist), sodass der Ausdruck direkt verteilt werden kann. Der Dateiname enthält Klausurtitel, Klasse, Datum und Uhrzeit (`flaicheckbot-bericht_<Titel>_<Klasse>_<Datum_Uhrzeit>.pdf`).
