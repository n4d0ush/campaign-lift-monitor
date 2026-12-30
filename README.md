# Campaign Lift Monitor

**Heeft een marketingcampagne echt extra boekingen opgeleverd, en klopt de data waarmee je dat meet?**

Een klein project op **gesimuleerde data**. Er zit geen data van KLM of Air France in. Alle aannames staan in `src/liftmonitor/config.py`.

## Het probleem

Een luchtvaartmaatschappij adverteert in veel landen (*markten*). Na een campagne stijgen de boekingen. Maar waren die er zonder campagne ook geweest?

- Campagnes starten vaak als het seizoen al aantrekt. Dan lijkt elke campagne te werken.
- Een advertentieplatform telt ook klanten mee die toch al wilden boeken.
- Soms klopt de meting zelf niet: een *tag* (het stukje code dat een boeking doorgeeft) valt weg of telt dubbel.

## De aanpak

1. **Simuleren** (`simulate.py`): 24 markten, ruim 3,5 jaar, 48 campagnes van 28 dagen. Een kwart van de campagnes doet niets. Omdat ik de waarheid ken, kan ik elke methode controleren.
2. **SQL** (`sql/`): van kanaalniveau naar één rij per markt per dag. Draait lokaal in DuckDB.
3. **Meetfouten zoeken** (`anomaly.py`): een vaste regel, een robuuste mediaan en een machine learning-model, met evenveel meldingen (ongeveer 5 per week).
4. **Campagne-effect meten** (`lift.py`): voorspel hoeveel boekingen er zónder campagne waren geweest. Het verschil met de meting is het effect (*lift*).
5. **Foutmarge**: doe alsof er campagnes waren in een jaar zonder campagnes. Wat je dan 'meet' is pure fout, en dat geeft de marge.

De modellen en drempels gebruiken alleen data van vóór de campagne of dag die ze beoordelen. Tests controleren dat.

## Resultaten

Gemiddeld over 10 gesimuleerde werelden (`python run_robustness.py`), met verdachte dagen verwijderd. Echte effecten liggen tussen 0% en 15%.

| Methode | Gemiddelde fout (procentpunt) | Scheefheid (procentpunt) | Goede besluiten (van 48) | Resultaat |
|---|---|---|---|---|
| Voor/na-vergelijking | 9,1 | +5,4 | 33,4 | € 1,07 mln |
| Zelfde periode vorig jaar | 8,4 | +0,3 | 32,0 | € 0,89 mln |
| Andere markten (*DiD*) | 7,0 | +2,3 | 35,3 | **€ 1,14 mln** |
| Andere markten + seizoen | 6,8 | +0,5 | 34,8 | € 1,07 mln |
| Gewogen markten + seizoen (*ridge*) | **5,6** | −0,5 | **35,7** | € 1,11 mln |
| Cijfer van het platform (eigen aanname) | 6,7 | +6,7 | 31,0 | € 1,01 mln |
| *Alles herhalen* | – | – | 29,2 | € 0,94 mln |
| *Perfecte kennis* | – | – | 48,0 | € 1,46 mln |

*Goed besluit* = een campagne herhalen als de extra marge hoger is dan de kosten, en anders stoppen. *Resultaat* = de marge min kosten van de campagnes die je herhaalt.

![Fout per methode](reports/figures/1_fout_per_methode.png)

**Wat ik hieruit haal**

- **Het model meet beter, maar beslist nauwelijks beter.** De fout daalt van 9,1 naar 5,6 procentpunt. In goede besluiten scheelt het bijna niets met de simpele vergelijking met andere markten, en die levert zelfs iets meer geld op.
- **Eén campagne blijft lastig te meten.** Een fout van 5,6 procentpunt is groot bij effecten van 0% tot 15%.
- **Planning helpt ook.** Loot je de startdatum, dan daalt de scheefheid van de voor/na-vergelijking van +5,4 naar +1,7 procentpunt, zonder beter model.
- **Schone data helpt.** Verdachte dagen weglaten verlaagt de fout van het ridge-model van 6,9 naar 5,6 procentpunt.
- **Voor meetfouten is machine learning niet nodig.** De mediaanmethode en het ML-model vinden allebei 70% van de meetfouten, de vaste regel 21%.

![Meetfouten gevonden](reports/figures/2_meetfouten_gevonden.png)

![Voorbeeld](reports/figures/3_voorbeeld_campagne.png)

In dit voorbeeld meet het model +25%, terwijl het echte effect +13% was. Zo ver kan een losse meting ernaast zitten. Het gat in de blauwe lijn is een dag die als verdacht is verwijderd.

## Beperkingen

- **Gesimuleerde data.** De verhoudingen volgen uit mijn aannames. De cijfers zeggen niets over echte campagnes.
- **Het platformcijfer is een aanname.** Ik heb zelf ingesteld dat het 4% tot 12% te veel claimt. Dat het te hoog uitkomt, is dus geen ontdekking.
- **De foutmarge is te krap.** Een marge van 90% bevat bij het ridge-model de waarheid in 82% van de gevallen, en in een onrustige markt in 78%.
- **In een onrustige markt wordt de winst klein.** Met 50% grotere schokken is de fout 7,5 procentpunt, tegen 8,0 voor de simpele vergelijking.
- **Vergelijkingsmarkten zijn nodig.** Als alle markten tegelijk campagne voeren, werkt deze aanpak niet goed.
- **Het kalibratiejaar heeft geen campagnes.** In het echt is zo'n schoon jaar er zelden.
- **Geen effect na afloop, geen prijzen en geen concurrentie** in de simulatie.

## Volgende stappen

1. Een echt experiment ontwerpen: loot welke markten of regio's de campagne krijgen.
2. Campagnes samen schatten, zodat ze van elkaar leren (een hiërarchisch model).
3. De foutmarge verbeteren door rekening te houden met het aantal vergelijkingsmarkten.
4. Vergelijken met [Meridian GeoX](https://developers.google.com/meridian/geox), Googles open-source pakket voor zulke experimenten.

## Installeren en draaien

**Windows (Command Prompt, geen PowerShell)**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py
python -m pytest -q
streamlit run dashboard.py
```

**macOS/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
python -m pytest -q
streamlit run dashboard.py
```

`run_pipeline.py` duurt minder dan een minuut en rekent één wereld door. `run_robustness.py` herhaalt alles in 10 werelden en duurt ongeveer 5 tot 10 minuten; daaruit komen de tabel en de eerste twee figuren.

## De SQL in BigQuery proberen

De SQL is in DuckDB getest en op BigQuery-syntaxis gecontroleerd, maar **niet in BigQuery zelf gedraaid**. Zo doe je dat in de gratis sandbox:

1. Open de BigQuery-console, maak een project en een dataset `marketing`.
2. Kies *Create table* → *Upload*, kies `data/raw_bookings.csv`, noem de tabel `raw_bookings` en zet *Auto detect* aan.
3. Plak `sql/01_daily_bookings.sql`, vervang `raw_bookings` door `marketing.raw_bookings`, en sla het resultaat op als `marketing.daily_bookings`.
4. Doe hetzelfde met `sql/02_same_weekday.sql` en `marketing.daily_bookings`.

## Bestanden

| Bestand | Wat het doet |
|---|---|
| `config.py` | Alle aannames |
| `simulate.py` | Maakt de data en de waarheid |
| `warehouse.py` | Draait de SQL in DuckDB |
| `anomaly.py` | Zoekt dagen met een meetfout |
| `lift.py` | Schat het campagne-effect en de foutmarge |
| `pipeline.py`, `plots.py` | Voegt alles samen en maakt figuren |
| `tune_ridge.py` | Laat zien hoe de modelinstelling is gekozen |
| `dashboard.py` | Dashboard per campagne |

## Hoe dit project is gemaakt

Dit project is gebouwd met generatieve AI (Claude). De AI stelde de opzet voor en schreef het grootste deel van de code. Ik heb het gedraaid, gecontroleerd en doorgewerkt.

Tijdens het bouwen ging er het nodige mis, en dat is leerzaam:

- De eerste versie, zonder seizoenscorrectie, overschatte het effect fors. Markten die in hetzelfde seizoen pieken, voerden zelf ook campagne en vielen dus weg als vergelijking.
- Daarna zijn ook de aannames over ruis en seizoen gematigd, omdat losse campagnes anders vrijwel niet te meten waren. Het resultaat bij meer onrust staat bij de beperkingen.
- Een test liet zien dat het ML-model via een gemiddelde ongemerkt in de toekomst keek (*leakage*). Dat is hersteld.
