# Data-Collection (DUPLO HAR)

Tools om een video-dataset te verzamelen voor **Human Action Recognition** van demontage-acties (DUPLO-project). Video's komen van links of van **zoektermen**. Ze worden omgezet naar één vaste **resolutie** en **fps**, krijgen een **label** (actieklasse) en worden optioneel geknipt in **clips** of omgezet naar **frames**.

| Script | Wat het doet |
|---|---|
| [DUPLO.pyw](DUPLO.pyw) / [gui.py](gui.py) | Desktop-app zonder terminal (interface in [gui/index.html](gui/index.html)) |
| [start.bat](start.bat) / [start.sh](start.sh) | Start de desktop-app op Windows / Linux |
| [terminal.bat](terminal.bat) / [terminal.sh](terminal.sh) / [menu.py](menu.py) | Hetzelfde als menu in de terminal |
| [common.sh](common.sh) | Gedeelde installatie voor de `.sh`-scripts |
| [collect.py](collect.py) | Downloaden (links of zoektermen), omzetten, knippen, frames |
| [dedup_frames.py](dedup_frames.py) | Vergelijkbare frames wegfilteren, alleen unieke houden |
| [split_dataset.py](split_dataset.py) | Train/val/test-splitsing per bronvideo |
| [keywords.txt](keywords.txt) | Zoektermen per actieklasse, gekoppeld aan eDIM |
| [links.txt](links.txt) | Eigen lijst met links (optioneel met label) |
| [tests/](tests/) | Automatische tests (zonder internet, venster of ffmpeg) |

## Hoe het werkt

```
 links.txt / -s / keywords.txt
            │
            ▼
 1. Zoeken      YouTube-zoekopdracht (alleen titels + duur, nog geen download)
            │
            ▼
 2. Filteren    al verwerkt?  te kort/te lang?  livestream?  → overslaan
            │
            ▼
 3. Downloaden  yt-dlp haalt de video op in een geschikte kwaliteit → data/raw/
            │
            ▼
 4. Omzetten    ffmpeg: vaste fps + resolutie (pad/crop/stretch), H.264-mp4
            │   optioneel: knippen in clips van X seconden
            ▼
 5. Frames      (optioneel) losse jpg/png-beelden per video of clip
            │
            ▼
 6. Registreren regel in manifest.csv (per video) en clips.csv (per clip),
                originele download wordt verwijderd
            │
            ▼
 split_dataset.py → train / val / test, per label en per bronvideo
```

- **Zoeken (stap 1–2).** Het script vraagt bij YouTube meer kandidaten op dan nodig (`n × --search-factor`). Die gaan door de filters, en het downloadt tot er `n` gelukt zijn. Omdat het zoeken alleen titels en duur ophaalt, gaat dit snel.
- **Downloaden (stap 3).** yt-dlp kiest de kleinste kwaliteit die nog minstens zo hoog is als je doelresolutie. Er wordt dus geen 4K gedownload als je 640x640 wilt.
- **Omzetten (stap 4).** Elke video krijgt precies dezelfde resolutie en fps. Bij `pad` blijft de beeldverhouding behouden met zwarte balken, bij `crop` worden de randen weggesneden, bij `stretch` wordt het beeld uitgerekt. Bij `--clip-length` legt ffmpeg op elke clipgrens een keyframe, zodat er exact geknipt wordt.
- **Onthouden (stap 6).** `manifest.csv` onthoudt wat al gedaan is (video + instellingen). Draai je het script opnieuw, dan worden alleen nieuwe video's verwerkt. Andere instellingen, zoals een andere resolutie, tellen als nieuw werk.
- **Splitsen.** `split_dataset.py` leest `clips.csv` en verdeelt per label de *bronvideo's* (niet de losse clips) over train/val/test. Zo komen bijna identieke clips nooit aan beide kanten terecht.

## Installatie

Nodig: **Python 3.10 of nieuwer**. De startscripts maken zelf een `.venv` in deze map en installeren alles. Die staat los van de omgeving van andere onderdelen in de repository.

| | Windows | Linux |
|---|---|---|
| Desktop-app | dubbelklik op `DUPLO.pyw` of `start.bat` | `bash start.sh` |
| Menu in de terminal | dubbelklik op `terminal.bat` | `bash terminal.sh` |

Op Debian/Ubuntu heb je eenmalig deze pakketten nodig:

```bash
sudo apt install python3-venv              # altijd
sudo apt install libxcb-cursor0 xdg-utils  # alleen voor de desktop-app
```

Goed om te weten op Linux:

- De desktop-app heeft glibc 2.34 of nieuwer nodig (bijv. Ubuntu 22.04 of Debian 12).
- Het venster gebruikt Qt, en die versie kan geen H.264-video afspelen. In de bibliotheek blijven de voorbeelden van video's daarom zwart en opent *Openen in videospeler* de video in je eigen speler. Frames werken gewoon.
- Op een server zonder beeldscherm gebruik je `terminal.sh` of de commando's hieronder.

Liever zelf installeren?

```bash
# Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows
py -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

De voorbeelden met `python ...` hieronder werken op beide systemen, zolang deze omgeving actief is.

ffmpeg komt automatisch mee via `imageio-ffmpeg`. Een eigen ffmpeg op je PATH heeft voorrang.

## Desktop-app (makkelijkste manier)

Dubbelklik op Windows op **[DUPLO.pyw](DUPLO.pyw)** (of `start.bat`). Er komt geen terminalvenster in beeld. De eerste keer installeert hij alles zelf en zie je een klein venster met de voortgang. Op Linux draai je `bash start.sh`. Via **Hulp** in de app maak je een snelkoppeling op je bureaublad (op Linux ook in het app-menu).

- **Verzamelen:** kies *Links*, *Zoeken* of *keywords.txt*, plak of typ in het invoerveld en druk op de pijl (of Ctrl+Enter). Bij zoeken laat **Preview** eerst zien wat er gedownload wordt. Het knopje met de schuifjes opent de instellingen. Die worden onthouden.
- **Voortgang:** elke taak verschijnt als bericht met een voortgangsbalk. Tijdens een taak wordt de pijl een stopknop.
- **Bibliotheek:** bekijk je video's, frames en unieke frames per label. Klik op een beeld om het groot te zien. Met de pijltjes ga je naar het volgende. *Toon in map* opent de map in Verkenner of je Linux-bestandsbeheer.
- **Unieke frames**, **Splitsen**, **Overzicht** en **Zoektermen** staan in de zijbalk. **Hulp** legt de stappen en de woorden uit.
- **Doorzoeken:** bij zoeken blijft hij steeds meer resultaten bekijken tot het gevraagde aantal nieuwe video's binnen is (maximaal 1000 resultaten per zoekterm).
- **Afwijzen:** in de preview wijs je een video af met *Afwijzen*. Bij downloaden zoekt hij dan een andere. In de bibliotheek haal je met *Afwijzen* een gedownloade video uit je dataset. De bestanden gaan naar `data/afgewezen/`. Afgewezen video's staan in `data/rejected.txt` en komen niet meer terug. Toch terug? Haal de regel daar weg.
- **Label:** kies in het invoerveld een bestaand label (uit je data, keywords.txt en links.txt) of typ een nieuwe naam. Zelf gemaakte labels haal je weg met het kruisje. Bij zoeken zonder label wordt de zoekterm het label.
- **Weergave** (linksonder): thema's Warm, Koel, Nacht en Contrast, of **Aangepast** met schuifjes voor tint, kleurigheid, helderheid en contrast (zoals in Ableton). Verder accentkleuren (ook een eigen kleur) en drie tekstgroottes.
- **Toegankelijkheid:** statussen met tekst en kleur, meldingen voor screenreaders, volledig met het toetsenbord te bedienen, en geen animaties als *minder beweging* aan staat in je systeem.

De app gebruikt dezelfde scripts als de terminal. Met het kopieerknopje bij een taak kopieer je het commando.

## Menu in de terminal

Dubbelklik op **[terminal.bat](terminal.bat)** (Linux: `bash terminal.sh`), of draai `python menu.py` of `python collect.py` zonder opties.

```
Wat wil je doen?
  1) Video's downloaden van link(s)
  2) Links uit een bestand (links.txt)
  3) Zoeken op trefwoord en N video's downloaden
  4) Alle klassen uit keywords.txt verzamelen
  5) Frames ontdubbelen (alleen unieke frames houden)
  6) Dataset splitsen in train/val/test
  7) Overzicht: wat heb ik al verzameld?
  0) Afsluiten
```

Tijdens het werk zie je live wat het programma doet: een voortgangsbalk bij downloaden en omzetten (met procent, snelheid en resterende tijd), en een "bezig"-indicator bij zoeken.

**Toegankelijkheid:** elke statusregel heeft naast een kleur ook een tekstlabel (`OK`, `FOUT`, `LET OP`, ...), zodat je niet op kleur hoeft te vertrouwen. Wil je geen kleuren en geen bewegende regels (prettig met een screenreader of in een logbestand)? Gebruik dan `terminal.bat --plain`, `bash terminal.sh --plain`, `python menu.py --plain` of `--plain` bij elk script. De standaardinstelling `NO_COLOR=1` werkt ook. Stuur je de uitvoer naar een bestand, dan gaan kleuren en animaties vanzelf uit.

Het menu vraagt stap voor stap naar de link of zoekterm, het label, de resolutie, fps, clips, enz. Enter neemt de standaardwaarde tussen `[haakjes]`. Bij zoeken krijg je eerst een preview. Voor het starten toont het menu het volledige commando, zodat je dat later ook direct kunt gebruiken.

## Snel starten (commandoregel)

```powershell
# 1. Kijk eerst wat de zoektermen opleveren (er wordt niets gedownload)
python collect.py -k keywords.txt --max-duration 600 --dry-run

# 2. Verzamelen: N video's per zoekterm, 640x640 @ 15 fps, clips van 10 s
python collect.py -k keywords.txt --max-duration 600 -r 640x640 --fps 15 --clip-length 10 --no-audio

# 3. Splitsen in train/val/test
python split_dataset.py --copy
```

## collect.py

### Bronnen

```powershell
python collect.py https://youtu.be/XXXX                                  # één link
python collect.py LINK1 LINK2 --label unscrewing                         # links met label
python collect.py -f links.txt                                           # lijst met links
python collect.py -s "laptop teardown remove battery" --label removing_component -n 20
python collect.py -k keywords.txt                                        # alle klassen
```

**keywords.txt**: één regel per zoekterm, `label | zoekterm | aantal`. Meerdere zoektermen met hetzelfde label komen in dezelfde klassemap terecht. Het script blijft doorzoeken tot er *aantal* nieuwe video's zijn die door de filters komen.

**links.txt**: `link` of `label | link` per regel.

### Opties

| Optie | Standaard | Uitleg |
|---|---|---|
| `-s, --search` | | Zoekterm voor YouTube (mag vaker) |
| `-k, --keywords` | | Bestand met zoektermen |
| `-n, --count` | `10` | Aantal video's per zoekterm |
| `--label` | | Label voor links/zoektermen zonder eigen label |
| `--dry-run` | | Alleen tonen wat zoektermen opleveren |
| `--search-factor` | `3` | Zoekt `n × factor` kandidaten om filters op te vangen |
| `--min-duration` / `--max-duration` | | Filter op lengte in seconden (livestreams worden altijd overgeslagen) |
| `-r, --resolution` | `1280x720` | `BxH` of `720p` (16:9) |
| `--fps` | `30` | Doel-framerate |
| `-m, --mode` | `pad` | `pad` = zwarte balken, `crop` = bijsnijden, `stretch` = uitrekken |
| `--clip-length` | | Knip in clips van zoveel seconden |
| `--min-clip` | halve clip | Restclip korter dan dit wordt weggegooid |
| `--frames` | | Ook losse frames exporteren |
| `--frame-fps` | = `--fps` | Frames per seconde voor de export |
| `--frame-format` | `jpg` | `jpg` of `png` |
| `--dedup` | | Na afloop vergelijkbare frames wegfilteren (zie hieronder) |
| `--dedup-threshold` | `10` | Hoe streng (0–64) |
| `--plain` | | Geen kleuren en geen bewegende voortgang |
| `--no-audio` | | Audio verwijderen |
| `-o, --output` | `data` | Uitvoermap |
| `--playlist` | | Bij een playlist-link alle video's ophalen |
| `--keep-raw` | | Originele download bewaren |
| `--force` | | Opnieuw verwerken, ook als het al gedaan is |
| `--crf` / `--preset` | `20` / `medium` | Kwaliteit en snelheid van de encoder |
| `--cookies-from-browser` | | Bijv. `chrome` voor video's waarvoor je ingelogd moet zijn |

## dedup_frames.py: alleen unieke frames

Video's hebben veel bijna identieke frames, bijvoorbeeld als de camera stilstaat of de handen even niet bewegen. Om te labelen (bijv. voor YOLO) wil je die niet allemaal.

```powershell
python dedup_frames.py                      # data/frames -> data/frames_unique
python dedup_frames.py data -t 14           # strenger: alleen echt andere beelden houden
python dedup_frames.py data --scope video   # alleen binnen dezelfde video vergelijken
python dedup_frames.py data --extract 2     # eerst 2 frames/s uit data/videos halen
python collect.py -k keywords.txt --frames --frame-fps 2 --dedup   # direct na het downloaden
```

**Hoe het werkt:** elk frame krijgt een *perceptual hash*. Dat is een vingerafdruk van 64 bits die beschrijft hoe het beeld eruitziet, niet de exacte pixels. Frames worden op volgorde langsgelopen en vergeleken met **alle** frames die al bewaard zijn. Verschillen er hoogstens `--threshold` bits met één daarvan, dan is het een duplicaat. Lege frames (zwart beeld, overgangen) worden ook weggefilterd.

| Drempel `-t` | Effect (getest op een demontagevideo, 3 frames/s) |
|---|---|
| `0` | alleen identieke frames weg (99% blijft) |
| `6` | licht filteren (70% blijft) |
| `10` (standaard) | zelfde scène met kleine verschuiving telt als dubbel (43% blijft) |
| `14` | alleen duidelijk andere beelden (30% blijft) |

De originele frames blijven staan. De unieke frames komen in `frames_unique/` en `dedup_report.csv` zegt per frame of het uniek, dubbel (en van welk frame) of leeg is. Met `--delete` worden de duplicaten echt verwijderd.

> Voor **HAR** is de beweging zelf de informatie. Gebruik ontdubbelde frames voor het labelen van objecten en gereedschap, en de volledige video's of clips voor het trainen op acties.

## split_dataset.py

```powershell
python split_dataset.py data --train 0.7 --val 0.15 --test 0.15 --seed 42 --copy
```

Er wordt **per bronvideo** gesplitst: clips uit dezelfde video komen nooit in zowel train als test. Anders lekken bijna identieke beelden door en zijn de scores te mooi. De splitsing gebeurt per label. Vanaf 3 video's per klasse krijgen val en test elk minstens één video. De vaste `--seed` maakt de splitsing reproduceerbaar.

## Uitvoer

```
data/
├── videos/<label>/   omgezette video's of clips (..._clip000.mp4, ...)
├── frames/<label>/   (met --frames) één map per video/clip
├── frames_unique/    (na ontdubbelen) alleen de unieke frames, zelfde mappen
├── dedup_report.csv  per frame: uniek / dubbel (van welk frame) / leeg
├── manifest.csv      per bronvideo: link, zoekterm, label, titel, duur, oude en nieuwe resolutie/fps
├── clips.csv         per uitvoerbestand: label, pad, start/eind (s) in de bronvideo
├── splits/           train.csv, val.csv, test.csv, classes.txt
└── dataset/          (met --copy) <split>/<label>/clip.mp4
```

Paden in de CSV's zijn relatief aan `data/`, dus je kunt de map verplaatsen of delen. Video's die al met dezelfde instellingen verwerkt zijn, worden overgeslagen: je kunt zoektermen of links toevoegen en het script gewoon opnieuw draaien.

## Tests

```bash
python -m unittest discover -s tests -v
```

De tests hebben geen internet, venster of ffmpeg nodig. Ze controleren het inlezen van zoektermen en links, het ontdubbelen, het splitsen en de Linux-functies van de app.

## Belangrijk

- **Zoekresultaten zijn ruis.** Een video bij "unscrewing" bevat ook andere acties, en clips van 10 s zijn *zwak gelabeld*: het label geldt voor de video, niet voor elke clip. Gebruik deze data voor pre-training of om mee te beginnen, en controleer of verfijn de labels in CVAT of Label Studio. Gebruik voor de evaluatie bij voorkeur handmatig gelabelde DUPLO-opnames.
- **Privacy.** DUPLO-opnames kunnen herkenbare personen tonen. Verwerk die lokaal en upload ze niet zonder waarborgen naar externe cloudomgevingen.
- **Rechten.** Download alleen video's die je voor onderzoek mag gebruiken. Het manifest bewaart de bron van elke video.
