# Coral Bay Highway – Mario Kart Wii Custom Track

Eigenständige Küstenhighway-Strecke für den Slot **Luigis Piste** (`beginner_course`).
Layout, Modelle, Texturen und Schilder sind neu erstellt; es ist kein Port einer bestehenden Strecke.

![Übersicht](release/preview/Overview.png)

## Installation

| Datei | Ziel auf der Disc / im Riivolution-Patch |
|---|---|
| `release/Race/Course/beginner_course.szs` | `/Race/Course/beginner_course.szs` |
| `n_Circuit32_n.brstm` (nicht im Repo) | `/sound/strm/n_Circuit32_n.brstm` |
| `n_Circuit32_f.brstm` (nicht im Repo) | `/sound/strm/n_Circuit32_f.brstm` |

Die beiden Musikdateien nutzt das Spiel auch für Marios Piste. Vorher Originale sichern.
Mehrspieler: das Spiel lädt `beginner_course_d.szs`; dafür kann dieselbe SZS unter diesem Namen kopiert werden.

## Technik

- 3 Runden, ca. 149.000 Einheiten pro Runde, 28 Itemboxen, 84 CPU-Punkte, 58 Checkpoints (12 Key), 20 Respawns, 3 Eröffnungskameras
- 45.654 Dreiecke, 28 Texturen, Alpha-Vegetation, gebackenes Sonnenlicht und Schatten
- Animiert (CHR0/SRT0): Windräder, Boote, Möwen, Meer, Wasserfall, Boostfelder

## Neu bauen

Benötigt Python (numpy, scipy, opencv, pillow, shapely), Node mit Playwright, ffmpeg und
[Wiimms SZS Tools](https://github.com/Wiimm/wiimms-szs-tools) im `PATH`.

    python3 tools/textures.py build/tex
    python3 tools/build_track.py build/tex build/course.d <entpackte Basisstrecke>
    wszst create build/course.d --szs -o --dest release/Race/Course/beginner_course.szs
    python3 tools/verify.py build/course.d build/track.json

`<entpackte Basisstrecke>` liefert nur `itembox.brres` und `posteffect/`.
`tools/brstm.c` wandelt PCM in eine geloopte BRSTM um.
