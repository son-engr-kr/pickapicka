# Pickapicka

**[son-engr-kr.github.io/pickapicka](https://son-engr-kr.github.io/pickapicka/)** · [Download](https://son-engr-kr.github.io/pickapicka/#download)

Cull and edit a shoot on your own machine. Scores every frame for sharpness and
exposure, groups them into scenes, suggests what to keep — then gives you a
non-destructive editor for the ones you do.

Built for post-shoot triage on a few hundred to a few thousand frames. Runs
entirely locally; nothing is uploaded. The installed app checks GitHub for new
versions and updates itself in one click ([Updating](docs/install.md#updating));
Preferences turns the check off.

Called Picture Classifier up to 0.9.0; [upgrading from it](docs/install.md#upgrading-from-picture-classifier).



https://github.com/user-attachments/assets/0e347ade-1275-46f8-acc5-1e2b6cb20fc5



[![Video guide: getting started with v0.9.0 (2:51)](docs/images/guide.jpg)](https://youtu.be/y_Lt25yDufM)

![The grid](docs/images/grid.jpg)

Decide with one key per frame, filter by decision, and let the per-scene
suggestion do the first pass. Subject detection puts the frames that missed the
car at the bottom, and measures sharpness on the car rather than on the whole
frame.

![The editor](docs/images/editor.jpg)

Exposure through to a tone curve, local adjustments on radial, gradient and
brush masks, crop and straighten, film emulation, watermarks — all
non-destructive, and all previewed at the resolution you will export at.

## Install

On a Mac (Apple Silicon), paste this into Terminal and press Return; it asks
for your password once and opens the app:

```bash
curl -fsSL https://son-engr-kr.github.io/pickapicka/install.sh | bash
```

Prebuilt installers for **macOS** (Apple Silicon) and **Windows** (x64) are
also on the [Releases page](https://github.com/son-engr-kr/pickapicka/releases):
download, run, launch. Both are unsigned, so the first launch needs
System Settings → Privacy & Security → Open Anyway on macOS (right-click →
Open before macOS 15), or More info → Run anyway on Windows. The Terminal line
above skips that step. Step by step: [docs/install.md](docs/install.md).

With [uv](https://github.com/astral-sh/uv), on any platform including Linux:

```bash
uv tool install git+https://github.com/son-engr-kr/pickapicka
pickapicka serve
```

Installing from source, and the CLI, are in [docs/install.md](docs/install.md).

## First run

`pickapicka serve` opens a landing page. The first time, it asks where to keep your
projects, a workspace folder kept apart from your photos, and offers a default.
Then create a project by name, point it at your photos (the wizard says how many
it found there), and say what the shoot is *of* if it has a subject. Scoring
runs once; after that the project opens where you left it.

Your photos are never moved or modified. Everything the app decides lives in the
project's own folder, in a `picks.json` that points at them.

Launched as an app, it opens with a short intro and a chime; Preferences turns
the sound off. The app lives in its browser tab: it quits about fifteen seconds
after its last tab closes (once an export or scoring that is still running has
finished), and opening it again while it runs brings it up in a fresh tab and
closes the old one. `pickapicka serve` from a terminal runs until it is stopped.

## What it does

**One window, three places**: a bar across the top names the project (click it
to switch to another) and has three tabs, **Projects**, **Cull** and **Edit**,
with what is running in the background, Export, Preferences and help beside
them.

**Culling**: per-frame blur and exposure scores, per-scene pick/review/reject
suggestions, scenes by folder or by EXIF time gap, one-key decisions, focus
peaking that measures edge steepness rather than contrast, a loupe, HDR bracket
auto-merge, subject and face grouping, and a mark on photos where somebody has
their eyes shut.
→ [docs/culling.md](docs/culling.md)

**Editing**: AI denoise on the RAW itself, a RAW's lens corrected the way its
camera does it, the full slider set plus a tone curve, up to 16 layers each built
from shapes that add, subtract and intersect, crop and straighten, defocus and
motion and bloom and mosaic, film emulation built as a chain rather than a
filter, watermarks from EXIF templates, presets that carry only the parts you
tick, and twenty looks to start from (pastel, cinematic, film, black and white,
comic and more) that leave each photo's brightness as it was. Finish one photo of
a series and the rest take its edit, each with its exposure and white balance
matched to it. Somebody blinked: they get their own eyes back from another frame.
→ [docs/editing.md](docs/editing.md)

**With an AI assistant**: Claude Code or another assistant that runs commands
can look at the photos, cull, apply looks and export through the `pickapicka`
command, each change showing in the open window as it is made.
→ [docs/assistant.md](docs/assistant.md)

**Projects**: workspaces holding projects by name, three folder layouts, RAW
treated as first-class, re-link when a folder moves, and delete that renames
rather than deletes.
→ [docs/projects.md](docs/projects.md)

## Keyboard

`P` pick · `R` reject · `V` review · `U` clear (each decides the highlighted
photo and moves to the next) · `1`–`5` stars, `0` none · `6`–`9` colour
labels · `←` `→` move · `[` `]` a screen on or back · `Enter` viewer ·
`C` compare · `E` edit · `,` `.` exposure down or up a third of a stop
(`<` `>` a stop), on the selection when there is one · `I` photo info · `X`
select · `D` download the selection · `B` subject boxes · `K` focus peaking ·
`L` loupe · `?` every shortcut · `⌘,` / `Ctrl+,` preferences

In the viewer: a click zooms to 100% there · scroll or pinch zooms · drag pans ·
`F` fit ↔ 100% · `+` `-` zoom · `Tab` hide the bars · `S` straighten (drag
along a line that should be level)

In the editor: `O` `D` `R` `G` `B` add an object, depth, radial, gradient or brush
mask · `\` show the mask · `Del` remove it · `C` hold the original · `F` fit ↔ 100% ·
`⌘Z` / `Ctrl+Z` undo · `⇧⌘Z` / `Ctrl+Y` redo

A bar along the bottom of the culling screen, the viewer and the editor shows
the keys for where you are, and `?` opens the full list, by screen. Hovering any
button shows what it does and its shortcut. The first time you open a project,
and the first time you open the editor, a guided tour walks through the
screen; the shortcut list replays it.

## Built on

numpy, OpenCV and Pillow for the pipeline; `onnxruntime` with YOLOX-tiny
(Apache-2.0) for subject detection; `insightface` for faces, and MediaPipe's face
mesh (Apache-2.0) for their eyes; scikit-learn for the grouping; FastAPI and
vanilla JS for the interface; rawpy for RAW, and
[RawNIND](https://github.com/trougnouf/rawnind_jddc)'s UtNet2 by Benoit Brummer
and Christophe De Vleeschouwer (CC BY 4.0) to denoise it.

No PyTorch, no framework in the browser, no network.

## Docs

- [Install and run](docs/install.md) — every install route, the CLI
- [Culling](docs/culling.md) — scoring, scenes, subjects, people
- [Editing](docs/editing.md) — the pipeline and every stage in it
- [Projects and files](docs/projects.md) — layouts, RAW, persistence
- [With an AI assistant](docs/assistant.md): the command line an assistant works with
- [Development](docs/development.md) — tests, releasing

## License

MIT — see [LICENSE](LICENSE).
