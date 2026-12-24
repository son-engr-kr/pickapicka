# Development

## Running the tests

```bash
uv run pytest tests/          # all of it
```

pytest is in the `dev` dependency group, which uv installs by default, so that
line needs no flags. Every suite also runs on its own, and reports the same
count either way:

```bash
uv run python tests/test_editing.py      # the grade pipeline and masks
uv run python tests/test_grading.py      # colour wheels, HSL, split tone
uv run python tests/test_healing.py      # spot, heal, clone
uv run python tests/test_redeye.py       # red-eye and pet-eye
uv run python tests/test_segment.py      # automatic-mask segmentation
uv run python tests/test_rangemask.py    # selection by tone and by colour
uv run python tests/test_sharpening.py   # texture, dehaze, denoise, sharpen
uv run python tests/test_lens.py         # distortion, CA, vignetting
uv run pytest tests/test_tiff.py         # reading the tags of a RAW's TIFF
uv run pytest tests/test_lensdata.py     # each maker's lens correction, read from its file
uv run pytest tests/test_lens_correction.py  # a corrected RAW, the same in every view
uv run python tests/test_lut.py          # .cube parsing and application
uv run python tests/test_transform.py    # crop, straighten, perspective
uv run python tests/test_geometry.py     # crop and straighten
uv run python tests/test_film.py         # the film chain
uv run python tests/test_watermark.py    # camera names, EXIF, stamping
uv run python tests/test_objects.py      # subject detection
uv run python tests/test_cluster.py      # grouping settings
uv run python tests/test_userstate.py    # remembered view, presets
uv run python tests/test_paths.py        # app-data dirs, legacy migration
uv run python tests/test_folderinfo.py   # what the setup screens say about a folder
uv run python tests/test_metadata.py     # EXIF and colour profile on export
uv run python tests/test_exporting.py    # export names, sizes, formats, copying
uv run python tests/test_portrait.py     # skin smoothing
uv run python tests/test_portrait_lines.py  # wrinkles, neck lines, dark circles
uv run python tests/test_reshape.py      # face shape warps
uv run pytest tests/test_faceparams.py   # a face's own portrait settings
uv run pytest tests/test_strayhair.py    # stray hair, on a drawn head whose background is known
uv run pytest tests/test_clothes.py      # clothes wrinkles, on a drawn garment that is known ironed
uv run pytest tests/test_bodyshape.py    # body shape and its joints, on a drawn person (tests/madebody.py)
uv run pytest tests/test_edges.py        # masks moved onto a photo's edges, on a drawn outline that is known
uv run pytest tests/test_clickmask.py    # what a click selects; the model checks skip until it is downloaded
uv run pytest tests/test_depthmask.py    # the scale of distances; the model checks skip until it is downloaded
uv run pytest tests/test_found_masks.py  # object, depth and automatic masks through the server
uv run pytest tests/test_aifill.py       # AI fill; the model checks skip until it is downloaded
uv run pytest tests/test_facemesh.py     # shut eyes; the model checks skip until it is downloaded
uv run pytest tests/test_openeyes.py     # eyes taken from another photo, on made-up heads
uv run pytest tests/test_genfill.py      # generative fill; the model check skips until it is downloaded
uv run pytest tests/test_modelstore.py   # downloading, resuming, deleting optional models
uv run pytest tests/test_raw_range.py    # what a RAW holds above white and between two levels
uv run pytest tests/test_tones.py        # Highlights and Shadows by area, light past white in every view
uv run pytest tests/test_denoise.py      # AI denoise round a stand-in for its model
uv run pytest tests/test_matching.py     # a series matched to one finished photo
uv run pytest tests/test_fairskin.py     # the fair skin guide's sliders, on made-up skin under a known light
uv run pytest tests/test_guides.py       # the other guides': subjects, light and colour, on made-up photos
uv run python tests/test_app_entry.py    # the bundled app starting with no console
uv run python tests/test_launch.py       # the launch intro's address and chime
uv run pytest tests/test_updater.py     # update checks, checksums, the install scripts
uv run pytest tests/test_imfile.py      # image files on Korean and other non-ASCII paths
uv run pytest tests/test_scenes.py      # folder and time-gap scene grouping
uv run pytest tests/test_languages.py   # which language a page gets, and that each has words for everything
```

Most suites collect their own `test_*` functions out of `globals()` and call
them. Two things follow, and both have bitten:

- **The runner has to be the last thing in the file.** A test defined below it
  does not exist when it collects, so it is skipped without a word.
  `test_editing.py` ran 37 of 97 that way while printing a pass;
  it now asserts that what it collected matches what the file declares.
- A test that takes a pytest fixture cannot be called by such a loop.
  `test_redeye.py` (monkeypatch) and `test_segment.py` (skipif on the
  downloaded model) hand `__main__` to `pytest.main` instead of skipping.

They lean on properties rather than golden images: that a window of a render
matches the same part of the whole render, that a neutral setting is a genuine
no-op, that grain does not change size with the render resolution. Those are the
things that broke in practice.

## Changing a screen

The page is `src/pickapicka/web/`: `index.html`, `style.css` and `app.js`, plain
and without a build step, read from disk on each request, so a reload shows a
change. What it looks like, and the rules it keeps to, are in
[docs/design.md](design.md).

The pictures in the README, the guides and on the website are 1440 by 828 at a
scale of 5/3, of a made-up shoot: public-domain photos of Yellowstone, nearly all
by the National Park Service, from Wikimedia Commons. A new picture keeps to
photos that anybody may use, and shows nobody who could be recognised.

## Languages

The interface comes in English, Korean, Japanese and Simplified Chinese
(Preferences → General). It is written in English, in `index.html`, `app.js` and
the server's messages, and the English is the key a translation is found by:

```js
tr("Undo")                          // a sentence as it is
tr`Move ${plural(n, "photo")} to ${name}?`   // the key is "Move {0} to {1}?"
trs(err.detail)                     // what the server said, always in English
```

Text in `index.html` needs nothing: `web/i18n.js` goes through the page once,
before `app.js` reads it, and takes an element with words of its own as one
sentence ("Press <0>?</0> any time to open this."). `data-as-is` leaves an element
alone, and `data-sense` tells two uses of one word apart.

The words are in `web/lang/<tag>.json`, in three parts. `terms` are the names of
controls, of culling and of the app's looks, by the groups somebody can keep in
English; `text` is the rest of the page; `server` is what the server says. In a
translation:

- `[[Exposure]]` is that control's name, whichever language it is shown in. A
  sentence that names a term has to write it so.
- `{0}` stays, in any order. One that only agrees in English
  (`${n === 1 ? "is" : "are"}`) is left out.
- Korean writes both forms of a particle after a word it cannot know, `을(를)`,
  and the page picks one.

After changing or adding a sentence:

```bash
uv run python tools/languages.py             # what is missing, unused or wrong
uv run python tools/languages.py --todo ko   # the missing ones, as JSON to fill in
```

`tests/test_languages.py` fails until every language has it. A sentence is
better whole than put together from pieces: other languages have another order.
Text that is saved or compared stays in English, and is translated where it is
shown ("Person 3" in a project is shown as 인물 3).

A new language is a line in `LANGUAGES` (`language.py`), its file, and the fonts
it needs in `style.css` (`:root:lang(...)`).

## The makers' lens corrections

`lensdata.py` reads the correction a RAW file carries. No maker documents its
own, so each was checked against the JPEG the camera put inside the same RAW. A
few hundred patches were found in both that JPEG and the plain decode, and where
the correction puts them was compared with where the camera did. What was left
over, as the median distance in percent of half the frame's diagonal (0.02 is
about a pixel at 33 MP), over 32 files from 31 bodies:

| Maker | Bodies | Left over |
|---|---|---|
| Sony | A7 IV, A7C II, A6400, RX100 VA, ZV-1 | 0.002 to 0.012 |
| Nikon | Z 5, Z 6, Z 30, Z 50, Z fc | 0.002 to 0.014 |
| Olympus, OM | E-M1, E-M10 III, TG-6, OM-1, OM-5 | 0.004 to 0.006 |
| Panasonic | S5, G9, G100, LX100, TZ200 | 0.007 to 0.022 |
| Fujifilm | X-T2, X-T30, X-T5, X100V, X-E4 | 0.010 to 0.033 |
| Fujifilm | X-S10 | 0.077 |
| DNG | DJI FC220, FC6310; Pixel 4a; Leica Q2 | 0.014 to 0.054 |
| DNG | DJI FC7303 | 0.090 |

The FC7303's JPEG is 1% tighter than its DNG asks for in the middle and the same
at the corners; the file is followed. Canon (R, R5) and the iPhone 12 Pro have
nothing that is read.

Three things differ from darktable and RawTherapee, where the JPEGs said so:

- **Sony's values run from the middle to the corner**, at i / (n - 1), and not
  half a step further out. Over the 12 files with real distortion that leaves
  0.026% against 0.036%, and it is closer in every one.
- **Sony's shading table is not applied.** The camera has lit the corners in the
  RAW already: RAW and JPEG are equally bright there, within 0.08 stops, where the
  table asks for 0.74, and the RAW's photon noise grows towards the corners as a
  multiplied signal's does.
- **Fujifilm's knots are even in the radius squared**, and its table is read
  before the zoom that fills the frame.

A Nikon's light is scaled by the share its Vignette control gave the JPEG, which
matches within 0.05 stops on a Z 6 and a Z fc and falls 0.2 short on a Z 50.

The correction is one cubic pass over the frame, colour by colour where they part:
about 0.13 s at 33 MP and 0.02 s on the preview, on an M5 Pro.

## Windows

Development happens on macOS, and every Windows-only bug so far passed there:
a windowed exe starting with no stdout, paths split on `/` where Windows uses
`\`, and OpenCV unable to open a path with Korean in it. Three things now
catch that class of bug before a user does:

- **Tests** (`.github/workflows/tests.yml`) runs the whole suite on Windows and
  macOS on every push and pull request.
- The **Build Windows app** and **Build macOS app** workflows start the built
  app, then run `packaging/smoke_score.py` against it: it creates and scores a
  project the way the UI does, with the home folder, the workspace and the
  photos all on Korean paths with spaces, and reads every thumbnail and image
  back.
- `cv2.imread` / `cv2.imwrite` hand the path to the C runtime as a narrow
  string, which Windows reads in the ANSI code page. Use `imfile.imread` /
  `imfile.imwrite`, which open the file in Python and pass OpenCV the bytes;
  `tests/test_imfile.py` fails on any direct call left in the package.

Text files are always opened with an explicit `encoding="utf-8"`: the Windows
default is the ANSI code page too (cp949 on a Korean system).

## Cutting a release

A release is cut by pushing a `v*` tag. Two GitHub Actions fire on it and
both attach their output to the **same** GitHub Release:

- **Build macOS app** builds the `.app` and packages a `.pkg`.
- **Build Windows app** builds the PyInstaller bundle and wraps it in an
  Inno Setup installer (`setup.exe`).

```bash
# 1. bump "version" in pyproject.toml, then:
git commit -am "chore: bump to 0.1.4"
git tag v0.1.4
git push origin main v0.1.4
```

The tag push triggers both workflows; build artifacts publish to the
GitHub Release automatically, with no manual upload. To dry-run a platform build
*without* cutting a release, use **Actions → Build … app → Run workflow**
(workflow_dispatch); it uploads an artifact instead of publishing a release.

## The website

The landing page at <https://son-engr-kr.github.io/pickapicka/> lives in
`site/`: `index.html` and `style.css` are the page, and `build.py` fills in the
latest release (version, date, a direct link and size for each installer) and
copies in the screenshots, icons and fonts from the rest of the repository, so
none of them is kept twice. It uses only the standard library:

```bash
python3 site/build.py /tmp/site && python3 -m http.server -d /tmp/site 8000
```

The **Website** workflow (`.github/workflows/pages.yml`) builds and deploys it
to GitHub Pages on a push that touches any of those files, and after each
release build. A release published by the build workflows' own token fires no
`release` event, so it follows the builds instead, and waits until the release
has both installers.
