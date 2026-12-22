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
uv run pytest tests/test_aifill.py       # AI fill; the model checks skip until it is downloaded
uv run pytest tests/test_genfill.py      # generative fill; the model check skips until it is downloaded
uv run pytest tests/test_modelstore.py   # downloading, resuming, deleting optional models
uv run pytest tests/test_raw_range.py    # what a RAW holds above white and between two levels
uv run pytest tests/test_tones.py        # Highlights and Shadows by area, light past white in every view
uv run pytest tests/test_denoise.py      # AI denoise round a stand-in for its model
uv run python tests/test_app_entry.py    # the bundled app starting with no console
uv run python tests/test_launch.py       # the launch intro's address and chime
uv run pytest tests/test_updater.py     # update checks, checksums, the install scripts
uv run pytest tests/test_imfile.py      # image files on Korean and other non-ASCII paths
uv run pytest tests/test_scenes.py      # folder and time-gap scene grouping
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

- **Build macOS app** — builds the `.app` and packages a `.pkg`.
- **Build Windows app** — builds the PyInstaller bundle and wraps it in an
  Inno Setup installer (`setup.exe`).

```bash
# 1. bump "version" in pyproject.toml, then:
git commit -am "chore: bump to 0.1.4"
git tag v0.1.4
git push origin main v0.1.4
```

The tag push triggers both workflows; build artifacts publish to the
GitHub Release automatically — no manual upload. To dry-run a platform build
*without* cutting a release, use **Actions → Build … app → Run workflow**
(workflow_dispatch); it uploads an artifact instead of publishing a release.

## The website

The landing page at <https://son-engr-kr.github.io/pickapicka/> lives in
`site/`: `index.html` and `style.css` are the page, and `build.py` fills in the
latest release (version, date, a direct link and size for each installer) and
copies in the screenshots, icons and font from the rest of the repository, so
none of them is kept twice. It uses only the standard library:

```bash
python3 site/build.py /tmp/site && python3 -m http.server -d /tmp/site 8000
```

The **Website** workflow (`.github/workflows/pages.yml`) builds and deploys it
to GitHub Pages on a push that touches any of those files, and after each
release build. A release published by the build workflows' own token fires no
`release` event, so it follows the builds instead, and waits until the release
has both installers.
