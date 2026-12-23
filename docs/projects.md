# Projects and files

![The start screen: the project opened last large, six others beside it, each with its line of decisions](images/start.jpg)

- **Workspaces & projects**: pick a workspace folder, then create projects
  inside it *by name* (DaVinci-Resolve style). The start screen shows the
  projects of a workspace as pictures, the one opened last the largest, each
  with its line of decisions (a tick a photo: green picked, amber to review,
  red rejected, grey undecided), so what is half done stands out. On first
  launch it explains the workspace and offers `Pickapicka-Projects` in your
  home folder; choosing a folder that already holds photos gets a warning,
  since the workspace should be separate from them. The new-project wizard
  counts the photos in the folder you pick and stops you at a folder with none.
  Photos are referenced by path; if a photo folder moves, the app offers to
  **re-link** it (matching by folder structure, then by file name). A folder
  holding none of the photos is turned down with the old place kept, and one
  holding only some asks before it is used. **Deleting a project never touches
  your photos**: it renames the project folder to `<name>.deleted-<timestamp>`
  and hides it from the list. Decisions and edits stay inside, so renaming the
  folder back restores it.
- **A workspace is a plain folder** you choose; the app keeps nothing in it but
  project folders, and the workspace list itself is in `state.json`. **Merge
  into…** (Preferences → Workspaces) moves every project of a workspace into
  another one, listed or a new folder, deleted ones too so they can still be
  restored. A name already taken gets the old workspace's name added, as
  `wedding (Old-Projects)`. The old workspace then leaves the list, and its
  folder is deleted only if nothing else is in it; a project that could not
  move (the open one, say) keeps it listed.
- **Where a project is kept**: Preferences → Workspaces → **Keep new
  projects** chooses between *in the workspace* (above) and *with the photos*,
  a hidden `.pickapicka/<name>/` inside the photo folder. Kept with the photos,
  the project travels with them: move or copy the photo folder and the project
  goes along, with nothing to re-link. Every scan skips `.pickapicka/`, so its
  thumbnails are never scored. Changing the setting offers to move the existing
  projects across (the open one stays put until it is closed). A project kept
  with its photos is in every workspace's list; if its photo folder has moved,
  its card says so and clicking it asks where the folder went.
- **Selecting projects** (the **Select** button above the list) moves the
  chosen ones into their photo folders or into any workspace, or **merges** two
  or more into a new project over the folder their photos have in common.
  Decisions, stars, labels and edits are carried across by each photo's path
  (the most recent call wins where two projects disagree), including onto a
  merged HDR result that is detected again and onto a RAW that now takes the
  place of the JPEG a project had scored. Everything else is scored again.
  Top-level folders under the common folder that belong to none of them are
  left out, and so are the folders a project left out, where the merged project
  can express that (the preview names the ones it cannot). What any project
  detected (subjects, faces) is detected; a setting they disagree on goes back
  to its default. Scenes by folder would make each project one scene, so a
  merged project groups by time gap unless one of the projects already covered
  the whole common folder. The preview shows how many photos the merged project
  will have against the projects' total before anything is written. People
  names are made again, and the original projects are kept.
- **Moving to another drive**: move the folders with Finder (or Explorer), then
  let the app catch up, all at once rather than a project at a time.
  - A **workspace** whose folder moved is flagged above the project list and
    in Preferences → Workspaces; **Locate…** points it at the new place, and
    its projects, recents and remembered views follow.
  - **Photos** of workspace projects: re-link one project (the banner above the
    list starts it, and asks which one when several cannot find their photos).
    The app works out which folder moved (`/A/Photos` → `/B/Archive` from
    `/A/Photos/2024/x` → `/B/Archive/2024/x`) and offers the other projects
    whose photos were in it, each checked against a sample of its photos at
    the new place.
  - Photos on a **drive that is not connected** have not moved: the banner,
    the project's card and the re-link dialog name the drive, and plugging it
    back in is all they need. The one offered first for a re-link is the one
    opened last whose drive is there.
  - Projects **kept with their photos** moved along with them. **Find
    projects…** looks through a folder or drive for every `.pickapicka`
    project in it and lists them. One the app knew somewhere else is
    recognised by an id kept in its `picks.json` and moved in the list rather
    than listed twice; a project not opened since this version has no id yet,
    so its old entry is removed by hand.
  The app never moves photos itself.
- **Exports** go to a dated folder in `~/Downloads` unless you choose another,
  the same place a quick download goes.
- **See how it works**: an animated walk-through of the above, from the photo
  folder to the workspace, a project pointing at the photos, the work filling
  the project, and what deleting and exporting do. It plays on the first-launch
  screen, and **See how it works** in the start screen's workspace menu or
  **What is a project?** in the new-project wizard replays it.

## Folder layouts

All three of these are supported. Switch scene grouping (by folder vs. by
time gap) inside the app.

```
# Flat
my-photos/
  IMG_0001.JPG
  IMG_0002.JPG
  picks.json   (auto-created)
```

```
# Pre-grouped folders (each subfolder becomes a scene)
wedding-2025/
  Scene_001/
    IMG_0001.JPG
  Scene_002/
    IMG_0010.JPG
  picks.json
```

```
# Project root with a JPEG subfolder (the wizard asks, see below)
shoot/
  RAW/
  JPEG/
    Scene_001/
      IMG_0001.JPG
  picks.json   (at shoot/)
```

Supported extensions: `.jpg`, `.jpeg`, `.png` plus common RAW formats
(`.cr2`/`.cr3`, `.nef`, `.arw`, `.raf`, `.rw2`, `.orf`, `.dng`, …),
case-insensitive. When a shot has both a RAW and a same-named JPEG, the RAW is
used. If the two live in separate trees, `RAW/` and `JPEG/` say, name them under
**RAW and JPEG in separate folders** in the new-project wizard. Videos and
sidecars are ignored.

Two files with the same name in different subfolders of one scene (two camera
bodies, or a counter that wrapped) are two photos. A RAW and a JPEG of the same
name are one shot when they share a folder or sit in folders of the same name
(`RAW/A` beside `JPEG/A`).

Every subfolder is scanned. A folder that is not part of the shoot (video
stills, exports, a working folder for a trailer) can be left out under
**More → Folders…**; the project remembers it in `ignored_dirs` and no scan
looks inside it again.

## How decisions are persisted

Everything lives in `<photo_dir>/picks.json` next to your images. Re-scoring
preserves your pick/review/reject decisions, stars, colour labels, edits and
saved edit slots by relative path, along with the scene grouping and the folders
left out. Re-clustering resets cluster labels and priorities (face indices
change), but per-photo decisions are kept.

Caches (`picks.json.thumbs/`, `picks.json.faces/`,
`picks.json.embeddings.npy`) are recreated on demand and safe to delete.

## Where the app keeps its own files

Nothing about your photos lives here — that is all in `picks.json`. This is the
app's own state: the workspace list, recent projects, the remembered per-project
view, and saved edit presets.

| | macOS | Windows | Linux |
| --- | --- | --- | --- |
| `state.json` | `~/Library/Application Support/pickapicka/` | `%LOCALAPPDATA%\pickapicka\` | `~/.local/share/pickapicka/` |
| model weights | `~/Library/Caches/pickapicka/models/` | `%LOCALAPPDATA%\pickapicka\Cache\models\` | `~/.cache/pickapicka/models/` |
| `app.log` (Windows) | | `%LOCALAPPDATA%\pickapicka\app.log` | |

Linux honours `$XDG_DATA_HOME` and `$XDG_CACHE_HOME` if they are set.

The Windows app runs with no console, so what it would have printed goes to
`app.log` instead. If it misbehaves, that file says why.

The split is by what it costs to lose. `state.json` cannot be regenerated, so it
sits in the data directory and gets backed up. The app also keeps ten copies of it,
one for each of the last days it changed on, in `settings-copies/` beside it. If the
project list is ever empty while a copy still has projects that are there, the start
screen offers to **Restore** it, and keeps what was added since. A `state.json` that
cannot be read is never written over: it is set aside as `state.json.damaged-…`, and
the start screen says so. Projects are in their own folders, so losing this file never
loses a decision or an edit. The YOLOX weights (~20 MB)
re-download on demand, so they sit in the cache directory and stay out of every
Time Machine snapshot — deleting them only costs one download.

Versions up to 0.5.0 kept both in `~/.picture-classifier/`, and 0.6.0 through
0.9.0, when the app was called Picture Classifier, in the directories above with
`picture-classifier` in place of `pickapicka`. The first run of any `pickapicka`
command, which includes launching the app, moves either kind of old install
across and prints what it moved. It will not overwrite anything already at the
destination, and it leaves an old directory in place if there is anything in it
that it did not move.

InsightFace's face models are the one exception: they stay in `~/.insightface/`,
which is that library's own location, shared with any other tool on the machine
that uses it. Redirecting them would force a several-hundred-MB re-download and
duplicate a cache that is meant to be shared.
