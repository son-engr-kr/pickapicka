# Culling

Getting from a card full of frames to the ones worth keeping. The grid is the
whole job: decide, filter, move on.

![The culling screen: nine photos of a scene with a line under each in the colour of its decision, the scenes on the left, the photo's details on the right](images/grid.jpg)

## The screen

- **The top bar**: the project's name (a menu of recent projects to switch to),
  the tabs **Projects**, **Cull** and **Edit**, a note of anything running in
  the background (an export, a re-score, face grouping), Export, `?`,
  Preferences and Quit. The editor opens under it, so the tabs always say where
  you are, and leaving the editor by a tab asks first about an unsaved edit. The
  viewer and Compare cover it, which leaves the photo the height.
- **The line of decisions**: a shoot is drawn as one line, a tick a photo in the
  order they were taken, green for a pick, amber for review, red for a reject
  and grey while undecided. The whole shoot's is at the top of the sidebar, each
  scene has its own under its name, and so has each project on the start screen,
  so how far along something is, and where its good stretches are, is seen
  without reading a number. The scene's line above the grid can be clicked: it
  marks what is on screen and takes you to the photo you click. The same colour
  runs under a photo wherever it is shown.
- **The sidebar** starts with the whole shoot, then lists the scenes, each with
  how many are left or picked. People, Subjects and Grouping are folded away
  below them.
- **Scene previews**: up to four small photos under each scene, so a scene is
  known by what is in it rather than by its number. Its picks come first; until
  there are four, the rest are the best-looking photo (lowest badness) of each
  stretch of the scene's time, leaving out rejects. In the scene that is open,
  clicking one puts the cursor on that photo. Preferences → Screen turns them
  off.
- **The row above the grid** has the filters, each with how many photos it would
  show in this scene, stars, colour label and order, how many photos are on
  screen, focus peaking, Compare, the info panel, and **More** for what acts on
  a whole scene or project. In a narrower window stars, label and order go
  behind a button.
- **The grid scrolls.** 1, 2, 4 or 8 per screen sets how large photos are, and
  the grid then picks the rows and columns that show them largest: upright
  photos stand four in a row, and 8 shows nine when three rows of three make
  them larger. The arrow keys scroll a row at a time to keep the cursor in view,
  `[` `]` move a screen, and the scene's line says which photos are showing
  ("61–68 of 734"). Only
  the rows on screen are built, so a scene of thousands scrolls as smoothly as
  one of twenty. Thumbnails are made in the background as soon as a project
  opens, so a fresh shoot does not show black tiles for long.
- **A tile** shows its photo, its decision, stars and label, and nothing else
  until you are on it: then it has the decision buttons and a way into the
  editor. One not decided yet says what is suggested in one word ("Pick?").
- **The info panel** (`I`) beside the grid shows the highlighted photo's
  histogram, the suggestion and why in words, its faces, and the camera and
  exposure, with the decision buttons and Quick edit (see *Deciding*). It
  steps aside on a window narrower than 1180 px.
- **The viewer** (`Enter`) shows the photo at once from its thumbnail while the
  full image loads, with the decision buttons, the reasons for the suggestion,
  and a **filmstrip** of the scene along the bottom. The editor has the same
  filmstrip; moving to another photo there with an unsaved edit asks whether to
  save it first. Preferences can turn
  the filmstrip off, which gives its height to the photo.
- **Zoom in the viewer**: a click goes to 100% where it lands and a second one
  back to fit; scroll or pinch zooms about the pointer (up to 400%), `+` and
  `-` zoom about the middle, `F` or `Z` toggles fit and 100%, and a drag pans.
  Fit / 100% / 200% and the current scale are in the bar below the photo. The
  zoom and the place are kept as you move to the next photo, so a burst is
  checked frame after frame at the same spot. `Tab` hides every bar, leaving
  only the photo (the keys still decide and move), which matters most for a
  portrait frame on a landscape screen.
- **The original in the viewer** (`C`): held, it shows an edited photo as it
  was before the edit until the key is released, as in the editor; a quick
  tap leaves the original up until the next press. The original is the whole
  frame, uncropped, and zoomed in it is lined up on the edited frame at the
  same scale, so the same detail stays in the same place. On an HDR merge
  the original is its 0 EV frame. The button left of Fit does the same with a
  click.

- **Scoring shows how long is left**: the steps (find photos, score, group
  faces, open), how many are done, the time left, and **Stop**. Stopping a new
  project leaves nothing listed (its RAW previews stay cached for the next
  try); stopping a re-score leaves the project as it was.
- **Preferences** (the gear, or `⌘,`) hold the app's settings (its language,
  updates, sound, the tours), what is on the screen (the key bar, the info panel and the
  filmstrip and their sizes, the loupe, how dark it is behind photos), the
  workspaces, the AI models, and a way to each of the project's own settings.

- **The interface speaks English, Korean, Japanese and Simplified Chinese.** It
  follows the computer's language until one is chosen in Preferences → General.
  The names of editing controls, the words of culling (Pick, Review, Reject) and
  the names of the app's looks can each stay in English while the rest is
  translated, for anybody who knows them from videos or another editor. Names of
  files, folders and people are never translated.

## Scoring and suggestions

- **Per-photo scoring**: Laplacian blur, brightness exposure, optional
  closed-eye detection. Face detection can be switched off per project in *More
  → Re-score…*: on a shoot where every person is a bystander, clustering them
  into People and penalising their closed eyes is just noise.
- **Eyes shut**: each photo's larger faces are looked at once, in the
  background as the project opens, and a photo where one has its eyes shut gets
  a mark on its tile and a ring round that face. The info panel says whose they
  are and the **Eyes shut** filter lists the photos. Looking down is the same
  picture from the front, so it says "shut or looking down", and it is a mark
  to look by: it never changes a score or a suggestion.
  - On 1,659 of the larger faces in real shoots it marked 53, two of them open
    eyes that were out of focus and two that could not be told either way. It
    is weakest on a face that is blurred or leans over a long way. Faces under
    100 px across, and faces less than half as wide as the photo's widest, are
    left alone.
  - It takes about 20 ms a photo, and a 7 MB model that is downloaded the first
    time a project with faces is opened.
  - Those eyes can be opened: see *Open eyes* in
    [editing](editing.md#open-eyes).
- **Per-scene auto-suggestion**: top 30% pick / middle review / bottom 30%
  reject, normalized within each scene.

## Scenes

- **Scene grouping**: by folder structure, by EXIF capture-time gaps
  (configurable in minutes), or **folder, then time**: each subfolder split
  wherever you paused for longer than the gap, as `reception · 1`,
  `reception · 2` (a folder that stays one scene keeps its plain name), for
  folders that still run for hours. Switch any time without re-scoring, from
  *Grouping* in the sidebar. The new-project wizard previews each
  on the chosen folder before anything is scored: the scenes each subfolder
  would make, a timeline of the shoot that re-splits as you drag the gap
  slider, or each folder cut into its scenes; it suggests folder, then time
  when a subfolder has long pauses in it. The grouping survives a re-score: a
  time-gap project used to come back from one grouped by folder.
- **Folders left out**: *More → Folders…* lists the top-level folders under
  the photo folder, and any of them can be left out of the project: a folder
  of video stills or exports kept inside the shoot, say. Leaving one out takes
  its photos out of the project at once; nothing on disk is touched, and every
  later scan skips it.
- **The folder changing under an open project**: on opening, and whenever the
  app's window comes back into focus, the photo folder is checked against the
  project, and a bar over the photos says what changed.
  - **New photos** are added with **Add them**: only they are scored, and their
    faces and subjects join the groups already there, so people keep their
    names (a re-score regroups everything and resets them). A RAW arriving for
    a photo already in as a JPEG would replace it, so only a re-score brings
    that in.
  - A photo whose **original is gone** stays, dimmed and marked *Original
    missing*, shown from its thumbnail; the **Missing** filter lists them. It
    cannot be edited (the app says so instead of failing), and **Remove from
    project** takes those photos out, their marks with them, after asking.
  - **Photos moved within the folder** (a subfolder renamed, files moved
    between subfolders) are followed on their own, with their marks, edits,
    scores, faces and cached thumbnails, and the bar says how many. A gone
    photo and a new file are taken for one photo moved when they have the same
    file name and the same capture time (a JPEG with none: the same size), and
    no other new file could be it; otherwise they stay gone and new, so a
    different card's `IMG_0001` is never given another photo's marks. HDR
    brackets follow their frames. Scenes are made again, as a folder may be a
    scene. Not while a photo is open in the viewer or the editor; the next
    check does it.
  - **Folders…** opens the Folders dialog, to leave a new folder out before
    adding its photos. Nothing is re-scored on its own.

## Deciding

One key per frame, without leaving the keyboard: `P` pick, `R` reject, `V`
review, `U` clear. Each acts on the highlighted photo and moves on to the next,
in the grid and in the viewer alike; with a filter such as Undecided, where the
decided photo leaves the list, the next one is already in its place. Decisions
show at once and are saved in the background in the order made, so keys can be
pressed as fast as you can judge. The bar along the bottom always shows the
keys for where you are, `?` lists every one (also in the
[README](../README.md#keyboard)), and hovering any button shows its shortcut.

- **Stars and colour labels**, set apart from the decision, with Lightroom's
  keys: `1`–`5` stars and `0` none, `6`–`9` a red, yellow, green or blue label
  (the same key again removes it). They show on the tiles, the filmstrip, the
  viewer and the info panel, where they can be clicked, and the row above the
  grid filters on them. Exports carry them as `xmp:Rating` and `xmp:Label`,
  which Lightroom and Bridge read, and the EXIF Rating Windows shows; a copied
  original gets them in its own XMP, its image data untouched. The number keys
  used to be aliases for the decisions: those are `P`, `R` and `V` (and `A`).
![Compare: four frames of a fox pouncing into snow, two picked, one to review, one rejected](images/compare.jpg)

- **Compare** (`C`): two to four photos side by side, the selection or the
  highlighted photo and the next. One pane is active (`Tab` or a click); the
  arrows swap its photo for the one before or after, and the decision, star and
  label keys act on it. `Z`, or a click, takes every pane to 100% at the same
  place, and dragging one pans them all, to see which frame of a burst is
  sharpest. `Esc` returns to the grid on the active photo.
- **Quick edit**, what Lightroom calls Quick Develop, without opening the
  editor: `.` and `,` brighten or darken by a third of a stop, `>` and `<` by a
  stop, in the grid and in the viewer. The info panel has the rest under
  **Quick edit**: Exposure, Contrast, Highlights, Shadows, Whites, Blacks,
  Black point, White point, Gamma, Temperature, Tint, Clarity, Vibrance,
  Saturation, Clean and Straighten, each with `«` `‹` `›` `»` (a stop and a
  third of one for Exposure, 10 and 2 levels for Black and White point, 20 and
  5 for the others, as Lightroom's are; 1° and 0.1° for Straighten, the editor
  slider's own steps), its name to set it back to 0, and **Auto** for each
  photo's own auto tone (exposure, contrast, whites and blacks only; the
  editor's Auto starts the edit over). Above them is the **tone curve**, the
  editor's, drawn after the levels with their triangles under it: dragging a
  point or a triangle sets it on every photo the step would act on, and the
  rows follow.
- **Straightening** in the viewer: `S` (or the level in its bar), then
  drag along a line in the photo that should be level, or upright, and the
  photo turns by what it is off, as Lightroom's Straighten tool does. The
  angle is read off the photo as it is shown, already straightened, so a
  second line corrects what the first left, at any zoom. It stays on for the
  next photo until `S` or `Esc`. **Level** in the info panel is the editor's
  Upright Level for each photo: the roll measured from its own lines becomes
  its Straighten (and a perspective it had goes, as in the editor). Check what
  it did: on 30 picks of a forest hike it found lines to go by in 4, and
  turned one of those, a mountain view that was already level with a spruce
  in front, by 14°. A line drawn by hand is the sure way.
  Like the decision keys it acts on the selection when there is one, else on
  the highlighted photo, and in the viewer on the photo shown. A step is
  relative: each photo's own value moves, so photos exposed differently stay
  different, and nothing else in their edits changes. It is saved at once and
  the tiles and the viewer show it: on a 33 MP RAW in the viewer at 2560 px,
  saving a step and rendering the photo again take 0.06 to 0.09 s together,
  where the render alone took over a second, as the viewer now keeps the last
  four photos decoded. Steps made in a row on
  the same photos are one Undo in the message that follows (or `⌘Z`).

The keyboard cursor follows the mouse only when the mouse moves: a pointer
resting on the grid does not pull the cursor when the page turns under it.

- **Bulk actions**: *More → Reject undecided* for a scene you are done with;
  export to a folder (preserving structure, flattened, or one folder per
  combination of people).
- **What an export writes**: from all scenes, the one open, or the scenes you
  tick (each with how many photos it adds), and of them the picks, everything
  not rejected, or all. The count follows the choice. The folder is a dated one
  in `~/Downloads`, named after the scene when it is one
  (`wedding_reception · 2_20261011-1030`), until you type or browse to another.
- **Export options**: JPEG at a chosen quality, or uncompressed TIFF for
  print; full size or a long edge (4K, 2048 px, 1080 px or your own); file
  names from a template (`{name}` `{seq}` `{date}` `{time}` `{scene}`
  `{project}`); and metadata kept whole, kept without location, or left out.
  The export runs in the background with a progress bar and can be stopped,
  and the dialog opens on the settings used last.
- **File size**: a JPEG is at most 12 MB a photo unless you change it (untick
  it for no limit). As Lightroom's Limit File Size does, only the quality
  comes down, to the highest that fits, and only where a photo would be over;
  the size in pixels never changes. A megabyte here is a million bytes, as
  Finder counts, so a limit a site gives in binary megabytes is met too. On a
  33 MP forest hike at quality 95, 2 of 10 frames were over 12 MB (15.8 and
  13.3); they came out at 11.4 and 11.7, and the rest as they were. Finding
  the quality costs about half a second a photo over the limit. A photo that is
  over even at the lowest quality is not exported, and the result names it: a
  smaller long edge lets it fit. An untouched JPEG over the limit is written
  afresh instead of copied. TIFF is uncompressed, so it has no limit. Download
  the selection keeps to the same limit.
- **Versions**: with **Each saved slot too** ticked, an export writes every
  saved edit slot of a photo (see *Slots* in the editing guide) as a file of
  its own beside the photo, `a0_bw.jpg` after a slot named `bw`, `a0_slot2.jpg`
  after one with no name. A slot that would come out the same as the photo, or
  as another slot, is left out, and a version never takes the name of a file
  already there. The count says how many versions go out with the photos.
- **Metadata survives the export.** Camera, lens, exposure, capture time,
  copyright and GPS are carried into every rendered file. Orientation is reset
  because the pixels are already upright, and the size is the exported size.
  The camera's private MakerNote and the embedded thumbnail are left out: the
  first cannot be relocated safely and can push the EXIF past a JPEG's 64 KB
  limit, and the second would show the unedited frame. The colour profile is
  the original's (sRGB for RAW); a file that had none gets none. A photo with
  no edits, exported as a full-size JPEG with all its metadata, is copied byte
  for byte instead.
- **Download the selection** (`D`): saves the selected photos straight to your
  Downloads folder, without a dialog. Edits are baked and RAW is rendered, so
  what lands there is the photo as you graded it, as a full-size JPEG with its
  metadata, under Export's file size limit. One photo goes in loose, several go
  into a dated subfolder; nothing already there is ever overwritten.

## Filtering and picking up where you left off

- **Filter by decision or by edited**: alongside
  all/undecided/pick/review/reject there is **Edited**, which shows only the
  photos you have actually graded: useful for a last pass over your own work,
  or for finding what still needs it.
- **Reopens where you left it**: the scene, filter, grid layout and the photo
  you were on are remembered per project, and the full-screen viewer reopens if
  that is where you were. It is the photo that is kept, not just the page, so
  with the Undecided filter (where each decision takes a photo out of the list)
  you land back on the right shot. Saved as you move, and once more on leaving
  the project, quitting or closing the tab. Stored per project in the app's
  `state.json` (see
  [projects.md](projects.md#where-the-app-keeps-its-own-files)); a scene that
  has since been regrouped away falls back to the first one, and a photo no
  longer in the filter falls back to its page.
- **Project history**: recent folders are remembered so you can reopen them
  from the landing page.

## Judging sharpness

- **Focus peaking** (`K`): tints what is actually in focus, on the grid tiles
  and in the viewer. The badness score says which frame is sharpest overall;
  this says *what* is sharp, which is the real question when one frame nailed
  the headlight and the next nailed the badge. Sharpness is measured as how
  much an edge collapses under a small extra blur, which is independent of how
  much contrast it has, so a hard-lit but defocused boundary is not mistaken
  for a sharp one, and a frame with nothing in focus lights up nothing.
  Sensitivity is tight / normal / loose.
- **Loupe** (`L`): in the single-photo viewer, hovering shows a live magnified
  panel of whatever is under the cursor, parked in the letterbox margin so it
  stays off the photo (and dodging to the other side when it can't). 1:1 / 2:1 /
  4:1 against the source pixels, nearest-neighbour: the point is to see the
  softness, not to smooth it away. It is for the fitted photo, and steps aside
  while the viewer is zoomed; the scroll wheel zooms the photo, and the loupe's
  magnification is the 1:1 / 2:1 / 4:1 buttons.

## Subjects

Tell a project what it is a shoot *of* and the scoring changes shape: frames
missing the subject sort down, and sharpness is measured on the subject rather
than on the whole frame.

- **Subject detection (cars, pets, anything COCO)**: tell a project what it is
  a shoot *of*, at creation or any time afterwards (*More → Re-score…* asks,
  since changing it is what a re-score is for), and object detection joins the
  scoring: frames missing the subject sort down, prominence counts, and
  **sharpness is measured on the subject instead of the whole frame** (so a
  panned or bokeh'd shot of a tack-sharp car stops reading as blurry). Boxes
  overlay the grid and viewer with `B`, and you can filter by class. Uses
  YOLOX-tiny (Apache-2.0) on the `onnxruntime` already in the stack, with no
  PyTorch; about 20 MB downloaded on first use.
- **Subject grouping**: look-alike subjects are grouped so you can filter to
  "just this car". Unlike the person clusters this is *appearance*-based
  (colour and how it sits on the shape), because no reliable consumer vehicle
  re-identification model exists: two same-colour, same-shape cars will land in
  one group, and **Rename or hide…** is there for exactly that reason. It can
  be switched off, and switching it off clears what it produced.
- **Grouping settings** (the gear next to *Group again*, under People): both
  passes are configurable per project and remembered: how close two faces must
  be to count as one person and the fewest faces that make one, and for subjects
  the same plus a minimum
  size and confidence so background traffic is ignored. Loosening the subject
  distance from 0.15 to 0.45 on the same shoot goes from 1 group to 3, so it is
  worth a try when the grouping looks wrong. Settings survive a re-score.

## People

- **Face clustering**: detects faces with `insightface` and clusters them
  per-person via DBSCAN on embeddings.
- **Drag-and-drop people priority**: rank face clusters by importance, in
  **Names and order…**. **Time** and **People** above the grid pick the order
  within each scene: Time (the default) is shooting order, and People puts
  photos containing higher-priority people first. People order pulls a burst
  apart wherever its frames see different people, which is why it is not the
  default. The choice is remembered per project with the filter and layout.
- **Exclude clusters**: hide irrelevant clusters (background people, false
  positives) from sorting and chips.

## Scoring and grouping are one button

- **One button for scoring and grouping**: *More → Re-score…* opens a dialog
  asking what to detect, then scores and groups in one run. Scoring recomputes
  face embeddings, which discards every group, so grouping follows automatically
  rather than leaving a project with faces and nobody grouped into them. *Group
  again*, under People, re-groups without re-scoring, which is what you want
  after changing a grouping setting. *Rename or hide…*, under Subjects, never
  re-scores: doing so would throw away the names you just typed.

## HDR brackets

- **HDR bracket auto-merge**: detects auto-exposure brackets from EXIF and
  exposure-fuses each into one photo, with a tunable real-estate "look"
  (shadow lift, local contrast, saturation) and an HDR-vs-0 EV compare (`C` in
  the viewer).
