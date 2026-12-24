# Design

What the interface looks like and why, for whoever changes a screen. The values
are in `src/pickapicka/web/style.css`, as variables at its top; this page is the
reasons, and what to keep to. The website (`site/`) wears the same look.

## Colour belongs to the photographs

People judge colour in this app. A tinted interface, or a bright blue button
beside a face, shifts how the eye reads the skin next to it. So:

- **Every surface is a true grey**: red, green and blue are equal in all of them.
- **The interface speaks in brightness.** What is on is lit, what is off is dim.
  There is no accent colour, and no blue.
- **Hue is kept for four things**: the three decisions, the five colour labels
  and the stars, controls that are about colour (the white balance sliders, the
  mixer, the wheels, the curves' channels), and the app's own mark.
- **A mark drawn on a photo is white with a dark edge**, which shows on any
  picture. Where it has to say *what* is marked it has a hue, so that nobody
  takes it for part of the photo: red over what a mask covers, violet over what
  an AI fill is to replace.
- **Nothing stays on a photo that is being judged.** A mask's tint comes with the
  shape being made and goes when one of the layer's sliders is touched (`lendTint`),
  unless **Show mask** was ticked by hand.
- **A photo is never rounded**, bordered or shaded. A rounded corner is a crop
  nobody asked for. People, shown as faces, are circles.

| Variable | Value | For |
| --- | --- | --- |
| `--well` | `#131313` | what is behind photos, and the inside of a field |
| `--page` | `#1b1b1b` | the page, the panels |
| `--lift` | `#282828` | a control at rest, a chosen row |
| `--lift-2` | `#363636` | a control that is hovered, or on |
| `--line`, `--line-2` | `#2b2b2b`, `#474747` | a rule between two parts, the edge of a field or a menu |
| `--ink` | `#f2f2f2` | what is said |
| `--ink-2` | `#b8b8b8` | what explains it |
| `--ink-3` | `#929292` | what is there if you look for it; 4.5:1 up to `--lift`, so not on `--lift-2` |
| `--lit`, `--lit-ink` | `#f2f2f2`, `#141414` | the one main action, a tool that is armed, the cursor |
| `--pick`, `--review`, `--reject` | `#55b972`, `#e2ae42`, `#e65f54` | the decisions; text on them is dark |

The red is also the lettering of an error, and of a button that takes something
away for good; the amber is also that of a warning. Nothing says "done" in green.

## The line of decisions

A shoot is one line, a tick a photo in shooting order, in the colour of its
decision. It is the same line wherever a set of photos is named: the whole shoot
at the top of the sidebar, each scene under its name, each project on the start
screen, and over the grid, where it is also the way to get to a photo. Under a
single photo, in a tile, the viewer, the filmstrip or Compare, it is that photo's
own tick. Anything new that stands for photos carries it too; nothing else on a
screen is drawn like it.

`stripSvg` in `app.js` draws it, from one letter a photo (`stripLetters`;
`_decision_strip` in `server.py` sends a project's).

## The photo gets the room

- **One row of controls** over the grid, one under the photo in the viewer and in
  the editor. A second row costs an upright photo height, which is what it is
  short of. The viewer and Compare cover the top bar as well.
- **A tile carries what was decided, not what can be done.** Its buttons come
  with the cursor. What the app suggests is one word.
- **The grid picks its own rows and columns**: those that show these photos
  largest (`gridShape`).
- What is needed once a shoot goes in a menu, a fold or Preferences. What is
  needed on every photo has a key.
- **Explanations are asked for**, behind a `?` beside the heading. A line of help
  that is always there is read once and in the way ever after.

## Type

**Archivo**, 400 to 700 in weight and 85 to 100% in width, for everything, with
figures of one width so that numbers do not jump while a slider is dragged. The
app's name alone is set in Poppins, as on its icon. Both are in
`web/fonts/` with their licences (SIL Open Font License 1.1).

| Variable | Size | For |
| --- | --- | --- |
| `--t-xs` | 11px | what a photo or a setting is annotated with; nothing to be read is smaller |
| `--t-sm` | 12px | controls |
| `--t-md` | 13px | reading, headings of sections |
| `--t-lg` | 16px | the title of a dialog |
| `--t-xl` | 26px | the start screen |

A heading is told by its weight (600), not by capitals, spacing or colour.
Sentence case throughout.

## Controls

| To say | Use |
| --- | --- |
| the main action of this place; one, or none | `button.primary` (lit) |
| an ordinary action | `button` (28px high, no border) |
| an action that should not draw the eye | `button.quiet` |
| something is taken away for good | `button.danger`; where photo files are deleted, `button.danger-solid` |
| a toggle that is on | `.active` (raised grey) |
| a tool that has the pointer, so the next click on the photo is its | `.armed` (lit) |
| one of a few | `.seg` |
| one of many | `select`, or `select.bare` in a row of controls |
| on or off, where it is a setting | `input.switch`; in a list, a plain checkbox |
| what a control does, when its name does not say it | `.note` |

- **A slider** is a hairline, lit from its zero to where it stands, and its name
  and number are bright once it was moved. Add one by its row (`.look-row`) and
  call `paintSlider`; `sliderRest` says where a double-click puts it back to.
- **Every control that is only an icon** has a `title` and an `aria-label`, and an
  icon is asked for in the markup, `data-icon="crop"`; `hydrateIcons` puts it in.
  To change such a button's words later, use `setBtnLabel`, which leaves the icon.
- **The focus ring** is 2px and lit. `Tab` goes round inside the dialog on top.
- A control changes state in 110 to 130 ms, and at once when the system asks for
  less movement.

## Dialogs

A dialog is a `.dlg` in a `.scrim`: a head, a body that scrolls, a foot with the
answer on the right. Questions and errors are the app's own too, never the
browser's:

- `await tell(title, body)` says something went wrong, or that something is so.
- `await sure(title, body, yes, { danger })` asks before going on.
- `await askName(title, body, value, yes)` asks for a name.
- `await askChoice(title, body, choices)` is for more than two answers.

`Enter` never says yes to something that cannot be taken back.

## Words

- A button says what happens: **Reject undecided**, **Apply to all 40**. One that
  asks something more first ends in `…`.
- The same thing has the same name on every screen, in the shortcut list, in the
  tours and in these pages.
- An error says what happened and what to do about it.
- Numbers come with what they count: "12 left", not a bare 12.
- Every sentence is translated ([Languages](development.md#languages)), so it is
  written whole, and a control has room for a longer word than its English one.

## Checking a change

- Look at it at 1180 by 720 as well as large. Stars, label and order go behind a
  button there, and nothing may be cut off.
- Look at it with upright photos, with one photo, with none, and with a scene
  of several hundred.
- Text is at least 4.5:1 on what it stands on.
- The tours and the guides find controls by their ids. A control that moves or
  goes needs its step changed too (`TOURS`, `GUIDES` in `app.js`).
- Look at it in Korean or Japanese too: words break and wrap in other places.
- The page's files are read from disk on each request, so a reload shows a change.
