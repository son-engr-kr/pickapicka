# Editing

Non-destructive throughout: the original file is never written to, and
adjustments bake in only on export or download.

![The editor: a bighorn ram with two layers in the list, and the sliders beside it](images/editor.jpg)

## Adjustments

- **In-app photo editing**: adjust any photo right from the picking screen:
  Exposure, Contrast, Highlights/Shadows/Whites/Blacks, Levels (Black point,
  White point, Gamma), Temperature/Tint, Vibrance/Saturation/Clean,
  Texture/Clarity/Dehaze/Denoise/Sharpen/Vignette, and a draggable **tone
  curve**, with the original a key away (hold `C`) and an **Auto** button. Save
  **presets**, and **give an edit or a preset to many photos at once** (a whole
  scene, all picks, or a hand-picked selection).
- **Highlights and Shadows by area.** Both change the light of whole areas
  rather than of single tones: how bright an area is comes from an edge-keeping
  blur of the photo (a guided filter), and every pixel in it is multiplied by the
  same amount. A sky comes down with its clouds as contrasty as they were, a dark
  coat opens up without turning grey, white stays white, black stays black and no
  colour shifts. Whites and Blacks move the white and black points, and Contrast
  bends towards both ends instead of cutting them off.
- **What a RAW holds past white.** A camera's sensor goes on recording red and
  blue for up to a stop and a half after green has reached white, so a sky or a
  lamp that looks blown often still has its colour and shape in the file.
  **Highlights**, a lower **Exposure** and a lower **Whites** bring it back, on
  the photo and on a mask, and what is still past white is cut off as the camera
  would. Where one or two colours ran out they are rebuilt from the others and
  from the colour of the light's own edge, so string lights come back yellow;
  where all three did, the light stays white. A JPEG has none of this: its
  Highlights darkens the light tones and leaves white where it is.
- **Fast on large files.** A photo opens in the editor in about a fifth of a
  second (a RAW in under half), a slider drag re-renders in a few milliseconds
  and the settled preview in tens, sized to the canvas you are looking at; the
  photos either side are decoded ahead, so stepping to the next one is
  immediate. Export grades a frame in bands on four threads.
- **Edits are not lost by leaving.** Moving to the next or previous photo (`←`
  `→`, or the filmstrip) with something unsaved asks whether to save, discard
  or keep editing, so a stray arrow does not rewrite the photo; `Enter` answers
  Save, and the photo saved is named beside the button. Closing with `Esc` or
  `×` while something is unsaved asks the same; **Cancel** asks before
  discarding; and the browser warns before a reload or a closed tab would drop
  an unsaved edit.
- **White balance by click.** Temperature and Tint are channel gains rather
  than a Kelvin conversion, and the eyedropper beside them solves the pair for
  you: click something that ought to be grey (a white wall, a shirt, a grey
  card) and the values that make it grey land on the sliders. Two properties
  are worth knowing. It reads the **ungraded original**, so the answer is
  absolute and replaces whatever is set rather than stacking onto it; and when
  the cast is further than the sliders reach (the gains stop at 1.25/0.75, about
  1.7 stops between red and blue) it goes as far as it can and says so instead
  of quietly pinning at the end. A deep tungsten frame is one of those: take the
  rest with the blue channel curve.

  For a yellow cast on skin specifically, the white balance is only the first
  of three moves — the other two are lifting the exposure end of the tone
  sliders and taking the yellow band down in the colour mixer, because a face
  under a bad lamp keeps some of its cast in the orange and yellow hues after
  the light itself is neutral. The **Portrait** presets are that recipe with
  numbers in it.

  The other way round, warming a photo without the faces going orange with
  it, is **Skin tone** in the Portrait panel (see below).

## Repairs

Two stages that fix the captured image rather than interpret it, and they run
**before** everything tonal. That order is not cosmetic:

- A red pupil left in place is amplified by every stage that follows — vibrance
  finds it, the curve lifts it, a colour-range mask keys off it.
- A heal applied *after* a grade diffuses from pixels a curve has already
  crushed, so the repair has the grade baked into it and stops matching its
  surroundings the moment you move the curve again.

- **Heal, clone and spot**, in the editor's **Heal & red eye** panel. **Spot**
  is one click on dust or a blemish; **Heal** is painted over what should go
  and fills it from what surrounds it. Both copy real pixels from a matching
  place nearby (shown dashed, as a clone's source is) and blend them into the
  region's edge in the gradient domain (Perez et al., "Poisson Image Editing",
  2003), so the repair carries the photo's own grain. The source is chosen once,
  as the repair is placed: the candidate whose surround looks like the region's
  surround and whose inside is plain (no other speck, no edge). Before this a
  heal diffused inward from the edge (`cv2.inpaint`), which on a grainy sky left
  a smooth disc crossed by horizontal and vertical streaks; repairs made then
  still render that way; **Clone** copies from a place you pick
  (Alt-click, or the first click), through a feathered edge, and every stroke
  reads from that same point. **Size** is the brush, `[` and `]` nudge it, and
  each repair in the list can be switched off or removed. The repairs are
  drawn on the photo while the panel is open on the **Retouch** tab.
  - What this is good at, and what it is not, stated plainly: dust, sensor
    spots, lint, a blemish, a stray hair, a power line against a sky — excellent,
    indistinguishable in practice. Anything asked to reproduce *texture* —
    fabric, foliage, gravel, hair — over more than a few pixels smears, and no
    parameter fixes that; it is what a diffusion fill is. Measured, the error in
    the filled area is about twenty times larger on a woven texture than on a
    smooth gradient at the same radius.
  - When heal smears, reach for **clone**: it copies real texture from a place
    you choose, which is the honest answer.
  - Nothing here downloads a model or borrows weights, so it carries no licence
    on to you. A heavier model for large regions is a separate, opt-in thing.
- **AI fill** is a heal whose pixels a model draws: paint over what should go,
  and when the stroke is let go the model fills it with what belongs there,
  pores and all, carrying an edge such as a jaw line or a crease through the
  hole instead of smearing it. The model is MI-GAN (ICCV 2023), 28 MB, with
  its code and weights both under the MIT licence, so it carries no licence on
  to you either; it is fetched the first time it is used. A stroke takes a
  fraction of a second.
  - Measured on 60 holes cut into five real faces, where the original pixels
    are the truth: the fine texture inside the fill came to 95% of the skin's
    own (the truth: 96%), against 31% for Heal; the error against the truth
    was three quarters of Heal's.
  - What it is not good at: a hole wider than about 250 px at full resolution
    is filled at less than full resolution and comes out softer than the skin
    beside it, and where a crease runs into the stroke it can leave a short
    dark dash at the edge. Paint past the end of a line rather than stopping on
    it.
  - A fill is pixels, not a setting, so it is kept as a file in the project's
    `fills` folder and the heal names it. It moves with the project, a merged
    project takes the ones its edits name, and it is never copied to another
    photo: a preset or **Apply to more…** leaves AI fills out, and replacing a
    photo's edit keeps that photo's own. Made from the photo as the lens
    corrections leave it, before any other repair, so changing an earlier heal
    does not make it stale.
  - **Remove blemishes** in the Portrait panel uses AI fill for every spot it
    finds when **with AI fill** is ticked (the default).
- **Generative** is the heavier tool for larger regions, where AI fill runs
  out: an eye bag, a fan of crow's feet, a glasses frame or a strand of hair
  across skin. It is Stable Diffusion 1.5 inpainting with the LCM-LoRA fused
  in, four steps on the CPU, about 15 seconds a stroke on a recent laptop (22
  the first time), longer on an older one. On a 6% hole under an eye AI fill
  left dark dashes where the creases ran in and this redrew the lid's fold;
  across a glasses frame AI fill broke the frame and this carried it through.
  - Each stroke's noise comes from the stroke itself, so the same stroke gives
    the same fill. **Again**, next to a generative fill in the list, draws it
    differently.
  - What it draws is matched to the photo's colour round it: the model's
    decoder leaves a slow colour drift, measured on the ring of known pixels
    round the hole and taken out inside it.
  - It is an opt-in download of 1.9 GB, and its licences (CreativeML
    OpenRAIL-M, and OpenRAIL++-M for the LCM-LoRA) allow commercial use but
    forbid a list of uses (Attachment A), which the download shows and asks
    you to accept. It is never in the installer.
  - It uses 10 to 12 GB of memory while it works. The download states how much
    this computer has and warns when that is tight.

- **Red-eye and pet-eye**, which are genuinely different problems and not one
  control with a switch. Red-eye pulls a flash-reddened pupil to a neutral built
  from the channels the flash did *not* contaminate, and **protects the
  catchlight** — killing it is what makes a corrected eye look dead. Pet-eye
  gates on luminance instead, because a tapetum reflection is green or yellow or
  blown white and a red-channel test finds none of it, and it draws a synthetic
  catchlight back in because the real one was destroyed.
  - **Find red eyes** looks for people's eyes automatically. **Fix an eye** and
    **Pet eye** take one eye at a time: drag from the centre of the pupil out
    to the edge of the iris (or of the glow, for a pet). The circle is verified
    and tightened, not taken as drawn, so one much larger than the eye, or over
    anything red that is not an eye, is refused.
  - The automatic detection finds *eyes* geometrically first and only then tests
    for redness. That ordering is the whole defence against the failure this
    feature is infamous for: a red jumper, red lipstick and a brake light are all
    compact saturated red blobs, and none of them is ever looked at, because no
    eye is there.
- Both are stored as normalized coordinates, so a repair means the same thing at
  every render size, and a preset can carry them — sensor dust lands in the same
  place on every frame a body shoots, so "remove the dust spots" is exactly the
  kind of thing to apply across a whole shoot. AI fills are the exception, as
  above: their pixels belong to one photo.

## Portrait

- **Smooth skin** evens out every face the editor finds: blotches, uneven tone
  and fine lines go, and the pores stay. It is frequency separation. What is
  finer than the pores is left alone, and the band above it is evened out with
  an edge-aware (guided) filter, so a nostril or the line of the jaw stays
  sharp while a blotch does not.
- **Sized to each face.** Every radius is a fraction of that face's width, so a
  headshot and a face in a group photo get the same look; the texture slider,
  sized to the frame, cannot do that.
- **Only the skin.** The skin is the segmenter's face-skin class, run on a crop
  around each face, where it follows the jaw rather than the blocky outline it
  gives on a whole frame. The eyes, brows and mouth are cut out with polygons
  from InsightFace's 106-point landmarks, from the model pack the app already
  downloads for face grouping. How much contrast counts as a blotch is
  relative to the skin's own brightness, so an underexposed face is smoothed as
  much as a well-exposed one.
- Measured on a real face at full strength: the band finer than the texture
  split keeps 95-97% of its amplitude, and the blotch band drops to 70-76%.
  Deliberately short of plastic; stack negative texture on top for more.
- **Whiten teeth** takes the yellow out of the teeth and brightens them, inside
  the inner-lip line. What counts as teeth is what is bright for that opening
  and not red, so lips, gums and tongue are left alone; on a real smile it
  picked the upper teeth and left the shadowed lower ones. A third of the
  colour is kept, since fully neutral teeth read as grey.
- **Whiten eyes** clears redness from the whites of the eyes and lifts them,
  inside the eye outlines. Coloured reflections in glasses and the eyelid skin
  are not near-neutral, so they are left out.
- **Remove blemishes** finds spots on every face, at full resolution, and heals
  each with a spot heal in the **Heal & red eye** list, where any of them can be
  switched off or removed. A blemish is a round spot, darker or redder than the
  skin round it and never bluer. It is found at sizes from 0.6% to 1.6% of the
  face width and judged against that skin's own pores. The eyes, the nose and a
  wide zone round the eyes are left out, as is the edge of the skin. On two
  real, clear-skinned faces it found the one small dark spot each had and
  nothing else. It has not been measured on real acne.
- **Wrinkles** softens the lines on the face: crow's feet, the lines under the
  eyes and across the forehead, and the fine part of the smile lines. A line is
  a long, narrow valley, found with Frangi's line measure at two scales sized
  to the face, and what comes out is the band between the pores and a scale
  wider than the crease, in every channel, so the softened line goes back to
  the skin's colour instead of turning into a lighter orange one. The pores
  are finer than that band and stay. On a test face a line kept 30% of its
  depth at full strength and a round spot of the same depth kept 72%: spots
  are for **Remove blemishes**. The upper lids (up to the brows), the eyes,
  the mouth and the nose are left alone, since their folds are their shape,
  and so are glasses and earrings, which the segmenter finds: on a real face
  with wire-rimmed glasses the rims were untouched.
- **Dark circles** lifts the shadow under each eye towards the colour of the
  cheek just below it, measured once per photo. Only the low band moves, so
  the texture of the skin rides along, and only ever lighter: an under-eye
  that is already bright is not darkened.
- **Neck lines** does what Wrinkles does, on the neck: the segmenter's skin
  under the jaw line, with a wider band, since neck creases are broader than
  the lines round the eyes. The shadow under the jaw is shape, not a line, and
  stays.
- The skin stages run in that order (lines and shadows on the skin as it was
  shot, then the smoothing, then the whitening), so each one sees what it was
  tuned on.

### Stray hair

- **Stray hair** takes the single hairs that stand off a head out of the
  background and puts the background back, grain and all. The slider is how much
  of them goes, for everyone or for the face you clicked.
- **What it takes.** A hair is a line about a pixel wide on the preview, dark or
  lit from behind, that starts at the head, or near a hair that does. It has to
  stand out over both its sides, so the rim of a lamp is not one, and be no brighter
  and no darker than that person's own hair. Nothing past about 0.8 of a face width
  from the hair is touched.
- **What stays.** Locks, since the segmenter calls them hair; hairs over skin or
  clothes, where there is no telling which were meant; and the last bit next to
  the head, over which the removal fades in, so that the head does not look cut
  out.
- **What goes in their place** is worked out from the pixels round each hair. Over a
  plain wall or sky the haze between crowded hairs goes with them. Over a background
  with a shape, such as a window frame, only the hairs themselves go: what the haze
  hides there would be a guess.
- Hairs too faint for the photo's noise are left, and so is a face under 48 pixels
  wide on the preview. It needs no new model: it is a line filter on the frame the
  segmenter has read. The hairs are looked for once per photo and kept, so the 100%
  view and the export take out the same ones.

### Clothes wrinkles

- **Clothes wrinkles** takes the creases out of what somebody wears. The slider
  is how much of them goes, for everyone or for the face you clicked.
- **What it takes.** A crease is light and shade on cloth of one colour, wider
  than the weave and narrower than the body under it. That band of the
  brightness is smoothed, and nothing else is: no colour moves, and nothing is
  painted in.
- **What stays.** The weave, stitching, and the wide shading that shows the
  shape of a shoulder or a sleeve. A print, a badge, a button or a zip is told
  by its steep edges or by its colour, and stands out from the cloth as it did.
- **What to look out for.** A deep fold gets shallower and does not go. A
  quilted jacket loses some of its padding, and a stripe or a rib in the
  cloth's own colour fades with the creases, since both are only light and
  shade: lower the slider for those.
- The clothes are the segmenter's, from the head to the feet, and belong to the face
  they lie under; between two people, to the nearer one. Without a face nobody's are
  found. It needs no new model, and the creases are looked for once per photo and
  kept, so every view and the export take out the same ones.

### Open eyes

- **Open eyes…** gives somebody who blinked their own eyes back, from another
  photo of the shoot where they are open. Nothing is drawn or made up. It looks
  for the same person in the other photos, nearest in time first, keeps the ones
  where the eyes are open and the head is held nearly the same way, and shows
  their eyes beside the ones in this photo, the best fit first. Click one to put it
  on the photo, another to try that instead, or **As shot** to take it off.
- With several people in the photo, click the face first. Without one it takes the
  first whose eyes look shut, which the panel names.
- **It is a repair.** It is listed as *Eyes* under **Heal & red eye**, where it can
  be switched off or removed, and pointing at it says which photo it came from.
  Like an AI fill it is a file in the project's `fills` folder and never goes to
  another photo. **Whiten eyes** and the other face tools find the eyes open.
- **How they are lined up.** Both faces are read as a mesh of 478 points with a
  depth (MediaPipe's face mesh), and the other head is turned, scaled and moved in
  three dimensions onto this one by the points an eyelid does not move: brows,
  nose, forehead, temples and cheeks. On 306 pairs of real photos of one person,
  with the eyes open in both so that the right place was known, they landed 1.1%
  of an eye's width off when the head had hardly turned and 3.3% for a turn of up
  to ten degrees.
- **Light and grain** are this photo's. The other photo's light is brought to it by
  the skin round each eye, so a shadow across the face falls on the eyes as well,
  and the patch is softened or given noise until its finest detail is this skin's.
- **What it refuses**, saying which: a head turned more than 11 degrees
  differently, a face less than half the size, and two faces that do not line up.
- **What comes along** is the other photo's too: where the eyes look, and what is
  reflected in a pair of glasses. The pictures to choose from show both.
- The finished result was judged on rendered heads, where the same frame with the
  eyes open was there to hold it against. On real photos the placement and the
  light were measured, not the result, so look at it at 100%.
- It needs the **Eyes** model (7 MB, Apache-2.0), the one that marks shut eyes in
  the grid.

### Skin tone

- **Skin tone**, 0 to 100, keeps the skin natural when the photo is warmed,
  graded or given a look. The scene takes the edit; each face's skin, its neck
  and the arms and hands take a little of it, and an orange or yellow cast is
  held back. The brightness is always the photo's, so exposure and contrast
  land on the skin as they do everywhere else.
- **Why skin needs it.** On the ColorChecker's light-skin patch, Temperature
  +60 takes CIELAB chroma from 21.7 to 39.3 and turns the hue by only 3
  degrees: an orange face is over-saturation more than a new hue. The looks do
  it too, without Temperature: Peach and Golden hour raise skin chroma by over
  a third, and Gold film and Faded 70s turn a bright cheek 20 to 32 degrees
  towards yellow. A wall can take that; skin is judged against a narrow memory
  of what skin looks like.
- **What it holds the skin to.** Each skin pixel to itself, the same render
  with the colour edits left out (white balance, vibrance and saturation, the
  channel curves, the colour mixer, the wheels, the look and film), not to one
  "skin colour". Measured skin is too varied for one: over the 14,533 spectra
  of the ISSA database, ethnicity explains half the variance of lightness but
  only 13% of hue, and the face and the arms differ by about 10 degrees.
- **How far it lets the skin move.** The change is split into chroma and hue,
  the hue as CIE's metric hue difference, so the same turn counts for less on
  a paler skin. Each part goes through a curve that passes a small change
  almost whole and eases a large one towards a limit it never passes. The
  research on preferred skin colour shapes three of its rules: hue is
  tolerated less than chroma, a yellowing skin loses its appeal faster than a
  reddening one, and people prefer skin at a hue of about 46 degrees whatever
  the skin group (Cao, Luo and Liu, and Peng et al., CIC 2020). So chroma may
  fall freely (black and white and faded looks go through), the yellow side is
  held twice as tightly as the red, and a turn towards 46 degrees is free: a
  face in shade goes magenta, and warming it is the fix, not the problem.
- **The limits were set by eye**, on fourteen portraits from a hiking shoot,
  inside the bounds the studies give. At the half-liked boundary Cao et al.
  measured (14.6 in chroma), a face under Temperature +80 was as orange as
  without the hold; a chroma limit of 8 still left it peach, and 4 to 5 kept
  it natural with the forest round it warm. It is 5, and the hue limits 2.5
  towards yellow and 5 towards red. No study measures how far skin may move
  from what it was before it looks wrong, so these are a choice, not a
  finding.
- **What each rule does**, measured by taking it out, on the same fourteen
  frames at Temperature +80 (medians over each face's skin, averaged):
  - The hold: skin chroma rose by 9.7 without it and by 4.8 with it.
  - The body skin: without it, the arms and hands kept 8.9 of their 9.2 while
    the faces beside them were held.
  - The free turn towards 46 degrees: most of these faces were in shade and
    magenta, and warming turned them 25 degrees. With the turn free the hold
    let 23 of those through; without it, 15.
  - The tighter yellow side: on these frames it changed nothing at
    Temperature +80, since nearly every turn was the free one. On the faces
    already past 46 degrees, Gold film and Faded 70s turned them 1.3 to 2.5
    degrees less with it than with both sides at 5.
  - Near grey (a specular highlight) a pixel's hue says nothing, so its whole
    change counts as chroma. Split by hue there, a warm shift on a noisy
    highlight scattered three times as much.
- **Where it runs.** After every colour edit and before the masks, so what a
  mask does to a face is left as it was meant. Faces come from the same
  analysis as the rest of the panel, the arms and hands from the segmenter's
  body skin, held at the All faces value. A face's own setting holds its face
  and neck only.

### Face shape

- **Eye size, Face width, Jaw, Chin, Nose width and Mouth width**, each -100 to
  100, warp every face found. Nothing is painted in: each output pixel is read
  from somewhere else in the photo, through local warps from Gustafsson's
  "Interactive Image Warping" (1993), placed on the face's own landmarks and
  sized to them. Eyes are scaled round their centre; the jaw line, the nose's
  wings and the mouth's corners are moved.
- Measured at full strength on a real face: the cheek line moves in by 7% of
  the distance between the eyes for Face width, the jaw by 8.5% for Jaw, the
  chin by 9.5% for Chin, and an eye is 1.33 times its size at its centre, 1.06
  corner to corner. On six real faces no setting, alone or all together at
  either end, folds the photo over: the most any patch was squeezed was to 57%
  of its area, in the ring round an enlarged eye.
- The warp is the last thing applied to the face, after the skin, the heals and
  the masks, so everything placed on the face moves with it. Heals and masks are
  stored where the photo itself has them, so while a tool that places one is out
  the preview shows everybody as they were, and the new shapes come back when it
  is put down.
- The background beside a moved jaw stretches with it, as it does in any
  liquify: the warp reaches 45% of the distance between the eyes past the jaw
  line. On a plain backdrop it does not show; a straight line that close to a
  strongly slimmed jaw bends.
- The resampling is Lanczos, because most of the face moves by a fraction of a
  pixel while the photo round it is not resampled at all. On a real cheek,
  bilinear kept 74% of the finest detail and Lanczos 94%, so the reshaped skin
  is not visibly softer than the skin beside it.
- Faces are found once per photo when the panel is opened, and marked on the
  photo while it is open. A face under about 4% of the frame is left alone.

### Body shape

- **Body width, Shoulders, Waist, Arms, Legs, Leg length and Head size**, each
  -100 to 100, move the body under every face. Like Face shape it is a warp and
  paints nothing in. A model finds the joints the first time: RTMPose-s, 20 MB,
  downloaded from OpenMMLab once you agree to it, and run on this computer.
- At the end of a slider the whole width changes by 10%, the shoulders by 10%,
  the waist by 15%, the arms by 16%, the legs by 13%, and the head and the
  length of the legs by 9%. A limb changes less where it leaves the trunk.
- A part is scaled evenly from its bones, not pulled in at its outline, so the
  stripes of a shirt all get narrower by the same bit. An arm that hangs beside a
  slimmer waist keeps its own width, a hand on the hip goes with the hip, and
  hands and faces keep their size.
- What is right behind the body moves with it, less and less, down to nothing
  1.7 face widths away. **A straight line close to the body bends a little**, and
  clearly only with several sliders at their ends. No place is squeezed below
  about 40% of its area: on 37 real photos the tightest kept 40% with all but
  Leg length at -100, and nothing folded over.
- **Leg length works on whole rows of the photo**, from the hips down to the
  feet, so no line bends at all. Whoever stands beside is stretched with them.
  The room comes from the floor and from over the head, at most a third of each,
  and feet that were in the picture stay in it. For somebody who sits it does
  nothing, and legs cut off by the edge of the photo can only get longer.
- Between two people each place belongs to whoever's bones are nearer, so making
  one slimmer leaves the other as they were, and nobody else's face moves.
- It needs a face, both shoulders in sight, and a face of at least 16 pixels in
  the preview. With no body to be found the sliders do nothing.
- Without the model the editor offers to download it, an export says which model
  is missing, and the grid shows the photo with the rest of its edit.

### One face at a time

- The sliders set **All faces** until a face is picked: click it on the photo,
  or its number at the top of the panel. A picked face follows All faces until
  a slider is moved for it; from then on it has **its own settings**, all of
  them, starting from the ones it had, and All faces leaves it alone. So one
  person in a group can be left out of a slimming by setting their own Face
  width back to 0. **Same as all faces** takes a face's own settings away.
- A face's own settings are tied to where the face is, not to its number,
  since another analysis can list the faces in a different order: they belong
  to the face whose centre is within half its width of where it was.
- They stay with the photo. A preset or **Apply to more…**
  carries the All faces settings to another photo and leaves the faces' own
  behind, and the photo they land on keeps the ones it already had.

## Automatic masks

- **Six one-click masks** — Subject, Background, Skin, Face, Hair, Clothes — from
  one segmentation model, added to the same 16-mask stack as the drawn kinds and
  carrying the same full slider set. So "brighten the subject" and "cool the
  background" are one click and one slider, and they compose with a radial or a
  brush you drew yourself.
- The model (16 MB, Apache-2.0) is fetched the **first time you add an automatic
  mask**, not at startup — a shoot with nobody in it never pays for it.
- **Its edge is the photo's.** The model answers on a small picture, so on its own
  its edge is soft and a little beside the real one. The mask is moved onto the
  edges the photo has: a shoulder against a wall comes out sharp, and where hair
  half covers a pixel the mask is still a half. Feather starts at zero, since the
  good edge is already there, and is available for when you want it softer. An
  edit from before this came in keeps the softer mask it was made with until
  you update its process.
- Somebody who is small in the frame is small in the model's picture too, and
  their outline comes out rough. Clicking them with **Object** (below) is the
  better mask there.
- The mask is computed from the **whole, ungraded frame**, and this matters twice
  over. Shown only the visible window at 1:1, the segmenter would find a
  different subject than the fit view found, and the mask would jump as you
  panned. Shown graded pixels, it would crawl every time you moved a slider.
  Neither happens: one field per photo, cropped to whatever is being rendered.
- Press `\` to see exactly what it selected. The editor draws its own tint for a
  radial or a brush, but a segmentation is not a shape it can redraw, so that one
  comes back from the server as an image.

## Objects and distances

![One click on an owl selects all of it, down to the tip of its tail, and leaves the branch it sits on](images/select.jpg)

- **Object** (`O`) selects whatever you click: a car, a tree, the sky, one person
  of three. Click a part that was left out to add it, `Alt`-click one that does
  not belong to take it away (**Add** and **Take away** in the panel do the same
  without the key), and click a mark to remove it. Or drag a box round the
  thing. On the 36 things it was tuned on, one click was enough for 34; where it
  takes part of a thing, or too much, the next click or two usually put that
  right.
- **Depth** (`D`) selects by how far away things are: the foreground, or all that
  is behind somebody. The strip in the panel shows how much of the photo lies at
  each distance, the nearest on the left, and its two ends drag; or press **Pick
  on the photo** and click what should be in it. Feather is how far past the two
  ends the selection fades.
- The scale of distances is each photo's own, 0 the nearest thing in it and 100
  the furthest, not metres. That is what makes "the far end a little darker" a
  preset: it finds the far end of the next photo as well.
- What an edit keeps is the clicks and the distances, not a picture of the mask.
  Put on another photo, a click asks for what is in that place there, so an
  Object layer carries well within a burst and not between scenes.
- Each comes from a model that runs on this computer (126 MB and 99 MB, both
  Apache 2.0), fetched when the tool is first picked up. A photo is read once,
  which takes up to about a second, and a click after that answers at once.
  Without its model a layer does nothing in the grid's tiles; the editor and an
  export offer the download instead of leaving it out.
- The edges are fitted to the photo's like an automatic mask's. The outline of a
  thing that is out of focus comes out somewhat crisper than the thing is; a
  little Feather puts that right.

## Range shapes

- **Select by tone, not by shape.** A **Range** has no geometry at all: it
  selects every pixel in a band of perceptual lightness, so "every mid-tone" is
  one click.
- Better, a range **narrows any layer** when it intersects it, an automatic
  selection included. "The subject, but only its highlights" is one layer with
  one slider set, not two fighting over the same pixels.
- The selection is measured on the **whole, ungraded frame** at one fixed grid,
  and both halves of that matter. Measured on a 1:1 window it would select a
  different set of tones than the fit preview did, because a window's histogram
  is not the frame's. Measured on graded pixels it would move every time you
  moved a slider — a luminance range would chase the exposure you were setting
  through it.
- The price of the fixed grid, stated plainly: a selection finer than that grid
  is not available. A range mask will not pick single leaves out of a sky or
  catch a one-pixel specular highlight. That is the trade for a slider you can
  tune against the preview and trust on export.
- Press `\` to see the selection. For a layer narrowed by a range the tint is
  the stack *narrowed* to the selection, which is what actually gets graded.

## Layers and their shapes

- **A layer carries the whole grade**: every slider, the vignette, the tone
  curves (master and red, green, blue), the colour mixer, the colour-grading
  wheels, a look and film, all in its place. With a layer selected the panels
  edit it, the same panels as for the photo. So "turn the oranges redder, on
  the face only" is a Skin layer and the mixer's orange band, and "a film look
  on the background" a Background layer and the Film panel. A layer's part is
  what the same part does to the whole photo, only where the layer is. What
  stays with the photo has a reason to: the geometry (straighten, crop, lens,
  perspective) moves the whole frame, the repairs and portrait retouching are
  already placed where they act, and the watermark is a stamp on the frame.
- **A layer is a set of shapes with one set of sliders.** **New layer** (`N`)
  makes an empty one and asks what it covers: an object, a range of distances, a
  tonal range, a radial, a gradient, a brush, or an automatic Subject,
  Background, Skin, Face, Hair or Clothes selection. **Add another shape** puts
  more into it. The list names layers by their place, and a double-click on one
  gives it a name of its own; what is in it is listed under its name. So "the
  subject, minus a brushed-out hand" or "a gradient, but only over the ellipse"
  is one layer, Lightroom's mask components.
- **What a shape covers is tinted red while you make it.** The tint goes as soon
  as you touch one of the layer's sliders, which is judged on the photo, or leave
  the layer, and comes back when you change the shape again. **Show mask** (`\`)
  overrules it: ticked it stays on, over every layer while the whole photo is
  picked, and cleared it stays off until the next shape.
- **Each shape after the first says how it meets the ones above it**: **Add**
  (the union, the larger alpha wins), **Subtract** (taken out, `a × (1 − b)`)
  or **Intersect** (only the overlap, `a × b`). The choice sits on the shape's
  row and can be changed at any time; the one under *Add another shape* is for
  the next.
- **Narrowing a layer to some tones is a Range that intersects it.** Edits made
  before shapes stacked carried that range on the layer itself; the editor
  shows it as the same Range shape, last in the stack, and renders it the same.
- **Feather, inside/outside and a Range's tones belong to each shape**, the
  amount to the whole layer. Click a shape's row, or grab its handle on the
  photo, to work on it; the other shapes stay outlined. `O`, `D`, `R`, `G` and
  `B` add an object, a range of distances, an ellipse, a gradient or a brush to
  the selected layer, and to a new one while the whole photo is selected.
- `Del` removes the selected shape. Removing the first moves the next one up
  into its place; removing the last leaves the layer empty, with its sliders,
  for another shape, and `Del` on an empty layer removes it. **Delete** in the
  layer's bar removes it and everything in it at once. `Esc` backs out of a
  shape before it backs out of the layer. A layer holds up to 9 shapes. One with
  none acts nowhere and is not saved.
- One meaning changed with this, for an inverted **automatic** mask that also
  carries a range: it used to invert after the range (everything except the
  subject's dark tones), while the tint showed the other reading. Every kind
  now inverts its own shape first and narrows that, so "outside the subject, but
  only its dark tones" renders as the tint showed it.

## Lens and perspective

- **Applied first, to the frame as shot**, as Lightroom's Lens Corrections and
  Transform panels are. Masks, repairs, the white-balance picker and red-eye
  are all placed on the corrected picture, which is the one on screen, so set
  these before the rest.
- **A RAW is corrected as the camera corrects its own JPEG**, by itself, for
  Sony, Fujifilm, Nikon Z, Panasonic, Olympus and OM System, and for a DNG that
  says how (DJI, Leica, Pixel). Such a camera's lenses are designed for it: the
  RAW holds the picture bent, dark in the corners and with coloured edges, and
  beside it the numbers that undo that. **Correct as the camera does**, under
  Lens, says what those are for this photo and turns it off. Nothing has to be
  downloaded or looked up, and a lens nobody has measured is covered too.
  - Canon's RAWs do not say it in a way anybody has worked out, a lens the body
    does not know says nothing, and a JPEG has been corrected already. None of
    these shows the switch.
  - A Nikon's corners are lit as far as its Vignette control was set, so they
    match the JPEG beside the RAW. A Sony's are lit in the RAW already.
  - An edit made before this (process 1 to 3) stays uncorrected, since its crop,
    layers and repairs were placed on the uncorrected picture, and **Update**
    leaves it so. Turn the switch on to have it, then check those.
  - A preset, and an edit added on top, leave each photo's switch as it was. A
    whole edit copied over takes it along.
  - The boxes round detected objects were found on the uncorrected picture, so
    they can sit a percent or two off.
- **Lens**, by hand and on top of that: **distortion** (+ straightens barrel, −
  pincushion), **colour fringing**, as red/cyan and blue/yellow or estimated
  from the photo, and **vignetting** with its midpoint. This vignetting is the
  correction that makes a flat wall come out flat. The creative vignette under
  Effects is a separate thing, applied last. Distortion and fringing share one
  resampling pass, and the frame keeps its size: correcting barrel drops the
  outermost ring, and pincushion is scaled to fit rather than leaving black
  corners.
- **Upright** reads the photo's own lines. **Level** straightens the horizon,
  and it does so through **Straighten**, which crops to the largest level
  rectangle instead of needing a zoom. **Vertical** also makes leaning verticals
  vertical. **Full** straightens horizontals too. **Auto** is Full held back so
  it does not look staged. The modes replace one another, and each is measured
  once when you press it and put on the sliders (vertical and horizontal
  keystone, rotate, aspect, scale, offset), so what you see is numbers you can
  adjust, and the preview and the export cannot disagree. A photo with no strong
  lines gets no correction, which is the right answer for fog.
- **What it costs**: with both a lens correction and a perspective set, the
  frame is resampled once for each, and again if it is straightened. Folding
  the perspective into the straighten would save a pass but put masks in
  uncorrected coordinates, where the editor could not draw them.

## Crop and straighten

- **Crop & straighten**: drag a box on the photo, or lock it to Free / Original /
  1:1 / 4:5 / 5:4 / 2:3 / 3:2 / 16:9 — corner and edge grips, a rule-of-thirds
  grid, and the output size in pixels as you go. **Straighten** turns the frame
  and cuts back to the largest rectangle of the same aspect that still fits, so
  levelling a horizon never leaves blank corners; positive levels one drooping
  to the right. Both are non-destructive, and you can crop at any point in the
  process: the grade — masks included — is measured against the **original**
  frame and the crop is taken out of the result, so cropping never drags a mask
  off the thing you drew it on or changes its size. The watermark is the one
  thing that follows the crop, since a signature belongs on the picture you end
  up with. Detection boxes are stored against the original frame but drawn
  through the crop, so they stay on the car they were found on; one the crop cuts
  out stops being drawn.

## Looks

- **A look sits under every slider**, the way a profile sits under Lightroom's:
  it is applied to the photo as shot, and the sliders then adjust the look.
  **Import a `.cube`** (1D or 3D, the format creative profiles and colourists'
  show LUTs ship in), or **match colours to another photo** of the same scene,
  which fits a table that moves this frame's colours towards that one's. The
  match is for a moment shot on two bodies: same subject, same light. It
  matches distributions, not content, so a grey street matched to a red sunset
  comes out red. **Amount** dials either kind back. A layer can carry its own
  look, applied before the rest of its grade as the photo's is.
- **Parsed strictly.** A file that is not a LUT (a wrong entry count, no
  declared size, a video-range flag) is refused with the line that is wrong,
  rather than guessed at.
- **The reference is taken as edited, the source as shot.** Matching to how a
  frame looks is the point, and the look is applied before any grading, so it
  has to be fitted on ungraded pixels.
- **A look library, shared by every project.** Imported and fitted looks are
  kept once each, and an edit stores a reference to one, not its table: a
  33-point cube is 290 KB, and one look across a shoot would otherwise sit in
  `picks.json` once per photo. A project also keeps its own copy of each look
  its edits use, so it still renders after the library is cleared or on
  another machine.

## Tone curves

- **Four point curves**: the master plus one each for **R, G and B**. The master
  runs first — it decides how bright a tone is — and the channel curves then
  decide what colour it takes there, which is the order that makes a split-toned
  shadow behave as you would expect.
- The inactive channels stay drawn on the canvas, thin and faint, because four
  curves that each hid the other three would make a split tone impossible to
  reason about. A tab carrying a change is marked, and **Reset curve** clears
  only the channel you are looking at.
- All four cost **nothing at render time**. White balance, exposure, the tone
  regions, contrast and every curve are pointwise and per-channel, so they
  collapse into the one per-channel lookup the pipeline already
  applies with `cv2.LUT` — adding a red curve adds a table to bake, not a pass
  over the frame.
- **Levels** in the Light panel, as Photoshop's: **Black point** and **White
  point** (0 to 100, in 8-bit levels) send that many of the darkest or
  brightest levels to pure black or white and stretch the rest over the full
  range; **Gamma** (-100 to 100) bends the midtones with both ends held, +100
  being a gamma of 2.0 and -100 of 0.5. Unlike Whites and Blacks they clip.
  They run after the tone sliders and before the master curve.
- The master curve is **drawn after the levels**, so its line is the response
  of both, and the levels are handles on it: the end points slide sideways to
  the black and white points, and the three triangles under the plot (black,
  grey, white) are Black point, Gamma and White point. Dragging one moves its
  slider and moving a slider moves it; a double-click puts a triangle back.

## Colour mixer

- **Colour mixer (HSL)**: eight hue bands — red, orange, yellow, green, aqua,
  blue, purple, magenta — each with Hue, Saturation and Luminance. Two details
  are worth knowing because they decide how it behaves:
  - The bands are **interpolated into each other**, not windowed. A hue sitting
    on a band's centre gets exactly that band's value, and one halfway between
    two centres gets a mix of both — so there is no seam between orange and
    yellow to discover later on a sunset, and no hue is either skipped or
    corrected twice.
  - **Near-greys are left alone.** The hue of an almost-grey pixel is numerical
    noise: a rounding error decides whether a patch of concrete is blue or
    purple. Pushing those pixels would speckle a flat wall with two different
    corrections, so the mixer fades out as saturation approaches zero and only
    moves colours that are actually there.
- Luminance is an **exposure change on that colour**: it multiplies the light,
  weighted by how much colour a pixel really has (its CIELAB chroma), the way
  darktable's color zones fade by chroma. Process 1 moved every pixel a fixed
  fraction of the way to white or black, so the darkest moved furthest, and its
  grey guard read HLS saturation, which inflates in the dark: Blue +10 lifted a
  dark blue-grey shadow three times as far as the sky. Now Blue +10 moves that
  shadow by about a twentieth of what it did (CIELAB difference 5.9 to 0.3),
  and a mid sky about 0.9 stops either way at +-100 (what process 1's +100 did
  to it).
- A **layer has its own mixer** (see Layers): the colour mixer is a statement
  about a colour, and a layer says where. It used to be the photo's alone, which
  left no way to turn one colour in one place.
- Each band also has **Clean** (see *Clean colour*), which takes that band's
  opposite out of it.

### Picked colours

- **Pick a colour** under the bands, then click it on the photo: a muddy sky,
  dull water, olive leaves. The colour you clicked gets the four sliders a band
  has (Hue, Saturation, Luminance, Clean) and a **Range** for how near a colour
  has to be to move with it. Up to eight, and they stack: each works on what the
  ones before it made, so "clean the sky, then turn the leaves greener" is two
  colours, one after the other.
- **One colour, not a slice of the circle.** A band is 60 degrees of hue and
  cannot tell a clear blue from the grey-blue of an overcast sky beside it. A
  picked colour is measured the way the colour range layer measures one (hue
  first, then saturation, lightness a little), so a clear blue picked at the
  default range takes only 0.08 of an overcast grey-blue.
- **What it catches is read off the photo as shot**, as the white balance
  eyedropper reads it. So a white balance moved afterwards, or an earlier
  colour that turned the sky, does not change what a later one catches, and
  the colour under the eyedropper is the colour selected. The masks select on
  the ungraded frame for the same reason.
- **Pixel by pixel, with a soft edge.** Unlike the colour range layer, which
  decides on a smoothed grid, a picked colour reads every pixel: a twig against
  the sky is not the sky's colour, and a smoothed selection would bleed the
  sky's move onto it. Reading every pixel has a price, which is noise: a pixel
  sitting on the edge of the selection is pushed in and out of it by its own
  noise. With the colour range's edge, a noisy sky on that edge came out with 3
  to 9 times the speckle the Blue band adds doing the same; so the edge is
  never narrower than the point where widening it stopped helping (1.2 to 1.3
  times the band's).
- A **layer has its own picked colours**, as it has its own mixer, and a preset
  carrying the mixer adds its colours beside the photo's own rather than taking
  them away (every look carries the mixer). Applying the same preset again
  replaces the ones it brought.
- Cost: about what a band costs. Measured on a 2048 px preview, one picked sky
  added 36 ms where the Blue band's saturation adds 28; a colour that covers
  little of the frame costs less, since only the pixels it reaches are graded.

## Clean colour

- **Clean**, 0 to 100, in the Colour panel and Quick edit, on every layer, and
  per band and per picked colour in the mixer. It takes each colour's
  opposite out of it: the yellow from a muddy sky, the red from dull water, the
  magenta from olive leaves.
- **Why a colour goes muddy.** A colour is the colour plus some grey, and the
  grey is its opposite mixed in: a sky with some yellow in it (red and green
  light) turns grey-blue. The colourist's cure is to take the opposite out and
  leave the colour where it is, pulling the red and green curves down under the
  sky. Done with curves on the whole photo that is a white balance, not a clean
  colour: on three hiking frames it moved the median 0.4 to 0.56 stops darker
  and turned grey granite lavender, and it turns a light-skin swatch 22 degrees
  towards magenta.
- **The same move, inside each pixel.** Every channel's ratio to the pixel's
  strongest channel is raised to a power, which is that curve pulled down at
  its middle. Three things follow. The strongest channel stays, so nothing
  clips. A grey, whose ratios are all 1, stays exactly. And every colour loses
  its own opposite whatever its hue, so one control does the sky, the water and
  the leaves, and a red flower or a yellow wall as well.
- **Not Saturation.** Saturation keeps a colour's lightness by raising its
  strongest channel, so a bright sky heads for clipping (the mixer's Saturation
  at +50 on four bands took one hiking frame's clipped pixels from 0.75% to
  4.75%) and turns electric.
  Clean takes light out instead, which is why it reads as deeper rather than
  brighter.
- **Its cost: it darkens.** Taking light out of a colour darkens it, most where
  the opposite carries the brightness: a sky loses red and green, a yellow only
  blue. At 100 the frame's median went 0.1 stops darker on autumn leaves and on
  cars, 0.43 on an orchard under a blue sky and 0.53 on an overcast one.
  Holding the brightness would mean raising the strongest channel, which is
  Saturation's clipping again.
- **The strength was set by eye**, on six frames (a clear and an overcast
  hiking sky, autumn leaves, an orchard with faces, fireworks, cars): at 100
  every ratio is squared. Half that was already strong; past 100 the sky went
  ultramarine and faces orange. The useful range is the lower half.
- **Skin.** Clean raises the chroma of skin as much as of anything, a little
  more than of a sky (a light skin's by 44% at 50, a mid sky's by 38%), so it
  counts as a colour edit
  for **Skin tone** in the Portrait panel, as Vibrance and the mixer do: turn
  that up and the faces stay as they were.
- The overall slider and a band's Clean are two passes of the same power, so
  they multiply: 50 overall and 50 on Blue clean a blue as 125 would.

## Colour grading

- **Three-way wheels** — a hue, a strength and a luminance for shadows,
  midtones and highlights, plus **Blending** (how far the three regions reach
  into each other) and **Balance** (where the shadow/highlight split sits).
- **Adding colour never moves brightness.** Every tint is a vector whose luma is
  zero, so strength changes hue and chroma and leaves the exposure you set
  exactly where you set it — no measuring the luminance and putting it back
  afterwards, and no drift when you stack two zones.
- The three regions are a **partition of the tonal range by construction**, at
  any Blending: no tone is graded twice and none is skipped. A mid grey at the
  default blending is entirely midtone, which is why a flat mid-grey frame will
  not respond to the shadow wheel at all — that is the control working, not
  failing.
- Luminance moves a region towards white or black and never past either, so a
  lifted shadow keeps its colour instead of clipping grey.
- Hue on its own does nothing: it is a direction, and strength is the distance.
  The panel says so rather than showing a number that is having no effect, and
  keeps a hue set first until its strength follows.
- **A hue is an angle**: red 0, yellow 60, green 120, cyan 180, blue 240, magenta
  300. It can be worked out and typed (click its number) rather than hunted for,
  and it goes round, so 370 is 10 and -150 is 210.
- **The wheel** shows each zone as a hand: where it points is the hue, how far it
  reaches the strength. Drag inside the disc for both or along its rim for the
  hue alone, or click one of the six angles. Two opposite hues make one straight
  line.
- **By the wheel** are the hues that follow from the other zones, set with a
  press. For shadows and highlights that is the other one's **Opposite**, 180
  degrees on. For midtones it is **Halfway** between the two ends, or **Next to
  highlights** and **Next to shadows**, 15 and 40 degrees along the same arc.
  Orange at 30 with sky blue at 210 gives 120, 45 and 170. Opposite tints of one
  strength cancel where the two zones meet, so they leave no third colour
  between them.
- **Strength is not Lightroom's Saturation.** The angles carry over from a
  Lightroom recipe, the amounts do not. On frames of a screen recording where
  only that slider moved, Lightroom's 41 on the shadows (hue 190) came nearest to
  a Strength of 68, and 49 points more on the highlights (hue 30) to 33. That is
  one photo, so take it as a reason to judge by eye, not as a conversion.

## Texture, dehaze and noise

- **Texture** and **Clarity** are the same operation at two scales, and the
  scale is the point. Clarity's wide radius and midtone mask move *regional*
  contrast; texture's small radius moves the finest detail the frame holds. So
  negative texture smooths skin without the flat look a blur gives — the edges
  of a face live in the low frequencies and are left alone — while positive
  texture finds fabric and bark rather than darkening one side of the sky.
- **Dehaze** inverts the haze model, or runs it forwards when negative to put
  atmosphere back into a frame that has none. The atmospheric light is fixed at
  white rather than estimated per frame: an estimate is a global statistic, so a
  1:1 window would arrive at a different one than the fit preview and the two
  renders would disagree. A slightly weaker dehaze that is identical at every
  zoom is worth more here than a better one that drifts.
- **Sharpening** is four sliders, not one: **Amount**, **radius** (the size of
  the edge being enhanced, half a pixel to three), **detail** (how much of the
  finest structure comes up with it) and **masking** (hold it off flat areas, so
  a sky or a cheek keeps its noise unamplified). Detail changes *which*
  frequencies are amplified rather than how much of one fixed mixture is, which
  is what makes it a control rather than a second Amount.
  - Halos are prevented at the source: each pixel is clamped into the range of
    luma already present around it, so on a step edge the transition can be made
    as steep as you like and still cannot overshoot the plateau it is heading
    for. Detail buys a little slack on top of that, which is what turning it up
    actually spends.
  - This replaced a bare unsharp mask, and **it is not the same picture**. The
    `sharpen` slider keeps its name and its scale, so an edit saved earlier
    loads with its number where it was — but at the same number the result now
    differs by around 6 levels on average and up to 40 on a hard edge, because
    the old one was free to overshoot. No setting of the other three brings the
    old look back; refusing to halo is the point of the new one. Every saved edit
    carrying a sharpen value gets better, and it does change.
  - Sharpening is the pipeline's **second and last** deliberate exception to
    resolution independence, for a different reason from denoise: what it fights
    is about a pixel of sensor and demosaic softness, and that does not get wider
    when the file does. Scaling the radius with the frame would not be a bigger
    version of the same look, it would be local contrast — which this pipeline
    already has two of, in Clarity and Texture, both correctly frame-relative.
- **AI denoise** (RAW only) takes the noise out of the sensor's own data, before
  anything else is done to the photo, and demosaics it in the same step. By the
  time a picture is finished its noise has turned into coloured blotches several
  pixels wide that look like detail; in the RAW it is still one independent
  error a pixel, and a network trained on pairs of noisy and clean RAWs can tell
  the two apart. **100** leaves none; around **80** keeps a little grain, so skin
  at ISO 12800 still looks like skin. Judge it at 1:1.
  - The first look at a photo makes its clean frame: two to three seconds for
    33 megapixels on an M5 Pro's GPU, some fifteen seconds and up without one.
    After that the slider answers at once, since it only mixes the clean frame
    with the plain one. Clean frames are kept in the app's cache folder, up to
    4 GB, the least recently used going first; one that is gone is made again.
  - It says which frame an edit starts from, so it is the whole photo's and not
    a layer's, and masks, faces and tone ranges do not move with it. Presets
    carry it as a part of its own, and a photo that is not a RAW leaves it out.
  - The grid's tiles are made without it: at that size a pixel is already the
    mean of a few hundred.
  - The model is 58 MB, downloaded the first time it is used: UtNet2 from
    [RawNIND](https://github.com/trougnouf/rawnind_jddc) by Benoit Brummer and
    Christophe De Vleeschouwer ([paper](https://arxiv.org/abs/2501.08924)),
    [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), in the ONNX form
    [darktable](https://github.com/darktable-org/darktable-ai) publishes.
- **Denoise** works on the finished picture, for a JPEG or for one layer. It
  splits the job, because luma and chroma noise look nothing alike.
  Chroma noise is coloured blotches several pixels across and the eye carries
  almost no chroma detail, so it is blurred away. Luma noise goes via non-local
  means, which averages a pixel only with the pixels whose neighbourhoods
  resemble its own — so an edge is only ever averaged with other copies of that
  edge, and it survives. See *Pipeline order* for why this one is judged at 1:1.

All but AI denoise carry onto masks, so Denoise can be held back to the shadows
where noise actually lives, and negative texture can be brushed onto skin alone.

## Local adjustments

- **Local adjustments (masks)**: grade just part of a photo. Draw a **radial**
  ellipse (drag to place, handles to resize and rotate), a **gradient** for
  skies and foregrounds, **brush** an area freehand (Alt to erase), or have it
  selected for you by a click, by distance, by tone or by what it is (see
  *Objects and distances*, *Range shapes* and *Automatic masks*). Each mask
  carries its own full slider set plus Feather, Amount and an inside/outside
  toggle, and can hold several shapes (see *Layers and their shapes*); up to
  16 layers per photo. Press `\` to tint the affected area.
- **Creative effects**, global or masked: **defocus** (disc-shaped lens blur, so
  highlights bloom into circles — put it on an inverted radial for fake shallow
  depth of field), **motion** blur with an angle (mask the car out of it and you
  have a panned shot), **glow** for headlights and low sun, **burn** for a light
  leak, and **mosaic** for a number plate. All sized relative to the frame, so
  the preview is the export.
- **Burn** is light reaching film where it should not. Painted with a brush
  layer it follows the stroke: red where it is faint (the red-sensitive layer
  records it first), orange, then yellow white at the core, with a haze carrying
  past the stroke. Its **colour** keeps it red or turns it yellow sooner. On the
  whole photo, sliders that appear under it draw the leak: **across** and
  **down** place it (at 0 or 100 it comes in from that edge), **size**,
  **length** from a round island to a streak across the frame, **angle**,
  **softness** from a crisp edge to a wide glow, **ragged** for a torn, patchy
  outline and **variation** for which tears. **Shuffle leak** fills them with
  one at random, an island, a streak or light in from an edge, more often near
  the bright parts of the photo, where a leak reads as part of the light; it
  can be tuned from there. Light added to light saturates rather than
  clipping, so the core keeps its colour.

## Film emulation

- **Film emulation** is the chain, not a filter. A "film look" shipped as a
  colour LUT plus white noise reads as a filter because that is what it is.
  This builds the effects in the order the physics happens: a characteristic
  (Hurter-Driffield) response applied to **log exposure** and anchored on mid
  grey, with independent toe and shoulder; a **dye-density crosstalk matrix**
  in density space, which is what produces the shadow/highlight colour
  crossover a per-channel curve cannot; **halation**, light scattering off the
  film base and re-exposing from behind, read from the red channel because red
  is what gets through to the base, and weighted red-first because that layer
  sits deepest: a bright edge bleeds warm and a red tail light most of all, as
  a tight ring round a light and a wider haze, added in linear light so it
  shows on a night background; its **colour** runs from deep red to yellow and
  its **threshold** says how bright a light has to be to bleed, down to a haze
  over everything bright; and **grain** fixed against the frame, correlated
  rather than per-pixel, the same size whether it is rendered as a thumbnail or
  at 1:1, and the same grain every time so the preview is the export. The grain
  mixes three crystal sizes rather than one, can give each dye layer its own
  (**colour**), peaks where **tone** puts it (shadows to highlights), and
  **Protect skin** keeps it off faces and necks found by the face model, so a
  portrait is not gritty. Seven stocks plus a Default button, each one click,
  then seventeen parameters underneath.
- **Stocks from film datasheets**: Natural 160, 400 and 800, Everyday 200 and
  Vivid 100 are Kodak colour negatives computed from their published curves
  (spectral sensitivities and characteristic curves, anchored at each sheet's
  reference exposure), so mid grey keeps its value. Each comes two ways. The
  plain one is the negative inverted as a scan: soft, with the film's colour
  response and its roll-off into the highlights. The **print** is the negative
  printed on Endura Premier paper from that paper's datasheet: punchy with deep
  blacks, and a photo darker than mid grey gets darker still. Picking a stock
  sets the curve and colour sliders to zero, where they leave it as it is, and
  from there they add to it; grain, halation and strength stay. On a stock the
  film runs in the order it happens: halation is light inside the emulsion, so
  it goes on before the negative; grain goes into each dye layer's density, as
  strong as that layer's granularity at that density; then the scan or the
  print shows it through its own curve. So a scan's grain carries on into the
  highlights and a print's fades toward paper white and black, the blue record
  (yellow dye) is the coarsest, and the stocks differ: Vivid 100 about half as
  grainy as Natural 400, Natural 800 about half as much again. Granularity
  against density is published only for Kodak's VISION3 motion picture stocks,
  so each stock borrows the nearest one's curves (a stand-in, and named as
  one), and the stocks are scaled by the Print Grain Index on their sheets
  through an assumed law; how grainy overall stays the slider. Grain only adds
  fluctuation about the curves, which are averages, so raising it never tints
  the photo. Tone tilts a stock's own grain towards the shadows or the
  highlights, and colour says how much of each layer's grain is its own (how
  the layers' grain correlates in a scan is not published; all their own looks
  like a digital sensor's colour noise). The tables are baked by
  `tools/film_stocks/bake.py`, which stops unless each stock passes its ISO
  5800 speed check, Kodak's grey-card aim, an ordered grey axis and a check of
  the tables against the model; the source data and its MIT licence are in
  `tools/film_stocks/NOTICE.md`. Reading behind it: Newson/Delon/Galerne (CGF
  2017) on resolution-independent grain, Norkin/Birkbeck (DCC 2018) and AV1
  §7.18.3 on autoregressive grain synthesis.

## Watermarks and shooting info

- **Watermarks**: stamp a signature and the shooting info in one of five styles
  (minimal, gradient bar, plate, corner rule, filmstrip caption), anywhere in
  the frame. Lines are templates — `{name}`, `{camera}`, `{lens}`, `{focal}`,
  `{aperture}`, `{shutter}`, `{iso}`, `{date}`, `{file}` — and a token that has
  no value takes its separator with it, so a lens-less frame prints
  "α7C II", never "α7C II · ". Sized against the frame, so the preview is the
  export; skipped on grid thumbnails where it would just be noise.
- **Camera names, spelled properly**: EXIF stores codenames, so `ILCE-7CM2`
  becomes **α7C II** and `NIKON Z 6_2` becomes **Z 6II**. ~100 bodies across
  Sony, Canon, Nikon, Fujifilm, Panasonic, OM System, Leica and Ricoh, picked
  from a searchable list or overridden by hand; unknown bodies still read
  sensibly instead of vanishing.
- **Shooting info**: camera, lens, focal length, aperture, shutter and ISO are
  read once at scoring time and shown in the viewer — and available to the
  watermark. RAW files get theirs from the embedded preview, and the lens's name
  from the maker's own tags where the preview has none.

## AI models

Preferences, **AI models**, lists every model the app downloads (AI denoise, AI
fill, Generative fill, the automatic, object and depth masks, subject detection,
eyes, body shape) with its size, its licence and whether it is here.

- **Download** and **Delete** are there for each. A download runs in the
  background with its progress; one that stops (a dropped connection, a server
  error) says why, and **Try again** picks up where it stopped. Every file is
  checked against its pinned SHA-256 and thrown away if it does not match.
- AI denoise, AI fill and Generative fill can be switched **off**. A feature
  that is off, or whose model is not here, stays where it is in the editor;
  using it opens the download, or asks to switch it back on. Deleting a model
  leaves what it already made in your photos as it is.
- **Between fills** says whether Generative fill stays loaded after a fill,
  so the next starts at once, or is freed, giving its memory back for about
  five seconds more a fill. **Automatic**, the default, keeps it loaded only
  on a computer with at least two and a half times the memory it uses (32 GB
  and up).

## Working at full resolution

- **1:1 editing**: the editor previews fitted by default, but zoomed in it
  renders the visible window from the **full-resolution original**, so you can
  judge real sharpness while grading. Pinch or scroll to zoom, continuously
  and about the pointer, up to 800%: a pinch as far as the fingers move, a
  wheel notch about a fifth; fit/50/100/200/400% jump straight there, and the
  bar shows the zoom. Drag to pan (space or middle-drag to pan past a mask).
  Each zoom or pan is a fresh render of the window, so until it arrives the
  picture already on screen is stretched or moved to where its part of the
  frame now sits, and the render waits for the gesture to settle: it used to
  hold the old picture still, letterboxed, and a pinch stepped through the
  zoom levels one per event, from fit to 200% in a flick.
- **Typed values**: click a slider's number to type the value instead of
  dragging to it. Enter (or clicking away) sets it, Esc leaves it as it was, and
  the arrow keys step it. It is clamped to the slider's range and rounded to a
  tenth. Exposure shows +-4 stops but takes a typed value up to +-5, and widens
  to show it (darktable's soft and hard limits).
- **Steps and fine control**: sliders hold tenths. A plain drag and the arrow
  keys move by whole units (exposure by 0.05 stops); **Shift**+arrow moves ten,
  **Option(Alt)**+arrow a tenth, and **Option-drag** moves at a tenth of the
  speed from where the slider was, down to its tenths. Shift for big steps is
  what Lightroom, Capture One and darktable all do; Option for fine is
  Lightroom's "Fine Adjust".
- **Gentler near zero**: a slider running -100..100 maps its position the way
  RawTherapee's brightness, contrast and saturation do (a base-2 logarithmic
  scale anchored at the middle): a quarter of the way along reads 19 rather than
  25, so the small values most edits live in get more of the slider. The values,
  and what they do, are unchanged.
- **Process versions**: an edit carries the maths it was made with, as in
  Lightroom. Process 2 put exposure in stops of light (process 1 doubled the
  gamma-encoded value per unit, about 2.2 stops at mid grey) and changed the
  colour mixer's luminance (see Colour mixer). An edit made before keeps
  process 1 and renders exactly as it did; the bar under the photo says **Old
  process · Update**, and a click there moves it across, converting exposure so
  mid grey stays put.
  Process 3 changed only the film: the grain in three sizes, with colour, tone
  and Protect skin, and a halation driven by red light and added in linear
  light, with colour, threshold, a ring and a stronger top end; the datasheet
  stocks come with it, their grain in the negative. Process 4 changed Contrast,
  Highlights, Shadows, Whites and Blacks, and renders a RAW from everything its
  file holds and with its lens undone as the camera would (see Lens and
  perspective); before it Highlights at -100 turned white to mid grey and Shadows at
  +100 did the same to black. An edit that uses what a later process changed keeps
  the old maths and shows the badge. One that does not looks the same at either,
  so it shows none, and moves up by itself when film, a tone slider or a preset is
  put on it. New edits, Auto and a reset are made at the current process.
  An app older than an edit has no maths for it, so a project with one new edit
  opens only in a version that knows its process. 0.22 and older show such a
  project as an empty grid; later ones say that the app needs updating. The
  project itself is unharmed either way.
- **Four tabs, one open at a time**, down the right edge: **Adjust**, then what
  is done to the photo itself, **Retouch** (heal and red eye, portrait) and
  **Geometry** (crop and straighten, lens and perspective), and **Output**
  (watermark, slots).
  Adjust starts with what its sliders act on: **Whole photo**, or one of its
  layers. With the whole photo picked it has every section, light and colour
  through the tone curve, colour mixer, grading, detail, creative effects,
  look and film; with a layer picked it shows that layer's shapes and the
  sections a layer can carry (light, colour, detail, creative), under a heading
  naming it. Auto, Like last photo and Reset stay above the sliders, Save and
  Cancel below them, and undo and the original are under the photo. A tab that
  holds something shows a dot, Adjust the number of layers, and so does a closed
  section, so a crop or a heal is not forgotten behind something nobody opened.
  Leaving a tab puts its tool down, and the editor opens on the tab it was left
  on. **Presets** and **Guides**, at the two ends of the same column, open over
  the whole panel.
- **A slider says whether it was moved**: its track is lit from zero to where it
  stands, and its number is bright. A double-click on a slider puts it back.
- **A panel as wide as you want it**: drag the divider between the photo and the
  adjustments (or focus it and use the arrow keys); double-click it for the
  default width. The width is kept for next time.
- **RAW support**: RAW files are first-class in the grid. When a shot exists as
  both a RAW and a JPEG, the RAW is preferred; edit it and export a JPEG.
  Grid, editor and export all show the same decode (camera white balance, no
  auto-brightening), so a tile is a small version of the file you will get, not
  the camera's own rendering of the shot. That decode is cached per RAW inside
  the project on the first scan, which is why a RAW shoot takes a little longer
  to score and nothing after that.

## Slots

Six stashes per photo, on the **Output** tab. Each row says what it holds
(`light · colour · 2 masks`) and when it was put there, and carries its own
controls:

| Control | What it does |
| --- | --- |
| the row | Loads that slot. |
| the save button | Writes what is on screen into that slot, empty or not. |
| the pencil button | Names it. Overwriting the slot keeps its name. |
| the × button | Clears it. |

One action per control, on purpose. The first version of this panel was a row of
numbered chips where a click meant *save* on an empty slot and *load* on a full
one, with overwrite hidden behind ⌥: which of the three you got depended on
state the chip did not show, and overwriting was undiscoverable. A row per slot
costs a little height and removes the mode.

The slot the working edit currently matches is marked **on screen**; once you
move a slider away from it, it says **edited, not saved** instead. Both are
recomputed from the values rather than remembered, so neither can claim
something the pixels do not, and when two slots hold the same thing the one you
last saved into or loaded wins the marker.

**Nothing is written behind your back.** Editing after loading a slot does not
update that slot, and it is the "edited, not saved" line that says so.
Auto-saving would be the one behaviour that defeats the feature: the stash you came
back to would be overwritten by the experiment you were trying to be able to
abandon. Folding a change in is the save button on that row.

Three properties are what make them worth using while experimenting:

- **A slot is not an edit.** Filling one changes nothing about what the photo
  renders as, and does not move `edited_at`. Loading one only changes the
  working edit, which you then still have to **Save** to commit.
- **They are written to `picks.json` immediately**, so they outlive *Cancel*,
  closing the editor, and quitting the app. Backing out of a dead end costs one
  click rather than the whole grade.
- **They carry the whole edit** (masks, curves, film, watermark, crop), because
  they are the same dict the photo stores.

An empty rack is not stored at all, so a photo you have never stashed anything
on stays exactly as small in the database as it was before slots existed.

**Slots are also versions.** A photo can go out in more than one look, colour
and black and white say, with each look in a slot:

- **Export** with **Each saved slot too** ticked writes each slot as a file of
  its own beside the photo, with the slot's name after the photo's
  (`a0_bw.jpg`), or its number when it has none (`a0_slot2.jpg`). A slot that
  renders the same as the photo's own edit, or as a slot before it, is left
  out.
- **Apply to more** fills a slot on many photos at once: **Save as** *A
  version, in slot N*, with a name. The edit or preset is laid on each photo's
  own edit as usual, and the result goes into the slot, so the photos render
  as before. The dialog says how many already hold something in that slot,
  which this replaces, and lists them before applying (see *Presets*).
  **Nothing** with a slot chosen empties that slot instead.

## Presets

A preset is a named set of **parts** of an edit, and it carries only the parts
ticked when it was saved. How it behaves follows what Lightroom, Capture One,
darktable and DxO PhotoLab agree on, which is also what the old *add* and
*replace* modes did not do.

Twenty **looks** come with the app, listed after your own presets in six
groups: Bright & soft (Pastel, Airy, Peach, Cotton candy), Vivid (Vivid,
Clear, Golden hour, Autumn), Moody (Cinematic, Moody, Heritage, Forest), Film
(Portrait film, Daylight film, Gold film, Faded 70s), Black & white (Noir,
Silver) and Comic (Anime, Comic). They are the kind of colour an Instagram
filter gives, for landscapes and portraits alike, and they are presets like
any other (Amount, Remove, Shift-click), read-only. Each is made of the parts
that are a look rather than a correction of this photo: the tone curves, the
colour mixer and the grading wheels, and film for the film looks. None
carries Light, so the Exposure slider stays where it was, and all of them
carry **Keep brightness** (below), so the photo's brightness does too. The two
black and white looks carry Colour for its Saturation, which also puts
Temperature and Tint at zero. Moody, Heritage, Noir, Anime and Comic carry
Detail & effects for clarity, texture or a vignette, and so set sharpening and
noise reduction too; the five with a glow carry Creative. Hovering one says
what it is for.

- **Saving** (**Presets** at the top of the column of tabs, then **Save this
  edit…**) lists every part: Light, Colour, Tone curve, Colour mixer, Colour grading,
  Detail & effects, Creative, Look, Film, Layers, Portrait (all faces), Crop &
  straighten, Lens & perspective, Watermark, Auto light and Keep brightness.
  *Modified* (the default) ticks every part this edit sets; crop, lens and the
  watermark are marked as usually the photo's own when they are, to untick if
  the preset is a look rather than this photo. *All* and *None* are there too;
  *All* leaves Auto light and Keep brightness to be ticked by hand. Heals, red
  eye and a face's own portrait settings are never part of one.
- **Applying** sets each ticked part to the stored value, **a zero included**,
  and leaves every other part of the photo's edit as it was. Values are
  absolute: a preset at +0.5 EV puts the photo at +0.5 EV, whatever it was at.
- **Layers** a preset brings are added beside the photo's own, marked as its,
  and applying the same preset again replaces them instead of stacking a second
  set. An automatic layer (Subject, Skin, Hair...) selects what that photo
  has; when it has nothing for it (a Skin layer on a photo with nobody in it)
  the layer is left out and the editor says so. "Nothing" is no pixel above
  0.5, the segmenter's own line between more likely than not.
- **Auto light** is a part with no values: on applying, each photo's own auto
  tone sets exposure, contrast, whites and blacks, so one preset suits frames
  exposed differently. It runs after a stored Light part, so it wins for those
  four.
- **Keep brightness** is the other part with no values, and the opposite
  promise. A look's curves and colours move a frame's midtone, and a fixed
  curve cannot know where that midtone is: an unedited RAW's sits near a
  quarter of the way up, a frame after Auto near the middle, a night frame
  lower still. So on applying, the photo is rendered small with and without
  the preset, and the preset's master curve is bent (a gamma under it, which
  leaves its own black and white where they were) until the photo's median
  brightness is what it was. Measured against the photo itself rather than
  against a target, a night frame stays a night frame and a snowfield stays
  bright. The bend never blows out or blocks up more of the frame than the
  preset itself does; where the midtone cannot come all the way back without
  that, it comes as far as it can. On 80 picks of a hiking shoot, the twenty
  looks moved the median by 0.03 stops on average with it, where their curves
  alone moved it by up to a fifth of a stop. It is measured on the photo's own
  grade without its layers, and costs about 30 ms an apply.
- **The preset just applied** shows above the sliders for as long as the edit is
  exactly as it left it: **Amount** (0 to 200) moves every value
  from where the photo had it towards the preset's, and **Remove** goes back to
  the edit from before. Clicking another preset meanwhile *replaces* it;
  **Shift**-click lays the new one over it. Any other change makes the preset
  part of the edit and the line goes; undoing back to it brings the line back.
- What Amount cannot scale is set as stored whenever it is above 0: a look, a
  film stock, a crop, a blur's angle, sharpening's radius, detail and masking.
  A look's and a film's own strength scale up to 100 and no further, as those
  are blends.
- **The list** is pictures: each preset as it would land on this photo.
  Hovering one shows it on the photo itself until the pointer moves off, and
  says what it carries ("Mixer · 3 bands", "1 layer").
- **Apply to more** takes a preset too, and lays it on each photo's own edit by
  the same rules (each with its own auto tone and its own automatic layers), and
  can save the result as a version in a slot instead (see *Slots*). It is also
  how a preset goes onto many photos from the grid: tick them (or `X`), then
  **Apply an edit…** in the bar that appears.
- **Before it is applied**, when any of the photos already has an edit, the
  dialog lists them, each with what this would take from it ("replaces Tone
  curve, Colour mixer") or "on top of its edit" when it takes nothing. **Only
  the other N** leaves them out; **Apply to all** goes ahead. The check works
  this out without reading the photos, so Keep brightness is not counted (it only
  bends the curve under what it lands on), Auto light counts as replacing Light
  wherever the photo has Exposure, Contrast, Whites or Blacks set, and matching
  a series as replacing Light and Colour wherever it has Exposure or Temperature
  and Tint.
- **While it runs** the dialog counts the photos, a few to a request; a look
  that keeps the brightness takes about half a second a photo (275 picks of a
  hiking shoot took 136 s). **Undo** (or `⌘Z`) in the message after it puts
  every photo back exactly as it was: its edit, when it was edited, and its
  slots. If it fails part way, what went through stays and Undo takes that
  back.

## A series like one finished photo

Finish one photo of a series, then give the others its edit. The look is the same
for all of them, but the numbers for exposure and white balance are not: between
two frames a few seconds apart the light on a face can differ by a stop, and a
camera on auto white balance settles somewhere else. So those two are set from
each photo's own light, and the rest is copied.

- **From the editor**: **Apply to more…** takes the edit as it is on screen,
  saved or not. **From the grid**: select the photos, **Apply an edit…**, and
  pick the finished one by its picture; those in the selection come first, then
  the scene's, the last edited first.
- **One photo at a time**: **Like last photo** (`L`) in the editor gives the open
  photo the edit of the one you saved last, matched to its light. It takes the
  place of the look the photo had, keeps its crop, lens and repairs, and shows
  above the sliders with **Remove**, as a preset does.
- **Copy** lists the parts the finished edit sets. All are ticked but the crop, the
  lens and the watermark, which are usually a photo's own, and the heals, which
  are worth ticking when they are dust on the sensor: that is at the same place in
  every frame. With none ticked only the light is matched.
- **Other settings** says what becomes of the parts not copied: **Keep** leaves
  them as each photo has them, **Clear** takes them away, but for its crop, lens,
  repairs and its faces' own settings.
- **Exposure** moves by half of the difference in light, read on the face of a
  person who is in both photos (or towards the middle of the frame, when nobody
  is) and in the bright parts. Half, because a frame facing the sun and one
  facing away are both right a little apart: against exposures set by hand in
  several shoots, setting all of the difference was further off (0.66 stops on
  average) than copying the number (0.59), and half of it nearer (0.49). A
  photo is not raised so far that its brightest parts blow out.
- **White balance** takes back only what the camera changed between the two RAWs.
  A sunset is warm and stays warm. Within a minute on one camera the light is
  taken to be the same and all of the change is taken back; otherwise as much
  of it as brings the same person's skin, or with nobody in both the frame as a
  whole, nearest to the finished photo's. A JPEG does not say what its camera
  did, so its Temperature and Tint are copied.
- Skin is only compared between photos of **the same person**, never between two
  people: it is not meant to look alike, and evening it out would lighten or
  darken someone.
- Two very different white balances (daylight against a tungsten lamp) are further
  apart than Temperature and Tint reach; those photos come as near as they can.

## Guides

A guide is an editing method that is set for the photo in front of you and then
walked through step by step, so a recipe does not have to be remembered or
worked out again on every photo.

Press **Guides**, at the foot of the column of tabs, pick one from the list, and
press **Start**. Start measures the photo and sets every slider the method uses,
as one change that one undo takes back. Each step then opens the right tab and
panel, highlights the control, says what to look for and what it was set to
("Set for this photo: Exposure +0.65"), and sits beside the adjustments panel
without covering or dimming the photo.

| Guide | What Start does |
| --- | --- |
| **Fair skin** | Lights the faces, then takes yellow and orange out of the skin (below). |
| **Natural portrait** | Exposure until the face is lit, on a Face layer for whatever the rest of the photo has no room for; blemishes healed; light smoothing, wrinkles, neck, eyes and teeth; Glow with the light behind them. |
| **Make the subject stand out** | Finds the person, animal or vehicle, lights it, and makes the rest darker, greyer and a little soft, with the ground in front darkest. A dim photo of a person is brightened first, until the face is lit. |
| **Warm subject, cool surroundings** | The same subject warmer, the rest cooler, a little haze and a soft light on them. |
| **Landscape that leads the eye** | Exposure, bright and dark parts brought back, a curve steepest where most of the photo's tones lie, a little blue in the darks, Vibrance. |
| **Film look** | Faded curve, green shadows, quieter yellows and greens, grain, and halation round lights. |
| **Teal and orange** | 30 degrees in the highlights, 185 to 200 in the shadows, each as strong as this photo needs. |
| **Opposite colours** | A warm hue the photo has, its opposite 180 degrees away, and a third between them for people or a lot of green. |
| **Black and white, by colour** | Saturation out, blues darker and greens, reds and skin lighter in the Colour mixer, as an orange filter has them; Contrast where the photo has not the range of a full print; a dark Vignette. |
| **Dodge and burn, by brightness** | A layer on the bright third of the photo, lifted, and one on the dark third, lowered. The middle of the photo, or the face, stays as bright as it was. |
| **Sunlight from the side** | A warm, bright, slightly hazy light from the side that is brighter already, the far side darker, and a little Glow. |
| **Day to dusk** | Exposure down, bright parts further, blue and less colour, dark corners, and a warm light on the faces. |

- **It aims at a result, not at a number.** Where a preset puts the same values on
  every photo, a guide has something measured on the finished picture to reach
  (how bright the face is, how far the shadows have turned teal) and moves the
  slider until this photo is there. What has nothing to work on is left alone, and
  its step says so: no halation without lights, no Ground layer where there is no ground.
- **What is yours stays yours.** A guide touches only the sliders it is about.
  Colour guides keep the brightness, of the face where there is one. The shape of a
  face, dark circles and a landscape's white balance are never set: their steps
  point at them and leave them to you. On the next photo a guide waits for
  **Set automatically**, so looking through photos never changes them.
- **What it cannot do, it says.** A photo with no face, or no person, animal or
  vehicle of any size, is left as it was, and the steps still work by hand. A
  photo that is dark and was not shot in daylight, going by its aperture, shutter
  speed and ISO, is taken for a night and not brightened, nor turned into dusk.
- **The subject** is the largest person, animal or vehicle, with one in the middle
  counting for more. People are selected with the automatic Subject mask. Anything
  else is an object mask, which needs a download (126 MB) that the guide offers the
  first time.
- **Where the aims come from.** The hue angles and the order of the steps are those
  of the lectures the guides are made from. The brightness of a face (lightness 55)
  and of a scene (42) are close to those of photos finished by hand: their faces had a
  median of 52 when they were edited, or 58 as RAW files are shown since 0.20, and
  their frames one of 40. The strength of a grade is that of the
  Cinematic look, which turns shadows by 7.6 and highlights by 7.0 in CIELAB (medians
  over real photos). The rest was set by eye, the four techniques at the end of the list
  entirely. All of it is a place to start from. A
  guide takes 1 to 8 seconds, the longest being the search for blemishes at full size.
- **Fair skin** raises **Exposure** on the whole photo until the face is lit (by two
  stops at most, and less where more of the frame would burn out), adds a **Skin**
  layer or takes the one there is, and on it moves Temperature and Tint together,
  lifts Exposure and takes off a little Contrast and Saturation, then sets **Smooth
  skin** to at least 45.

  It aims at one skin colour (CIELAB lightness 64.5, hue 55 degrees), chosen by eye,
  for everybody in the photo and whatever their own skin is, so take it as a
  place to start. It works in this order because cooling alone, which suits a
  bright photo taken outdoors, takes red out as it puts blue in: on a dim,
  lamp-lit face (lightness 39, hue 64) Temperature -55 left the skin darker and
  greener (37 and 72), where this brings it to 65 and 56. Under strongly coloured
  light, such as a red stage, it says that the skin keeps some of its cast.
- **A step on a layer waits for that layer.** "Yellow and pink" points
  at the layer list, with Do it, until the Skin layer is the one selected, and
  only then at Temperature and Tint. Skipping a setup step with Next can therefore never send
  the slider to the whole photo, or to the layer an earlier step made.
- **It follows you to the next photo.** Moving to another photo with a guide
  open starts that guide again from its first step, on the new photo's own
  layers, so one recipe can be walked through a whole set.
- **Nothing is locked.** **Next** and **Back** work at any time, a step marks
  itself checked once you change its control, the editor's shortcuts (`C` to
  compare with the original, `F` to zoom, undo and redo) keep working, and
  **Stop** closes the card while keeping every edit you made.

## Pipeline order

The order the stages run in is not arbitrary, and two parts of it are worth
knowing because they decide what a slider means. AI denoise is before all of
them: it is which frame of the RAW they start from.

1. **Grade** — white balance, then tone, then dehaze, denoise and texture, then
   clarity, then the colour mixer, then Clean, then the picked colours in
   their order, then the wheels, then vibrance and saturation, then the
   optical effects (defocus, smear, bloom), then
   sharpen, then the vignette. Masks run after the global pass, each blending a
   locally graded copy through its own alpha: its look first, then this same
   grade on its own values. The middle three are in that order
   for a reason: haze is a property of the light, so it goes before anything
   reads detail out of the frame, and detail is amplified only *after* the noise
   under it has been dealt with. The mixer comes before vibrance and saturation
   for the same kind of reason: it decides what each colour *is*, and those two
   then decide how much of all of them there is.
2. **Film** — the capture medium, applied to the graded frame.
   Then Skin tone, which needs every colour edit done before it can hold the
   skin against them, and before the masks.
3. **Geometry** — straighten, then crop. This comes *after* the grade, so a mask
   is measured against the original frame and cropping never drags it off the
   thing it was drawn on.
4. **Watermark** — last, and placed against the cropped frame, because a
   signature belongs on the picture you end up with.

Everything that has a size — a blur radius, a vignette, grain, a watermark — is
measured against the whole frame rather than against the array being rendered.
That is what makes the thumbnail, the fit preview, a 1:1 window and the export
agree with each other, and it is why the 1:1 view can be trusted while grading.

**Denoise** is the one deliberate exception. Noise is a per-pixel quantity, so a
fitted preview has already averaged most of it away and there is nothing left
there to remove; its strength is measured in levels at the resolution being
rendered. Judge it at 1:1, which is what Lightroom asks of you for the same
reason.
