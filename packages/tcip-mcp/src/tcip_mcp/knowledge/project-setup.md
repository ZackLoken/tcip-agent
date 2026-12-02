---
name: project-setup
description: "The front-door arc: turn a breeder's raw pile of photos plus a stated goal into a structured, trainable TCIP project. Covers creating the project (its id, display name, site and capture invariances), ingest_images (capture-date bucketing), translating a goal into a trait/task/subjects.json, model-proposed bootstrap annotation, splitting, bespoke model design, training, inference, and review handoff. Load this when someone arrives with unstructured images and a phenotyping goal rather than a prepared dataset."
---

# Project setup: from raw photos to a trainable project

The real user is a tree-crop breeder, not an ML engineer, and the first interaction
is a sentence, not a folder picker:

> "I have all these images of hazelnut bushes with catkins on the plant. Help me detect
> the individual catkins."

Your job is to turn that (a raw image folder plus a goal) into a structured project the
rest of the platform (and the GUI) can work with. Do not improvise per-project file ops;
follow this arc. Each step links out to the domain skill that owns its detail.

## 0. Orient

A conversation the agent terminal starts new (and one cleared or forked in Claude Code or Codex)
begins with its orientation in context, put there by the terminal's session hook: the operating
contract's posture, then the project's parts, saying what each holds and how many entries it was
cut from; `load_project_memory` reads past it. A resumed conversation is told nothing new, since
it already holds what it was told. After a compaction, Claude Code's and Codex's sessions launched
for a project are told the posture and its memory again, and those launched for none are told the
posture and that they have none again; Antigravity's are told nothing, its always-on rule carrying
the contract into every turn. A session launched for none holds no project in the terminal
whatever project its tools go on to create, and reads that project's memory through
`load_project_memory`. A session with no orientation reads the
project's memory through `load_project_memory` (kind='reports' and kind='retrospectives') and its
overview through `inspect_project` and its data-state findings through `diagnose_project`. A
session resuming a project after a long wait reads
the hand-off written before it (the newest retrospective), the record of the run it names
(`monitor_training` or `get_experiment`) and the knowledge documents for the stage it resumes.
An ambiguous goal or an unconfirmed format is friction the `operating-contract` document's posture
reports.

Within the project's own directory, where the `operating-contract` document places what you write
for a project, its scripts and model sources, a scoring pass among them, go under `code/`, and the
tables, masks, images and notes they write under `outputs/` beside it, never under `code/`.

## 1. Create the project

When someone arrives with a folder of photos and a goal, the project is created and the photos
ingested before anything else. Creation needs the display name, the site and the six capture
invariances; whichever of them their message does not give are asked for together, in one
message, and nothing else is asked before creation. Once the photos are ingested, look at them on
the canvas with the person and read what the images show for yourself (scale references, cards,
how the subjects are posed, which captures repeat) before asking. Every question about the
measurement protocol, the reference data and plant identity comes after that, on the canvas, one
at a time, and only where neither the images nor their answers settle it.

Projects live under the workspace `TCIP_WORKSPACE` names (every process refuses to start without
it), one folder per project. `initialize_project(project_path, display_name, site, invariances)`
creates one: its `.tcip/` scaffold and its record (`tcip_mcp.project_record`), which holds a
freshly minted `id`, the `display_name` the picker shows, the `site`, and the capture
`invariances`. The id is the project's identity; the
folder's name and the display name are neither of them identity, so a display name is the
breeder's own words, for example (hazelnut, one marked example) `Hazelnut catkin counts, north
block`.

The site (field/orchard) is the breeder's own words too, recorded once on the record and shown
in the picker. Ask the human for both rather than guessing them from a path or filename; a project
that already records a different site, display name or invariances refuses the call rather than
silently overwriting it. A site or an invariance answer typed wrong once is corrected by `tcip
write-project-record` (its `site` or `invariances` form, naming the person with `--user`), and the
invariances also from the Setup tab, which shows the six answers the record carries; each
correction leaves one `project_record_corrected` line in the project's log.

The invariances are six facts the breeder answers at creation, each how far a transform of the
image leaves the trait's measurement what it was: whether a horizontal flip (`horizontal_flip`),
a vertical flip (`vertical_flip`), a shift in hue or saturation (`color`), a shift in brightness
or contrast (`intensity`) or a change in the size objects appear at (`scale`) does, and the
largest rotation about the image's center, in degrees, under which it does (`rotation`; 0 for
none, 180 for any). Ask each one; none is guessed from the crop or the trait's name. At launch
each transform a training run's augmentation states is judged against the record, and one the
recorded answers do not hold under, as stated, is refused naming the invariance.

This MCP server acts on the one project it was started for (`--project <path>`); every tool that
acts on a project takes that one, never a path you pass. A server started for no project acts on
the project `initialize_project` creates from then on, so ingest follows creation in the same
session; the answer's `session_project` names the project the tools act on. A server started for
a project stays on it, and a project created there is worked on by a server started for it: the
GUI opens it from the picker, and the agent terminal it starts runs a server for the project the
GUI has open.

A display name that turns out wrong is corrected from the project picker's own Rename control. A
rename changes the display name alone: the folder, every run, mapping, registry and delivery stay
where they are, since each record names in-project paths relative to the project.

## 2. Ingest: `ingest_images`

Structure the raw pile into the canonical layout of the project this server was started for. One
auditable primitive:

```python
ingest_images(source="<raw folder or glob>")
```

- Copies by default (originals are left byte-identical); pass `copy=False` only when
  the human explicitly wants the source moved.
- Buckets by the capture date each file itself states → ISO `YYYY-MM-DD`: a photo's EXIF
  `DateTimeOriginal`, a raster's own date metadata (its `DateTime` tag, an EXIF IFD, or the
  default-domain metadata item you name as `raster_date_item`, which item a stitching engine
  writes being that engine's own convention). A file that states none goes to
  `images/undated/`; each file's entry in the manifest's `files` carries its `date` on a
  `kind`: `dated` with the item that stated it as its `source`, `unstated`, or `unreadable`
  with the `message` its container could not be read. When you know a capture date a file
  does not state, or the date it states is wrong, state it afterwards as its own act:
  `state_capture_date(images, date, rationale)` moves those images, with every record keyed
  by them, into the date's bucket, and the audit line records the date and why it is known.
- Detects band groups in every bucket the call touched: sibling single-band files one capture
  wrote (a multispectral rig's) are recorded as one logical image by a `.bandgroup` manifest,
  reported under `band_groups`.
- Never overwrites, and refuses a stem collision before copying a byte: two source files
  landing on the same bucket+stem (case-folded), or a source colliding with an existing
  image or `.bandgroup` manifest, refuses the whole call, naming both sides; re-ingesting
  the exact same file already placed is the one exception, skipped and reported in
  `skipped_collisions`. A source `.bandgroup` file that will not read refuses the whole call
  before anything is copied or moved, as a raised tool error naming that file.
- Copies no photograph that will not read: each photograph (a file decoded through Pillow, not
  a TIFF, an array container or a band group's manifest or member) is decoded before it is
  copied, and one whose pixels will not decode is copied nowhere and named in `refused` with
  its reason. The reason asks for a readable copy of the original, says the photograph states
  more pixels than the platform opens and gives that limit in megapixels, or names a missing
  decoder when the environment has none for its extension. A PNG whose pixels decode whole is
  copied even when Pillow refuses a chunk that follows them. A file of an extension the
  platform does not read is named in `refused` too, and a file that could not be read at all
  (missing, held by another program, denied) in `errors`; the rest of the batch is copied. When
  nothing is copied, the call answers an error naming every refusal and failure, and leaves no
  audit line.
- Relay the manifest to the human: its `files` (each with its date, which names its bucket),
  `skipped_collisions`, `refused` and `errors`, especially a refusal, many files in the
  undated bucket (their dates may need stating), and each `unreadable` date, which separates
  files whose date could not be read from files that simply state no date. Every file the call
  copies is copied whatever its date; the date never gates ingestion.

A photograph that goes bad after ingest is met where it is read: `run_inference` over a capture
reads every photograph's header before predicting anything and names each that will not read in
one error, and one whose pixels fail during the pass is named the same way, with nothing
published. `propose_annotations`, `import_coco`, `import_labels`, `score_predictions` and a
`run_inference` raster pass over it answer the same sentence naming it.

`ingest_images` does not annotate, split, choose a task, or write `subjects.json`; the
next steps do. After it, `inspect_project` reports the capture dates and image count.

After ingest, `register_dataset(dataset_root, crop)` records the dataset's identity (a minted
`id` plus a whole-dataset content fingerprint) in `<dataset_root>/dataset.json` and the project's
dataset registry, so a later delivered number can be traced back to the exact data behind
it. `crop` is required and is never inferred from the path or a slug. The user can register the
selected dataset from the Setup tab too, through the same function, and change a registered
dataset's crop there after a confirmation listing the open project's plant mappings built over
it.

## 3. Translate the goal into a trait, task, and `subjects.json`

Turn the breeder's sentence into a trait and the subjects they distinguish. Propose the trait with
`propose_trait` and have the breeder confirm it in the Setup tab before any annotation or training;
what its entry holds is the meaning door in the `delivery` document. The CV task is yours to
derive from the data, not from the phrasing (see the `pipeline-design` document):

- Task: the task string is an input to `build_dataset`, which routes a known set; a bespoke
  `dataset_source` is the seam for a task it does not route. A breeder saying "detect the
  individual catkins" names the *object* and the *phenotype* (the catkin, and a count), not the
  CV task. Which task measures that is yours to derive from object scale, separability, and what
  the trait actually counts; their verb is vocabulary, not the answer.
- Subject: the object class the annotations isolate (e.g. `catkin`, `bush`), not a path
  segment. Labels are one document per image, a record in the dataset root's database keyed by
  the image's capture and stem, holding every subject's annotation
  records for that image; `subject` is a field inside each record, resolved through the dataset's
  `subjects.json` registry. Multiple subjects coexist in the same document (a bush isolated
  alongside its catkins).
- Subjects: register the subject/attribute vocabulary in `subjects.json` via the audited
  `write_subject_registry(dataset_root, subjects)` tool (never hand-edit the file) for what the
  breeder actually distinguishes: it validates the nested subject/attribute shape and writes the
  file plus an audit record. A run over a subject reads every attribute declared for it, one
  per-instance head each. Keep it minimal first (progressive disclosure); subject semantics
  live in `subjects.json`, never in filenames.

## 4. Bootstrap annotation (engine-assisted)

There must be something to train on. Three paths (see the `annotation` document):

- Agent/MCP path, one image per call: `propose_annotations` → `stage_proposals` →
  `focus_human_attention` → `capture_live_canvas`, a rendered image (`visualize`)
  only for what the canvas cannot draw. The engines and their parameters, grid passes, the run's
  identity, choosing an engine by what survives review and the review on the breeder's canvas
  are the `annotation` document's, and so is when an empty label document is a negative.
- Human path: hand off to the GUI Annotate tab for the breeder to label a seed set.
- Existing labels in an external dataset-level COCO: `import_coco(document, dataset_root, date, vertex_spacing, rationale)`
  converts them into per-image documents over the images `ingest_images` placed under that date.
  Nothing trains on the COCO file itself.

Never train or evaluate on an unconfirmed format: the one per-image label reader refuses any
document of another shape rather than guessing, every training, calibration and review reader
reads through it, and a dataset-level COCO enters only through `import_coco`.

## 5. Select: `draw_splits`

Draw a leakage-free train/val/calibration selection with `draw_splits` (group-aware, keeps
sibling tiles of one source image in the same split; there is no held-out test list, and no
launch path honors one). It copies nothing: a selection lists, per sample, the image source, the
label document, a group key and a side, so a draw spanning capture dates trains in place. Nothing
is written without `output_path` (the same draw's stats only). A side whose ratio is zero is not
drawn, and `subject` is required whenever its ground truth is per-image label documents,
whose admission is subject-scoped and whose scope carries every attribute the registry declares
for that subject; a selection over `<stem>.png` masks or a `.csv` table of one
row per image takes none, since each is admitted by existing. Its samples are
drawn through the same admission a training run
uses, and a run names it with `data.split.selection_dir` to train against that exact partition
instead of drawing its own; the `calibration` side is never bound to a loader, so a run's own
selection (`val`) side is never what the checkpoint is later validated against (see the
`evaluation` skill's Calibration/Holdout Split section). A run that drew its own split can have
that exact partition frozen into a selection afterwards with `freeze_selection(experiment_id)`,
so a later run binds to it from the data picker; a frozen selection records an empty
`calibration` side and an `origin` naming the run, and the calibration doors refuse it by their
own floor.

## 6. Build a model, train, infer

- Write an `nn.Module` (from scratch or importing the plain blocks) + a `train(ctx)` loop,
  build via `model_source` → `build_from_model_source`, pre-flight with `model_contract`; see
  the `pipeline-design` document.
- `launch_training` (immutable experiment per run) → watch metrics.
- `run_inference` to produce predictions for the review loop.

## 7. Prioritize review + deliver

`prioritize_review_queue` to focus the breeder's attention on the model's weakest
predictions, then deliver per the `delivery` document.

## Reading the live session: `view_gui_state`

The GUI (a separate process) and you share the project's store, not memory. `view_gui_state`
is the bridge: it reads this project's GUI snapshot and returns what the human is
looking at right now: `active_tab` and the `dataset` (`dataset_root`, `subject`, `date`,
`images`, each a name and its path, and `current_image_index`, the one in view; `null` while no
capture is chosen or the chosen one will not list, `refused_choice` then holding that capture and
the sentence it was refused with). Call it when the human says "this image" or "the
one I'm on" without a path. The nav index is persisted debounced as they page through
frames, so it lags a beat; treat it as "roughly where they are," not a frame-exact cursor.
It reads this project's own snapshot: while the GUI has another project open, that snapshot is
where the human last was in this project, not what they are looking at now.

Everything a project holds lives under its own `.tcip/` beside its data: the experiment store,
the model registry and its audit log (a dataset's own audit log stays beside that dataset).
`tcip archive-project <project> --output-path <path>` bundles the project into a ZIP at the
destination you name, or `--output-dir <dir>` writes the identical bundle as a directory tree;
`tcip import-project <bundle_path> <destination>` restores either container into a destination
dir, keeping the project's id, round-tripping back to an `inspect_project`-visible project. A
training run started for a project keeps writing to that project whatever the GUI opens
meanwhile.

`ingest_images` leaves one audit line per act that copies, moves or skips a file, none for one
that answers an error, and copies by default, so ingestion never moves a source image.
