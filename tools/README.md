# tools/

Not a Python package (no `__init__.py`); each file is an entry point run with
`python tools/<name>.py`, or from the repository root as `python -m tools.<name>` when it imports
the test suite's helpers or another tool. Read a script's own module docstring and `--help` for
exact usage; this index says what each does, and for `cross_family_ask.py` how a run is made and
read. CI and development tooling only; the operator commands a breeder or an operator runs against
a project are documented in `README.md`'s Running section instead.

- `gate_baseline.py` - runs CI's own jobs locally; its module docstring says which jobs and steps
  it leaves out.
- `cross_family_ask.py` - poses one question to several agent harnesses and records comparable
  answers; its module docstring and `--help` say which families it runs, under which conditions,
  and what each run records. How a run is made and read:
  - Never pipe it. It prints its verdict last, `RUN OK` or `RUN FAILED`, and exits 1 on a failed
    run, so a pipeline takes the other command's status.
  - A run's verdict is that line and the lines after it, which give each faulted family with its
    `fault`. Without `--serial`, a family whose run raised an error has no `meta.json`, and its row
    is in `summary.json`; a refusal (`SystemExit`) inside a family's run, and under `--serial` any
    raise, ends the command before it writes `summary.json` or a verdict. A `meta.json`'s
    `exit_code` is the harness's, or -1 or -2 for a timeout or a failed launch.
  - A review prompt ends with a sentence requiring the whole answer in the final message and
    forbidding plan mode and any file write. Without it the claude family may compose its answer
    as a file, which the tool recovers only from a write it was refused.
  - A prompt limits what a run may change and never forbids shell commands, since Codex reads
    files through its shell.
  - A family whose run the vendor cut off is run again once, with the prompt unchanged, under a
    new question id, since a run folder that exists is refused.
  - The cause of an Antigravity run with no answer is in that run's `stderr.txt`.
  - A report of a run gives each family's model and effort as its `meta.json` records them, in
    `model_resolved` and `effort_requested`.
- `cold_walkthrough.py` - serves the built web app over a harness root's scratch workspace through
  `serve_capture_app.py`, runs one cold reader through `cross_family_ask.py`'s `browser-only`
  condition, prompted with a goal file's text and the page's address from a new empty folder, and
  records the walk in its own folder; run as `python -m tools.cold_walkthrough`. Its module
  docstring says what each walk records and how the caller builds the scratch project.
- `list_tools.py` - prints the live MCP tool registry (count + names); the single source of truth
  for "how many domain tools exist," since the count drifts as tools are added/renamed.
- `generate_frontend_routes.py` - generates the browser's route-path module, over FastAPI's
  effective route contexts whose names the frontend's non-test sources read as `ROUTES.<name>` (the
  reads `tests.READS_SCRIPT` finds through the TypeScript compiler, run under `node`
  over the frontend's installed packages; a read naming no registered route is refused), and the
  dev server's proxy config over every registered route, both formatted by the frontend's
  installed Prettier, so the frontend references a path by name instead of restating the string a
  second time.
- `generate_frontend_types.py` - renders the browser's types module at its `GENERATED_PATH` from
  the pydantic models its `declared_models` lists, so the browser's types are a projection of the
  backend's rather than hand-transcribed. Run after changing a declared model;
  `tests/test_generated_frontend_types.py` fails when the checked-in module is stale.
- `generate_record_schemas.py` - renders the validation-mode JSON schema of every stored record
  model its `STORED_RECORDS` lists (what a reader validates a record the platform wrote against)
  into `tests/stored_record_schemas.json`. Run after changing a stored record model;
  `tests/test_stored_record_schemas.py` fails when the checked-in snapshot is stale, and the pull
  request template then asks how the records already written are conformed.
- `generate_*_fixture.py` - each writes to its `GENERATED_PATH` what the platform's own routes
  serve for scenes it makes in a scratch session (`fixture_session.py`), the fixtures the frontend
  tests read; its module docstring names the scenes. Run after changing what those routes serve;
  `tests/test_generated_frontend_fixtures.py` holds each file to what a regeneration serves.
- `generate_harness_discovery.py` - writes the Claude row's settings file: its `Edit` denials,
  from each provider row's harness files and the store's state directory, and its `WebFetch`
  grants, from the `cv-research` document's source list. Run after changing a row's harness files,
  the state directory or that source list; `tests/test_harness_discovery_generated.py` fails when
  the checked-in file is stale, and when the repository tracks a skill or the operating contract's
  block, which a terminal launch alone writes, into the workspace.
- `verify_skill_tools.py` - guardrail holding every tool name in agent-facing prose to the MCP tool
  registry: a fabrication check over every table whose header's first column is "Tool", and an
  orphan check for a registered tool no surface names anywhere.
- `verify_skill_traits.py` - flags any trait-like token in a crop/domain `SKILL.md` that isn't a
  real name in `crops.yml`, to catch fabricated trait names in skill prose.
- `serve_capture_app.py` - starts and stops `python -m tcip_web` over a caller-named harness root's
  scratch workspace; its module docstring and `--help` say what it refuses, when a server counts as
  ready, and what it records.
- `generate_favicon.ps1` - renders the browser-tab favicon from the source logo: crops its
  transparent margins, resizes the result to 512x512, and writes it plus a 32x32 copy to the
  frontend's public assets.
- `smoke_terminal_e2e.py` - live smoke exercising the in-app agent terminal against one provider
  row's real harness end to end (spawn, websocket attach, prompt, response), named by its id. Costs
  one model turn.
