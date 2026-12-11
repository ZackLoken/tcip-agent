# CLAUDE.md

The rules for anyone, a person or an agent, changing this repository. `CONTRIBUTING.md` is the
page for reporting a problem or asking for a feature. Where this file and a knowledge document
disagree, the document wins on a domain fact and this file wins on how the code is written.

## The operating contract

The platform's agent works under one operating contract,
`packages/tcip-mcp/src/tcip_mcp/knowledge/operating-contract.md`, a knowledge document that every
terminal launch renders into the workspace in the form its harness reads. Its sections "The
foundation" and "Invariants that protect the science" bind the platform's code too: read them
before changing code under `packages/`. This file restates none of it.

Beyond what the contract's section "The foundation" settles, any file, tool, record or schema may
be changed or replaced. That one exists is no reason to keep it.

## Where things are

- The README holds the roadmap, and no other file does.
- Each package under `packages/` has a `CLAUDE.md` with what binds only that package.
- Domain knowledge is the documents under `packages/tcip-mcp/src/tcip_mcp/knowledge/`. A terminal
  launch writes each one into the workspace as a skill naming `serve_domain_knowledge`, and the
  contract into the harness's instruction file, so a change to either is made in its document.
  Every way a document reaches a harness serves it whole.
- A fact has one owning knowledge document, and any other document that needs it points there.

## Invariants for platform code

Each invariant here and in the contract is a guarantee the platform owes. The tool, file, refusal
or schema that provides one may be replaced, as long as the guarantee holds.

- The platform's own code is the measurement gate, the trait entry, the records and the rails, and
  as little else as possible.
- A required value is a pydantic field or a parameter with no default, so its type refuses it
  when it is missing. No hand-written check says the same again.
- A refusal written by hand ships with a test, made through the platform's own producer, that a
  legitimate call still succeeds.
- A record or log is addressed by a `Key` that one function of the module owning its store builds,
  and no other code builds that store's keys. A file is addressed by the path its owning module
  computes.

## Data on disk

- A consumer is code with a caller, and nothing on disk is one.
- Every project, record, lock, hash, log row and checkpoint on disk is sample data that exercises
  the implementation.
- A change that re-keys, re-shapes or invalidates stored data conforms it or discards it in the
  same change.
- A mechanism is never kept, shaped or recommended to preserve stored data, keep it readable or
  migrate it. So there is no branch for a record that predates a field, no default for a key an
  older record lacks, no hash restored so an old lock stays bound, and no reader kept for rows
  already written.
- Where a review, a report or a recommendation names existing data as a reason to keep something,
  that sentence is a defect.

## Code

- One fact has one spelling. A change that touches a fact looks for everything else that states
  it.
- A second key, field, flag or parameter that must agree with the first is a derived spelling,
  whichever change introduced it. The change that touches its surface deletes it. It is never kept
  beside the first, reconciled with it, or left as a question of which one governs.
- That change also conforms every test config, sample project and knowledge sentence that carried
  the derived spelling. They are sample data, and their shape never constrains the change.
- The commonest case is a record that gains a fact per item. The parameter that carried that fact
  once for the whole run is deleted, since its single value is usually the very limit the record
  lifts; copying the value onto each item would rebuild the limit one level down.
- A fact that cannot be derived again and has nowhere to live yet is an open issue, never a
  spelling left in place.
- Every process binds the store once, at its entry point, with `tcip_store.bind()`.
- Code outside `packages/tcip-store` imports `tcip_store`'s public names, the ones its
  `__init__.py` lists in `__all__`, never a submodule.
- Only a module under `packages/tcip-mcp/src/tcip_mcp/pipelines/` imports torch or torchvision at
  its top. Every other module under `packages/` imports them, and imports any module of that
  folder that does, inside the function that uses it, so the MCP server starts whether or not
  torch is installed.
- The web backend acts on the project it has open, except where `packages/tcip-web/CLAUDE.md`
  says otherwise, and the MCP server on the project `packages/tcip-mcp/src/tcip_mcp/server.py`
  binds.
  Every other entry point obtains its project once and passes it to what it calls.
- Code follows SOLID where a departure would cost a caller or a maintainer something today. An
  abstraction for a case that cannot occur is no fix, and "one fact has one spelling" is the
  repository's DRY.

## Tests and gates

- A test builds its input through the platform's own producer (an MCP tool, a pipeline function, a
  route, the document writer), never through a hand-built fixture standing in for one.
- A test reads what the agent or a user receives from the producer that gives it: the hook's
  orientation, a rendered instruction file, the settings, the argv, a route's answer.
- A fact two code paths must agree on ships an agreement test, which compares the two paths' own
  records with each other, never each with a fixture. It guards that they still agree and never
  justifies keeping a second implementation.
- A metric, a derivation or a training mechanism ships a test comparing its number with an
  external reference: pycocotools for average precision, scikit-learn for the agreement and
  classification metrics, and a tiny dataset whose right answer is known in advance for a training
  or freezing mechanism. A suite that compares the platform only with itself proves nothing about
  a number.
- A change that replaces a hand-written implementation with a library call lands with that test as
  its gate.
- The gates for a change are its own test files and the Commands lines for what it touched: the
  ruff and mypy lines for Python, the markdown line for a markdown file, and the five frontend
  lines for a frontend file. CI is the full gate.
- CI's checkout is shallow except in a job that sets `fetch-depth`, so a test that names a real
  commit passes on a full clone and refuses on the runner.

## Commands

```bash
conda activate tcip-agent
pytest <the change's test files> --tb=short --timeout=300 -q   # CI runs the whole suite
ruff check packages tests tools
ruff format --check packages tests tools
mypy                               # roots from mypy.ini, run from the repo root
python tools/list_tools.py         # the MCP tool list; no document states its count
npx --yes markdownlint-cli2@0.23.3   # the markdown gate, run from the repo root
npm --prefix packages/tcip-web/frontend run format:check   # the frontend gate, whole and in order
npm --prefix packages/tcip-web/frontend run lint
npm --prefix packages/tcip-web/frontend run typecheck
npm --prefix packages/tcip-web/frontend test
npm --prefix packages/tcip-web/frontend run build
python -m tcip_web                 # backend plus built UI at http://127.0.0.1:8765
tcip dump-store <project> <out_dir>   # a project's records and logs written out as files
```

- The repository's `.mcp.json` starts the MCP server for no project, so its project tools refuse
  until `initialize_project` creates one. The knowledge tools need no project.
- When a client's tool list is stale, restart the client.

## Conventions

- "User" names a person using the platform, and "breeder" the expert whose definition a trait's
  measurement rests on. A sentence about both says "breeder".
- A standing capability the agent uses is an MCP tool, which runs in the tcip server; each
  harness row's `confinement` in `packages/tcip-web/src/tcip_web/terminal.py` states what that
  harness's own enforcement restricts and leaves open. When an operator runs it too, its console
  command calls the same function. A capability only an operator uses is a console command alone.
- A trait is asserted only after it is read in
  `packages/tcip-mcp/src/tcip_mcp/knowledge/crops/crops.yml`.
- Shipped prose (comments, docstrings, log and UI strings, test names, file names, scripts, the
  README, the knowledge documents, the `CLAUDE.md` files) is written for its next reader. It
  carries no tracking label, no date of a decision and no account of the change that wrote it.
  Where nothing is left without those, write nothing.
- A docstring states what the function does and its contract: its inputs, what it returns and
  what it refuses. It never restates a rule of a `CLAUDE.md`, never names its callers and never
  explains a rejected alternative.
- A rejected alternative lives in the change's design, and the reason for a change in its commit
  message.
