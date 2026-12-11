# packages/tcip-mcp

## Tools

- Every MCP tool is declared by `server.tool` in its area's module under `src/tcip_mcp/tools/`, a
  function another module defines included (`tool()(fn)`).
- The server supplies `project`, `bound` and `actor` at each call (`server._CONTEXT`). A tool that
  acts on the server's project takes it through `project` or `bound`, and a tool that records who
  acted takes `actor`.
- A call naming any argument outside the tool's listed schema, one of those three included, is
  refused before the tool runs (`tests/test_a_call_with_an_unlisted_argument_is_refused.py`).
- Importing `tcip_mcp.server` and building its server load no torch or torchvision
  (`tests/test_tool_manifest.py`), and the import loads no transformers
  (`tests/test_proposal_engines.py`), so every tool registers whether or not torch is installed.

## The audit log

- Every change of state is recorded in the audit log of the root it changed, a dataset's own or
  a project's own.
- Every audit line is built in `audit.py` (`audit_line`, `@audited`) and appended to the log
  `audit.audit_log_key` names, by `audit.py`'s functions or inside a transaction as below. No
  other code, a script included, writes the log any other way.
- A tool that changes state is `@audited`, unless it or the library function it calls records
  its own line; then it is not decorated.
- A door only an operator runs that changes state keeps `@audited` without registering as a tool
  (`project_tools.archive_project`).
- Code that holds its records and its line in one transaction appends the line inside it
  (`audit_line(...).stored()`), so neither lands without the other. A line that follows a
  committed change goes through `record_event_or_raise`, or through `append_or_raise` for a line
  built before the change.
- The audit log records changes of state and nothing else: a read-only tool and a render under
  `.tcip/artifacts/viz/` leave no line (`tests/test_audit_records_mutations_only.py`).

## Label records

- Every stored label record is written by `dataset_layout.save_label_document` or
  `dataset_layout.write_label_records`, or re-keyed unchanged to a new capture by
  `ingest_tools.state_capture_date`, and by no other code.
