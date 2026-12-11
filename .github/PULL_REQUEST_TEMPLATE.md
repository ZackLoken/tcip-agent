What it does: what a user or the agent can do or see after this change, the test or check that
shows it, and any new dependency.

Screen: when a frontend file changed, each control, message and refusal the change touches, read
against "What a user meets at the screen" in `packages/tcip-web/CLAUDE.md`, and what a user sees
afterward.

Design: when the change touches a stored record, a refusal, an operating-point stamp or a delivery
gate, the design it was built from, in this description or linked from it. When
`tests/stored_record_schemas.json` changes, one of three: how each
new field of an already-written record is derived, with the conform script that derives it posted
on this pull request; why no written record carries the field; or that the written records are
discarded.

Closes: where the change answers an issue, the line `Closes #<issue>`, last and on a line of its
own.
