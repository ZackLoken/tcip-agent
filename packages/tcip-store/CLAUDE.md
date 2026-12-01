# packages/tcip-store

The storage seam: a root's records and logs in one SQLite database, and the files the platform
writes by path. Loads on top of the root `CLAUDE.md` and the operating contract it imports, which
apply here and aren't restated.

## Layout

```text
src/tcip_store/
  __init__.py          # the public surface, re-exported
  model.py             # Key, Version, Versioned, LogPage, canonical_path
  errors.py            # every refusal the seam raises but a refused read's
  refusal.py           # a refused read, served and raised: its place beside why (the model's
                        #   issues, or the error's sentence), and its two boundaries: validated,
                        #   the one validation, and unreadable, any other error stopping a read
  values.py            # what a value must be to be stored, and its two spellings: a record
                        #   (encode_record) and a log line (encode_log_line), read by decode_value
  store.py             # the module functions over the one backend a process binds
  sqlite_backend.py    # the database: <root>/.tcip/store.db, WAL at full synchronous and never
                        #   checkpointed at a close, one connection per process, thread and
                        #   root; the roots it held and marked lost; the transaction handle Txn
  file_backend.py      # a file written atomically by path under its lock, and the lock a root's
                        #   database is created under
```

## Conventions specific to this package

- A record or log is addressed by a `Key` (store, root, parts); the module that owns a store defines
  the one function that builds its keys, and no other code builds them. A file is addressed by the
  path its owning module computes.
- A transaction is one commit over one root's records and logs: `txn.write`, `txn.delete` and
  `txn.append` land together or not at all.
- Nothing reads back the files `tcip dump-store` writes.
- No dependency on `tcip-annotation`, `tcip-mcp`, or `tcip-web`.
