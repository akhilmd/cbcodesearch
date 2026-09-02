# cbcodesearch

Semantic + lexical code search for AI coding agents: a stateless MCP server backed by
Couchbase (GSI/BHIVE hybrid vector search) and Ollama (local embeddings).

Your agent asks *"where is rollback to a seqno handled"* and gets a ranked list of the
right functions, instead of a dozen rounds of grep-then-read. Search is hybrid: a dense
(meaning) arm and a BM25 (keyword) arm, fused in the query engine, so conceptual
questions and exact identifiers both work.

**Two dependencies, both of which you may already run:** a Couchbase 8.5+ cluster and
Ollama. Nothing leaves your machine: the embeddings are local and the index lives in your
own cluster.

---

## 1. Prerequisites

| | |
|---|---|
| **Couchbase 8.5+** | Data, Query and Index services. Enterprise (BHIVE vector indexes). |
| **Ollama** | with an embedding model pulled; `embeddinggemma` is the default. |
| **Python 3.11+** | and [uv](https://docs.astral.sh/uv/), for the install below. |

```bash
ollama pull embeddinggemma
```

Create the bucket cbcodesearch will use (once). Named `cbcodesearch` by default; the scope is
`_default` and each codebase gets its own collection inside it, created automatically.

```bash
# UI, CLI, or REST, any way you like:
curl -u <admin>:<password> -X POST http://localhost:8091/pools/default/buckets \
  -d name=cbcodesearch -d bucketType=couchbase -d ramQuota=1024
```

> **Sizing:** a 130k-chunk corpus is comfortably served by a 1 GB quota, but that bucket
> is holding vectors; give it room if you index several large repos.

## 2. Install

```bash
git clone https://github.com/akhilmd/cbcodesearch && cd cbcodesearch
uv venv && uv pip install -e .
```

## 3. Configure

Configuration is **environment variables only**: there is no implicit config file, so
nothing is read behind your back. For local use, put them in a file and name it
explicitly with `--env-file`.

```bash
cp .env.example .env.local     # then edit it
```

`.env.local` (this file holds a password; it is gitignored, keep it that way):

```bash
COUCHBASE_CONNECTION_STRING=couchbase://localhost
COUCHBASE_USERNAME=Administrator
COUCHBASE_PASSWORD=your-password
COUCHBASE_BUCKET=cbcodesearch

OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_MODEL=embeddinggemma
```

That is the whole required set. Everything else has a working default:

| Variable | Default | What it does |
|---|---|---|
| `COUCHBASE_SCOPE` | `_default` | Scope holding the per-codebase collections. |
| `COUCHBASE_MANAGEMENT_URL` | *derived* | Only needed if the address a node advertises is not the one you can reach. |
| `CBCODESEARCH_ROOTS` | *(unset)* | Colon-separated codebases to keep synced, **when your MCP client does not advertise workspace roots**. VS Code and Claude Code do, so you rarely need this. |
| `CBCODESEARCH_SYNC_INTERVAL_SECONDS` | `300` | How often the background sync runs. `0` turns the timer off. |
| `CBCODESEARCH_SYNC_JITTER` | `0.2` | Spread, so several editor windows do not tick in lockstep. |
| `CBCODESEARCH_FULL_HASH_EVERY_N_SYNCS` | `20` | How often a sync re-hashes every file instead of trusting size+mtime. |
| `CBCODESEARCH_MAX_FILE_BYTES` | `1048576` | Files larger than this are skipped. |
| `CBCODESEARCH_CUSTOM_IGNORE_PATTERNS` | *(unset)* | Extra ignore globs, on top of `.gitignore`. |
| `CBCODESEARCH_EMBED_CONCURRENCY` / `_BATCH` | `2` / `64` | Ollama request concurrency and batch size. |
| `CBCODESEARCH_LOG_LEVEL` | `info` | `debug` for the full picture on stderr. |

### Check it before going further

```bash
.venv/bin/cbcodesearch --env-file .env.local doctor
```

`doctor` verifies the cluster version and services, the vector-search functions, the
bucket, Ollama, the model and its dimensions, and prints the exact registration command
for your machine. **If doctor is not green, nothing else will work**; each failure comes
with the one line you need to fix it.

## 4. Add it to Claude Code

```bash
claude mcp add cbcodesearch -s user -- \
  /absolute/path/to/cbcodesearch/.venv/bin/cbcodesearch \
  --env-file /absolute/path/to/cbcodesearch/.env.local serve
```

Use the line `doctor` printed; it fills in the absolute paths for you. Notes:

- **`-s user`** registers it for every project. Use `-s project` for one repo (writes
  `.mcp.json`, which is shareable), or omit for `-s local` (this project, just you).
- **Absolute paths matter.** The MCP client launches the server from its own working
  directory with its own environment, so a bare `cbcodesearch` would not be found.
- **No credentials on the command line.** The env file is *named*, not copied, so your
  password never lands in shell history or a config you might share.

To check, remove, or re-add:

```bash
claude mcp list              # is it registered, and does it connect?
claude mcp get cbcodesearch        # show the registration
claude mcp remove cbcodesearch     # remove it (add -s user if you registered with it)
```

Then restart Claude Code so it picks up the server.

## 5. Index your codebases

Ask your agent (*"index all the codebases in this workspace"*) or do it yourself:

```bash
.venv/bin/cbcodesearch --env-file .env.local index ~/src/my-repo
```

Either way it is **one-time setup per codebase**. Indexing is bound by embedding
throughput (~17 chunks/s locally), so a large repo takes minutes; the vector indexes are
built at the end, so a codebase can be fully loaded but **not yet searchable** for a
short window after.

Watch it with `status` (the agent polls this automatically) or:

```bash
.venv/bin/cbcodesearch --env-file .env.local status            # everything indexed here
.venv/bin/cbcodesearch --env-file .env.local status ~/src/my-repo
```

The per-codebase report shows the corpus size, per-index build state **with a live
percentage while a build is running**, whether it is searchable yet, the last sync, and
when the indexes were last built.

```bash
.venv/bin/cbcodesearch --env-file .env.local search "how are leases renewed" --codebase ~/src/my-repo
.venv/bin/cbcodesearch --env-file .env.local delete ~/src/my-repo   # drop the index entirely
```

## 6. Staying current

Once indexed, **you do not have to think about this.** The MCP server runs a background
sync every 5 minutes (`CBCODESEARCH_SYNC_INTERVAL_SECONDS`) over every codebase in its sync
list, which it takes from your editor's workspace folders: add a folder to the workspace
and it is kept current, remove it and it stops.

Only changed files are re-read (a content-hashed Merkle tree), and only changed *chunks*
are re-embedded, so a sync over an unchanged repo costs milliseconds.

Two things worth knowing:

- The timer lives **inside the MCP server process**, so it runs while your editor session
  is open, not in the background afterwards. The first sync after reopening catches up.
- Right after your agent edits a file, `index` syncs the change so it is searchable
  immediately rather than waiting for the tick. The agent has that tool and knows when
  to use it.

## 7. Teach your agent to reach for it

The tool descriptions already tell the agent to prefer `search` over grep. Project
instructions are a stronger signal, so for repos where you want this reliably, add to
your `CLAUDE.md`:

```markdown
## Code search

Default to the cbcodesearch MCP server's `search` for finding and understanding code in this
repository. It is hybrid (meaning plus keyword, BM25), so it answers questions ("where is X
handled", "how does Y work") and known-symbol lookups equally well: symbols are indexed
case- and style-insensitively (`plasmaDump` ≡ `plasma_dump`, found from "parse config"
too), and results rank defining and heavy-use sites first. If you are about to run
`grep … | head`, that is a `search` query. Read the files it points at rather than
scanning directories.

Use grep when its guarantees are the point: complete enumeration of every occurrence
(renames, audits, counts), punctuation-exact or regex patterns (`err != nil`, log format
strings), content that is not indexed (logs, gitignored files), or a file edited seconds
ago (or call `index`, then search).

If tests or docs crowd out the implementation, re-run the same query with
`exclude=["_test.go", ".md"]` rather than scrolling past them. Reach for it when the
results disappoint, not by default: tests are often the clearest statement of intended
behaviour, and the right hits when you are asking how something is exercised.

At the start of a session, `status` lists what is indexed and searchable.
```

The split is by *guarantee*, not by query type: ranked relevance is `search`'s,
exhaustiveness and byte-exactness are grep's. A grep piped through `head` is asking for
ranked top-k, which is what the index does properly.

**Where to put it:** `./CLAUDE.md` in the repo (shared with the team, checked in),
`./CLAUDE.local.md` (just you, gitignore it), or `~/.claude/CLAUDE.md` (every project on
your machine). Claude Code re-reads it when a session starts, so restart the session
after changing it. `/memory` inside Claude Code opens it in an editor.

For a repo where the index should never go stale between ticks, a `PostToolUse` hook on
`Edit|Write` running `cbcodesearch index <codebase>` closes the loop in seconds.

## 8. The MCP tools

| Tool | What it is for |
|---|---|
| `search` | The one the agent uses constantly. Hybrid semantic + keyword search; filters by subtree, extension and path pattern. |
| `index` | Builds a first index in the background and returns immediately; on an already indexed codebase it syncs incrementally, for the moment just after an edit. With no codebase it covers every workspace root. |
| `status` | What is indexed, what is still building (with %), what is searchable, and which workspace roots are *not* indexed yet. |
| `delete` | Drop a codebase's index. Destructive; the agent is told to confirm first. |

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `no servable vector index` | The build has not finished. `status` shows the percentage; wait for both `ix_dense` and `ix_sparse` to be online. |
| `nothing is indexed on this machine yet` | Run `index` for the codebase, or ask the agent to. |
| Server not listed in Claude Code | `claude mcp list` to see the connection error; then run `doctor`. Restart the session after adding. |
| Searches miss a just-edited file | The tick has not run. Ask for `index`, or add the `PostToolUse` hook. |
| Everything fails after moving a repo | Collection identity includes the absolute path. Re-index at the new path and `delete` the old one. |

## Design

The design document and its rationale live in `plans/` (not published). The short
version: chunk identity is `(path, content)` so an edit at the top of a file does not
churn every chunk below it; every write is idempotent or CAS-guarded so N servers on one
codebase converge instead of corrupting; and all state lives in Couchbase, so a server is
a pure function of `(codebase on disk, collection in the cluster, config)`: kill it at
any moment and the next one resumes.
