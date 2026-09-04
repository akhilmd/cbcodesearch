# cbcodesearch

Semantic + lexical code search for AI coding agents: a stateless MCP server backed by
Couchbase (GSI/BHIVE hybrid vector search) and Ollama (local embeddings).

Your agent asks *"where is rollback to a seqno handled"* and gets a ranked list of the
right functions, instead of a dozen rounds of grep-then-read. Search is hybrid: a dense
(meaning) arm and a BM25 (keyword) arm, fused in the query engine, so conceptual
questions and exact identifiers both work. Nothing leaves your machine: the embeddings
are local and the index lives in your own cluster.

## 1. Quick start

This assumes Ollama and Couchbase Server are already running, with an
embedding model pulled and a `cbcodesearch` bucket created. If not, do
[Dependencies](#3-dependencies) first, then come back.

```bash
brew install uv                         # skip if you have uv

git clone https://github.com/akhilmd/cbcodesearch && cd cbcodesearch
uv venv && uv pip install -e .

cp .env.example .env.local              # put your Couchbase password in it
.venv/bin/cbcodesearch --env-file .env.local doctor
```

Rather not use uv? [Read this](#python-and-uv) for the plain `venv` + `pip` route.

`doctor` verifies both dependencies end to end and **prints the exact registration
command for your machine**. Paste what it prints, which will look like:

```bash
claude mcp add cbcodesearch -s user -- \
  /absolute/path/to/cbcodesearch/.venv/bin/cbcodesearch \
  --env-file /absolute/path/to/cbcodesearch/.env.local serve
```

Restart Claude Code, then ask your agent to *"index the codebases in this workspace"*.
Indexing is one-time per codebase; a background sync keeps it current after that.

### What using it looks like

```text
You:    How does TTL expiry get enforced?

Agent:  search(query="expiry pager exptime purge compaction",
               codebase="kv_engine", exclude=["_test", "tests/", ".md"])

        12 results (dense+sparse, 345 ms, index last synced 2026-09-03T02:25:41Z)
        NOTE: 8 hit(s) suppressed by exclude=["_test", "tests/"]. Drop it if the
        answer is missing.
        1. engines/ep/src/paging_visitor.cc:127-156  [cpp]
        2. engines/ep/src/item_pager.cc:546-571      [cpp]
        3. engines/ep/src/paging_visitor.h:176-198   [cpp]
        ...

Agent:  reads the three files it was pointed at, greps for every caller of the
        one enum it found, and answers with file:line citations.
```

The agent names a codebase by folder name (`codebase="kv_engine"`), keeps tests and docs
out of an implementation question with `exclude`, and is told what that filter suppressed
so it can drop it if the answer went missing. Searches take ~200–350 ms end to end.

## 2. How it works

Your agent (Claude Code, or any MCP client) talks to `cbcodesearch serve` over MCP on stdio and
sees four tools: `search`, `index`, `status` and `delete`. Two services do the heavy
lifting. Ollama computes the embeddings; Couchbase stores the index and runs the query.

```text
INDEX   via index tool, or the 5-minute timer
   codebase ──▶ chunk ──────────▶ embed ──▶ encode ──▶ write ──▶ build
             │                      │                    │         │
    ┌────────┴──────────┐  ┌────────┴────────┐   ┌───────┴─────────┴────────┐
    │ tree-sitter - AST │  │      Ollama     │   │        Couchbase         │
    │  merkle - diff    │  │ embedding model │   │  index state lives here  │
    └───────────────────┘  └─────────────────┘   └──────────────────────────┘

SEARCH  via search tool
  query ──▶ embed ──▶ encode ──▶ dense + sparse ──▶ fuse ──▶ fetch ──▶ reply
              │                        │              │        │
     ┌────────┴────────┐     ┌─────────┴──────────────┴────────┴───────┐
     │      Ollama     │     │                Couchbase                │
     │   query vector  │     │  scan indexes   fuse ranks   get chunks │
     └─────────────────┘     └─────────────────────────────────────────┘
```

**Index.** `scan` walks the tree honouring `.gitignore`; a Merkle tree of content hashes
finds what changed. `chunk` splits code into functions and classes with tree-sitter (about
60 languages), markdown into sections, and anything else into line windows. `embed` asks
Ollama for a dense vector, but only for chunk text it has not seen before. `encode`
computes a BM25 sparse vector locally. `write` stores each chunk under a key derived from
its path and content, so a repeat is a no-op and an edit near the top of a file does not
churn the chunks below it. A per-file manifest is recorded once its chunks are durable.
`build` issues one `BUILD INDEX` at the end, so a codebase is loaded for a short while
before it is searchable.

**Search.** The query is embedded and encoded, and both vectors go to Couchbase in one
statement: `ix_dense` is scanned for meaning, `ix_sparse` for keywords, and the query
engine fuses the two rankings with `RECIPROCAL_FUSION`. Subtree and extension filters run
inside the scans; path patterns apply over a wider fused window, and the reply says how
many hits they suppressed. The top ids are then fetched and returned as ranked snippets.

**Stateless.** All index state lives in Couchbase: chunks, per-file manifests, stats, sync
state and leases. Several editor windows share one index, and a lease stops them syncing
the same codebase at once. Kill a server mid-index and nothing is lost: the next sync
skips finished files, embeds the rest and builds any index the dead run missed. `status`
reads the cluster rather than process memory, so it is correct after a restart and shows
a sync that another process is running.

Every tool has a CLI twin, plus `doctor`, so the stack works with no agent attached. The
design notes and their rationale live in `plans/` (not published).

## 3. Dependencies

Ollama and Couchbase, both of which you may already run, and Python 3.11+. Everything
cbcodesearch needs from the two services is six lines in `.env.local`, the file named by the
`claude mcp add` command in [Quick start](#1-quick-start).

### Python and uv

cbcodesearch needs Python 3.11, 3.12 or 3.13. [uv](https://docs.astral.sh/uv/) is a fast
drop-in for `venv` + `pip`, and the quick start uses it because it also *supplies* the
interpreter: `uv venv` reads the supported range from `pyproject.toml`, picks a matching
Python, and downloads one if you have none. Worth having if your system `python3` is
newer than 3.13. Without Homebrew: `curl -LsSf https://astral.sh/uv/install.sh | sh`.

It is not required, though — this is a plain PEP 517 project:

```bash
python3.11 -m venv .venv                # 3.12 or 3.13 equally fine
.venv/bin/pip install -e .              # '.[dev]' adds pytest and ruff
```

Either route leaves you the same `.venv/bin/cbcodesearch`.

### Ollama

Install from [ollama.com](https://ollama.com) (or `brew install ollama`), start it, and
pull an embedding model. `embeddinggemma` is the default:

```bash
ollama pull embeddinggemma
```

That gives you the two Ollama lines of `.env.local`:

```bash
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_MODEL=embeddinggemma
```

A different embedding model works too: set `OLLAMA_MODEL` and `doctor` will probe its
dimensions. Changing models later invalidates stored vectors (the index is re-embedded).

### Couchbase Server 8.5+

**Enterprise Edition 8.5 or newer** with the **Data, Query and Index** services; BHIVE
vector indexes serve the dense arm. Install from
[couchbase.com/downloads](https://www.couchbase.com/downloads), initialize the cluster,
then create the bucket cbcodesearch will use (once). Named `cbcodesearch` by default; the scope is
`_default`, and each codebase gets its own collection inside it, created automatically:

```bash
# UI, CLI, or REST, any way you like:
curl -u <admin>:<password> -X POST http://localhost:8091/pools/default/buckets \
  -d name=cbcodesearch -d bucketType=couchbase -d ramQuota=1024
```

That gives you the four Couchbase lines of `.env.local`:

```bash
COUCHBASE_CONNECTION_STRING=couchbase://localhost
COUCHBASE_USERNAME=Administrator
COUCHBASE_PASSWORD=your-password
COUCHBASE_BUCKET=cbcodesearch
```

With both halves filled in, `doctor` should be green: it checks the cluster version and
services, the vector-search functions, the bucket, Ollama, the model and its dimensions.
**If doctor is not green, nothing else will work**; each failure comes with the one line
you need to fix it.

## 4. Index your codebases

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

## 5. Staying current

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

## 6. Teach your agent to reach for it

The tool descriptions already tell the agent to prefer `search` over grep. Project
instructions are a stronger signal still, and they come in **two tiers with different
jobs**. Keeping them separate is what keeps each one short enough to stay loaded in every
session.

### Tier 1 (global): how to use the tool (`~/.claude/CLAUDE.md`)

The same everywhere, written once. It teaches the *tool*, so it never mentions any
particular repo:

```markdown
## Code search

Default to the cbcodesearch MCP server's `search` for finding and understanding code in this
repository. It is hybrid (meaning plus keyword, BM25), so it answers "where is X handled"
and known-symbol lookups alike: symbols match case- and style-insensitively (`plasmaDump`
≡ `plasma_dump`, found from "parse config" too). If you are about to run `grep … | head`,
that is a `search` query. Read the files it points at rather than scanning directories.

Phrase queries with identifiers and domain nouns, not scenario sentences. The semantic
arm matches prose with prose, so "the expiry pager visits documents and deletes them"
surfaces test bodies and design docs, while "expiry pager exptime purge compaction"
surfaces the implementation. This matters more than any filter.

Decide as you compose the query whether tests and docs are noise for what you are
asking, and if so pass `exclude` with it: `exclude=["_test.go", ".md"]` for an
implementation question. Not by reflex: tests are often the clearest statement of
behaviour and are the right hits when you are asking how something is exercised. The
reply says what it suppressed, so drop the filter if the answer is missing.

Use grep when its guarantees are the point: complete enumeration of every occurrence
(renames, audits, counts), punctuation-exact or regex patterns (`err != nil`, log format
strings), content that is not indexed (logs, gitignored files), or a file edited seconds
ago (or call `index`, then search).

At the start of a session, `status` lists what is indexed and searchable.
```

The split is by *guarantee*, not by query type: ranked relevance is `search`'s,
exhaustiveness and byte-exactness are grep's. A grep piped through `head` is asking for
ranked top-k, which is what the index does properly.

### Tier 2 (per repo): this repo's conventions (`./CLAUDE.md`)

What the global file *cannot* know: how this tree names its tests, where its docs live,
what is noise for an implementation question. Facts only, no re-explaining the tool, and
every fact verified, because agents guess conventions plausibly and wrongly (a `_test.cc`
pattern silently misses a repo whose tests are `ep_testsuite.cc` and plural `_tests.cc`).
A real one, generated and verified by an agent:

```markdown
## Repo conventions for code search

Verified exclude list for an implementation question:
`exclude=["_test", "tests/", "test_file", "docs/", ".md"]`

- `_test`, not `_test.cc`: this repo also has plural `_tests.cc` files that a
  `.cc`-anchored pattern silently misses.
- `tests/`: the integration tests plus the harness files `_test` misses.
- `test_file`: util/file/test_file.cc holds the fault-injection ops and ranks
  top-3 on any IO-error query; no other pattern catches it.

Docs come in several formats: docs/*.md design notes, TLA+ specs under docs/tla/
that rank high on concurrency queries, and a LaTeX paper under docs/paper/. Drop
`docs/` and `.md` when you want code rather than design intent.

Do not exclude deps/, vendor/ or testdata/: measured to suppress zero hits
(none of it is indexed here).
```

Note the shape: the pattern that beats the naive one, the one special file worth naming,
and, as valuable as any of it, **what was measured not to need excluding**, so the next
session does not re-derive it.

### Generating tier 2

Do not write it by hand; have an agent in that repo discover and verify it. Paste this:

```
There is already a global CLAUDE.md telling you how to use the cbcodesearch MCP server.
What it cannot know is this repo's conventions, so write a short ./CLAUDE.md
recording just those, without re-explaining the tool.

Work them out empirically rather than guessing. `exclude` entries match as plain
substrings on the relative path (an entry starting with "." is a file extension),
so enumerate real filenames before choosing patterns: "_test.cc" matches
foo_test.cc but not testsuite.cc. Establish how test files are actually named
here, where documentation lives and in what formats, and which vendored,
generated or specification directories are noise for an implementation question.

Verify every pattern before recording it: run one `search` query with and
without your exclude list and compare the "NOTE: N hit(s) suppressed" line and
the surviving hits. A pattern that suppresses nothing is wrong; so is one that
removes something you wanted. Record what you chose NOT to exclude, and why.

Keep it to a dozen lines of facts.
```

The suppression NOTE in every search reply is the measuring instrument: it lets the
authoring agent prove a pattern does something before writing it down.

**Where these files live:** `~/.claude/CLAUDE.md` for the global tier; `./CLAUDE.md` in
the repo for the conventions tier (checked in, shared with the team) or
`./CLAUDE.local.md` (just you, gitignored). Claude Code reads them when a session starts,
so restart the session after changing one. `/memory` inside Claude Code opens them in an
editor.

For a repo where the index should never go stale between ticks, a `PostToolUse` hook on
`Edit|Write` running `cbcodesearch index <codebase>` closes the loop in seconds.

## 7. The MCP tools

| Tool | What it is for |
|---|---|
| `search` | The one the agent uses constantly. Hybrid semantic + keyword search; filters by subtree, extension, and exclusion. |
| `index` | Builds a first index in the background and returns immediately; on an already indexed codebase it syncs incrementally (for the moment just after an edit). With no codebase, covers every workspace root. |
| `status` | What is indexed, what is still building (with %), what is searchable, and which workspace roots are *not* indexed yet. |
| `delete` | Drop a codebase's index. Destructive; the agent is told to confirm first. |

## 8. Configuration reference

Configuration is **environment variables only**: there is no implicit config file, so
nothing is ever read behind your back. The env file is always named explicitly with
`--env-file`, and `.env.local` is gitignored because it holds a password; keep it that
way.

The six variables from [Dependencies](#3-dependencies) are the whole required set.
Everything else has a working default:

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

### Registering the server

`doctor` prints the `claude mcp add` line for your machine. What its parts mean, and
how to undo it:

- **`-s user`** registers it for every project. Use `-s project` for one repo (writes a
  shareable `.mcp.json`), or omit for `-s local` (this project, just you).
- **Absolute paths matter**: the MCP client launches the server from its own working
  directory, so a bare `cbcodesearch` would not be found.
- **No credentials on the command line**: the env file is *named*, not copied, so your
  password never lands in shell history.
- `claude mcp list` / `get cbcodesearch` / `remove cbcodesearch` to check, inspect, or undo.

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `no servable vector index` | The build has not finished. `status` shows the percentage; wait for both `ix_dense` and `ix_sparse` to be online. |
| `nothing is indexed on this machine yet` | Run `index` for the codebase, or ask the agent to. |
| Server not listed in Claude Code | `claude mcp list` to see the connection error; then run `doctor`. Restart the session after adding. |
| Searches miss a just-edited file | The tick has not run. Ask for `index`, or add the `PostToolUse` hook. |
| Everything fails after moving a repo | Collection identity includes the absolute path. Re-index at the new path and `delete` the old one. |
