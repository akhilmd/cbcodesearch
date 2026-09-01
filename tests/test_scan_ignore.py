"""Layered ignore rules and the secrets denylist (spec §5.1 stage 1, §8.3).

Negation is why this module delegates to `pathspec`: hand-rolled gitignore matching keeps
going wrong on `!`. The negation tests here are the argument for the dependency.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cbcodesearch.scan.ignore import (
    DEFAULT_IGNORE_PATTERNS,
    SECRET_BLOB_MIN_LENGTH,
    SECRET_FILE_PATTERNS,
    IgnoreRules,
    is_secret_name,
    looks_like_secret_blob,
    normalize,
    read_pattern_file,
    shannon_entropy,
)


def rules(**kwargs) -> IgnoreRules:
    """Rules with no defaults unless a test asks for them, so each test states its own
    premises rather than inheriting fifty patterns."""
    kwargs.setdefault("defaults", ())
    kwargs.setdefault("read_gitignore", False)
    return IgnoreRules.build(Path("/nonexistent"), **kwargs)


def written(tmp_path: Path, name: str, body: str) -> Path:
    (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / name).write_text(body)
    return tmp_path / name


# -- negation, the reason pathspec is a dependency -------------------------------------


def test_a_negation_re_includes_a_file_the_same_layer_excluded():
    spec = rules(defaults=("*.log", "!keep.log"))
    assert spec.ignored("debug.log")
    assert not spec.ignored("keep.log")


def test_a_later_layer_overrides_an_earlier_one():
    """The whole point of layering: a `.contextignore` must be able to bring back a tree
    the built-in defaults exclude, without editing the defaults."""
    spec = rules(defaults=("vendor/",), custom_patterns=("!vendor/ourfork/",))
    assert spec.ignored("vendor/other/x.go")
    assert not spec.ignored("vendor/ourfork/x.go")


def test_the_last_match_within_a_layer_wins_not_the_first():
    """gitignore's own rule, and the one a first-match implementation gets wrong."""
    spec = rules(defaults=("!keep.log", "*.log"))
    assert spec.ignored("keep.log"), "the later pattern must win"


def test_a_negation_cannot_be_undone_by_an_earlier_layer():
    spec = rules(defaults=("!src/generated.go",), custom_patterns=("*.go",))
    assert spec.ignored("src/generated.go")


def test_a_decision_names_the_layer_and_the_pattern():
    """'Why is my file not indexed?' is the question this module exists to answer."""
    spec = rules(defaults=("*.log",), custom_patterns=("!keep.log",))

    dropped = spec.check("debug.log")
    assert dropped.ignored and dropped.pattern == "*.log" and dropped.source == "defaults"

    kept = spec.check("keep.log")
    assert not kept.ignored
    assert kept.pattern == "!keep.log"
    assert kept.source == "CBCODESEARCH_CUSTOM_IGNORE_PATTERNS"
    assert "re-included" in str(kept)


def test_no_opinion_is_none_not_false():
    """None ('no layer matched') and False ('a negation kept it') are different facts;
    collapsing them would lose the ability to explain a re-inclusion."""
    assert rules(defaults=("*.log",)).check("src/main.go") is None


# -- directory semantics ---------------------------------------------------------------


def test_a_directory_pattern_matches_the_directory_and_its_contents():
    spec = rules(defaults=("node_modules/",))
    assert spec.ignored("node_modules", is_dir=True)
    assert spec.ignored("node_modules/left-pad/index.js")


def test_a_directory_pattern_does_not_match_a_file_of_the_same_name():
    spec = rules(defaults=("build/",))
    assert not spec.ignored("build")
    assert spec.ignored("build", is_dir=True)


def test_an_anchored_pattern_only_matches_at_the_root():
    spec = rules(defaults=("/build/",))
    assert spec.ignored("build/x.o", is_dir=False)
    assert not spec.ignored("src/build/x.o")


def test_an_unanchored_pattern_matches_at_any_depth():
    spec = rules(defaults=("__pycache__/",))
    assert spec.ignored("a/b/c/__pycache__/mod.pyc")


# -- nested .gitignore scoping ---------------------------------------------------------


def test_a_nested_gitignore_governs_only_its_own_subtree():
    """`docs/.gitignore` saying `build/` must not hide `src/build/`: the bug a flat
    concatenation of every .gitignore in the tree would introduce."""
    spec = rules().nested("docs", ("build/",))
    assert spec.ignored("docs/build/index.html")
    assert not spec.ignored("src/build/main.go")


def test_a_nested_gitignore_outranks_the_root_one():
    spec = rules(defaults=("*.go",)).nested("src", ("!*.go",))
    assert spec.ignored("cmd/main.go")
    assert not spec.ignored("src/main.go"), "the deeper file decides"


def test_nested_returns_a_new_instance_and_leaves_the_original_alone():
    """The walk hands the same base rules to every sibling directory; mutation would
    leak one subtree's .gitignore into the next."""
    base = rules(defaults=("*.log",))
    extended = base.nested("docs", ("*.md",))
    assert extended.ignored("docs/readme.md")
    assert not base.ignored("docs/readme.md")


def test_empty_patterns_add_no_layer():
    base = rules(defaults=("*.log",))
    assert base.nested("docs", ()) is base


# -- reading pattern files -------------------------------------------------------------


def test_pattern_files_are_read_and_layered_in_order(tmp_path):
    written(tmp_path, ".gitignore", "*.log\n")
    written(tmp_path, ".contextignore", "!important.log\ndocs/\n")
    spec = IgnoreRules.build(tmp_path, defaults=())

    assert spec.ignored("debug.log")
    assert not spec.ignored("important.log")
    assert spec.ignored("docs/x.md")


def test_both_ignore_file_names_are_honoured(tmp_path):
    written(tmp_path, ".cbcodesearchignore", "*.tmp\n")
    assert IgnoreRules.build(tmp_path, defaults=()).ignored("scratch.tmp")


def test_comments_and_blank_lines_are_not_patterns(tmp_path):
    written(tmp_path, ".contextignore", "# a comment\n\n*.log\n")
    spec = IgnoreRules.build(tmp_path, defaults=())
    assert spec.ignored("x.log")
    assert not spec.ignored("# a comment")


def test_a_missing_pattern_file_is_no_patterns_not_an_error(tmp_path):
    assert read_pattern_file(tmp_path / "nope") == ()


def test_an_unreadable_pattern_file_does_not_stop_indexing(tmp_path):
    """An indexing run must not fail because a `.gitignore` has odd permissions; the
    worst acceptable outcome is indexing a little more than asked."""
    path = written(tmp_path, ".gitignore", "*.log\n")
    path.chmod(0o000)
    try:
        assert read_pattern_file(path) == ()
    finally:
        path.chmod(0o644)


def test_an_absurdly_large_pattern_file_is_refused(tmp_path, caplog):
    import logging

    written(tmp_path, ".gitignore", "*.log\n" * 60_000)
    with caplog.at_level(logging.WARNING):
        assert read_pattern_file(tmp_path / ".gitignore") == ()
    assert "larger than" in caplog.text


def test_the_git_enumerator_asks_for_no_gitignore_layer(tmp_path):
    """`git ls-files --exclude-standard` has already applied every .gitignore correctly;
    re-applying the root one on deep paths would not be a harmless no-op."""
    written(tmp_path, ".gitignore", "*.log\n")
    spec = IgnoreRules.build(tmp_path, defaults=(), read_gitignore=False)
    assert not spec.ignored("debug.log")
    assert [layer.source for layer in spec.layers] == []


# -- the shipped defaults --------------------------------------------------------------


@pytest.mark.parametrize("path", [
    "node_modules/left-pad/index.js",
    "vendor/github.com/pkg/errors/errors.go",
    ".git/config",
    "build/main.o",
    "__pycache__/mod.cpython-311.pyc",
    "package-lock.json",
    "go.sum",
    "api/service.pb.go",
    "static/app.min.js",
    "docs/diagram.png",
    "lib/libfoo.dylib",
    "docs/dcp/resources/upr_session_3.graffle",
])
def test_the_defaults_exclude_what_nobody_wants_indexed(path):
    assert IgnoreRules.build(Path("/nonexistent"), read_gitignore=False).ignored(path)


@pytest.mark.parametrize("path", [
    "src/main.go",
    "go.mod",
    "cmd/server/main.rs",
    "kv_engine/daemon/memcached.cc",
    "README.md",
    "Makefile",
    "scripts/deploy.sh",
    "deploy/values.yaml",
    "schema/tables.sql",
    "Dockerfile",
    "src/outbound.go",
    "internal/building.py",
])
def test_the_defaults_keep_real_source(path):
    """The failure that matters most is over-exclusion, because it is silent: the file
    simply never appears in a result and nothing says why. `*.out` must not eat
    `outbound.go`, `build/` must not eat `building.py`."""
    assert not IgnoreRules.build(Path("/nonexistent"), read_gitignore=False).ignored(path)


def test_there_is_no_extension_allowlist():
    """A deliberate choice against an extension allowlist. An allowlist of ~30 code
    extensions indexes nothing at all in a repository of shell scripts or Terraform.
    Membership here is a denylist plus the content guards."""
    spec = IgnoreRules.build(Path("/nonexistent"), read_gitignore=False)
    for exotic in ("infra/main.tf", "build.gradle.kts", "query.n1ql", "app.erl", "x.zig"):
        assert not spec.ignored(exotic)


# -- the secrets denylist (§8.3) -------------------------------------------------------


@pytest.mark.parametrize("path", [
    ".env",
    ".env.local",
    ".env.production",
    "certs/server.pem",
    "certs/server.key",
    "keys/id_rsa",
    "keys/id_ed25519",
    "deploy/credentials.json",
    ".npmrc",
    ".netrc",
    "infra/terraform.tfstate",
    "infra/prod.tfvars",
    "gcp/service-account-prod.json",
    "setup.env",
    "config/prod.env",
])
def test_secret_filenames_are_refused(path):
    assert is_secret_name(path)


def test_a_prefixed_env_file_is_as_much_a_secret_as_a_bare_one():
    """The spec's `.env` and `.env.*` match a file *called* `.env`, and nothing else.
    `prod.env` is the same file with a prefix, and scanning plasma turned up a real
    `setup.env` that walked straight past both patterns (findings 3.1)."""
    assert is_secret_name("setup.env") and is_secret_name("deploy/prod.env")
    assert not is_secret_name("env/env.go"), "a package named env is not a secret"


@pytest.mark.parametrize("path", [
    ".env.example",
    ".env.sample",
    "prod.tfvars.example",
])
def test_committed_example_files_are_not_secrets(path):
    """`.env.example` exists to be read; refusing it would hide the one file that
    documents what the real one needs."""
    assert not is_secret_name(path)


@pytest.mark.parametrize("path", [
    "internal/id_generator.go",
    "crypto/verify_rsa.c",
    "auth/credentials.py",
    "auth/credentials_test.go",
    "pkg/keyring/keys.go",
    "docs/keys.md",
    "identity/idp.go",
])
def test_the_denylist_does_not_swallow_source_code(path):
    """The spec's §8.3 wording (`id_*`, `*_rsa`, `credentials*`) would drop every file
    here. Losing real source silently is a worse failure than indexing one more config
    file, so the shipped patterns name real filenames instead. Deviation recorded in
    findings 3.1."""
    assert not is_secret_name(path)


def test_the_denylist_patterns_are_all_gitignore_syntax():
    """A malformed pattern would silently match nothing, disabling part of the denylist
    without any error, so assert the whole list still compiles and still fires."""
    assert len(SECRET_FILE_PATTERNS) > 20
    assert is_secret_name(".env") and is_secret_name("a/b/c/server.pem")


# -- the entropy heuristic -------------------------------------------------------------


def test_a_bare_token_file_is_recognised_as_a_secret():
    blob = b"AKIAIOSFODNN7EXAMPLEwJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY\n"
    assert looks_like_secret_blob(blob, len(blob))


def test_a_hex_token_file_is_recognised():
    blob = b"3f8a29b4c7e15d06a9b2f4e8c1d73056b8a4f29e7c3d15a06b9f2e48\n"
    assert looks_like_secret_blob(blob, len(blob))


@pytest.mark.parametrize("body", [
    b"package main\n\nfunc main() {\n\tprintln(\"hello\")\n}\n",
    b"# Title\n\nSome prose about the system.\n",
    b"short\n",
    b"a" * 60 + b"\n",                        # long but zero entropy
    b"const apiKey = \"deadbeefdeadbeefdeadbeefdeadbeef\"\n",  # code *about* a secret
])
def test_source_and_prose_are_never_mistaken_for_secrets(body):
    """A false positive here deletes real code from the corpus without asking, so the
    heuristic is built to almost never fire."""
    assert not looks_like_secret_blob(body, len(body))


def test_a_large_file_is_never_a_bare_token():
    blob = b"3f8a29b4c7e15d06a9b2f4e8c1d73056b8a4f29e7c3d15a06b9f2e48\n"
    assert not looks_like_secret_blob(blob, 100_000)


def test_a_multi_line_file_is_never_a_bare_token():
    token = b"3f8a29b4c7e15d06a9b2f4e8c1d73056b8a4f29e7c3d15a06b9f2e48\n"
    assert not looks_like_secret_blob(token * 8, len(token) * 8)


def test_a_token_shorter_than_the_threshold_is_not_flagged():
    short = b"3f8a29b4c7e15d06\n"
    assert len(short.strip()) < SECRET_BLOB_MIN_LENGTH
    assert not looks_like_secret_blob(short, len(short))


def test_binary_content_is_not_decoded_as_a_token():
    assert not looks_like_secret_blob(b"\xff\xfe\x00\x01" * 40, 160)


def test_entropy_orders_the_way_the_threshold_assumes():
    assert shannon_entropy("aaaaaaaa") == 0.0
    assert shannon_entropy("0123456789abcdef" * 3) > 3.9
    assert shannon_entropy("thequickbrownfox") < shannon_entropy("aB3+xZ9/qW2=mN7-")


# -- path normalisation (§8.8) ---------------------------------------------------------


def test_paths_are_normalised_to_nfc():
    """macOS hands back NFD, Linux gives NFC; the same file must not hash two ways.

    Both spellings are built from explicit code points rather than source literals: a
    literal accented name in this file is already NFC, so the obvious test asserts
    NFC == NFC and keeps passing with normalisation removed.
    """
    decomposed = "cafe\u0301/main.go"   # e + combining acute, what macOS returns
    composed = "caf\u00e9/main.go"       # one code point, what Linux returns
    assert decomposed != composed, "the two spellings must actually differ"
    assert normalize(decomposed) == composed
    assert normalize(composed) == composed


def test_normalisation_strips_a_leading_dot_slash_and_backslashes():
    assert normalize("./src/main.go") == "src/main.go"
    assert normalize("src\\main.go") == "src/main.go"


def test_default_patterns_are_a_tuple_so_they_cannot_be_mutated_by_a_caller():
    assert isinstance(DEFAULT_IGNORE_PATTERNS, tuple)


# -- pruning support: which negations the walk must descend for -------------------------


def test_an_anchored_negation_marks_its_directories_as_worth_descending():
    spec = rules(defaults=("vendor/",), custom_patterns=("!vendor/ourfork/",))
    assert spec.may_reinclude("vendor"), "the parent on the path"
    assert spec.may_reinclude("vendor/ourfork"), "the named directory itself"
    assert not spec.may_reinclude("vendor/other"), "an unrelated sibling"
    assert not spec.may_reinclude("node_modules")


def test_an_unanchored_negation_marks_nothing():
    """`!keep.log` says nothing about where it lives; honouring it during the walk would
    mean opening every excluded tree on the off-chance. git refuses it outright."""
    assert not rules(custom_patterns=("!keep.log",)).may_reinclude("node_modules")


def test_a_leading_slash_counts_as_anchored():
    assert rules(custom_patterns=("!/build/keep/",)).may_reinclude("build")


def test_a_wildcard_stops_the_anchor_at_the_literal_part():
    spec = rules(custom_patterns=("!vendor/*/keep/",))
    assert spec.may_reinclude("vendor")
    assert not spec.may_reinclude("other")


def test_a_nested_layers_anchor_is_relative_to_that_layer():
    spec = rules().nested("sub", ("!vendor/ourfork/",))
    assert spec.may_reinclude("sub/vendor")
    assert not spec.may_reinclude("vendor")


def test_plain_ignore_patterns_produce_no_anchors():
    assert not rules(defaults=("vendor/", "*.log")).may_reinclude("vendor")


# -- layer precedence is by rank, not by insertion order -------------------------------


def test_a_nested_gitignore_ranks_below_the_users_own_patterns():
    """A subdirectory's `.gitignore` is *discovered* after the user's settings are loaded,
    but must not therefore outrank them. Appending layers in discovery order let a file
    checked into the repository overrule the setting the user typed."""
    spec = IgnoreRules.build(Path("/nonexistent"), defaults=(), read_gitignore=False,
                             custom_patterns=("*.go",)).nested("src", ("!*.go",))
    assert spec.ignored("src/main.go"), "CBCODESEARCH_CUSTOM_IGNORE_PATTERNS wins"


def test_a_contextignore_still_outranks_every_gitignore(tmp_path):
    written(tmp_path, ".gitignore", "*.go\n")
    written(tmp_path, ".contextignore", "!*.go\n")
    spec = IgnoreRules.build(tmp_path, defaults=()).nested("src", ("*.go",))
    assert not spec.ignored("src/main.go")


def test_the_deepest_gitignore_decides_among_gitignores():
    spec = (rules(defaults=("*.go",))
            .nested("a/b", ("!*.go",))
            .nested("a", ("*.go",)))
    assert not spec.ignored("a/b/main.go"), "depth 2 outranks depth 1 whatever the order"
    assert spec.ignored("a/main.go")
