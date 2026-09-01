"""Extension → grammar, and the per-language rules (spec §5.1 stage 3, findings 0.6)."""

from __future__ import annotations

import pytest

from cbcodesearch.chunk.languages import (
    EXTENSION_LANGUAGE,
    FILENAME_LANGUAGE,
    LANGUAGE_RULES,
    get_parser,
    language_for,
    rules_for,
    supported_languages,
)


@pytest.mark.parametrize(("path", "expected"), [
    ("src/main.go", "go"),
    ("daemon/memcached.cc", "cpp"),
    ("engine/store.cpp", "cpp"),
    ("lib/parser.c", "c"),
    ("mod/thing.py", "python"),
    ("app/index.ts", "typescript"),
    ("app/View.tsx", "tsx"),
    ("app/index.js", "javascript"),
    ("A.java", "java"),
    ("src/lib.rs", "rust"),
    ("scripts/deploy.sh", "bash"),
    ("infra/main.tf", "terraform"),
    ("deploy/values.yaml", "yaml"),
    ("schema/tables.sql", "sql"),
    ("api/service.proto", "proto"),
    ("README.md", "markdown"),
])
def test_extensions_map_to_grammars(path, expected):
    assert language_for(path) == expected


def test_a_c_header_goes_to_the_cpp_grammar_not_c():
    """`.h` is ambiguous, and the choice is not a coin flip: parsing 40 kv_engine headers as
    C produced errors in 38 of them (1,102 error nodes) against 8 (71) as C++. The C++
    grammar accepts nearly all C; the reverse is not close. Measured in 3.2; see findings."""
    assert language_for("engine/vbucket.h") == "cpp"
    assert language_for("lib/util.c") == "c", "a .c file still uses the C grammar"


@pytest.mark.parametrize(("name", "expected"), [
    ("Makefile", "make"),
    ("CMakeLists.txt", "cmake"),
    ("Dockerfile", "dockerfile"),
    ("Gemfile", "ruby"),
])
def test_build_files_are_recognised_by_name(name, expected):
    """Their extension is absent or lies: `CMakeLists.txt` is not plain text."""
    assert language_for(f"some/dir/{name}") == expected


def test_an_unknown_extension_is_none_not_an_error():
    """None routes the file to the line-window fallback, which is a supported outcome."""
    assert language_for("notes.xyzzy") is None
    assert language_for("LICENSE") is None


def test_extension_matching_is_case_insensitive():
    assert language_for("SRC/MAIN.GO") == "go"
    assert language_for("A.Java") == "java"


def test_every_mapped_language_has_rules():
    """A mapping with no rules would parse and then find no symbols, quietly turning a
    supported language into structureless chunks."""
    for extension, language in EXTENSION_LANGUAGE.items():
        assert rules_for(language) is not None, f"{extension} maps to unknown {language}"
    for name, language in FILENAME_LANGUAGE.items():
        assert rules_for(language) is not None, f"{name} maps to unknown {language}"


def test_every_language_rule_names_symbol_nodes():
    without = [name for name, rules in LANGUAGE_RULES.items()
               if not rules.symbols and name != "go_mod"]
    assert without == [], f"these would produce no symbols at all: {without}"


@pytest.mark.parametrize("language", [
    "go", "cpp", "c", "python", "typescript", "tsx", "javascript", "java", "rust",
    "bash", "yaml", "json", "sql", "terraform", "markdown", "proto", "cmake",
])
def test_the_grammars_we_claim_actually_load(language):
    """The pack ships prebuilt wheels, so breadth is free, but only for grammars that are
    really there. A missing one is silent: every file of that language falls back."""
    assert get_parser(language) is not None


def test_an_unknown_grammar_is_none_rather_than_an_exception(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        assert get_parser("not-a-language") is None
    assert "no grammar" in caplog.text


def test_parsers_are_cached():
    assert get_parser("go") is get_parser("go")


def test_the_language_list_is_broad_enough_to_be_worth_no_configuration():
    """The point of the pack is that a repository of Terraform, shell or CMake gets real
    chunks with nothing to set up."""
    assert len(supported_languages()) > 40
    assert len(EXTENSION_LANGUAGE) > 80


def test_python_marks_its_docstring_as_internal():
    """Python is the one language where attaching a preceding comment would double-count:
    the docstring is already inside the definition's span."""
    assert rules_for("python").doc_is_internal
    assert not rules_for("go").doc_is_internal


def test_rust_allows_an_attribute_between_a_comment_and_its_item():
    assert "attribute_item" in rules_for("rust").interveners
    assert rules_for("go").interveners == frozenset()


def test_java_looks_for_block_comments():
    """Java's doc comment is a `block_comment`, not a `comment`; looking for the wrong
    node type means every Javadoc becomes an orphan chunk."""
    assert "block_comment" in rules_for("java").comments


def test_wrappers_are_declared_where_the_span_and_the_name_differ():
    assert "export_statement" in rules_for("typescript").wrappers
    assert "decorated_definition" in rules_for("python").wrappers
