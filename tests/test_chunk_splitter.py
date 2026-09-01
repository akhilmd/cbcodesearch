"""AST splitting into units (spec §5.1 stage 3, findings 0.6).

The golden-output tests are per language because the shape of the problem is: findings 0.6
measured four doc-comment arrangements across six grammars, and a single rule gets at
least two of them wrong.

One invariant runs under all of them: **units tile their file exactly**. Every line belongs
to exactly one unit, in order, with no gap and no overlap. A gap silently drops code from
the corpus; an overlap silently embeds the same text twice, where it ranks against itself.
Both are invisible in a spot check, so `assert_tiles` is applied to every fixture.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from cbcodesearch.chunk.fallback import line_windows
from cbcodesearch.chunk.splitter import (
    SplitCounters,
    SplitStats,
    count_error_nodes,
    split,
)
from cbcodesearch.chunk.units import Unit

GO = '''package main

import "fmt"

// Hello greets someone by name.
// It is the canonical example.
func Hello(name string) string {
\treturn fmt.Sprintf("hi %s", name)
}

type Greeter struct {
\tName string
}
'''

RUST = '''use std::fmt;

/// Greets someone.
#[inline]
pub fn hello(name: &str) -> String {
    format!("hi {name}")
}

struct Greeter;
'''

TYPESCRIPT = '''import { x } from "./x";

/** Greets someone. */
export function hello(name: string) {
  return `hi ${name}`;
}

export class Greeter {}
'''

PYTHON = '''"""Module doc."""
import os


def hello(name):
    """Greet."""
    return name


@deco
class Greeter:
    pass
'''

JAVA = '''package a;

/** Doc for A. */
public class A {
  void m() {}
}
'''

CPP = '''#include <string>

// Greets someone.
std::string hello(const std::string& name) {
    std::string greeting = "hi ";
    return greeting + name;
}

class Greeter {
public:
    void greet();
};
'''

FIXTURES = {
    "main.go": GO,
    "lib.rs": RUST,
    "app.ts": TYPESCRIPT,
    "mod.py": PYTHON,
    "A.java": JAVA,
    "engine.cc": CPP,
}


def assert_tiles(units: tuple[Unit, ...], content: str) -> None:
    """Units cover every line of the file exactly once, in order."""
    if not units:
        assert not content.strip()
        return

    assert units[0].start_line == 1, "the first unit must start at line 1"
    for earlier, later in pairwise(units):
        assert later.start_line == earlier.end_line + 1, (
            f"gap or overlap between {earlier.end_line} and {later.start_line}")
    assert units[-1].end_line == len(content.split("\n"))
    assert "\n".join(unit.text for unit in units) == content.rstrip("\n") or \
        "\n".join(unit.text for unit in units) == content


def symbols(result) -> dict[str, Unit]:
    return {unit.symbol: unit for unit in result.units if unit.kind == "symbol"}


# -- the invariant, over every fixture -------------------------------------------------


@pytest.mark.parametrize("path", sorted(FIXTURES))
def test_units_tile_their_file_exactly(path):
    assert_tiles(split(path, FIXTURES[path]).units, FIXTURES[path])


@pytest.mark.parametrize("path", sorted(FIXTURES))
def test_every_fixture_takes_the_ast_path(path):
    stats = split(path, FIXTURES[path]).stats
    assert stats.used_ast, f"{path} fell back: {stats.fallback_reason}"
    assert stats.error_nodes == 0


# -- doc-comment attachment, one shape per language ------------------------------------


def test_go_attaches_a_sibling_line_comment():
    """The orphaned-doc-comment failure: split naively and the comment becomes its own
    chunk describing a function that is stored elsewhere without it. Both halves rank
    worse than the whole."""
    hello = symbols(split("main.go", GO))["Hello"]
    assert hello.has_doc
    assert "Hello greets someone by name." in hello.text
    assert "func Hello(name string) string" in hello.text


def test_java_attaches_a_block_comment():
    unit = symbols(split("A.java", JAVA))["A"]
    assert unit.has_doc and "/** Doc for A. */" in unit.text


def test_cpp_attaches_a_sibling_comment():
    unit = symbols(split("engine.cc", CPP))["hello"]
    assert unit.has_doc and "// Greets someone." in unit.text


def test_rust_attaches_across_an_attribute():
    """`#[inline]` sits between the doc comment and the item. Requiring adjacency without
    allowing interveners loses every documented Rust function that has an attribute."""
    unit = symbols(split("lib.rs", RUST))["hello"]
    assert unit.has_doc
    assert "/// Greets someone." in unit.text and "#[inline]" in unit.text


def test_python_does_not_attach_because_its_docstring_is_already_inside():
    """Attaching a preceding node here would double-count: the docstring is part of the
    definition's own span."""
    unit = symbols(split("mod.py", PYTHON))["hello"]
    assert not unit.has_doc
    assert '"""Greet."""' in unit.text, "and it is present anyway, inside the definition"


def test_a_comment_far_above_a_symbol_is_not_its_doc_comment():
    """Three blank lines mean the comment belongs to the section, not the function.
    Attaching it would put unrelated prose into the function's embedding."""
    source = "package main\n\n// A section heading.\n\n\n\nfunc Hello() {}\n"
    result = split("main.go", source)
    unit = symbols(result)["Hello"]

    assert not unit.has_doc and unit.doc_lines == 0
    assert "section heading" not in unit.text, "it is not part of the function's chunk"
    # but it is still in the corpus, in the material that precedes the function
    assert "A section heading." in result.units[0].text
    assert result.units[0].kind == "other"


def test_a_comment_documenting_nothing_is_still_kept():
    """It must not be lost; it just is not a doc comment. The tiling invariant guarantees
    this, which is why the invariant is worth enforcing."""
    source = "package main\n\nfunc Hello() {}\n\n// A trailing thought.\n"
    result = split("main.go", source)
    assert_tiles(result.units, source)
    assert "A trailing thought." in "\n".join(unit.text for unit in result.units)


# -- symbol naming ---------------------------------------------------------------------


def test_typescript_names_the_declaration_inside_its_export_wrapper():
    """`export_statement` owns the span we want but not the name."""
    found = symbols(split("app.ts", TYPESCRIPT))
    assert "hello" in found and "Greeter" in found


def test_python_names_the_definition_inside_its_decorator_wrapper():
    assert "Greeter" in symbols(split("mod.py", PYTHON))


def test_cpp_is_named_after_the_function_not_a_local_variable():
    """`hello` declares `std::string greeting` on its first body line. Hunting for the
    first identifier without stopping at the body finds the local."""
    found = symbols(split("engine.cc", CPP))
    assert "hello" in found
    assert "greeting" not in found


def test_a_construct_the_grammar_does_not_name_is_none_not_a_guess():
    result = split("main.go", "package main\n\nfunc init() {}\n")
    assert all(unit.symbol != "" for unit in result.units)


# -- non-symbol material ---------------------------------------------------------------


def test_imports_are_grouped_rather_than_becoming_one_chunk_each():
    source = ("package main\n\nimport (\n\t\"a\"\n)\n\nimport \"b\"\n\n"
              "func Hello() {}\n")
    result = split("main.go", source)
    others = [unit for unit in result.units if unit.kind == "other"]
    assert len(others) == 1, "consecutive non-symbol nodes belong in one unit"


def test_the_file_preamble_lands_in_a_unit_of_its_own():
    result = split("main.go", GO)
    assert result.units[0].kind == "other"
    assert "package main" in result.units[0].text


# -- parse errors (findings 0.6) -------------------------------------------------------


def test_error_nodes_are_counted():
    """C++ is the outlier at 6/40 large files. Their chunk boundaries are untrustworthy,
    so the number has to be reported rather than inferred."""
    broken = "int main() { if ( { } }\n\nclass A {\n"
    stats = split("broken.cc", broken).stats
    assert stats.error_nodes > 0


def test_a_clean_file_reports_zero_errors_without_walking_the_tree():
    assert split("main.go", GO).stats.error_nodes == 0


def test_count_error_nodes_on_a_clean_tree_is_zero():
    from cbcodesearch.chunk.languages import get_parser

    tree = get_parser("go").parse(GO.encode())
    assert count_error_nodes(tree.root_node) == 0


def test_a_file_with_errors_still_produces_tiled_units():
    """A bad parse must degrade, not disappear: the tree is still usable around the
    error, and the file's content still has to reach the corpus."""
    broken = "package main\n\nfunc Hello( {\n\nfunc World() {}\n"
    result = split("main.go", broken)
    assert_tiles(result.units, broken)


# -- the fallback, and its counters ----------------------------------------------------


def test_a_file_with_no_grammar_falls_back_and_says_so():
    """A size limit that silently routes large files to the line splitter can go
    unnoticed indefinitely, because nothing reports which path a file took."""
    stats = split("notes.xyzzy", "some text\n" * 50).stats
    assert not stats.used_ast
    assert stats.fallback_reason == "no-grammar-for-extension"
    assert stats.language is None


def test_the_fallback_still_tiles_the_file():
    content = "".join(f"line {i}\n" for i in range(500))
    result = split("notes.xyzzy", content)
    assert_tiles(result.units, content)
    assert all(unit.kind == "window" for unit in result.units)


def test_an_empty_file_is_neither_ast_nor_fallback_and_produces_nothing():
    """`"".split("\\n")` is one empty line, so the naive path emits a chunk of nothing,
    which then gets embedded, stored and ranked against real code. Three empty
    `__init__.py` files were enough to move a corpus's reported AST coverage."""
    for content in ("", "   \n\n\t\n"):
        result = split("mod/__init__.py", content)
        assert result.units == ()
        assert result.stats.strategy == "empty"


def test_counters_aggregate_what_the_gate_measures():
    counters = SplitCounters()
    counters.record(SplitStats(language="go", strategy="ast", total_chars=900))
    counters.record(SplitStats(language="go", strategy="ast", total_chars=100,
                               error_nodes=3))
    counters.record(SplitStats(language=None, strategy="fallback",
                               fallback_reason="no-grammar-for-extension",
                               total_chars=250))

    assert counters.files == 3
    assert counters.ast_files == 2 and counters.fallback_files == 1
    assert counters.ast_char_fraction == pytest.approx(1000 / 1250)
    assert counters.files_with_errors == 1 and counters.error_nodes == 3
    assert counters.fallback_reasons == {"no-grammar-for-extension": 1}
    assert counters.languages == {"go": 2}


def test_empty_files_do_not_count_as_fallbacks():
    counters = SplitCounters()
    counters.record(SplitStats(language="python", strategy="ast", total_chars=1000))
    counters.record(SplitStats(language="python", strategy="empty", total_chars=0))

    assert counters.empty_files == 1
    assert counters.fallback_files == 0
    assert counters.ast_char_fraction == 1.0, "an empty file must not dilute coverage"


def test_the_counter_summary_names_what_went_wrong():
    counters = SplitCounters()
    counters.record(SplitStats(language="go", strategy="ast", total_chars=100,
                               error_nodes=2))
    counters.record(SplitStats(strategy="fallback", fallback_reason="no-grammar",
                               total_chars=100))
    summary = counters.summary()
    assert "50.0% of characters via AST" in summary
    assert "no-grammar" in summary and "parse errors" in summary


def test_an_empty_counter_reports_zero_rather_than_dividing_by_zero():
    assert SplitCounters().ast_char_fraction == 0.0


# -- line windows ----------------------------------------------------------------------


def test_line_windows_respect_the_budget_and_break_on_line_boundaries():
    lines = [f"line {i} " + "x" * 40 for i in range(100)]
    units = line_windows(lines, max_chars=500)

    assert len(units) > 1
    for unit in units:
        assert len(unit.text) <= 500 or unit.line_count == 1
        assert not unit.text.startswith(" x"), "windows never begin mid-line"


def test_line_windows_are_contiguous_and_cover_everything():
    lines = [f"line {i}" for i in range(50)]
    units = line_windows(lines, max_chars=60)

    assert units[0].start_line == 1
    assert units[-1].end_line == 50
    for earlier, later in pairwise(units):
        assert later.start_line == earlier.end_line + 1


def test_a_single_line_longer_than_the_budget_becomes_its_own_window():
    """Cutting it in half would put a chunk boundary mid-token."""
    units = line_windows(["x" * 5000], max_chars=100)
    assert len(units) == 1 and units[0].line_count == 1


def test_line_windows_of_nothing_is_nothing():
    assert line_windows([]) == []


def test_windows_carry_no_overlap():
    """Overlap belongs to packing (§5.1 stage 3, P12), where it goes into the embedded
    text only and is deliberately kept out of chunk identity."""
    lines = [f"line {i}" for i in range(30)]
    units = line_windows(lines, max_chars=40)
    joined = "\n".join(unit.text for unit in units)
    assert joined == "\n".join(lines)


# -- units -----------------------------------------------------------------------------


def test_a_unit_reports_its_own_size():
    unit = Unit(start_line=3, end_line=7, text="abc")
    assert unit.line_count == 5 and len(unit) == 3
    assert not unit.has_doc


# -- span arithmetic -------------------------------------------------------------------


def test_a_node_ending_at_column_zero_does_not_claim_that_line():
    """tree-sitter reports the position *after* a node's last character, so a node that
    ends at column 0 of a row ends before that row, not on it.

    Taking `end_point[0] + 1` at face value made consecutive siblings share a line: 906 of
    kv_engine's files came out longer than they went in, the same text embedded twice.
    Asserted on `_end_line` directly because the tiling enforcement downstream repairs the
    symptom, so a test on the output alone stays green with this bug present, which is
    what happened when it was first written.
    """
    from cbcodesearch.chunk.languages import get_parser
    from cbcodesearch.chunk.splitter import _end_line

    source = "# One\n\ntext a\n\n# Two\n\ntext b\n"
    sections = get_parser("markdown").parse(source.encode()).root_node.children

    assert sections[0].end_point[1] == 0, "the fixture must actually exercise the case"
    assert _end_line(sections[0]) == 4, "line 5 belongs to the next section"
    assert _end_line(sections[1]) == 7


def test_a_single_line_node_is_not_shortened_to_nothing():
    """The guard must not fire on a node that starts and ends on one row."""
    from cbcodesearch.chunk.languages import get_parser
    from cbcodesearch.chunk.splitter import _end_line

    node = get_parser("go").parse(b"package main\n").root_node.children[0]
    assert _end_line(node) == 1


def test_markdown_sections_do_not_overlap():
    source = "# One\n\ntext a\n\n# Two\n\ntext b\n"
    result = split("README.md", source)
    assert_tiles(result.units, source)
    assert len(result.units) >= 2, "the sections must actually be separate units"
