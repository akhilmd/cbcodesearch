"""Extension → grammar, and the per-language rules the splitter needs (spec §5.1 stage 3).

`tree-sitter-language-pack` ships prebuilt wheels for 165+ grammars, so a repository of
Terraform, shell or CMake gets AST chunks rather than line windows with nothing to
configure, build or compile.

Three things vary per language:

**Which nodes are worth a chunk.** `function_declaration` in Go, `function_item` in Rust,
`function_definition` in C++ and Python.

**What wraps them.** TypeScript's `export_statement` and Python's `decorated_definition`
own the span we want, but the name lives on the node inside.

**Where the doc comment lives.** Findings 0.6 measured four shapes; getting this wrong
orphans doc comments as contentless chunks while the function they described has none:

    Go, C++, TS   `comment` is a preceding *sibling* of the declaration
    Java          same, but the node type is `block_comment`
    Rust          `line_comment`, and an `attribute_item` can sit in between
    Python        the docstring is *inside* the definition's body, already in its span

So Python needs no attachment, and Rust must step over attributes.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LanguageRules:
    """How to read one language's tree."""

    name: str
    #: Node types that deserve to be their own unit.
    symbols: frozenset[str] = frozenset()
    #: Wrappers whose span we keep but whose *inside* names the symbol.
    wrappers: frozenset[str] = frozenset()
    #: Node types that can carry a doc comment, as a preceding sibling.
    comments: frozenset[str] = frozenset()
    #: Node types allowed to sit between a doc comment and the thing it documents.
    interveners: frozenset[str] = frozenset()
    #: True when the docstring lives inside the symbol's own span (Python), so there is
    #: nothing to attach and attaching anything would double-count it.
    doc_is_internal: bool = False
    #: Nodes never to descend into when hunting for a symbol's name.
    bodies: frozenset[str] = field(default_factory=lambda: _BODY_NODES)


#: Bodies to stop at when looking for a name; otherwise the first identifier found is a
#: local variable somewhere inside the function.
_BODY_NODES = frozenset({
    "block", "body", "compound_statement", "class_body", "field_declaration_list",
    "declaration_list", "statement_block", "enum_body", "interface_body", "impl_item",
    "do_block", "suite",
})

_C_FAMILY_SYMBOLS = frozenset({
    "function_definition", "declaration", "class_specifier", "struct_specifier",
    "enum_specifier", "union_specifier", "namespace_definition", "template_declaration",
    "type_definition", "preproc_function_def",
})

_COMMENT = frozenset({"comment"})


def _rules(name: str, symbols: set[str], **kwargs) -> LanguageRules:
    kwargs.setdefault("comments", _COMMENT)
    return LanguageRules(name=name, symbols=frozenset(symbols), **kwargs)


LANGUAGE_RULES: dict[str, LanguageRules] = {
    "go": _rules("go", {
        "function_declaration", "method_declaration", "type_declaration",
        "const_declaration", "var_declaration",
    }),
    "cpp": _rules("cpp", _C_FAMILY_SYMBOLS | {"linkage_specification"}),
    "c": _rules("c", _C_FAMILY_SYMBOLS),
    "objc": _rules("objc", _C_FAMILY_SYMBOLS | {
        "class_interface", "class_implementation", "method_definition",
    }),
    "python": _rules("python", {
        "function_definition", "class_definition", "decorated_definition",
    }, wrappers=frozenset({"decorated_definition"}), doc_is_internal=True),
    "typescript": _rules("typescript", {
        "function_declaration", "class_declaration", "interface_declaration",
        "type_alias_declaration", "enum_declaration", "abstract_class_declaration",
        "lexical_declaration", "export_statement", "method_definition",
    }, wrappers=frozenset({"export_statement"})),
    "javascript": _rules("javascript", {
        "function_declaration", "class_declaration", "lexical_declaration",
        "export_statement", "method_definition", "generator_function_declaration",
    }, wrappers=frozenset({"export_statement"})),
    "java": _rules("java", {
        "class_declaration", "interface_declaration", "enum_declaration",
        "record_declaration", "method_declaration", "constructor_declaration",
        "annotation_type_declaration",
    }, comments=frozenset({"block_comment", "line_comment", "comment"})),
    "rust": _rules("rust", {
        "function_item", "struct_item", "enum_item", "trait_item", "impl_item",
        "mod_item", "type_item", "macro_definition", "const_item", "static_item",
        "union_item",
    }, comments=frozenset({"line_comment", "block_comment"}),
        interveners=frozenset({"attribute_item"})),
    "ruby": _rules("ruby", {"method", "class", "module", "singleton_method"}),
    "php": _rules("php", {
        "function_definition", "class_declaration", "interface_declaration",
        "trait_declaration", "enum_declaration", "method_declaration",
    }),
    "csharp": _rules("csharp", {
        "class_declaration", "interface_declaration", "struct_declaration",
        "enum_declaration", "record_declaration", "method_declaration",
        "namespace_declaration", "constructor_declaration", "property_declaration",
    }),
    "kotlin": _rules("kotlin", {
        "function_declaration", "class_declaration", "object_declaration",
        "property_declaration",
    }),
    "scala": _rules("scala", {
        "function_definition", "class_definition", "object_definition",
        "trait_definition", "val_definition", "type_definition",
    }),
    "swift": _rules("swift", {
        "function_declaration", "class_declaration", "protocol_declaration",
        "property_declaration",
    }),
    "dart": _rules("dart", {
        "function_signature", "class_definition", "method_signature",
        "enum_declaration", "mixin_declaration",
    }),
    "go_mod": _rules("gomod", set()),
    "bash": _rules("bash", {"function_definition"}),
    "lua": _rules("lua", {"function_declaration", "assignment_statement"}),
    "perl": _rules("perl", {"subroutine_declaration_statement", "package_statement"}),
    "haskell": _rules("haskell", {"function", "data_type", "class", "instance", "signature"},
                      comments=frozenset({"comment", "haddock"})),
    "elixir": _rules("elixir", {"call"}),
    "erlang": _rules("erlang", {"function_clause", "attribute", "fun_decl"}),
    "zig": _rules("zig", {"function_declaration", "variable_declaration", "test_declaration"}),
    "julia": _rules("julia", {
        "function_definition", "struct_definition", "module_definition", "macro_definition",
    }),
    "r": _rules("r", {"binary_operator", "function_definition"}),
    "ocaml": _rules("ocaml", {"value_definition", "type_definition", "module_definition"}),
    "clojure": _rules("clojure", {"list_lit"}),
    "solidity": _rules("solidity", {
        "contract_declaration", "function_definition", "struct_declaration",
        "interface_declaration", "library_declaration", "event_definition",
    }),
    "groovy": _rules("groovy", {"function_definition", "class_definition"}),
    "powershell": _rules("powershell", {"function_statement", "class_statement"}),
    "matlab": _rules("matlab", {"function_definition", "class_definition"}),
    "verilog": _rules("verilog", {"module_declaration", "function_declaration"}),
    "vhdl": _rules("vhdl", {"entity_declaration", "architecture_body"}),
    "fortran": _rules("fortran", {
        "function", "subroutine", "module", "program",
    }),
    "ada": _rules("ada", {"subprogram_body", "package_declaration", "package_body"}),
    "gleam": _rules("gleam", {"function", "type_definition", "constant"}),
    "commonlisp": _rules("commonlisp", {"defun", "list_lit"}),
    "scheme": _rules("scheme", {"list"}),
    # -- configuration and data: still worth an AST, still worth chunking by structure --
    "hcl": _rules("hcl", {"block", "attribute"}),
    "terraform": _rules("terraform", {"block", "attribute"}),
    "yaml": _rules("yaml", {"block_mapping_pair", "document"}),
    "json": _rules("json", {"pair", "object", "array"}),
    "toml": _rules("toml", {"table", "pair"}),
    "ini": _rules("ini", {"section"}),
    "properties": _rules("properties", {"property"}),
    "sql": _rules("sql", {
        "statement", "create_table", "create_function", "create_view",
    }),
    "proto": _rules("proto", {"message", "service", "enum", "rpc"}),
    "cmake": _rules("cmake", {
        "function_def", "macro_def", "if_condition", "normal_command",
    }),
    "make": _rules("make", {"rule", "variable_assignment", "define_directive"}),
    "dockerfile": _rules("dockerfile", {
        "from_instruction", "run_instruction", "copy_instruction", "env_instruction",
    }),
    "markdown": _rules("markdown", {"section", "atx_heading", "fenced_code_block"}),
    "html": _rules("html", {"element", "script_element", "style_element"}),
    "css": _rules("css", {"rule_set", "media_statement", "keyframes_statement"}),
    "graphql": _rules("graphql", {
        "type_definition", "object_type_definition", "operation_definition",
    }),
    "xml": _rules("xml", {"element"}),
    "vue": _rules("vue", {"element", "script_element", "style_element"}),
    "svelte": _rules("svelte", {"element", "script_element", "style_element"}),
    "nix": _rules("nix", {"binding", "function_expression"}),
    "tsx": _rules("tsx", {
        "function_declaration", "class_declaration", "interface_declaration",
        "type_alias_declaration", "enum_declaration", "export_statement",
        "lexical_declaration", "method_definition",
    }, wrappers=frozenset({"export_statement"})),
}


#: Extension → key in `LANGUAGE_RULES`. Lower-cased, with the leading dot.
EXTENSION_LANGUAGE: dict[str, str] = {
    ".go": "go",
    ".c": "c",
    # `.h` goes to the C++ grammar, not C. The extension is ambiguous, but the C++ grammar
    # accepts almost all C while the reverse is nowhere near true: parsing 40 kv_engine
    # headers as C produced errors in 38 of them (1,102 error nodes) against 8 (71) as C++.
    # Measured in 3.2.
    ".h": "cpp",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".c++": "cpp",
    ".hh": "cpp", ".hpp": "cpp", ".hxx": "cpp", ".h++": "cpp", ".inl": "cpp", ".ipp": "cpp",
    ".m": "objc", ".mm": "objc",
    ".py": "python", ".pyi": "python", ".pyw": "python",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".java": "java",
    ".rs": "rust",
    ".rb": "ruby", ".rake": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".kt": "kotlin", ".kts": "kotlin",
    ".scala": "scala", ".sc": "scala",
    ".swift": "swift",
    ".dart": "dart",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".ksh": "bash",
    ".lua": "lua",
    ".pl": "perl", ".pm": "perl",
    ".hs": "haskell",
    ".ex": "elixir", ".exs": "elixir",
    ".erl": "erlang", ".hrl": "erlang",
    ".zig": "zig",
    ".jl": "julia",
    ".r": "r", ".rmd": "r",
    ".ml": "ocaml", ".mli": "ocaml",
    ".clj": "clojure", ".cljs": "clojure", ".cljc": "clojure",
    ".sol": "solidity",
    ".groovy": "groovy", ".gradle": "groovy",
    ".ps1": "powershell", ".psm1": "powershell",
    ".v": "verilog", ".sv": "verilog", ".svh": "verilog",
    ".vhd": "vhdl", ".vhdl": "vhdl",
    ".f90": "fortran", ".f95": "fortran", ".f03": "fortran", ".for": "fortran",
    ".adb": "ada", ".ads": "ada",
    ".gleam": "gleam",
    ".lisp": "commonlisp", ".cl": "commonlisp",
    ".scm": "scheme", ".ss": "scheme",
    ".tf": "terraform", ".tfvars": "terraform",
    ".hcl": "hcl",
    ".yaml": "yaml", ".yml": "yaml",
    ".json": "json", ".jsonc": "json",
    ".toml": "toml",
    ".ini": "ini", ".cfg": "ini",
    ".properties": "properties",
    ".sql": "sql",
    ".proto": "proto",
    ".cmake": "cmake",
    ".mk": "make",
    ".md": "markdown", ".markdown": "markdown", ".mdc": "markdown",
    ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "css", ".less": "css",
    ".graphql": "graphql", ".gql": "graphql",
    ".xml": "xml", ".xsd": "xml", ".pom": "xml",
    ".vue": "vue",
    ".svelte": "svelte",
    ".nix": "nix",
}

#: Files whose name names the language: build systems mostly, where the extension is absent
#: or lies.
FILENAME_LANGUAGE: dict[str, str] = {
    "Makefile": "make", "makefile": "make", "GNUmakefile": "make",
    "CMakeLists.txt": "cmake",
    "Dockerfile": "dockerfile", "Containerfile": "dockerfile",
    "Rakefile": "ruby", "Gemfile": "ruby",
    "BUILD": "python", "BUILD.bazel": "python", "WORKSPACE": "python",
    "go.mod": "go_mod",
}


def language_for(relative_path: str) -> str | None:
    """The grammar key for a path, or None when we have no grammar for it.

    None is not a failure: it routes the file to the line-window fallback, a supported
    outcome that must stay visible. A fallback nobody counts is a fallback nobody notices.
    """
    path = Path(relative_path)
    named = FILENAME_LANGUAGE.get(path.name)
    if named is not None:
        return named
    suffix = path.suffix.lower()
    if suffix == ".txt" and path.name == "CMakeLists.txt":  # pragma: no cover - defensive
        return "cmake"
    return EXTENSION_LANGUAGE.get(suffix)


def rules_for(language: str) -> LanguageRules | None:
    return LANGUAGE_RULES.get(language)


@functools.cache
def get_parser(language: str):
    """A parser for one grammar, or None when the pack cannot provide it.

    Cached because a scan calls this once per file; findings 0.6 measured `get_parser` at
    0.03 ms, so this is tidiness rather than a hot path.
    """
    try:
        from tree_sitter_language_pack import get_parser as pack_parser
    except ImportError:  # pragma: no cover - the dependency is declared
        log.warning("tree-sitter-language-pack is unavailable; every file will fall back")
        return None

    rules = LANGUAGE_RULES.get(language)
    grammar = rules.name if rules is not None else language
    try:
        return pack_parser(grammar)
    except Exception as exc:  # noqa: BLE001 - the pack raises several unrelated types
        log.warning("no grammar for %s (%s); falling back to line windows", grammar, exc)
        return None


def supported_languages() -> tuple[str, ...]:
    return tuple(sorted(LANGUAGE_RULES))
