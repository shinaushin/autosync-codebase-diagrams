"""Unit tests for umlgraph.py"""

import json
import pathlib
import tempfile
import textwrap
import unittest

from umlgraph import (
    AttributeModel,
    ClassModel,
    MethodModel,
    Suggestion,
    compute_diff,
    compute_fingerprint,
    detect_circular_deps,
    detect_deep_inheritance,
    detect_god_class,
    detect_large_param_list,
    detect_missing_abstraction,
    extract_classes,
    extract_fingerprint,
    format_diff,
    format_suggestions,
    generate_mermaid,
    main,
    parse_mermaid_classes,
    run_structural_analysis,
    suggestions_to_json,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_project(tmpdir, files: dict[str, str]) -> pathlib.Path:
    """Create a temp project with given {relpath: content} files."""
    root = pathlib.Path(tmpdir)
    for relpath, content in files.items():
        p = root / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(content))
    return root


def _cls(name, bases=None, attrs=None, methods=None, refs=None, source=""):
    """Shorthand ClassModel factory."""
    return ClassModel(
        name=name,
        bases=bases or [],
        attributes=[AttributeModel(name=a) for a in (attrs or [])],
        methods=[MethodModel(name=m, params=[]) for m in (methods or [])],
        referenced_types=set(refs or []),
        source=source,
    )


# ---------------------------------------------------------------------------
# Extraction tests
# ---------------------------------------------------------------------------

class TestExtractClasses(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_simple_class(self):
        root = _make_project(self.tmp.name, {
            "mod.py": """\
                class Foo:
                    x: int = 0
                    def bar(self) -> str:
                        return "hi"
            """
        })
        classes = extract_classes(root)
        self.assertEqual(len(classes), 1)
        cls = classes[0]
        self.assertEqual(cls.name, "Foo")
        attr_names = [a.name for a in cls.attributes]
        self.assertIn("x", attr_names)
        method_names = [m.name for m in cls.methods]
        self.assertIn("bar", method_names)

    def test_inheritance(self):
        root = _make_project(self.tmp.name, {
            "mod.py": """\
                class Base:
                    pass
                class Child(Base):
                    pass
            """
        })
        classes = extract_classes(root)
        child = [c for c in classes if c.name == "Child"][0]
        self.assertEqual(child.bases, ["Base"])

    def test_init_attributes(self):
        root = _make_project(self.tmp.name, {
            "mod.py": """\
                class Foo:
                    def __init__(self):
                        self.name = ""
                        self.count = 0
            """
        })
        classes = extract_classes(root)
        attrs = [a.name for a in classes[0].attributes]
        self.assertIn("name", attrs)
        self.assertIn("count", attrs)

    def test_method_params(self):
        root = _make_project(self.tmp.name, {
            "mod.py": """\
                class Foo:
                    def process(self, a, b, c):
                        pass
            """
        })
        classes = extract_classes(root)
        meth = classes[0].methods[0]
        self.assertEqual(meth.name, "process")
        self.assertEqual(meth.params, ["a", "b", "c"])

    def test_decorators(self):
        root = _make_project(self.tmp.name, {
            "mod.py": """\
                class Foo:
                    @staticmethod
                    def static_m():
                        pass
                    @classmethod
                    def class_m(cls):
                        pass
                    @property
                    def prop(self):
                        return 1
            """
        })
        classes = extract_classes(root)
        methods = {m.name: m for m in classes[0].methods}
        self.assertTrue(methods["static_m"].is_static)
        self.assertTrue(methods["class_m"].is_classmethod)
        self.assertTrue(methods["prop"].is_property)

    def test_skips_hidden_dirs(self):
        root = _make_project(self.tmp.name, {
            ".hidden/mod.py": "class Secret: pass\n",
            "visible.py": "class Visible: pass\n",
        })
        classes = extract_classes(root)
        names = [c.name for c in classes]
        self.assertNotIn("Secret", names)
        self.assertIn("Visible", names)

    def test_syntax_error_skipped(self):
        root = _make_project(self.tmp.name, {
            "good.py": "class Good: pass\n",
            "bad.py": "def f(\n",
        })
        classes = extract_classes(root)
        self.assertEqual(len(classes), 1)
        self.assertEqual(classes[0].name, "Good")

    def test_referenced_types(self):
        root = _make_project(self.tmp.name, {
            "mod.py": """\
                class Foo:
                    def do(self):
                        x = Bar()
                        return x
                class Bar:
                    pass
            """
        })
        classes = extract_classes(root)
        foo = [c for c in classes if c.name == "Foo"][0]
        self.assertIn("Bar", foo.referenced_types)

    def test_class_var_annotations(self):
        root = _make_project(self.tmp.name, {
            "mod.py": """\
                class Config:
                    debug: bool = False
                    name: str = "app"
            """
        })
        classes = extract_classes(root)
        attrs = [a.name for a in classes[0].attributes]
        self.assertIn("debug", attrs)
        self.assertIn("name", attrs)
        typed = {a.name: a.type_annotation for a in classes[0].attributes}
        self.assertEqual(typed["debug"], "bool")
        self.assertEqual(typed["name"], "str")


class TestVisibility(unittest.TestCase):
    def test_public(self):
        self.assertEqual(AttributeModel(name="x").visibility, "public")
        self.assertEqual(MethodModel(name="foo", params=[]).visibility, "public")

    def test_protected(self):
        self.assertEqual(AttributeModel(name="_x").visibility, "protected")

    def test_private(self):
        self.assertEqual(AttributeModel(name="__x").visibility, "private")

    def test_dunder_is_public(self):
        self.assertEqual(MethodModel(name="__init__", params=[]).visibility, "public")


# ---------------------------------------------------------------------------
# Fingerprint tests
# ---------------------------------------------------------------------------

class TestFingerprint(unittest.TestCase):
    def test_deterministic(self):
        classes = [_cls("A", methods=["foo"])]
        self.assertEqual(compute_fingerprint(classes), compute_fingerprint(classes))

    def test_order_independent(self):
        c1 = [_cls("A"), _cls("B")]
        c2 = [_cls("B"), _cls("A")]
        self.assertEqual(compute_fingerprint(c1), compute_fingerprint(c2))

    def test_different_classes_differ(self):
        c1 = [_cls("A")]
        c2 = [_cls("A", methods=["new_method"])]
        self.assertNotEqual(compute_fingerprint(c1), compute_fingerprint(c2))

    def test_extract_from_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".mmd", delete=False) as f:
            f.write("%% fingerprint: deadbeef\nclassDiagram\n")
            f.flush()
            self.assertEqual(extract_fingerprint(pathlib.Path(f.name)), "deadbeef")

    def test_extract_missing(self):
        self.assertIsNone(extract_fingerprint(pathlib.Path("/nonexistent.mmd")))


# ---------------------------------------------------------------------------
# Mermaid generation tests
# ---------------------------------------------------------------------------

class TestMermaidGeneration(unittest.TestCase):
    def test_header(self):
        mmd = generate_mermaid([_cls("Foo")])
        self.assertTrue(mmd.startswith("%% fingerprint:"))
        self.assertIn("classDiagram", mmd)

    def test_class_block(self):
        cls = _cls("Foo", attrs=["x"], methods=["bar"])
        mmd = generate_mermaid([cls])
        self.assertIn("class Foo {", mmd)
        self.assertIn("+ x", mmd)
        self.assertIn("+bar()", mmd)

    def test_inheritance_arrow(self):
        classes = [_cls("Base"), _cls("Child", bases=["Base"])]
        mmd = generate_mermaid(classes)
        self.assertIn("Base <|-- Child", mmd)

    def test_association_arrow(self):
        classes = [_cls("A", refs={"B"}), _cls("B")]
        mmd = generate_mermaid(classes)
        self.assertIn("A --> B", mmd)

    def test_no_self_association(self):
        classes = [_cls("A", refs={"A"})]
        mmd = generate_mermaid(classes)
        self.assertNotIn("A --> A", mmd)


class TestParseMermaidClasses(unittest.TestCase):
    def test_roundtrip_names(self):
        original = [_cls("Alpha", bases=["Beta"]), _cls("Beta")]
        mmd = generate_mermaid(original)
        parsed = parse_mermaid_classes(mmd)
        names = sorted(c.name for c in parsed)
        self.assertEqual(names, ["Alpha", "Beta"])

    def test_roundtrip_inheritance(self):
        original = [_cls("Base"), _cls("Sub", bases=["Base"])]
        mmd = generate_mermaid(original)
        parsed = parse_mermaid_classes(mmd)
        sub = [c for c in parsed if c.name == "Sub"][0]
        self.assertIn("Base", sub.bases)


# ---------------------------------------------------------------------------
# Diff tests
# ---------------------------------------------------------------------------

class TestDiff(unittest.TestCase):
    def test_no_changes(self):
        classes = [_cls("A", methods=["foo"])]
        d = compute_diff(classes, classes)
        self.assertEqual(d["added"], [])
        self.assertEqual(d["removed"], [])
        self.assertEqual(d["changed"], [])

    def test_added_class(self):
        old = [_cls("A")]
        new = [_cls("A"), _cls("B")]
        d = compute_diff(old, new)
        self.assertEqual(d["added"], ["B"])

    def test_removed_class(self):
        old = [_cls("A"), _cls("B")]
        new = [_cls("A")]
        d = compute_diff(old, new)
        self.assertEqual(d["removed"], ["B"])

    def test_changed_method(self):
        old = [_cls("A", methods=["foo"])]
        new = [_cls("A", methods=["foo", "bar"])]
        d = compute_diff(old, new)
        self.assertEqual(len(d["changed"]), 1)
        self.assertEqual(d["changed"][0]["name"], "A")

    def test_format_no_changes(self):
        d = {"added": [], "removed": [], "changed": []}
        self.assertEqual(format_diff(d), "No changes detected.")

    def test_format_with_added(self):
        d = {"added": ["NewClass"], "removed": [], "changed": []}
        out = format_diff(d)
        self.assertIn("+ NewClass", out)


# ---------------------------------------------------------------------------
# Structural analysis tests
# ---------------------------------------------------------------------------

class TestGodClass(unittest.TestCase):
    def test_under_threshold(self):
        cls = _cls("Small", methods=["a", "b", "c"])
        self.assertIsNone(detect_god_class(cls))

    def test_over_public_threshold(self):
        methods = [f"m{i}" for i in range(9)]
        cls = _cls("Big", methods=methods)
        result = detect_god_class(cls)
        self.assertIsNotNone(result)
        self.assertEqual(result.severity, "critical")
        self.assertEqual(result.category, "god_class")

    def test_over_total_threshold(self):
        attrs = [f"a{i}" for i in range(6)]
        methods = [f"_m{i}" for i in range(7)]  # protected, not public
        cls = _cls("Mixed", attrs=attrs, methods=methods)
        # 6 attrs + 7 methods = 13 total >= 12
        result = detect_god_class(cls)
        self.assertIsNotNone(result)


class TestDeepInheritance(unittest.TestCase):
    def test_shallow(self):
        classes = [_cls("A"), _cls("B", bases=["A"])]
        class_map = {c.name: c for c in classes}
        self.assertIsNone(detect_deep_inheritance(classes[1], class_map))

    def test_deep_chain(self):
        classes = [
            _cls("A"),
            _cls("B", bases=["A"]),
            _cls("C", bases=["B"]),
            _cls("D", bases=["C"]),
        ]
        class_map = {c.name: c for c in classes}
        result = detect_deep_inheritance(classes[3], class_map)
        self.assertIsNotNone(result)
        self.assertEqual(result.severity, "critical")
        self.assertIn("D -> C -> B -> A", result.evidence[0])

    def test_external_base_stops_chain(self):
        classes = [_cls("B", bases=["ExternalBase"]), _cls("C", bases=["B"])]
        class_map = {c.name: c for c in classes}
        # Chain: C -> B -> (ExternalBase not in map) = length 2, not deep
        self.assertIsNone(detect_deep_inheritance(classes[1], class_map))


class TestCircularDeps(unittest.TestCase):
    def test_no_cycle(self):
        classes = [_cls("A", refs={"B"}), _cls("B")]
        self.assertEqual(detect_circular_deps(classes), [])

    def test_mutual_reference(self):
        classes = [_cls("A", refs={"B"}), _cls("B", refs={"A"})]
        results = detect_circular_deps(classes)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].severity, "critical")
        self.assertEqual(results[0].category, "circular_dependency")

    def test_no_duplicate_pairs(self):
        classes = [_cls("A", refs={"B"}), _cls("B", refs={"A"})]
        results = detect_circular_deps(classes)
        self.assertEqual(len(results), 1)  # not 2


class TestLargeParamList(unittest.TestCase):
    def test_under_threshold(self):
        cls = ClassModel(name="X", methods=[MethodModel(name="f", params=["a", "b"])])
        self.assertEqual(detect_large_param_list(cls), [])

    def test_over_threshold(self):
        cls = ClassModel(name="X", methods=[
            MethodModel(name="f", params=["a", "b", "c", "d", "e"])
        ])
        results = detect_large_param_list(cls)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].severity, "warning")
        self.assertIn("5 parameters", results[0].description)

    def test_multiple_methods(self):
        cls = ClassModel(name="X", methods=[
            MethodModel(name="f", params=["a", "b", "c", "d", "e"]),
            MethodModel(name="g", params=["a", "b", "c", "d", "e", "f"]),
        ])
        results = detect_large_param_list(cls)
        self.assertEqual(len(results), 2)


class TestMissingAbstraction(unittest.TestCase):
    def test_few_subclasses(self):
        classes = [_cls("Base"), _cls("A", bases=["Base"]), _cls("B", bases=["Base"])]
        self.assertEqual(detect_missing_abstraction(classes), [])

    def test_many_subclasses(self):
        classes = [
            _cls("Base"),
            _cls("A", bases=["Base"]),
            _cls("B", bases=["Base"]),
            _cls("C", bases=["Base"]),
            _cls("D", bases=["Base"]),
        ]
        results = detect_missing_abstraction(classes)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].class_name, "Base")
        self.assertEqual(results[0].severity, "warning")


class TestRunStructuralAnalysis(unittest.TestCase):
    def test_integration(self):
        """Run all detectors on a set of classes with known issues."""
        classes = [
            _cls("A"),
            _cls("B", bases=["A"]),
            _cls("C", bases=["B"]),
            _cls("D", bases=["C"]),  # deep inheritance
            _cls("Big", methods=[f"m{i}" for i in range(10)]),  # god class
            _cls("X", refs={"Y"}),
            _cls("Y", refs={"X"}),  # circular dep
        ]
        # Add a large param method
        classes[0].methods.append(MethodModel(name="f", params=["a", "b", "c", "d", "e"]))
        suggestions = run_structural_analysis(classes)
        categories = {s.category for s in suggestions}
        self.assertIn("deep_inheritance", categories)
        self.assertIn("god_class", categories)
        self.assertIn("circular_dependency", categories)
        self.assertIn("large_param_list", categories)


# ---------------------------------------------------------------------------
# Suggestion serialization
# ---------------------------------------------------------------------------

class TestSuggestionOutput(unittest.TestCase):
    def test_to_dict(self):
        s = Suggestion(
            category="god_class", severity="critical",
            class_name="Foo", title="God Class: Foo",
            description="Too big", evidence=["10 methods"],
        )
        d = s.to_dict()
        self.assertEqual(d["category"], "god_class")
        self.assertEqual(d["source"], "structural")

    def test_to_json(self):
        s = Suggestion(
            category="god_class", severity="critical",
            class_name="Foo", title="T", description="D",
        )
        j = suggestions_to_json([s])
        parsed = json.loads(j)
        self.assertEqual(len(parsed), 1)

    def test_format_empty(self):
        self.assertEqual(format_suggestions([]), "No suggestions.")

    def test_format_grouped_by_severity(self):
        suggestions = [
            Suggestion(category="a", severity="critical", class_name="X",
                       title="Crit", description="d"),
            Suggestion(category="b", severity="info", class_name="Y",
                       title="Info", description="d"),
        ]
        out = format_suggestions(suggestions)
        # Critical should appear before info
        crit_pos = out.index("CRITICAL")
        info_pos = out.index("INFO")
        self.assertLess(crit_pos, info_pos)


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

class TestCLI(unittest.TestCase):
    def test_no_args(self):
        self.assertEqual(main([]), 1)

    def test_unknown_command(self):
        self.assertEqual(main(["bogus"]), 1)

    def test_generate_and_check(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text("class Foo:\n    pass\n")
            out = str(pathlib.Path(d) / "uml.mmd")
            self.assertEqual(main(["generate", d, out]), 0)
            self.assertTrue(pathlib.Path(out).exists())
            self.assertEqual(main(["check", d, out]), 0)

    def test_check_stale(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text("class Foo:\n    pass\n")
            out = str(pathlib.Path(d) / "uml.mmd")
            main(["generate", d, out])
            # Modify the class
            (pathlib.Path(d) / "mod.py").write_text(
                "class Foo:\n    def new_method(self):\n        pass\n"
            )
            self.assertEqual(main(["check", d, out]), 1)

    def test_diff(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text("class Foo:\n    pass\n")
            out = str(pathlib.Path(d) / "uml.mmd")
            main(["generate", d, out])
            self.assertEqual(main(["diff", d, out]), 0)

    def test_analyze_clean(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text(
                "class Small:\n    x: int = 0\n    def foo(self): pass\n"
            )
            self.assertEqual(main(["analyze", d]), 0)  # no critical = exit 0

    def test_analyze_json(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text(
                "class Small:\n    x: int = 0\n"
            )
            self.assertEqual(main(["analyze", d, "--json"]), 0)

    def test_analyze_ai_no_key(self):
        """analyze-ai without ANTHROPIC_API_KEY should fail gracefully."""
        import os
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            with tempfile.TemporaryDirectory() as d:
                (pathlib.Path(d) / "mod.py").write_text("class Foo: pass\n")
                self.assertEqual(main(["analyze-ai", d]), 1)
        finally:
            if old:
                os.environ["ANTHROPIC_API_KEY"] = old


if __name__ == "__main__":
    unittest.main()
