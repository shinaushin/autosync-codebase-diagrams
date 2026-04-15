"""Unit tests for depgraph.py"""

import json
import pathlib
import tempfile
import textwrap
import unittest

from depgraph import (
    build_graph,
    compute_diff,
    compute_fingerprint,
    discover_modules,
    extract_fingerprint,
    extract_imports,
    format_diff,
    generate_mermaid,
    main,
    parse_mermaid_graph,
)


class TestDiscoverModules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, relpath, content=""):
        p = self.root / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    def test_simple_module(self):
        self._write("foo.py")
        mods = discover_modules(self.root)
        self.assertIn("foo", mods)

    def test_package_init(self):
        self._write("pkg/__init__.py")
        self._write("pkg/sub.py")
        mods = discover_modules(self.root)
        self.assertIn("pkg", mods)
        self.assertIn("pkg.sub", mods)

    def test_skips_hidden_and_pycache(self):
        self._write(".hidden/secret.py")
        self._write("__pycache__/cached.py")
        self._write("visible.py")
        mods = discover_modules(self.root)
        self.assertEqual(list(mods.keys()), ["visible"])

    def test_skips_node_modules(self):
        self._write("node_modules/pkg/index.py")
        self._write("app.py")
        mods = discover_modules(self.root)
        self.assertEqual(list(mods.keys()), ["app"])

    def test_nested_package(self):
        self._write("a/__init__.py")
        self._write("a/b/__init__.py")
        self._write("a/b/c.py")
        mods = discover_modules(self.root)
        self.assertIn("a", mods)
        self.assertIn("a.b", mods)
        self.assertIn("a.b.c", mods)


class TestExtractImports(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, relpath, content):
        p = self.root / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(content))
        return p

    def test_import_statement(self):
        self._write("alpha.py", "x = 1")
        path = self._write("beta.py", "import alpha\n")
        known = {"alpha", "beta"}
        imports = extract_imports(path, known)
        self.assertEqual(imports, {"alpha"})

    def test_from_import(self):
        self._write("pkg/__init__.py", "")
        self._write("pkg/mod.py", "x = 1")
        path = self._write("main.py", "from pkg.mod import x\n")
        known = {"pkg", "pkg.mod", "main"}
        imports = extract_imports(path, known)
        self.assertIn("pkg.mod", imports)

    def test_ignores_external(self):
        path = self._write("app.py", "import os\nimport json\n")
        known = {"app"}
        imports = extract_imports(path, known)
        self.assertEqual(imports, set())

    def test_syntax_error_returns_empty(self):
        path = self._write("bad.py", "def f(\n")
        imports = extract_imports(path, {"bad"})
        self.assertEqual(imports, set())

    def test_prefix_resolution(self):
        """Import of 'pkg.mod.Class' resolves to 'pkg.mod' if that's known."""
        path = self._write("main.py", "from pkg.mod import Foo\n")
        known = {"main", "pkg", "pkg.mod"}
        imports = extract_imports(path, known)
        self.assertIn("pkg.mod", imports)


class TestBuildGraph(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, relpath, content=""):
        p = self.root / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(content))

    def test_basic_graph(self):
        self._write("a.py", "import b\n")
        self._write("b.py", "x = 1\n")
        graph = build_graph(self.root)
        self.assertIn("a", graph["modules"])
        self.assertIn("b", graph["modules"])
        self.assertIn(["a", "b"], graph["edges"])

    def test_no_self_imports(self):
        self._write("a.py", "import a\n")
        graph = build_graph(self.root)
        self.assertEqual(graph["edges"], [])

    def test_empty_project(self):
        graph = build_graph(self.root)
        self.assertEqual(graph["modules"], [])
        self.assertEqual(graph["edges"], [])


class TestFingerprint(unittest.TestCase):
    def test_deterministic(self):
        g = {"modules": ["a", "b"], "edges": [["a", "b"]]}
        self.assertEqual(compute_fingerprint(g), compute_fingerprint(g))

    def test_order_independent(self):
        g1 = {"modules": ["a", "b"], "edges": [["a", "b"]]}
        g2 = {"modules": ["b", "a"], "edges": [["a", "b"]]}
        self.assertEqual(compute_fingerprint(g1), compute_fingerprint(g2))

    def test_different_graphs_differ(self):
        g1 = {"modules": ["a", "b"], "edges": [["a", "b"]]}
        g2 = {"modules": ["a", "b", "c"], "edges": [["a", "b"]]}
        self.assertNotEqual(compute_fingerprint(g1), compute_fingerprint(g2))

    def test_extract_from_mermaid(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".mmd", delete=False) as f:
            f.write("%% fingerprint: abc123\ngraph TD\n")
            f.flush()
            fp = extract_fingerprint(pathlib.Path(f.name))
            self.assertEqual(fp, "abc123")

    def test_extract_missing_file(self):
        fp = extract_fingerprint(pathlib.Path("/nonexistent.mmd"))
        self.assertIsNone(fp)


class TestMermaidGeneration(unittest.TestCase):
    def test_includes_fingerprint(self):
        graph = {"modules": ["a"], "edges": []}
        mmd = generate_mermaid(graph)
        self.assertTrue(mmd.startswith("%% fingerprint:"))

    def test_includes_nodes_and_edges(self):
        graph = {"modules": ["a", "b"], "edges": [["a", "b"]]}
        mmd = generate_mermaid(graph)
        self.assertIn('a["a"]', mmd)
        self.assertIn('b["b"]', mmd)
        self.assertIn("a --> b", mmd)

    def test_dotted_names_sanitized(self):
        graph = {"modules": ["pkg.mod"], "edges": []}
        mmd = generate_mermaid(graph)
        self.assertIn('pkg_mod["pkg.mod"]', mmd)


class TestParseMermaidGraph(unittest.TestCase):
    def test_roundtrip(self):
        graph = {"modules": ["alpha", "beta"], "edges": [["alpha", "beta"]]}
        mmd = generate_mermaid(graph)
        parsed = parse_mermaid_graph(mmd)
        self.assertEqual(sorted(parsed["modules"]), sorted(graph["modules"]))
        self.assertEqual(sorted(tuple(e) for e in parsed["edges"]),
                         sorted(tuple(e) for e in graph["edges"]))


class TestDiff(unittest.TestCase):
    def test_no_changes(self):
        g = {"modules": ["a"], "edges": []}
        d = compute_diff(g, g)
        self.assertEqual(d["added_modules"], [])
        self.assertEqual(d["removed_modules"], [])
        self.assertEqual(d["added_edges"], [])
        self.assertEqual(d["removed_edges"], [])

    def test_added_module(self):
        old = {"modules": ["a"], "edges": []}
        new = {"modules": ["a", "b"], "edges": []}
        d = compute_diff(old, new)
        self.assertEqual(d["added_modules"], ["b"])

    def test_removed_edge(self):
        old = {"modules": ["a", "b"], "edges": [["a", "b"]]}
        new = {"modules": ["a", "b"], "edges": []}
        d = compute_diff(old, new)
        self.assertEqual(d["removed_edges"], [("a", "b")])

    def test_format_no_changes(self):
        d = {"added_modules": [], "removed_modules": [], "added_edges": [], "removed_edges": []}
        self.assertEqual(format_diff(d), "No changes detected.")

    def test_format_with_changes(self):
        d = {"added_modules": ["c"], "removed_modules": [], "added_edges": [], "removed_edges": []}
        out = format_diff(d)
        self.assertIn("+ c", out)


class TestCLI(unittest.TestCase):
    def test_no_args(self):
        self.assertEqual(main([]), 1)

    def test_unknown_command(self):
        self.assertEqual(main(["bogus"]), 1)

    def test_scan(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text("x = 1\n")
            # main prints to stdout, just check exit code
            self.assertEqual(main(["scan", d]), 0)

    def test_generate_and_check(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text("x = 1\n")
            out = pathlib.Path(d) / "graph.mmd"
            self.assertEqual(main(["generate", d, str(out)]), 0)
            self.assertTrue(out.exists())
            self.assertEqual(main(["check", d, str(out)]), 0)

    def test_check_stale(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text("x = 1\n")
            out = pathlib.Path(d) / "graph.mmd"
            main(["generate", d, str(out)])
            # Add a new module to make it stale
            (pathlib.Path(d) / "new_mod.py").write_text("y = 2\n")
            self.assertEqual(main(["check", d, str(out)]), 1)

    def test_diff(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "mod.py").write_text("x = 1\n")
            out = pathlib.Path(d) / "graph.mmd"
            main(["generate", d, str(out)])
            self.assertEqual(main(["diff", d, str(out)]), 0)


if __name__ == "__main__":
    unittest.main()
