#!/usr/bin/env python3
"""
umlgraph.py - UML class diagram extractor, structural analyzer, and
AI-powered suggestion engine for Python codebases.

Extracts class definitions via AST, generates Mermaid classDiagram files
with fingerprints, detects structural anti-patterns, and optionally runs
per-class AI analysis through the Claude API (cached by source hash).

Commands:
    generate     - Generate UML Mermaid diagram with fingerprint
    check        - CI gate: exit 1 if diagram is stale
    diff         - Human-readable structural diff
    analyze      - Structural suggestions only (no API)
    analyze-ai   - AI suggestions only (requires ANTHROPIC_API_KEY)
    analyze-all  - Merged structural + AI suggestions

Uses only Python standard library (urllib for API calls).
"""

import ast
import hashlib
import json
import os
import pathlib
import sys
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Class model
# ---------------------------------------------------------------------------

@dataclass
class MethodModel:
    name: str
    params: list[str]
    return_annotation: str | None = None
    is_static: bool = False
    is_classmethod: bool = False
    is_property: bool = False

    @property
    def visibility(self) -> str:
        if self.name.startswith("__") and self.name.endswith("__"):
            return "public"  # dunder methods are public
        if self.name.startswith("__"):
            return "private"
        if self.name.startswith("_"):
            return "protected"
        return "public"


@dataclass
class AttributeModel:
    name: str
    type_annotation: str | None = None
    is_class_var: bool = False

    @property
    def visibility(self) -> str:
        if self.name.startswith("__") and not self.name.endswith("__"):
            return "private"
        if self.name.startswith("_"):
            return "protected"
        return "public"


@dataclass
class ClassModel:
    name: str
    bases: list[str] = field(default_factory=list)
    attributes: list[AttributeModel] = field(default_factory=list)
    methods: list[MethodModel] = field(default_factory=list)
    referenced_types: set[str] = field(default_factory=set)
    source: str = ""
    filepath: str = ""
    lineno: int = 0

    @property
    def public_members(self) -> int:
        pub_attrs = sum(1 for a in self.attributes if a.visibility == "public")
        pub_meths = sum(1 for m in self.methods if m.visibility == "public"
                        and not m.name.startswith("__"))
        return pub_attrs + pub_meths

    @property
    def total_members(self) -> int:
        return len(self.attributes) + len(self.methods)


# ---------------------------------------------------------------------------
# Extraction layer
# ---------------------------------------------------------------------------

def _annotation_to_str(node) -> str | None:
    """Convert an AST annotation node to a readable string."""
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if isinstance(node, ast.Attribute):
        value = _annotation_to_str(node.value)
        return f"{value}.{node.attr}" if value else node.attr
    if isinstance(node, ast.Subscript):
        base = _annotation_to_str(node.value)
        sl = _annotation_to_str(node.slice)
        return f"{base}[{sl}]" if base and sl else base
    if isinstance(node, ast.Tuple):
        elts = ", ".join(filter(None, (_annotation_to_str(e) for e in node.elts)))
        return elts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left = _annotation_to_str(node.left)
        right = _annotation_to_str(node.right)
        return f"{left} | {right}" if left and right else None
    return None


def _collect_referenced_types(node: ast.ClassDef) -> set[str]:
    """Walk a class body to find type references (associations)."""
    refs = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id[0].isupper():
            refs.add(child.id)
        elif isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
            if child.value.id[0].isupper():
                refs.add(child.value.id)
    return refs


def _extract_class(node: ast.ClassDef, source_lines: list[str]) -> ClassModel:
    """Extract a ClassModel from an AST ClassDef node."""
    # Base classes
    bases = []
    for base in node.bases:
        if isinstance(base, ast.Name):
            bases.append(base.id)
        elif isinstance(base, ast.Attribute):
            bases.append(_annotation_to_str(base) or "?")

    # Attributes and methods
    attributes = []
    methods = []
    seen_attrs = set()

    for item in node.body:
        # Class-level annotated assignments
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            attr_name = item.target.id
            if attr_name not in seen_attrs:
                seen_attrs.add(attr_name)
                attributes.append(AttributeModel(
                    name=attr_name,
                    type_annotation=_annotation_to_str(item.annotation),
                    is_class_var=True,
                ))

        # Plain class-level assignments
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name) and target.id not in seen_attrs:
                    seen_attrs.add(target.id)
                    attributes.append(AttributeModel(
                        name=target.id, is_class_var=True))

        # Methods
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decorators = [
                (d.id if isinstance(d, ast.Name) else
                 d.attr if isinstance(d, ast.Attribute) else "")
                for d in item.decorator_list
            ]
            is_static = "staticmethod" in decorators
            is_classmethod = "classmethod" in decorators
            is_property = "property" in decorators

            params = []
            for arg in item.args.args:
                if arg.arg in ("self", "cls"):
                    continue
                params.append(arg.arg)

            methods.append(MethodModel(
                name=item.name,
                params=params,
                return_annotation=_annotation_to_str(item.returns),
                is_static=is_static,
                is_classmethod=is_classmethod,
                is_property=is_property,
            ))

            # Instance attributes from __init__ (self.x = ...)
            if item.name == "__init__":
                for stmt in ast.walk(item):
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            if (isinstance(target, ast.Attribute)
                                    and isinstance(target.value, ast.Name)
                                    and target.value.id == "self"
                                    and target.attr not in seen_attrs):
                                seen_attrs.add(target.attr)
                                attributes.append(AttributeModel(name=target.attr))
                    elif isinstance(stmt, ast.AnnAssign):
                        if (isinstance(stmt.target, ast.Attribute)
                                and isinstance(stmt.target.value, ast.Name)
                                and stmt.target.value.id == "self"
                                and stmt.target.attr not in seen_attrs):
                            seen_attrs.add(stmt.target.attr)
                            attributes.append(AttributeModel(
                                name=stmt.target.attr,
                                type_annotation=_annotation_to_str(stmt.annotation),
                            ))

    # Extract source text
    start = node.lineno - 1
    end = node.end_lineno if hasattr(node, "end_lineno") and node.end_lineno else start + 1
    source = "\n".join(source_lines[start:end])

    # Referenced types (for associations)
    referenced = _collect_referenced_types(node)
    # Remove self-references and base classes from associations
    referenced -= {node.name} | set(bases)

    return ClassModel(
        name=node.name,
        bases=bases,
        attributes=attributes,
        methods=methods,
        referenced_types=referenced,
        source=source,
        lineno=node.lineno,
    )


def extract_classes(root: pathlib.Path) -> list[ClassModel]:
    """Scan a directory and extract all class definitions."""
    classes = []
    root = root.resolve()
    for py in sorted(root.rglob("*.py")):
        rel = py.relative_to(root)
        parts = list(rel.parts)
        if any(p.startswith(".") or p == "__pycache__" or p == "node_modules" for p in parts):
            continue
        try:
            source = py.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=str(py))
        except (SyntaxError, UnicodeDecodeError):
            continue
        source_lines = source.splitlines()
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef):
                cls = _extract_class(node, source_lines)
                cls.filepath = str(rel)
                classes.append(cls)
    return classes


# ---------------------------------------------------------------------------
# Fingerprint layer
# ---------------------------------------------------------------------------

def compute_fingerprint(classes: list[ClassModel]) -> str:
    """SHA-256 of sorted class names, method names, attributes."""
    data = []
    for cls in sorted(classes, key=lambda c: c.name):
        entry = {
            "name": cls.name,
            "bases": sorted(cls.bases),
            "attributes": sorted(a.name for a in cls.attributes),
            "methods": sorted(m.name for m in cls.methods),
        }
        data.append(entry)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def extract_fingerprint(mmd_path: pathlib.Path) -> str | None:
    """Read the fingerprint from a Mermaid file header."""
    try:
        for line in mmd_path.read_text().splitlines()[:5]:
            if line.strip().startswith("%% fingerprint:"):
                return line.strip().split(":", 1)[1].strip()
    except FileNotFoundError:
        return None
    return None


# ---------------------------------------------------------------------------
# Generation layer (Mermaid classDiagram)
# ---------------------------------------------------------------------------

_VISIBILITY_MAP = {"public": "+", "protected": "#", "private": "-"}


def generate_mermaid(classes: list[ClassModel]) -> str:
    """Produce Mermaid classDiagram source with fingerprint."""
    fp = compute_fingerprint(classes)
    lines = [
        f"%% fingerprint: {fp}",
        "%% auto-generated by umlgraph.py - do not edit manually",
        "classDiagram",
    ]
    class_names = {cls.name for cls in classes}

    for cls in sorted(classes, key=lambda c: c.name):
        lines.append(f"    class {cls.name} {{")
        for attr in cls.attributes:
            vis = _VISIBILITY_MAP[attr.visibility]
            type_str = f" {attr.type_annotation}" if attr.type_annotation else ""
            lines.append(f"        {vis}{type_str} {attr.name}")
        for meth in cls.methods:
            vis = _VISIBILITY_MAP[meth.visibility]
            params = ", ".join(meth.params)
            ret = f" {meth.return_annotation}" if meth.return_annotation else ""
            prefix = ""
            if meth.is_static:
                prefix = "$"
            elif meth.is_classmethod:
                prefix = "$"
            lines.append(f"        {vis}{meth.name}({params}){ret}{prefix}")
        lines.append("    }")

    # Relationships
    for cls in sorted(classes, key=lambda c: c.name):
        # Inheritance
        for base in cls.bases:
            if base in class_names:
                lines.append(f"    {base} <|-- {cls.name}")
        # Associations (type references)
        for ref in sorted(cls.referenced_types):
            if ref in class_names and ref != cls.name:
                lines.append(f"    {cls.name} --> {ref}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Diff layer
# ---------------------------------------------------------------------------

def _class_signature(cls: ClassModel) -> dict:
    return {
        "bases": sorted(cls.bases),
        "attributes": sorted(a.name for a in cls.attributes),
        "methods": sorted(m.name for m in cls.methods),
    }


def compute_diff(old_classes: list[ClassModel], new_classes: list[ClassModel]) -> dict:
    """Compute structural differences between two class sets."""
    old_map = {c.name: c for c in old_classes}
    new_map = {c.name: c for c in new_classes}
    old_names = set(old_map.keys())
    new_names = set(new_map.keys())

    added = sorted(new_names - old_names)
    removed = sorted(old_names - new_names)
    changed = []
    for name in sorted(old_names & new_names):
        old_sig = _class_signature(old_map[name])
        new_sig = _class_signature(new_map[name])
        if old_sig != new_sig:
            diffs = []
            # Attribute changes
            old_attrs = set(old_sig["attributes"])
            new_attrs = set(new_sig["attributes"])
            for a in sorted(new_attrs - old_attrs):
                diffs.append(f"  + attribute: {a}")
            for a in sorted(old_attrs - new_attrs):
                diffs.append(f"  - attribute: {a}")
            # Method changes
            old_meths = set(old_sig["methods"])
            new_meths = set(new_sig["methods"])
            for m in sorted(new_meths - old_meths):
                diffs.append(f"  + method: {m}")
            for m in sorted(old_meths - new_meths):
                diffs.append(f"  - method: {m}")
            # Base changes
            old_bases = set(old_sig["bases"])
            new_bases = set(new_sig["bases"])
            for b in sorted(new_bases - old_bases):
                diffs.append(f"  + base: {b}")
            for b in sorted(old_bases - new_bases):
                diffs.append(f"  - base: {b}")
            if diffs:
                changed.append({"name": name, "changes": diffs})
    return {"added": added, "removed": removed, "changed": changed}


def parse_mermaid_classes(mmd_text: str) -> list[ClassModel]:
    """Parse a Mermaid classDiagram back into ClassModel objects."""
    classes = {}
    current_class = None
    relationships = []

    for line in mmd_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("%%") or stripped == "classDiagram" or not stripped:
            continue

        # Class declaration: class Name {
        if stripped.startswith("class ") and stripped.endswith("{"):
            name = stripped[6:].rstrip(" {").strip()
            current_class = ClassModel(name=name)
            classes[name] = current_class
            continue

        # End of class block
        if stripped == "}" and current_class:
            current_class = None
            continue

        # Inside a class block
        if current_class:
            # Parse attribute or method
            member = stripped.lstrip("+-#")
            if "(" in member:
                # It's a method
                mname = member.split("(")[0].strip()
                current_class.methods.append(MethodModel(name=mname, params=[]))
            else:
                # It's an attribute
                parts = member.strip().split()
                aname = parts[-1] if parts else member.strip()
                current_class.attributes.append(AttributeModel(name=aname))
            continue

        # Inheritance: Base <|-- Child
        if "<|--" in stripped:
            parts = stripped.split("<|--")
            base = parts[0].strip()
            child = parts[1].strip()
            relationships.append(("inherits", child, base))
            continue

    # Apply relationships
    for rel_type, child, parent in relationships:
        if rel_type == "inherits" and child in classes:
            classes[child].bases.append(parent)

    return sorted(classes.values(), key=lambda c: c.name)


def format_diff(diff: dict) -> str:
    """Format a diff dict for human consumption."""
    sections = []
    if diff["added"]:
        sections.append("Added classes:\n" + "\n".join(f"  + {c}" for c in diff["added"]))
    if diff["removed"]:
        sections.append("Removed classes:\n" + "\n".join(f"  - {c}" for c in diff["removed"]))
    for change in diff["changed"]:
        sections.append(f"Changed: {change['name']}\n" + "\n".join(change["changes"]))
    if not sections:
        return "No changes detected."
    return "\n\n".join(sections) + "\n"


# ---------------------------------------------------------------------------
# Structural analysis
# ---------------------------------------------------------------------------

@dataclass
class Suggestion:
    category: str
    severity: str  # "critical", "warning", "info"
    class_name: str
    title: str
    description: str
    evidence: list[str] = field(default_factory=list)
    source: str = "structural"  # "structural" or "ai"

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "severity": self.severity,
            "class_name": self.class_name,
            "title": self.title,
            "description": self.description,
            "evidence": self.evidence,
            "source": self.source,
        }


def detect_god_class(cls: ClassModel) -> Suggestion | None:
    """Classes with 8+ public members or 12+ total members."""
    pub = cls.public_members
    total = cls.total_members
    if pub >= 8 or total >= 12:
        evidence = [f"Public members: {pub}", f"Total members: {total}"]
        return Suggestion(
            category="god_class",
            severity="critical",
            class_name=cls.name,
            title=f"God Class: {cls.name}",
            description=(
                f"{cls.name} has {pub} public members and {total} total members. "
                "Consider splitting into smaller, focused classes with single responsibilities."
            ),
            evidence=evidence,
        )
    return None


def detect_deep_inheritance(cls: ClassModel, class_map: dict[str, ClassModel]) -> Suggestion | None:
    """Inheritance chains 3+ levels deep."""
    chain = [cls.name]
    current = cls
    visited = {cls.name}
    while current.bases:
        parent_name = current.bases[0]
        if parent_name in visited or parent_name not in class_map:
            break
        visited.add(parent_name)
        chain.append(parent_name)
        current = class_map[parent_name]
    if len(chain) >= 4:  # 3+ levels deep means 4+ nodes in chain
        chain_str = " -> ".join(chain)
        return Suggestion(
            category="deep_inheritance",
            severity="critical",
            class_name=cls.name,
            title=f"Deep Inheritance: {cls.name}",
            description=(
                f"{cls.name} is {len(chain) - 1} levels deep in inheritance. "
                "Consider using composition over inheritance to reduce coupling."
            ),
            evidence=[f"Chain: {chain_str}"],
        )
    return None


def detect_circular_deps(classes: list[ClassModel]) -> list[Suggestion]:
    """Mutual associations between any two classes."""
    suggestions = []
    class_names = {c.name for c in classes}
    seen_pairs = set()
    ref_map = {c.name: c.referenced_types & class_names for c in classes}

    for cls in classes:
        for ref in ref_map.get(cls.name, set()):
            if cls.name in ref_map.get(ref, set()):
                pair = tuple(sorted([cls.name, ref]))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    suggestions.append(Suggestion(
                        category="circular_dependency",
                        severity="critical",
                        class_name=cls.name,
                        title=f"Circular Dependency: {pair[0]} <-> {pair[1]}",
                        description=(
                            f"{pair[0]} and {pair[1]} reference each other. "
                            "Introduce an interface or mediator to break the cycle."
                        ),
                        evidence=[f"{pair[0]} references {pair[1]}", f"{pair[1]} references {pair[0]}"],
                    ))
    return suggestions


def detect_large_param_list(cls: ClassModel) -> list[Suggestion]:
    """Methods with 5+ parameters."""
    suggestions = []
    for meth in cls.methods:
        if len(meth.params) >= 5:
            suggestions.append(Suggestion(
                category="large_param_list",
                severity="warning",
                class_name=cls.name,
                title=f"Large Parameter List: {cls.name}.{meth.name}()",
                description=(
                    f"{cls.name}.{meth.name}() has {len(meth.params)} parameters. "
                    "Consider grouping related parameters into a data class or config object."
                ),
                evidence=[f"Parameters: {', '.join(meth.params)}"],
            ))
    return suggestions


def detect_missing_abstraction(classes: list[ClassModel]) -> list[Suggestion]:
    """Parent classes with 4+ direct subclasses."""
    child_count: dict[str, list[str]] = {}
    class_names = {c.name for c in classes}
    for cls in classes:
        for base in cls.bases:
            if base in class_names:
                child_count.setdefault(base, []).append(cls.name)

    suggestions = []
    for parent, children in sorted(child_count.items()):
        if len(children) >= 4:
            suggestions.append(Suggestion(
                category="missing_abstraction",
                severity="warning",
                class_name=parent,
                title=f"Missing Abstraction: {parent}",
                description=(
                    f"{parent} has {len(children)} direct subclasses. "
                    "Consider introducing intermediate abstract classes to group related subtypes."
                ),
                evidence=[f"Subclasses: {', '.join(sorted(children))}"],
            ))
    return suggestions


def run_structural_analysis(classes: list[ClassModel]) -> list[Suggestion]:
    """Run all structural detectors."""
    class_map = {c.name: c for c in classes}
    suggestions = []

    for cls in classes:
        s = detect_god_class(cls)
        if s:
            suggestions.append(s)
        s = detect_deep_inheritance(cls, class_map)
        if s:
            suggestions.append(s)
        suggestions.extend(detect_large_param_list(cls))

    suggestions.extend(detect_circular_deps(classes))
    suggestions.extend(detect_missing_abstraction(classes))
    return suggestions


# ---------------------------------------------------------------------------
# AI analysis layer (Claude API via urllib)
# ---------------------------------------------------------------------------

AI_SYSTEM_PROMPT = """\
You are a Python code reviewer. Analyze the given class and return suggestions as JSON.

Rules:
- Return a JSON array of suggestion objects
- Each suggestion has: category, severity, title, description, evidence (array of strings)
- Categories: design_pattern, conciseness, modularity, naming, pythonic, abstraction_level
- Severity MUST be "warning" or "info" only. NEVER use "critical".
- Be specific: reference actual method/attribute names
- Focus on actionable improvements, not style nitpicks
- If the class is well-written, return an empty array []

Response format (JSON only, no markdown):
[{"category": "...", "severity": "...", "title": "...", "description": "...", "evidence": ["..."]}]
"""

AI_CACHE_DIR = pathlib.Path(".umlgraph-cache")


def _source_hash(source: str) -> str:
    """SHA-256 hash of raw class source for cache keying."""
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def _get_cached(source: str) -> list[dict] | None:
    """Check cache for previously analyzed class."""
    if not AI_CACHE_DIR.exists():
        return None
    cache_file = AI_CACHE_DIR / f"{_source_hash(source)}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text())
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _set_cache(source: str, suggestions: list[dict]) -> None:
    """Store analysis results in cache."""
    AI_CACHE_DIR.mkdir(exist_ok=True)
    cache_file = AI_CACHE_DIR / f"{_source_hash(source)}.json"
    cache_file.write_text(json.dumps(suggestions, indent=2))


def analyze_class_with_ai(cls: ClassModel, api_key: str) -> list[Suggestion]:
    """Send a single class to Claude for analysis."""
    # Check cache first
    cached = _get_cached(cls.source)
    if cached is not None:
        return [
            Suggestion(
                category=s["category"],
                severity=s["severity"],
                class_name=cls.name,
                title=s["title"],
                description=s["description"],
                evidence=s.get("evidence", []),
                source="ai",
            )
            for s in cached
        ]

    # Build API request
    payload = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1024,
        "system": AI_SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": f"Analyze this Python class:\n\n```python\n{cls.source}\n```",
            }
        ],
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=data,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read())
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError) as e:
        print(f"  Warning: AI analysis failed for {cls.name}: {e}", file=sys.stderr)
        return []

    # Parse response
    text = ""
    for block in body.get("content", []):
        if block.get("type") == "text":
            text += block["text"]

    # Strip markdown fences if present
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        raw_suggestions = json.loads(text)
    except json.JSONDecodeError:
        print(f"  Warning: Could not parse AI response for {cls.name}", file=sys.stderr)
        return []

    if not isinstance(raw_suggestions, list):
        return []

    # Cache raw results
    _set_cache(cls.source, raw_suggestions)

    # Convert to Suggestion objects, enforcing severity cap
    suggestions = []
    for s in raw_suggestions:
        severity = s.get("severity", "info")
        if severity == "critical":
            severity = "warning"  # AI suggestions never critical
        suggestions.append(Suggestion(
            category=s.get("category", "general"),
            severity=severity,
            class_name=cls.name,
            title=s.get("title", ""),
            description=s.get("description", ""),
            evidence=s.get("evidence", []),
            source="ai",
        ))
    return suggestions


def run_ai_analysis(classes: list[ClassModel], api_key: str) -> list[Suggestion]:
    """Run AI analysis on all classes."""
    suggestions = []
    for i, cls in enumerate(classes, 1):
        cached = _get_cached(cls.source)
        status = "cached" if cached is not None else "analyzing"
        print(f"  [{i}/{len(classes)}] {cls.name} ({status})", file=sys.stderr)
        suggestions.extend(analyze_class_with_ai(cls, api_key))
    return suggestions


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def format_suggestions(suggestions: list[Suggestion]) -> str:
    """Format suggestions for terminal output."""
    if not suggestions:
        return "No suggestions."

    lines = []
    # Group by severity
    by_severity = {"critical": [], "warning": [], "info": []}
    for s in suggestions:
        by_severity.get(s.severity, by_severity["info"]).append(s)

    for severity in ["critical", "warning", "info"]:
        items = by_severity[severity]
        if not items:
            continue
        lines.append(f"\n{'=' * 60}")
        lines.append(f"  {severity.upper()} ({len(items)})")
        lines.append(f"{'=' * 60}")
        for s in items:
            source_tag = f"[{s.source}]" if s.source else ""
            lines.append(f"\n  {s.title} {source_tag}")
            lines.append(f"  {s.description}")
            if s.evidence:
                for e in s.evidence:
                    lines.append(f"    - {e}")

    # Summary
    total = len(suggestions)
    crit = len(by_severity["critical"])
    warn = len(by_severity["warning"])
    info = len(by_severity["info"])
    lines.append(f"\nTotal: {total} suggestions ({crit} critical, {warn} warning, {info} info)")
    return "\n".join(lines) + "\n"


def suggestions_to_json(suggestions: list[Suggestion]) -> str:
    """Serialize suggestions to JSON."""
    return json.dumps([s.to_dict() for s in suggestions], indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

USAGE = textwrap.dedent("""\
    Usage: python umlgraph.py <command> <args>

    Commands:
      generate    <project_dir> <output.mmd>      Generate UML diagram
      check       <project_dir> <diagram.mmd>      CI gate: exit 1 if stale
      diff        <project_dir> <diagram.mmd>      Structural diff
      analyze     <project_dir>                     Structural suggestions only
      analyze-ai  <project_dir>                     AI suggestions only (needs ANTHROPIC_API_KEY)
      analyze-all <project_dir>                     Structural + AI merged

    Options:
      --json      Output suggestions as JSON (for analyze commands)
""")


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print(USAGE, file=sys.stderr)
        return 1

    cmd = args[0]
    json_output = "--json" in args
    remaining = [a for a in args[1:] if a != "--json"]

    if cmd == "generate":
        if len(remaining) < 2:
            print("Usage: python umlgraph.py generate <project_dir> <output.mmd>", file=sys.stderr)
            return 1
        root = pathlib.Path(remaining[0])
        out = pathlib.Path(remaining[1])
        if not root.is_dir():
            print(f"Error: {root} is not a directory", file=sys.stderr)
            return 1
        classes = extract_classes(root)
        mmd = generate_mermaid(classes)
        out.write_text(mmd)
        fp = compute_fingerprint(classes)
        print(f"Generated {out} ({len(classes)} classes, fingerprint: {fp})")
        return 0

    elif cmd == "check":
        if len(remaining) < 2:
            print("Usage: python umlgraph.py check <project_dir> <diagram.mmd>", file=sys.stderr)
            return 1
        root = pathlib.Path(remaining[0])
        mmd_path = pathlib.Path(remaining[1])
        if not root.is_dir():
            print(f"Error: {root} is not a directory", file=sys.stderr)
            return 1
        if not mmd_path.exists():
            print(f"Error: {mmd_path} not found", file=sys.stderr)
            return 1
        classes = extract_classes(root)
        current_fp = compute_fingerprint(classes)
        stored_fp = extract_fingerprint(mmd_path)
        if current_fp != stored_fp:
            return 1
        return 0

    elif cmd == "diff":
        if len(remaining) < 2:
            print("Usage: python umlgraph.py diff <project_dir> <diagram.mmd>", file=sys.stderr)
            return 1
        root = pathlib.Path(remaining[0])
        mmd_path = pathlib.Path(remaining[1])
        if not root.is_dir():
            print(f"Error: {root} is not a directory", file=sys.stderr)
            return 1
        if not mmd_path.exists():
            print(f"Error: {mmd_path} not found", file=sys.stderr)
            return 1
        old_classes = parse_mermaid_classes(mmd_path.read_text())
        new_classes = extract_classes(root)
        d = compute_diff(old_classes, new_classes)
        print(format_diff(d))
        return 0

    elif cmd == "analyze":
        if len(remaining) < 1:
            print("Usage: python umlgraph.py analyze <project_dir>", file=sys.stderr)
            return 1
        root = pathlib.Path(remaining[0])
        if not root.is_dir():
            print(f"Error: {root} is not a directory", file=sys.stderr)
            return 1
        classes = extract_classes(root)
        suggestions = run_structural_analysis(classes)
        if json_output:
            print(suggestions_to_json(suggestions))
        else:
            print(format_suggestions(suggestions))
        return 1 if any(s.severity == "critical" for s in suggestions) else 0

    elif cmd == "analyze-ai":
        if len(remaining) < 1:
            print("Usage: python umlgraph.py analyze-ai <project_dir>", file=sys.stderr)
            return 1
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print("Error: ANTHROPIC_API_KEY environment variable not set", file=sys.stderr)
            return 1
        root = pathlib.Path(remaining[0])
        if not root.is_dir():
            print(f"Error: {root} is not a directory", file=sys.stderr)
            return 1
        classes = extract_classes(root)
        print(f"Analyzing {len(classes)} classes with AI...", file=sys.stderr)
        suggestions = run_ai_analysis(classes, api_key)
        if json_output:
            print(suggestions_to_json(suggestions))
        else:
            print(format_suggestions(suggestions))
        return 0

    elif cmd == "analyze-all":
        if len(remaining) < 1:
            print("Usage: python umlgraph.py analyze-all <project_dir>", file=sys.stderr)
            return 1
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print("Error: ANTHROPIC_API_KEY environment variable not set", file=sys.stderr)
            return 1
        root = pathlib.Path(remaining[0])
        if not root.is_dir():
            print(f"Error: {root} is not a directory", file=sys.stderr)
            return 1
        classes = extract_classes(root)
        # Structural (always runs)
        structural = run_structural_analysis(classes)
        # AI (separate path)
        print(f"Analyzing {len(classes)} classes with AI...", file=sys.stderr)
        ai = run_ai_analysis(classes, api_key)
        # Merge at output stage only
        merged = structural + ai
        if json_output:
            print(suggestions_to_json(merged))
        else:
            print(format_suggestions(merged))
        return 1 if any(s.severity == "critical" for s in merged) else 0

    else:
        print(f"Unknown command: {cmd}\n{USAGE}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
