import React, { useState, useEffect, useRef, useCallback, useMemo } from "react";

/**
 * UMLVisualizer - Interactive UML class diagram with merged suggestion panel.
 *
 * Props:
 *   classes: Array of ClassModel-like objects:
 *     { name, bases, attributes: [{name, type_annotation, visibility}],
 *       methods: [{name, params, return_annotation, visibility, is_static, is_property}],
 *       referenced_types }
 *   suggestions: Array of suggestion objects:
 *     { category, severity, class_name, title, description, evidence, source }
 *
 * Features:
 *   - UML class boxes with attributes and methods
 *   - Inheritance and association arrows
 *   - Force-directed layout with draggable nodes
 *   - Suggestion panel with filtering by category, severity, source
 *   - Bidirectional linking: clicking a suggestion highlights affected classes,
 *     clicking a class filters suggestions to that class
 *   - Zoom and pan
 */

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const BOX_MIN_WIDTH = 180;
const BOX_HEADER_HEIGHT = 28;
const BOX_ROW_HEIGHT = 18;
const BOX_PADDING = 8;
const FONT_SIZE = 11;
const HEADER_FONT_SIZE = 13;
const ARROW_SIZE = 8;

const SEVERITY_COLORS = {
  critical: "#dc2626",
  warning: "#d97706",
  info: "#2563eb",
};

const SEVERITY_BG = {
  critical: "#fef2f2",
  warning: "#fffbeb",
  info: "#eff6ff",
};

const SOURCE_LABELS = {
  structural: "Structural",
  ai: "AI",
};

const CATEGORY_LABELS = {
  god_class: "God Class",
  deep_inheritance: "Deep Inheritance",
  circular_dependency: "Circular Dependency",
  large_param_list: "Large Param List",
  missing_abstraction: "Missing Abstraction",
  design_pattern: "Design Pattern",
  conciseness: "Conciseness",
  modularity: "Modularity",
  naming: "Naming",
  pythonic: "Pythonic",
  abstraction_level: "Abstraction Level",
};

// ---------------------------------------------------------------------------
// Layout helpers
// ---------------------------------------------------------------------------

function measureBox(cls) {
  const attrCount = (cls.attributes || []).length;
  const methCount = (cls.methods || []).length;
  const rows = Math.max(attrCount + methCount, 1);
  const hasAttrs = attrCount > 0;
  const hasMeths = methCount > 0;
  // Separator lines between sections
  const separators = (hasAttrs ? 1 : 0) + (hasMeths ? 1 : 0);
  const height = BOX_HEADER_HEIGHT + (rows * BOX_ROW_HEIGHT) + (separators * 4) + BOX_PADDING;

  // Estimate width from longest member name
  let maxLen = cls.name.length;
  for (const a of cls.attributes || []) {
    const line = `${a.visibility === "public" ? "+" : a.visibility === "protected" ? "#" : "-"} ${a.type_annotation ? a.type_annotation + " " : ""}${a.name}`;
    maxLen = Math.max(maxLen, line.length);
  }
  for (const m of cls.methods || []) {
    const line = `${m.visibility === "public" ? "+" : m.visibility === "protected" ? "#" : "-"} ${m.name}(${(m.params || []).join(", ")})`;
    maxLen = Math.max(maxLen, line.length);
  }
  const width = Math.max(BOX_MIN_WIDTH, maxLen * 7 + BOX_PADDING * 2);
  return { width, height };
}

function initPositions(classes, width, height) {
  const positions = {};
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.35;
  classes.forEach((cls, i) => {
    const angle = (2 * Math.PI * i) / classes.length;
    positions[cls.name] = {
      x: cx + radius * Math.cos(angle),
      y: cy + radius * Math.sin(angle),
      vx: 0,
      vy: 0,
    };
  });
  return positions;
}

function simulateLayout(positions, classes, iterations = 250) {
  const classNames = Object.keys(positions);
  const edges = [];
  const nameSet = new Set(classNames);

  for (const cls of classes) {
    for (const base of cls.bases || []) {
      if (nameSet.has(base)) edges.push([cls.name, base]);
    }
    for (const ref of cls.referenced_types || []) {
      if (nameSet.has(ref) && ref !== cls.name) edges.push([cls.name, ref]);
    }
  }

  const repulsion = 15000;
  const attraction = 0.003;
  const idealLen = 200;
  const damping = 0.88;
  const dt = 0.7;

  for (let iter = 0; iter < iterations; iter++) {
    for (let i = 0; i < classNames.length; i++) {
      for (let j = i + 1; j < classNames.length; j++) {
        const a = positions[classNames[i]];
        const b = positions[classNames[j]];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 1);
        const force = repulsion / (dist * dist);
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        a.vx -= fx;
        a.vy -= fy;
        b.vx += fx;
        b.vy += fy;
      }
    }

    for (const [src, dst] of edges) {
      if (!positions[src] || !positions[dst]) continue;
      const a = positions[src];
      const b = positions[dst];
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 1);
      const force = attraction * (dist - idealLen);
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }

    for (const id of classNames) {
      const n = positions[id];
      n.vx *= damping;
      n.vy *= damping;
      n.x += n.vx * dt;
      n.y += n.vy * dt;
    }
  }
  return positions;
}

// ---------------------------------------------------------------------------
// UML Box SVG component
// ---------------------------------------------------------------------------

function UMLBox({ cls, x, y, highlighted, dimmed, selected, onMouseDown, onClick }) {
  const { width, height } = measureBox(cls);
  const vis = (v) => (v === "public" ? "+" : v === "protected" ? "#" : "-");
  const attrs = cls.attributes || [];
  const meths = cls.methods || [];

  let fillColor = "#ffffff";
  let strokeColor = "#374151";
  let headerBg = "#f3f4f6";

  if (selected) {
    strokeColor = "#2563eb";
    headerBg = "#dbeafe";
    fillColor = "#f0f7ff";
  } else if (highlighted) {
    strokeColor = "#d97706";
    headerBg = "#fef3c7";
    fillColor = "#fffbeb";
  }

  const opacity = dimmed ? 0.15 : 1;
  let rowY = BOX_HEADER_HEIGHT;

  return (
    <g
      transform={`translate(${x - width / 2}, ${y - height / 2})`}
      opacity={opacity}
      style={{ cursor: "pointer" }}
      onMouseDown={onMouseDown}
      onClick={onClick}
    >
      {/* Box background */}
      <rect width={width} height={height} rx={4} fill={fillColor} stroke={strokeColor} strokeWidth={selected ? 2 : 1.5} />
      {/* Header */}
      <rect width={width} height={BOX_HEADER_HEIGHT} rx={4} fill={headerBg} stroke={strokeColor} strokeWidth={selected ? 2 : 1.5} />
      <rect y={BOX_HEADER_HEIGHT - 4} width={width} height={4} fill={headerBg} />
      <text x={width / 2} y={BOX_HEADER_HEIGHT / 2 + 1} textAnchor="middle" dominantBaseline="middle" fontSize={HEADER_FONT_SIZE} fontWeight={700} fontFamily="system-ui, sans-serif" fill="#111827">
        {cls.name}
      </text>

      {/* Attributes section */}
      {attrs.length > 0 && (
        <>
          <line x1={0} y1={rowY} x2={width} y2={rowY} stroke={strokeColor} strokeWidth={0.5} />
          {attrs.map((a, i) => {
            const lineY = rowY + 2 + (i + 0.5) * BOX_ROW_HEIGHT;
            return (
              <text key={`a-${i}`} x={BOX_PADDING} y={lineY} fontSize={FONT_SIZE} fontFamily="monospace" fill="#374151" dominantBaseline="middle">
                {vis(a.visibility)} {a.type_annotation ? `${a.type_annotation} ` : ""}{a.name}
              </text>
            );
          })}
        </>
      )}

      {/* Methods section */}
      {(() => {
        const methStart = rowY + (attrs.length > 0 ? attrs.length * BOX_ROW_HEIGHT + 4 : 0);
        if (meths.length === 0) return null;
        return (
          <>
            <line x1={0} y1={methStart} x2={width} y2={methStart} stroke={strokeColor} strokeWidth={0.5} />
            {meths.map((m, i) => {
              const lineY = methStart + 2 + (i + 0.5) * BOX_ROW_HEIGHT;
              const prefix = m.is_static || m.is_classmethod ? "$" : "";
              const propTag = m.is_property ? " {property}" : "";
              return (
                <text key={`m-${i}`} x={BOX_PADDING} y={lineY} fontSize={FONT_SIZE} fontFamily="monospace" fill="#374151" dominantBaseline="middle">
                  {vis(m.visibility)} {m.name}({(m.params || []).join(", ")}){m.return_annotation ? `: ${m.return_annotation}` : ""}{prefix}{propTag}
                </text>
              );
            })}
          </>
        );
      })()}
    </g>
  );
}

// ---------------------------------------------------------------------------
// Suggestion Panel
// ---------------------------------------------------------------------------

function SuggestionPanel({ suggestions, filters, onFilterChange, selectedSuggestion, onSelectSuggestion, selectedClass, onSelectClass }) {
  const categories = [...new Set(suggestions.map((s) => s.category))].sort();
  const severities = [...new Set(suggestions.map((s) => s.severity))].sort();
  const sources = [...new Set(suggestions.map((s) => s.source))].sort();

  const filtered = suggestions.filter((s) => {
    if (filters.category && s.category !== filters.category) return false;
    if (filters.severity && s.severity !== filters.severity) return false;
    if (filters.source && s.source !== filters.source) return false;
    if (selectedClass && s.class_name !== selectedClass) return false;
    return true;
  });

  return (
    <div style={{ width: 360, borderLeft: "1px solid #e5e7eb", display: "flex", flexDirection: "column", background: "#fff", fontSize: 13, fontFamily: "system-ui, sans-serif" }}>
      {/* Header */}
      <div style={{ padding: "12px 16px", borderBottom: "1px solid #e5e7eb", fontWeight: 700, fontSize: 15, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span>Suggestions ({filtered.length})</span>
        {selectedClass && (
          <button onClick={() => onSelectClass(null)} style={{ fontSize: 11, color: "#6b7280", background: "#f3f4f6", border: "1px solid #d1d5db", borderRadius: 4, padding: "2px 8px", cursor: "pointer" }}>
            Clear class filter
          </button>
        )}
      </div>

      {/* Filters */}
      <div style={{ padding: "8px 16px", borderBottom: "1px solid #f3f4f6", display: "flex", gap: 6, flexWrap: "wrap" }}>
        <select value={filters.severity || ""} onChange={(e) => onFilterChange({ ...filters, severity: e.target.value || null })} style={{ fontSize: 11, padding: "2px 4px", borderRadius: 4, border: "1px solid #d1d5db" }}>
          <option value="">All severities</option>
          {severities.map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
        <select value={filters.source || ""} onChange={(e) => onFilterChange({ ...filters, source: e.target.value || null })} style={{ fontSize: 11, padding: "2px 4px", borderRadius: 4, border: "1px solid #d1d5db" }}>
          <option value="">All sources</option>
          {sources.map((s) => (
            <option key={s} value={s}>{SOURCE_LABELS[s] || s}</option>
          ))}
        </select>
        <select value={filters.category || ""} onChange={(e) => onFilterChange({ ...filters, category: e.target.value || null })} style={{ fontSize: 11, padding: "2px 4px", borderRadius: 4, border: "1px solid #d1d5db" }}>
          <option value="">All categories</option>
          {categories.map((c) => (
            <option key={c} value={c}>{CATEGORY_LABELS[c] || c}</option>
          ))}
        </select>
      </div>

      {/* Suggestion list */}
      <div style={{ flex: 1, overflowY: "auto" }}>
        {filtered.length === 0 && (
          <div style={{ padding: 24, textAlign: "center", color: "#9ca3af" }}>No suggestions match filters.</div>
        )}
        {filtered.map((s, i) => {
          const isSelected = selectedSuggestion === i;
          return (
            <div
              key={i}
              onClick={() => onSelectSuggestion(isSelected ? null : i)}
              style={{
                padding: "10px 16px",
                borderBottom: "1px solid #f3f4f6",
                cursor: "pointer",
                background: isSelected ? SEVERITY_BG[s.severity] : "transparent",
                borderLeft: `3px solid ${SEVERITY_COLORS[s.severity] || "#9ca3af"}`,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                <span style={{ fontWeight: 600, fontSize: 12 }}>{s.title}</span>
                <div style={{ display: "flex", gap: 4 }}>
                  <span style={{ fontSize: 9, padding: "1px 5px", borderRadius: 3, background: SEVERITY_COLORS[s.severity], color: "#fff", fontWeight: 600 }}>{s.severity}</span>
                  <span style={{ fontSize: 9, padding: "1px 5px", borderRadius: 3, background: "#e5e7eb", color: "#374151" }}>{SOURCE_LABELS[s.source] || s.source}</span>
                </div>
              </div>
              <div style={{ color: "#4b5563", fontSize: 11, lineHeight: 1.4 }}>{s.description}</div>
              {isSelected && s.evidence && s.evidence.length > 0 && (
                <div style={{ marginTop: 6, paddingLeft: 8, borderLeft: "2px solid #d1d5db" }}>
                  {s.evidence.map((e, j) => (
                    <div key={j} style={{ fontSize: 10, color: "#6b7280", marginBottom: 2 }}>{e}</div>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

export default function UMLVisualizer({ classes = [], suggestions = [] }) {
  const svgRef = useRef(null);
  const [positions, setPositions] = useState({});
  const [viewBox, setViewBox] = useState({ x: 0, y: 0, w: 1000, h: 700 });
  const [dragging, setDragging] = useState(null);
  const [panning, setPanning] = useState(null);
  const [selectedClass, setSelectedClass] = useState(null);
  const [selectedSuggestion, setSelectedSuggestion] = useState(null);
  const [filters, setFilters] = useState({ category: null, severity: null, source: null });

  // Layout
  useEffect(() => {
    if (!classes.length) return;
    const pos = initPositions(classes, 1000, 700);
    simulateLayout(pos, classes, 300);
    setPositions({ ...pos });
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const cls of classes) {
      const p = pos[cls.name];
      if (!p) continue;
      const { width, height } = measureBox(cls);
      minX = Math.min(minX, p.x - width / 2);
      minY = Math.min(minY, p.y - height / 2);
      maxX = Math.max(maxX, p.x + width / 2);
      maxY = Math.max(maxY, p.y + height / 2);
    }
    const pad = 60;
    setViewBox({ x: minX - pad, y: minY - pad, w: maxX - minX + pad * 2, h: maxY - minY + pad * 2 });
  }, [classes]);

  // Bidirectional linking: which classes are affected by selected suggestion
  const affectedClasses = useMemo(() => {
    if (selectedSuggestion == null) return null;
    const s = suggestions[selectedSuggestion];
    if (!s) return null;
    const names = new Set();
    names.add(s.class_name);
    // For circular deps, both classes are in the title
    if (s.category === "circular_dependency" && s.evidence) {
      for (const e of s.evidence) {
        const match = e.match(/^(\w+) references (\w+)$/);
        if (match) {
          names.add(match[1]);
          names.add(match[2]);
        }
      }
    }
    return names;
  }, [selectedSuggestion, suggestions]);

  // Mouse handlers
  const onNodeMouseDown = useCallback(
    (e, name) => {
      e.stopPropagation();
      setDragging({ name, startX: e.clientX, startY: e.clientY, origX: positions[name].x, origY: positions[name].y });
    },
    [positions]
  );

  const onNodeClick = useCallback(
    (name) => {
      setSelectedClass((prev) => (prev === name ? null : name));
      setSelectedSuggestion(null);
    },
    []
  );

  const onBgDown = useCallback(
    (e) => {
      if (e.target === svgRef.current || e.target.tagName === "svg") {
        setPanning({ startX: e.clientX, startY: e.clientY, origVB: { ...viewBox } });
      }
    },
    [viewBox]
  );

  const onMouseMove = useCallback(
    (e) => {
      if (dragging) {
        const svg = svgRef.current;
        const rect = svg.getBoundingClientRect();
        const scaleX = viewBox.w / rect.width;
        const scaleY = viewBox.h / rect.height;
        const dx = (e.clientX - dragging.startX) * scaleX;
        const dy = (e.clientY - dragging.startY) * scaleY;
        setPositions((prev) => ({
          ...prev,
          [dragging.name]: { ...prev[dragging.name], x: dragging.origX + dx, y: dragging.origY + dy },
        }));
      } else if (panning) {
        const svg = svgRef.current;
        const rect = svg.getBoundingClientRect();
        const scaleX = viewBox.w / rect.width;
        const scaleY = viewBox.h / rect.height;
        const dx = (e.clientX - panning.startX) * scaleX;
        const dy = (e.clientY - panning.startY) * scaleY;
        setViewBox({ ...panning.origVB, x: panning.origVB.x - dx, y: panning.origVB.y - dy });
      }
    },
    [dragging, panning, viewBox]
  );

  const onMouseUp = useCallback(() => {
    setDragging(null);
    setPanning(null);
  }, []);

  const onWheel = useCallback(
    (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.1 : 0.9;
      const svg = svgRef.current;
      const rect = svg.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * viewBox.w + viewBox.x;
      const my = ((e.clientY - rect.top) / rect.height) * viewBox.h + viewBox.y;
      setViewBox({ x: mx - (mx - viewBox.x) * factor, y: my - (my - viewBox.y) * factor, w: viewBox.w * factor, h: viewBox.h * factor });
    },
    [viewBox]
  );

  // Build edges
  const classNameSet = new Set(classes.map((c) => c.name));
  const inheritEdges = [];
  const assocEdges = [];
  for (const cls of classes) {
    for (const base of cls.bases || []) {
      if (classNameSet.has(base)) inheritEdges.push([cls.name, base]);
    }
    for (const ref of cls.referenced_types || []) {
      if (classNameSet.has(ref) && ref !== cls.name) assocEdges.push([cls.name, ref]);
    }
  }

  // Arrow math
  function edgePath(fromName, toName, boxes) {
    const fromPos = positions[fromName];
    const toPos = positions[toName];
    if (!fromPos || !toPos) return null;
    const fromBox = boxes[fromName];
    const toBox = boxes[toName];
    // Simple center-to-center with offset at box edge
    const dx = toPos.x - fromPos.x;
    const dy = toPos.y - fromPos.y;
    const dist = Math.sqrt(dx * dx + dy * dy);
    if (dist === 0) return null;
    const ux = dx / dist;
    const uy = dy / dist;
    // Exit from source box
    const sx = fromPos.x + ux * (fromBox ? fromBox.width / 2 + 2 : 20);
    const sy = fromPos.y + uy * (fromBox ? fromBox.height / 2 + 2 : 20);
    // Enter target box
    const ex = toPos.x - ux * (toBox ? toBox.width / 2 + 2 : 20);
    const ey = toPos.y - uy * (toBox ? toBox.height / 2 + 2 : 20);
    return { sx, sy, ex, ey, ux, uy };
  }

  const boxes = {};
  for (const cls of classes) {
    boxes[cls.name] = measureBox(cls);
  }

  if (!classes.length) {
    return (
      <div style={{ padding: 32, textAlign: "center", color: "#888", fontFamily: "system-ui" }}>
        No class data. Run <code>python umlgraph.py generate ./project uml.mmd</code> to get started.
      </div>
    );
  }

  return (
    <div style={{ display: "flex", height: "100%", minHeight: 600 }}>
      {/* Diagram area */}
      <div style={{ flex: 1, position: "relative" }}>
        <svg
          ref={svgRef}
          viewBox={`${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`}
          style={{ width: "100%", height: "100%", background: "#fafafa", cursor: panning ? "grabbing" : "grab" }}
          onMouseDown={onBgDown}
          onMouseMove={onMouseMove}
          onMouseUp={onMouseUp}
          onMouseLeave={onMouseUp}
          onWheel={onWheel}
        >
          {/* Inheritance edges (hollow triangle arrowhead) */}
          {inheritEdges.map(([child, parent]) => {
            const path = edgePath(child, parent, boxes);
            if (!path) return null;
            const dimmed = affectedClasses && !affectedClasses.has(child) && !affectedClasses.has(parent);
            const { sx, sy, ex, ey, ux, uy } = path;
            const ax1 = ex + ux * ARROW_SIZE - uy * ARROW_SIZE * 0.5;
            const ay1 = ey + uy * ARROW_SIZE + ux * ARROW_SIZE * 0.5;
            const ax2 = ex + ux * ARROW_SIZE + uy * ARROW_SIZE * 0.5;
            const ay2 = ey + uy * ARROW_SIZE - ux * ARROW_SIZE * 0.5;
            return (
              <g key={`inh-${child}-${parent}`} opacity={dimmed ? 0.1 : 1}>
                <line x1={sx} y1={sy} x2={ex} y2={ey} stroke="#374151" strokeWidth={1.5} />
                <polygon points={`${ex},${ey} ${ax1},${ay1} ${ax2},${ay2}`} fill="#fff" stroke="#374151" strokeWidth={1.5} />
              </g>
            );
          })}

          {/* Association edges (filled arrow) */}
          {assocEdges.map(([from, to]) => {
            const path = edgePath(from, to, boxes);
            if (!path) return null;
            const dimmed = affectedClasses && !affectedClasses.has(from) && !affectedClasses.has(to);
            const { sx, sy, ex, ey, ux, uy } = path;
            const ax1 = ex + ux * ARROW_SIZE * 0.7 - uy * ARROW_SIZE * 0.35;
            const ay1 = ey + uy * ARROW_SIZE * 0.7 + ux * ARROW_SIZE * 0.35;
            const ax2 = ex + ux * ARROW_SIZE * 0.7 + uy * ARROW_SIZE * 0.35;
            const ay2 = ey + uy * ARROW_SIZE * 0.7 - ux * ARROW_SIZE * 0.35;
            return (
              <g key={`assoc-${from}-${to}`} opacity={dimmed ? 0.1 : 1}>
                <line x1={sx} y1={sy} x2={ex} y2={ey} stroke="#6b7280" strokeWidth={1} strokeDasharray="4 3" />
                <polygon points={`${ex},${ey} ${ax1},${ay1} ${ax2},${ay2}`} fill="#6b7280" />
              </g>
            );
          })}

          {/* Class boxes */}
          {classes.map((cls) => {
            const pos = positions[cls.name];
            if (!pos) return null;
            const isAffected = affectedClasses ? affectedClasses.has(cls.name) : false;
            const isDimmed = affectedClasses ? !isAffected : false;
            const isSelected = selectedClass === cls.name;
            return (
              <UMLBox
                key={cls.name}
                cls={cls}
                x={pos.x}
                y={pos.y}
                highlighted={isAffected}
                dimmed={isDimmed}
                selected={isSelected}
                onMouseDown={(e) => onNodeMouseDown(e, cls.name)}
                onClick={() => onNodeClick(cls.name)}
              />
            );
          })}
        </svg>
      </div>

      {/* Suggestion panel */}
      {suggestions.length > 0 && (
        <SuggestionPanel
          suggestions={suggestions}
          filters={filters}
          onFilterChange={setFilters}
          selectedSuggestion={selectedSuggestion}
          onSelectSuggestion={setSelectedSuggestion}
          selectedClass={selectedClass}
          onSelectClass={setSelectedClass}
        />
      )}
    </div>
  );
}
