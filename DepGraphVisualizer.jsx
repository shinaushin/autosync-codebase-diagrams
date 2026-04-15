import React, { useState, useEffect, useRef, useCallback } from "react";

/**
 * DepGraphVisualizer - Interactive force-directed dependency graph.
 *
 * Props:
 *   graphData: { modules: string[], edges: [string, string][] }
 *
 * Features:
 *   - Force-directed layout computed in-browser
 *   - Draggable nodes with manual position adjustment
 *   - Hover highlights direct dependencies
 *   - Zoom and pan via mouse wheel / drag on background
 *   - Inline SVG rendering (no diagram library dependency)
 */

// ---------------------------------------------------------------------------
// Layout engine (simple force-directed)
// ---------------------------------------------------------------------------

function initPositions(modules, width, height) {
  const positions = {};
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.35;
  modules.forEach((mod, i) => {
    const angle = (2 * Math.PI * i) / modules.length;
    positions[mod] = {
      x: cx + radius * Math.cos(angle),
      y: cy + radius * Math.sin(angle),
      vx: 0,
      vy: 0,
    };
  });
  return positions;
}

function simulate(positions, edges, iterations = 200) {
  const nodes = Object.keys(positions);
  const k = 120; // ideal spring length
  const repulsion = 8000;
  const attraction = 0.005;
  const damping = 0.9;
  const dt = 0.8;

  for (let iter = 0; iter < iterations; iter++) {
    // Repulsive forces between all pairs
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = positions[nodes[i]];
        const b = positions[nodes[j]];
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

    // Attractive forces along edges
    for (const [src, dst] of edges) {
      if (!positions[src] || !positions[dst]) continue;
      const a = positions[src];
      const b = positions[dst];
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 1);
      const force = attraction * (dist - k);
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }

    // Update positions
    for (const id of nodes) {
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
// Component
// ---------------------------------------------------------------------------

const NODE_RADIUS = 8;
const FONT_SIZE = 11;
const ARROW_SIZE = 6;

export default function DepGraphVisualizer({ graphData }) {
  const svgRef = useRef(null);
  const [positions, setPositions] = useState({});
  const [hoveredNode, setHoveredNode] = useState(null);
  const [dragging, setDragging] = useState(null);
  const [viewBox, setViewBox] = useState({ x: 0, y: 0, w: 900, h: 600 });
  const [panning, setPanning] = useState(null);

  const modules = graphData?.modules || [];
  const edges = graphData?.edges || [];

  // Run layout on data change
  useEffect(() => {
    if (!modules.length) return;
    const width = 900;
    const height = 600;
    const pos = initPositions(modules, width, height);
    simulate(pos, edges, 300);
    setPositions({ ...pos });
    // Fit viewbox
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of Object.values(pos)) {
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x);
      maxY = Math.max(maxY, p.y);
    }
    const pad = 80;
    setViewBox({
      x: minX - pad,
      y: minY - pad,
      w: maxX - minX + pad * 2,
      h: maxY - minY + pad * 2,
    });
  }, [graphData]);

  // Drag handling
  const onMouseDown = useCallback(
    (e, mod) => {
      e.stopPropagation();
      setDragging({ mod, startX: e.clientX, startY: e.clientY, origX: positions[mod].x, origY: positions[mod].y });
    },
    [positions]
  );

  const onBackgroundDown = useCallback(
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
          [dragging.mod]: {
            ...prev[dragging.mod],
            x: dragging.origX + dx,
            y: dragging.origY + dy,
          },
        }));
      } else if (panning) {
        const svg = svgRef.current;
        const rect = svg.getBoundingClientRect();
        const scaleX = viewBox.w / rect.width;
        const scaleY = viewBox.h / rect.height;
        const dx = (e.clientX - panning.startX) * scaleX;
        const dy = (e.clientY - panning.startY) * scaleY;
        setViewBox({
          ...panning.origVB,
          x: panning.origVB.x - dx,
          y: panning.origVB.y - dy,
        });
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
      const newW = viewBox.w * factor;
      const newH = viewBox.h * factor;
      setViewBox({
        x: mx - (mx - viewBox.x) * factor,
        y: my - (my - viewBox.y) * factor,
        w: newW,
        h: newH,
      });
    },
    [viewBox]
  );

  // Highlight logic
  const highlightedEdges = new Set();
  const highlightedNodes = new Set();
  if (hoveredNode) {
    highlightedNodes.add(hoveredNode);
    for (const [src, dst] of edges) {
      if (src === hoveredNode || dst === hoveredNode) {
        highlightedEdges.add(`${src}->${dst}`);
        highlightedNodes.add(src);
        highlightedNodes.add(dst);
      }
    }
  }

  // Arrow endpoint calculation
  function arrowPoints(x1, y1, x2, y2) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const dist = Math.sqrt(dx * dx + dy * dy);
    if (dist === 0) return { ex: x2, ey: y2, ax1: x2, ay1: y2, ax2: x2, ay2: y2 };
    const ux = dx / dist;
    const uy = dy / dist;
    // Pull back to node edge
    const ex = x2 - ux * (NODE_RADIUS + 2);
    const ey = y2 - uy * (NODE_RADIUS + 2);
    // Arrowhead
    const ax1 = ex - ux * ARROW_SIZE - uy * ARROW_SIZE * 0.5;
    const ay1 = ey - uy * ARROW_SIZE + ux * ARROW_SIZE * 0.5;
    const ax2 = ex - ux * ARROW_SIZE + uy * ARROW_SIZE * 0.5;
    const ay2 = ey - uy * ARROW_SIZE - ux * ARROW_SIZE * 0.5;
    const sx = x1 + ux * (NODE_RADIUS + 2);
    const sy = y1 + uy * (NODE_RADIUS + 2);
    return { sx, sy, ex, ey, ax1, ay1, ax2, ay2 };
  }

  if (!modules.length) {
    return (
      <div style={{ padding: 32, textAlign: "center", color: "#888" }}>
        No dependency data. Run <code>python depgraph.py scan ./project</code> and pass the result.
      </div>
    );
  }

  return (
    <svg
      ref={svgRef}
      viewBox={`${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`}
      style={{ width: "100%", height: "100%", minHeight: 500, background: "#fafafa", cursor: panning ? "grabbing" : "grab" }}
      onMouseDown={onBackgroundDown}
      onMouseMove={onMouseMove}
      onMouseUp={onMouseUp}
      onMouseLeave={onMouseUp}
      onWheel={onWheel}
    >
      {/* Edges */}
      {edges.map(([src, dst]) => {
        const a = positions[src];
        const b = positions[dst];
        if (!a || !b) return null;
        const key = `${src}->${dst}`;
        const highlighted = highlightedEdges.has(key);
        const dimmed = hoveredNode && !highlighted;
        const { sx, sy, ex, ey, ax1, ay1, ax2, ay2 } = arrowPoints(a.x, a.y, b.x, b.y);
        return (
          <g key={key} opacity={dimmed ? 0.15 : 1}>
            <line x1={sx} y1={sy} x2={ex} y2={ey} stroke={highlighted ? "#2563eb" : "#999"} strokeWidth={highlighted ? 2 : 1} />
            <polygon points={`${ex},${ey} ${ax1},${ay1} ${ax2},${ay2}`} fill={highlighted ? "#2563eb" : "#999"} />
          </g>
        );
      })}

      {/* Nodes */}
      {modules.map((mod) => {
        const pos = positions[mod];
        if (!pos) return null;
        const highlighted = highlightedNodes.has(mod);
        const dimmed = hoveredNode && !highlighted;
        return (
          <g
            key={mod}
            opacity={dimmed ? 0.2 : 1}
            style={{ cursor: "pointer" }}
            onMouseDown={(e) => onMouseDown(e, mod)}
            onMouseEnter={() => setHoveredNode(mod)}
            onMouseLeave={() => setHoveredNode(null)}
          >
            <circle cx={pos.x} cy={pos.y} r={NODE_RADIUS} fill={highlighted ? "#2563eb" : "#4b5563"} stroke="#fff" strokeWidth={2} />
            <text x={pos.x} y={pos.y - NODE_RADIUS - 4} textAnchor="middle" fontSize={FONT_SIZE} fill={highlighted ? "#1e40af" : "#374151"} fontFamily="system-ui, sans-serif" fontWeight={highlighted ? 600 : 400}>
              {mod}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
