/**
 * GraphScholar AI — High-FPS Interactive HTML5 Canvas Force-Directed Graph Engine
 * Zero external CDN dependencies; supports HiDPI rendering, smooth pan/zoom,
 * node dragging, hover spotlighting, subgraph query highlighting, 4 layouts
 * (force, concentric, cluster, timeline), and PNG snapshot export.
 */

class KnowledgeGraphCanvas {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.nodes = [];
    this.edges = [];
    this.nodeMap = new Map();

    // Camera transform (world -> screen)
    this.camera = { x: 0, y: 0, zoom: 0.88 };
    this.targetCamera = null;

    // Interaction state
    this.hoveredNode = null;
    this.selectedNode = null;
    this.draggedNode = null;
    this.isPanning = false;
    this.panStart = { x: 0, y: 0 };
    this.pointerDownPos = { x: 0, y: 0 };

    // Highlight / Ego filtering state
    this.highlightNodes = new Set();
    this.highlightEdges = new Set();

    // Layout & rendering options
    this.layoutMode = 'force'; // 'force' | 'concentric' | 'cluster' | 'timeline'
    this.physicsRunning = true;
    this.showLabels = true;
    this.alpha = 1.0;

    this._bindEvents();
    this.resize();
    this._startLoop();
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    this.width = rect.width || window.innerWidth;
    this.height = rect.height || window.innerHeight;
    this.canvas.width = Math.floor(this.width * dpr);
    this.canvas.height = Math.floor(this.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  setData(rawNodes, rawEdges) {
    // Preserve previous positions where possible for smooth live updates
    const prevPos = new Map();
    for (const n of this.nodes) {
      prevPos.set(n.id, { x: n.x, y: n.y });
    }

    this.nodes = rawNodes.map((n, idx) => {
      const old = prevPos.get(n.id);
      const angle = (idx / Math.max(rawNodes.length, 1)) * Math.PI * 2;
      const spread = n.type === 'Paper' ? 210 : 340;
      const radius = this._computeRadius(n);
      return {
        ...n,
        x: old ? old.x : Math.cos(angle) * spread + (Math.random() - 0.5) * 80,
        y: old ? old.y : Math.sin(angle) * spread + (Math.random() - 0.5) * 80,
        vx: 0,
        vy: 0,
        radius,
      };
    });

    this.nodeMap = new Map(this.nodes.map((n) => [n.id, n]));
    this.edges = rawEdges
      .filter((e) => this.nodeMap.has(e.source) && this.nodeMap.has(e.target))
      .map((e) => ({
        ...e,
        sourceNode: this.nodeMap.get(e.source),
        targetNode: this.nodeMap.get(e.target),
      }));

    if (this.layoutMode !== 'force') {
      this._applyDeterministicLayout(this.layoutMode);
    } else {
      this.alpha = 1.0;
    }
  }

  _computeRadius(node) {
    if (node.type === 'Paper') {
      const prBoost = Math.min((node.pagerank || 0.005) * 320, 10);
      return 11 + prBoost;
    }
    if (node.type === 'Concept' || node.type === 'Method') {
      return 8.5 + Math.min((node.degree || 1) * 0.55, 7);
    }
    if (node.type === 'Dataset') {
      return 8 + Math.min((node.degree || 1) * 0.5, 6);
    }
    // Author
    return 6.2 + Math.min((node.degree || 1) * 0.45, 4);
  }

  setLayout(mode) {
    this.layoutMode = mode;
    if (mode === 'force') {
      this.physicsRunning = true;
      this.alpha = 1.0;
    } else {
      this._applyDeterministicLayout(mode);
      this.fitToNodes(this.nodes);
    }
  }

  _applyDeterministicLayout(mode) {
    const groups = {
      Paper: [],
      Method: [],
      Concept: [],
      Dataset: [],
      Author: [],
    };
    for (const n of this.nodes) {
      (groups[n.type] || groups.Concept).push(n);
    }

    if (mode === 'concentric') {
      const rings = [
        { list: groups.Concept, r: 150 },
        { list: groups.Method, r: 290 },
        { list: groups.Paper, r: 460 },
        { list: groups.Dataset, r: 610 },
        { list: groups.Author, r: 750 },
      ];
      for (const ring of rings) {
        const len = Math.max(ring.list.length, 1);
        ring.list.forEach((n, i) => {
          const a = (i / len) * Math.PI * 2 - Math.PI / 2;
          n.x = Math.cos(a) * ring.r;
          n.y = Math.sin(a) * ring.r;
          n.vx = 0;
          n.vy = 0;
        });
      }
    } else if (mode === 'cluster') {
      const centers = {
        Paper: { x: 0, y: 0 },
        Method: { x: -460, y: -220 },
        Concept: { x: 460, y: -220 },
        Dataset: { x: -420, y: 310 },
        Author: { x: 440, y: 310 },
      };
      for (const [type, list] of Object.entries(groups)) {
        const c = centers[type] || { x: 0, y: 0 };
        const cols = Math.max(1, Math.ceil(Math.sqrt(list.length)));
        const spacing = type === 'Paper' ? 76 : 56;
        list.forEach((n, idx) => {
          const row = Math.floor(idx / cols);
          const col = idx % cols;
          n.x = c.x + (col - cols / 2) * spacing;
          n.y = c.y + (row - Math.ceil(list.length / cols) / 2) * spacing;
          n.vx = 0;
          n.vy = 0;
        });
      }
    } else if (mode === 'timeline') {
      const papers = groups.Paper.slice().sort((a, b) => (a.year || 2020) - (b.year || 2020));
      const years = [...new Set(papers.map((p) => p.year || 2020))].sort((a, b) => a - b);
      const minY = years[0] || 2013;
      const maxY = years[years.length - 1] || 2025;
      const span = Math.max(1, maxY - minY);
      const byYearCount = new Map();

      papers.forEach((p) => {
        const yr = p.year || 2020;
        const slot = byYearCount.get(yr) || 0;
        byYearCount.set(yr, slot + 1);
        const normX = ((yr - minY) / span) * 1100 - 550;
        const offsetY = (slot - 2.2) * 84;
        p.x = normX;
        p.y = offsetY;
      });

      // Place non-paper nodes cleanly above/below average of their connected papers
      const others = this.nodes.filter((n) => n.type !== 'Paper');
      others.forEach((n, idx) => {
        let sumX = 0;
        let count = 0;
        for (const e of this.edges) {
          if (e.source === n.id && e.targetNode.type === 'Paper') {
            sumX += e.targetNode.x;
            count++;
          } else if (e.target === n.id && e.sourceNode.type === 'Paper') {
            sumX += e.sourceNode.x;
            count++;
          }
        }
        n.x = count > 0 ? sumX / count + ((idx % 5) - 2) * 28 : ((idx % 12) - 6) * 90;
        const band = n.type === 'Method' ? -330 : n.type === 'Concept' ? -430 : n.type === 'Dataset' ? 330 : 440;
        n.y = band + ((idx % 3) - 1) * 38;
      });
    }
  }

  setHighlight(nodeIds = [], edgeIds = []) {
    this.highlightNodes = new Set(nodeIds);
    this.highlightEdges = new Set(edgeIds);
    if (nodeIds.length > 0) {
      const subset = this.nodes.filter((n) => this.highlightNodes.has(n.id));
      if (subset.length > 0) {
        this.fitToNodes(subset);
      }
    }
  }

  clearHighlight() {
    this.highlightNodes.clear();
    this.highlightEdges.clear();
  }

  focusNode(nodeId) {
    const node = this.nodeMap.get(nodeId);
    if (!node) return;
    this.selectedNode = node;
    this.targetCamera = {
      x: -node.x * 1.15,
      y: -node.y * 1.15,
      zoom: 1.15,
    };
  }

  fitToNodes(nodeList = this.nodes) {
    if (!nodeList || nodeList.length === 0) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of nodeList) {
      if (n.x < minX) minX = n.x;
      if (n.x > maxX) maxX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.y > maxY) maxY = n.y;
    }
    const bw = Math.max(maxX - minX + 180, 260);
    const bh = Math.max(maxY - minY + 220, 260);
    const zoom = Math.min(Math.max(Math.min((this.width * 0.72) / bw, (this.height * 0.7) / bh), 0.28), 1.6);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    this.targetCamera = {
      x: -cx * zoom,
      y: -cy * zoom + 24,
      zoom,
    };
  }

  zoomBy(factor) {
    const nextZoom = Math.min(Math.max(this.camera.zoom * factor, 0.2), 3.2);
    const ratio = nextZoom / this.camera.zoom;
    this.camera.x *= ratio;
    this.camera.y *= ratio;
    this.camera.zoom = nextZoom;
    this.targetCamera = null;
  }

  togglePhysics() {
    this.physicsRunning = !this.physicsRunning;
    if (this.physicsRunning && this.layoutMode === 'force') {
      this.alpha = Math.max(this.alpha, 0.45);
    }
    return this.physicsRunning;
  }

  exportPNG() {
    const link = document.createElement('a');
    link.download = 'graphscholar-knowledge-graph.png';
    link.href = this.canvas.toDataURL('image/png');
    link.click();
  }

  // ------------------------------------------------------------------
  // Coordinate Transforms & Hit Testing
  // ------------------------------------------------------------------

  screenToWorld(sx, sy) {
    return {
      x: (sx - this.width / 2 - this.camera.x) / this.camera.zoom,
      y: (sy - this.height / 2 - this.camera.y) / this.camera.zoom,
    };
  }

  findNodeAt(sx, sy) {
    const w = this.screenToWorld(sx, sy);
    for (let i = this.nodes.length - 1; i >= 0; i--) {
      const n = this.nodes[i];
      const dx = w.x - n.x;
      const dy = w.y - n.y;
      const hitR = n.radius + 5 / this.camera.zoom;
      if (dx * dx + dy * dy <= hitR * hitR) {
        return n;
      }
    }
    return null;
  }

  // ------------------------------------------------------------------
  // Physics Simulation Step
  // ------------------------------------------------------------------

  _stepPhysics() {
    if (!this.physicsRunning || this.layoutMode !== 'force' || this.alpha < 0.004) return;
    const nodes = this.nodes;
    const nLen = nodes.length;
    if (nLen === 0) return;

    const repulsion = 2100;
    const gravity = 0.022;
    const damping = 0.84;

    // Pairwise repulsion
    for (let i = 0; i < nLen; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nLen; j++) {
        const b = nodes[j];
        let dx = a.x - b.x;
        let dy = a.y - b.y;
        let distSq = dx * dx + dy * dy + 16;
        const minDist = a.radius + b.radius + 26;
        if (distSq > 260000) continue;
        let force = (repulsion * this.alpha) / distSq;
        if (distSq < minDist * minDist) {
          force *= 2.2;
        }
        const dist = Math.sqrt(distSq);
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        a.vx += fx;
        a.vy += fy;
        b.vx -= fx;
        b.vy -= fy;
      }
    }

    // Spring attraction along edges
    for (const e of this.edges) {
      const a = e.sourceNode;
      const b = e.targetNode;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const ideal = e.type === 'CITES' ? 145 : e.type === 'SIMILAR_TO' ? 130 : e.type === 'AUTHORED' ? 95 : 120;
      const k = (e.type === 'SIMILAR_TO' ? 0.015 : 0.024) * this.alpha;
      const force = (dist - ideal) * k;
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }

    // Centering gravity + integration
    for (const n of nodes) {
      if (n === this.draggedNode) continue;
      n.vx += -n.x * gravity * this.alpha;
      n.vy += -n.y * gravity * this.alpha;
      n.vx *= damping;
      n.vy *= damping;
      n.x += Math.max(-18, Math.min(18, n.vx));
      n.y += Math.max(-18, Math.min(18, n.vy));
    }

    this.alpha *= 0.992;
  }

  // ------------------------------------------------------------------
  // Render Loop
  // ------------------------------------------------------------------

  _startLoop() {
    const tick = () => {
      this._stepPhysics();
      this._interpolateCamera();
      this._render();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  _interpolateCamera() {
    if (!this.targetCamera) return;
    const ease = 0.14;
    this.camera.x += (this.targetCamera.x - this.camera.x) * ease;
    this.camera.y += (this.targetCamera.y - this.camera.y) * ease;
    this.camera.zoom += (this.targetCamera.zoom - this.camera.zoom) * ease;
    if (
      Math.abs(this.targetCamera.x - this.camera.x) < 0.6 &&
      Math.abs(this.targetCamera.y - this.camera.y) < 0.6 &&
      Math.abs(this.targetCamera.zoom - this.camera.zoom) < 0.004
    ) {
      this.targetCamera = null;
    }
  }

  _render() {
    const ctx = this.ctx;
    const isLight = document.documentElement.getAttribute('data-theme') === 'light';
    ctx.clearRect(0, 0, this.width, this.height);

    // Subtle background dot grid
    this._drawGrid(ctx, isLight);

    ctx.save();
    ctx.translate(this.width / 2 + this.camera.x, this.height / 2 + this.camera.y);
    ctx.scale(this.camera.zoom, this.camera.zoom);

    const hasHighlight = this.highlightNodes.size > 0;
    const hoverFocus = this.hoveredNode ? this._getNeighborSet(this.hoveredNode.id) : null;

    // 1. Draw Edges
    for (const e of this.edges) {
      const a = e.sourceNode;
      const b = e.targetNode;
      const isQueryEdge = hasHighlight && (
        this.highlightEdges.has(e.id) ||
        (this.highlightNodes.has(a.id) && this.highlightNodes.has(b.id))
      );
      const isHoverEdge = hoverFocus && (a.id === this.hoveredNode.id || b.id === this.hoveredNode.id);

      let alpha = isLight ? 0.22 : 0.2;
      let width = 1.0;

      if (hasHighlight) {
        alpha = isQueryEdge ? 0.85 : 0.04;
        width = isQueryEdge ? 2.1 : 0.7;
      } else if (hoverFocus) {
        alpha = isHoverEdge ? 0.88 : 0.05;
        width = isHoverEdge ? 2.0 : 0.7;
      } else if (e.type === 'CITES') {
        alpha = isLight ? 0.38 : 0.34;
        width = 1.35;
      }

      ctx.beginPath();
      if (e.type === 'SIMILAR_TO') {
        ctx.setLineDash([4, 4]);
      } else {
        ctx.setLineDash([]);
      }
      ctx.strokeStyle = this._hexWithAlpha(e.color || '#94a3b8', alpha);
      ctx.lineWidth = width;
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();

      // Draw crisp directional arrowhead for highlighted or hovered directed edges
      if ((isQueryEdge || isHoverEdge) && e.type !== 'SIMILAR_TO') {
        this._drawArrowhead(ctx, a, b, e.color || '#94a3b8', alpha);
      }
    }
    ctx.setLineDash([]);

    // 2. Draw Nodes
    for (const n of this.nodes) {
      const isSelected = this.selectedNode && this.selectedNode.id === n.id;
      const isHovered = this.hoveredNode && this.hoveredNode.id === n.id;
      const isQueryHit = this.highlightNodes.has(n.id);

      let dimmed = false;
      if (hasHighlight && !isQueryHit) dimmed = true;
      else if (!hasHighlight && hoverFocus && !hoverFocus.has(n.id)) dimmed = true;

      const nodeAlpha = dimmed ? 0.14 : 1.0;

      // Halo glow for highlighted/selected/hovered nodes
      if ((isSelected || isHovered || isQueryHit) && !dimmed) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.radius + 7, 0, Math.PI * 2);
        ctx.fillStyle = this._hexWithAlpha(n.color, isSelected ? 0.36 : 0.24);
        ctx.fill();
      }

      // Main circle
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
      ctx.fillStyle = this._hexWithAlpha(n.color, nodeAlpha);
      ctx.fill();

      // Crisp border ring
      ctx.lineWidth = isSelected || isHovered ? 2.4 : 1.2;
      ctx.strokeStyle = isSelected
        ? '#ffffff'
        : this._hexWithAlpha(isLight ? '#ffffff' : '#0f172a', dimmed ? 0.2 : 0.85);
      ctx.stroke();

      // 3. Smart Non-Cluttering Labels
      const shouldShowLabel =
        this.showLabels &&
        !dimmed &&
        (isSelected ||
          isHovered ||
          isQueryHit ||
          (this.camera.zoom > 0.72 && n.type !== 'Author') ||
          this.camera.zoom > 1.18 ||
          (n.type === 'Paper' && n.radius > 14));

      if (shouldShowLabel) {
        const text = n.short_label || n.label;
        const fontSize = isSelected || isHovered ? 12 : n.type === 'Paper' ? 11 : 10;
        ctx.font = `${isSelected || isHovered ? 700 : 500} ${fontSize}px Inter, system-ui, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';

        const ty = n.y + n.radius + 4;
        const tw = ctx.measureText(text).width;

        // Pill backdrop behind label for effortless legibility
        ctx.fillStyle = isLight ? 'rgba(255,255,255,0.82)' : 'rgba(11,15,25,0.78)';
        ctx.beginPath();
        ctx.roundRect(n.x - tw / 2 - 4, ty - 1, tw + 8, fontSize + 4, 4);
        ctx.fill();

        ctx.fillStyle = isLight ? '#0f172a' : '#f1f5f9';
        ctx.fillText(text, n.x, ty + 1);
      }
    }

    ctx.restore();
  }

  _drawGrid(ctx, isLight) {
    const spacing = 42 * this.camera.zoom;
    if (spacing < 14) return;
    ctx.fillStyle = isLight ? 'rgba(15, 23, 42, 0.06)' : 'rgba(148, 163, 184, 0.08)';
    const offX = ((this.width / 2 + this.camera.x) % spacing + spacing) % spacing;
    const offY = ((this.height / 2 + this.camera.y) % spacing + spacing) % spacing;
    for (let x = offX; x < this.width; x += spacing) {
      for (let y = offY; y < this.height; y += spacing) {
        ctx.fillRect(x, y, 1.5, 1.5);
      }
    }
  }

  _drawArrowhead(ctx, a, b, color, alpha) {
    const angle = Math.atan2(b.y - a.y, b.x - a.x);
    const tipX = b.x - Math.cos(angle) * (b.radius + 4);
    const tipY = b.y - Math.sin(angle) * (b.radius + 4);
    const size = 6;
    ctx.beginPath();
    ctx.fillStyle = this._hexWithAlpha(color, alpha);
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(tipX - size * Math.cos(angle - 0.45), tipY - size * Math.sin(angle - 0.45));
    ctx.lineTo(tipX - size * Math.cos(angle + 0.45), tipY - size * Math.sin(angle + 0.45));
    ctx.closePath();
    ctx.fill();
  }

  _getNeighborSet(nodeId) {
    const set = new Set([nodeId]);
    for (const e of this.edges) {
      if (e.source === nodeId) set.add(e.target);
      else if (e.target === nodeId) set.add(e.source);
    }
    return set;
  }

  _hexWithAlpha(hex, alpha) {
    const clean = (hex || '#94a3b8').replace('#', '');
    const r = parseInt(clean.substring(0, 2), 16) || 148;
    const g = parseInt(clean.substring(2, 4), 16) || 163;
    const b = parseInt(clean.substring(4, 6), 16) || 184;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  // ------------------------------------------------------------------
  // Pointer & Wheel Event Handling
  // ------------------------------------------------------------------

  _bindEvents() {
    window.addEventListener('resize', () => this.resize());

    this.canvas.addEventListener('mousedown', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      this.pointerDownPos = { x: sx, y: sy };
      this.targetCamera = null;

      const hit = this.findNodeAt(sx, sy);
      if (hit) {
        this.draggedNode = hit;
        this.alpha = Math.max(this.alpha, 0.25);
      } else {
        this.isPanning = true;
        this.panStart = { x: sx - this.camera.x, y: sy - this.camera.y };
      }
    });

    window.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;

      if (this.draggedNode) {
        const w = this.screenToWorld(sx, sy);
        this.draggedNode.x = w.x;
        this.draggedNode.y = w.y;
        this.draggedNode.vx = 0;
        this.draggedNode.vy = 0;
        return;
      }

      if (this.isPanning) {
        this.camera.x = sx - this.panStart.x;
        this.camera.y = sy - this.panStart.y;
        return;
      }

      const hit = this.findNodeAt(sx, sy);
      if (hit !== this.hoveredNode) {
        this.hoveredNode = hit;
        this.canvas.style.cursor = hit ? 'pointer' : 'grab';
        if (this.callbacks.onHover) {
          this.callbacks.onHover(hit, e.clientX, e.clientY);
        }
      } else if (hit && this.callbacks.onHover) {
        this.callbacks.onHover(hit, e.clientX, e.clientY);
      }
    });

    window.addEventListener('mouseup', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const moved = Math.hypot(sx - this.pointerDownPos.x, sy - this.pointerDownPos.y);

      if (this.draggedNode && moved < 6) {
        this.selectedNode = this.draggedNode;
        if (this.callbacks.onSelect) {
          this.callbacks.onSelect(this.draggedNode);
        }
      } else if (this.isPanning && moved < 5) {
        this.selectedNode = null;
        if (this.callbacks.onBackgroundClick) {
          this.callbacks.onBackgroundClick();
        }
      }
      this.draggedNode = null;
      this.isPanning = false;
    });

    this.canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        this.targetCamera = null;
        const rect = this.canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const before = this.screenToWorld(sx, sy);

        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        this.camera.zoom = Math.min(Math.max(this.camera.zoom * factor, 0.2), 3.2);

        const after = this.screenToWorld(sx, sy);
        this.camera.x += (after.x - before.x) * this.camera.zoom;
        this.camera.y += (after.y - before.y) * this.camera.zoom;
      },
      { passive: false }
    );
  }
}

window.KnowledgeGraphCanvas = KnowledgeGraphCanvas;
