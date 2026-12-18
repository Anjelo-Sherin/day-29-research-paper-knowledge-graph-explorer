/**
 * GraphScholar AI — Application Controller
 * Connects the redesigned interactive UI, HTML5 Canvas Graph Engine,
 * NL-to-Cypher Studio, Path Finder, Live OpenAlex Ingestor, and Analytics.
 */

const ENTITY_COLORS = {
  Paper: '#6366f1',
  Author: '#10b981',
  Method: '#ec4899',
  Concept: '#f59e0b',
  Dataset: '#06b6d4',
};

const RELATION_COLORS = {
  USES: '#ec4899',
  ADDRESSES: '#f59e0b',
  EVALUATED_ON: '#06b6d4',
  CITES: '#818cf8',
  SIMILAR_TO: '#a78bfa',
  AUTHORED: '#10b981',
};

const state = {
  graphData: { nodes: [], edges: [], stats: {} },
  allNodesForSelect: [],
  activeEntities: new Set(['Paper', 'Method', 'Concept', 'Dataset']), // Core Research preset by default for ultra-clean first view!
  activeRelations: new Set(['USES', 'ADDRESSES', 'EVALUATED_ON', 'CITES', 'SIMILAR_TO']),
  similarityThreshold: 0.22,
  queryMode: 'nl', // 'nl' | 'cypher'
  lastCypher: '',
  lastQueryResult: null,
  selectedNodeId: null,
  schemaInfo: null,
  cypherExportText: '',
};

let graphCanvas = null;

// ---------------------------------------------------------------------------
// Utility Helpers
// ---------------------------------------------------------------------------

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.remove('show'), 2800);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  const ct = res.headers.get('content-type') || '';
  return ct.includes('application/json') ? res.json() : res.text();
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', async () => {
  initCanvas();
  bindNavigation();
  bindExplorerControls();
  bindPathFinder();
  bindIngestControls();
  bindConnectionsModal();

  await Promise.all([loadSchema(), loadFullNodeIndex(), refreshGraph(), loadHealth()]);
  renderFilterControls();
  setTimeout(() => graphCanvas.fitToNodes(), 450);
});

function initCanvas() {
  const canvasEl = document.getElementById('graph-canvas');
  const tooltipEl = document.getElementById('canvas-tooltip');

  graphCanvas = new KnowledgeGraphCanvas(canvasEl, {
    onSelect: (node) => openNodeInspector(node.id),
    onBackgroundClick: () => closeNodeInspector(),
    onHover: (node, clientX, clientY) => {
      if (!node) {
        tooltipEl.style.display = 'none';
        return;
      }
      const extra =
        node.type === 'Paper'
          ? `<div style="color:var(--text-secondary); margin-top:2px;">${node.year || ''} · ${escHtml(node.venue || '')} · ${(node.citations_count || 0).toLocaleString()} citations</div>`
          : `<div style="color:var(--text-secondary); margin-top:2px;">Connected to ${node.degree || 0} graph nodes</div>`;
      tooltipEl.innerHTML = `
        <div style="display:flex; align-items:center; gap:6px; margin-bottom:2px;">
          <span class="dot" style="background:${node.color}"></span>
          <strong style="font-size:11px; text-transform:uppercase; color:var(--text-secondary);">${escHtml(node.type)}</strong>
        </div>
        <div style="font-weight:700; line-height:1.3;">${escHtml(node.label)}</div>
        ${extra}
      `;
      tooltipEl.style.display = 'block';
      const rect = canvasEl.getBoundingClientRect();
      tooltipEl.style.left = `${Math.min(clientX - rect.left + 14, rect.width - 290)}px`;
      tooltipEl.style.top = `${Math.min(clientY - rect.top + 14, rect.height - 90)}px`;
    },
  });
}

async function loadHealth() {
  try {
    const h = await apiFetch('/api/health');
    updateTopbarStats(h.stats, h.neo4j);
    const geminiEl = document.getElementById('cfg-gemini-status');
    geminiEl.textContent = h.gemini_configured
      ? '✅ Gemini API key configured (LLM Text-to-Cypher active)'
      : 'ℹ️ Running with built-in zero-key Schema-Aware NL-to-Cypher Compiler.';
    const neoEl = document.getElementById('cfg-neo4j-status');
    neoEl.textContent = h.neo4j.connected
      ? `✅ Connected to live Neo4j (${h.neo4j.uri})`
      : 'ℹ️ Using Local NetworkX Graph Engine (zero setup).';
  } catch (err) {
    console.error(err);
  }
}

function updateTopbarStats(stats, neo4jInfo) {
  if (!stats) return;
  const papers = stats.entity_counts?.Paper || 0;
  const modeTag = neo4jInfo?.connected ? 'Neo4j Live' : 'Local Engine';
  document.getElementById('stats-summary-text').textContent =
    `${papers} Papers · ${stats.total_nodes} Nodes · ${stats.total_edges} Edges · ${modeTag}`;
}

async function loadSchema() {
  try {
    state.schemaInfo = await apiFetch('/api/schema');
    renderQuickChips();
  } catch (err) {
    console.error('Failed to load schema:', err);
  }
}

async function loadFullNodeIndex() {
  const full = await apiFetch('/api/graph');
  state.allNodesForSelect = full.nodes.sort((a, b) => {
    if (a.type !== b.type) return a.type.localeCompare(b.type);
    return a.label.localeCompare(b.label);
  });
  populatePathSelects();
}

async function refreshGraph() {
  const params = new URLSearchParams();
  if (state.activeEntities.size > 0) {
    params.set('entity_types', [...state.activeEntities].join(','));
  }
  if (state.activeRelations.size > 0) {
    params.set('relation_types', [...state.activeRelations].join(','));
  }
  params.set('similarity_threshold', String(state.similarityThreshold));

  const data = await apiFetch(`/api/graph?${params.toString()}`);
  state.graphData = data;
  graphCanvas.setData(data.nodes, data.edges);
  updateTopbarStats(data.stats);
  renderFilterControls();
}

// ---------------------------------------------------------------------------
// Navigation & Theme
// ---------------------------------------------------------------------------

function bindNavigation() {
  document.querySelectorAll('.nav-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.view;
      switchView(target);
    });
  });

  document.getElementById('btn-theme').addEventListener('click', () => {
    const root = document.documentElement;
    const isDark = root.getAttribute('data-theme') !== 'light';
    root.setAttribute('data-theme', isDark ? 'light' : 'dark');
    document.getElementById('btn-theme').textContent = isDark ? '🌙 Dark' : '☀️ Light';
  });
}

function switchView(viewName) {
  document.querySelectorAll('.nav-tab').forEach((b) => {
    b.classList.toggle('active', b.dataset.view === viewName);
  });
  document.querySelectorAll('.view-panel').forEach((p) => {
    p.classList.toggle('active', p.id === `view-${viewName}`);
  });
  if (viewName === 'explorer') {
    setTimeout(() => graphCanvas.resize(), 40);
  } else if (viewName === 'analytics') {
    loadAnalyticsView();
  }
}

// ---------------------------------------------------------------------------
// Explorer Controls: Query Bar, Filters, Layouts, Presets, Canvas Tools
// ---------------------------------------------------------------------------

function renderQuickChips() {
  const wrap = document.getElementById('quick-query-chips');
  if (!state.schemaInfo) return;

  if (state.queryMode === 'nl') {
    const items = state.schemaInfo.sample_questions.slice(0, 5);
    wrap.innerHTML = items
      .map((q) => `<button class="chip" data-nl="${escHtml(q)}">${escHtml(q)}</button>`)
      .join('');
    wrap.querySelectorAll('.chip').forEach((c) => {
      c.addEventListener('click', () => {
        document.getElementById('nl-query-input').value = c.dataset.nl;
        runNLQuery(c.dataset.nl);
      });
    });
  } else {
    const items = state.schemaInfo.sample_cypher_queries || [];
    wrap.innerHTML = items
      .map((item, idx) => `<button class="chip" data-cidx="${idx}">${escHtml(item.label)}</button>`)
      .join('');
    wrap.querySelectorAll('.chip').forEach((c) => {
      c.addEventListener('click', () => {
        const q = items[Number(c.dataset.cidx)].cypher;
        document.getElementById('cypher-query-input').value = q;
        runDirectCypher(q);
      });
    });
  }
}

function renderFilterControls() {
  const counts = state.graphData.stats?.entity_counts || {};
  const entWrap = document.getElementById('entity-filter-list');
  entWrap.innerHTML = Object.entries(ENTITY_COLORS)
    .map(([type, color]) => {
      const on = state.activeEntities.has(type);
      return `
        <div class="filter-toggle ${on ? '' : 'off'}" data-etype="${type}">
          <div class="filter-toggle-left">
            <span class="dot" style="background:${color}"></span>
            <span>${type}</span>
          </div>
          <span class="filter-count">${counts[type] || 0}</span>
        </div>
      `;
    })
    .join('');

  entWrap.querySelectorAll('.filter-toggle').forEach((el) => {
    el.addEventListener('click', async () => {
      const t = el.dataset.etype;
      if (state.activeEntities.has(t)) {
        if (state.activeEntities.size > 1) state.activeEntities.delete(t);
      } else {
        state.activeEntities.add(t);
      }
      await refreshGraph();
    });
  });

  const relCounts = state.graphData.stats?.relation_counts || {};
  const relWrap = document.getElementById('relation-filter-list');
  relWrap.innerHTML = Object.entries(RELATION_COLORS)
    .map(([rel, color]) => {
      const on = state.activeRelations.has(rel);
      return `
        <button class="rel-pill ${on ? '' : 'off'}" data-rtype="${rel}" style="border-left:3px solid ${color}">
          ${rel} (${relCounts[rel] || 0})
        </button>
      `;
    })
    .join('');

  relWrap.querySelectorAll('.rel-pill').forEach((el) => {
    el.addEventListener('click', async () => {
      const r = el.dataset.rtype;
      if (state.activeRelations.has(r)) state.activeRelations.delete(r);
      else state.activeRelations.add(r);
      await refreshGraph();
    });
  });
}

function bindExplorerControls() {
  // NL vs Cypher Mode Switch
  document.getElementById('mode-nl').addEventListener('click', () => setQueryMode('nl'));
  document.getElementById('mode-cypher').addEventListener('click', () => setQueryMode('cypher'));

  // Run NL Query
  document.getElementById('btn-run-nl').addEventListener('click', () => {
    runNLQuery(document.getElementById('nl-query-input').value);
  });
  document.getElementById('nl-query-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') runNLQuery(e.target.value);
  });

  // Run Direct Cypher
  document.getElementById('btn-run-cypher').addEventListener('click', () => {
    runDirectCypher(document.getElementById('cypher-query-input').value);
  });

  // Edit Generated Cypher button
  document.getElementById('btn-edit-cypher').addEventListener('click', () => {
    setQueryMode('cypher');
    document.getElementById('cypher-query-input').value = state.lastCypher || '';
    document.getElementById('cypher-query-input').focus();
  });

  document.getElementById('btn-close-results').addEventListener('click', () => {
    document.getElementById('query-results-card').classList.remove('open');
  });

  // Result Card Sub-Tabs
  document.querySelectorAll('.qr-tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.qr-tab-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const tab = btn.dataset.qrtab;
      document.getElementById('qr-papers-pane').style.display = tab === 'papers' ? 'grid' : 'none';
      document.getElementById('qr-table-pane').style.display = tab === 'table' ? 'block' : 'none';
    });
  });

  // Left Dock Collapse
  document.getElementById('btn-toggle-dock').addEventListener('click', () => {
    document.getElementById('left-dock').classList.toggle('collapsed');
  });

  // Focus Presets
  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('[data-preset]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const preset = btn.dataset.preset;
      graphCanvas.clearHighlight();
      if (preset === 'core') {
        state.activeEntities = new Set(['Paper', 'Method', 'Concept', 'Dataset']);
        state.activeRelations = new Set(['USES', 'ADDRESSES', 'EVALUATED_ON', 'CITES', 'SIMILAR_TO']);
        await refreshGraph();
        graphCanvas.fitToNodes();
      } else if (preset === 'full') {
        state.activeEntities = new Set(['Paper', 'Author', 'Method', 'Concept', 'Dataset']);
        state.activeRelations = new Set(['AUTHORED', 'USES', 'ADDRESSES', 'EVALUATED_ON', 'CITES', 'SIMILAR_TO']);
        await refreshGraph();
        graphCanvas.fitToNodes();
      } else if (preset === 'citations') {
        state.activeEntities = new Set(['Paper']);
        state.activeRelations = new Set(['CITES', 'SIMILAR_TO']);
        await refreshGraph();
        graphCanvas.fitToNodes();
      } else if (preset === 'traffic') {
        state.activeEntities = new Set(['Paper', 'Method', 'Concept', 'Dataset']);
        state.activeRelations = new Set(['USES', 'ADDRESSES', 'EVALUATED_ON', 'CITES', 'SIMILAR_TO']);
        await refreshGraph();
        document.getElementById('nl-query-input').value = 'Which methods are used for traffic prediction?';
        runNLQuery('Which methods are used for traffic prediction?');
      }
    });
  });

  // Similarity Threshold Slider
  const slider = document.getElementById('sim-threshold-slider');
  const valEl = document.getElementById('sim-threshold-val');
  slider.addEventListener('input', () => {
    valEl.textContent = Number(slider.value).toFixed(2);
  });
  slider.addEventListener('change', async () => {
    state.similarityThreshold = Number(slider.value);
    await refreshGraph();
    showToast(`Updated SIMILAR_TO threshold to ${state.similarityThreshold.toFixed(2)}`);
  });

  // Layout Switcher
  document.querySelectorAll('[data-layout]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-layout]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      graphCanvas.setLayout(btn.dataset.layout);
    });
  });

  // Quick Jump Node Search
  const searchInput = document.getElementById('node-search-input');
  const dropdown = document.getElementById('node-search-dropdown');
  searchInput.addEventListener('input', () => {
    const q = searchInput.value.trim().toLowerCase();
    if (!q) {
      dropdown.classList.remove('open');
      return;
    }
    const hits = state.allNodesForSelect
      .filter((n) => n.label.toLowerCase().includes(q) || n.type.toLowerCase().includes(q))
      .slice(0, 10);

    if (hits.length === 0) {
      dropdown.innerHTML = `<div class="search-item" style="color:var(--text-muted);">No matching entities</div>`;
    } else {
      dropdown.innerHTML = hits
        .map(
          (n) => `
          <div class="search-item" data-jump="${escHtml(n.id)}" data-type="${escHtml(n.type)}">
            <span class="dot" style="background:${n.color}"></span>
            <div style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">
              <span style="font-weight:600;">${escHtml(n.label)}</span>
              <span style="font-size:10.5px; color:var(--text-muted); margin-left:4px;">${n.type}</span>
            </div>
          </div>`
        )
        .join('');
      dropdown.querySelectorAll('.search-item[data-jump]').forEach((item) => {
        item.addEventListener('click', async () => {
          const nid = item.dataset.jump;
          const ntype = item.dataset.type;
          dropdown.classList.remove('open');
          searchInput.value = '';
          if (!state.activeEntities.has(ntype)) {
            state.activeEntities.add(ntype);
            if (ntype === 'Author') state.activeRelations.add('AUTHORED');
            await refreshGraph();
          }
          graphCanvas.focusNode(nid);
          openNodeInspector(nid);
        });
      });
    }
    dropdown.classList.add('open');
  });

  document.addEventListener('click', (e) => {
    if (!e.target.closest('.search-wrap')) dropdown.classList.remove('open');
  });

  // Bottom Canvas Controls
  document.getElementById('btn-zoom-in').addEventListener('click', () => graphCanvas.zoomBy(1.22));
  document.getElementById('btn-zoom-out').addEventListener('click', () => graphCanvas.zoomBy(0.82));
  document.getElementById('btn-fit').addEventListener('click', () => graphCanvas.fitToNodes());
  document.getElementById('btn-labels').addEventListener('click', (e) => {
    graphCanvas.showLabels = !graphCanvas.showLabels;
    e.currentTarget.classList.toggle('active', graphCanvas.showLabels);
  });
  document.getElementById('btn-physics').addEventListener('click', (e) => {
    const running = graphCanvas.togglePhysics();
    e.currentTarget.classList.toggle('active', running);
    e.currentTarget.textContent = running ? '⏸ Physics' : '▶ Physics';
  });
  document.getElementById('btn-clear-highlight').addEventListener('click', () => {
    graphCanvas.clearHighlight();
    document.getElementById('query-results-card').classList.remove('open');
    graphCanvas.fitToNodes();
    showToast('Focus cleared');
  });
  document.getElementById('btn-snapshot').addEventListener('click', () => {
    graphCanvas.exportPNG();
    showToast('Saved graph snapshot PNG');
  });

  document.getElementById('btn-close-inspector').addEventListener('click', closeNodeInspector);
}

function setQueryMode(mode) {
  state.queryMode = mode;
  document.getElementById('mode-nl').classList.toggle('active', mode === 'nl');
  document.getElementById('mode-cypher').classList.toggle('active', mode === 'cypher');
  document.getElementById('nl-input-wrap').style.display = mode === 'nl' ? 'flex' : 'none';
  document.getElementById('cypher-input-wrap').style.display = mode === 'cypher' ? 'block' : 'none';
  renderQuickChips();
}

// ---------------------------------------------------------------------------
// NL-to-Cypher & Direct Cypher Execution
// ---------------------------------------------------------------------------

async function runNLQuery(question) {
  if (!question || !question.trim()) return;
  const btn = document.getElementById('btn-run-nl');
  btn.textContent = 'Querying…';
  btn.disabled = true;
  try {
    const res = await apiFetch('/api/ask', {
      method: 'POST',
      body: JSON.stringify({ question: question.trim(), use_llm: true }),
    });
    await displayQueryResult(res);
  } catch (err) {
    showToast(`Query error: ${err.message}`);
  } finally {
    btn.textContent = 'Ask Graph';
    btn.disabled = false;
  }
}

async function runDirectCypher(cypher) {
  if (!cypher || !cypher.trim()) return;
  const btn = document.getElementById('btn-run-cypher');
  btn.textContent = 'Running…';
  btn.disabled = true;
  try {
    const res = await apiFetch('/api/cypher', {
      method: 'POST',
      body: JSON.stringify({ cypher: cypher.trim() }),
    });
    await displayQueryResult(res);
  } catch (err) {
    showToast(`Cypher error: ${err.message}`);
  } finally {
    btn.textContent = 'Run Cypher';
    btn.disabled = false;
  }
}

async function displayQueryResult(res) {
  state.lastQueryResult = res;
  state.lastCypher = res.cypher || '';

  const card = document.getElementById('query-results-card');
  const answerEl = document.getElementById('qr-answer-text');
  const badgesEl = document.getElementById('qr-meta-badges');
  const codeEl = document.getElementById('qr-cypher-code');
  const papersPane = document.getElementById('qr-papers-pane');
  const tablePane = document.getElementById('qr-table-pane');

  card.classList.add('open');
  answerEl.textContent = res.answer || '';
  codeEl.textContent = res.cypher || '';

  const safeBadge = res.safety?.is_safe
    ? `<span class="badge badge-safe">🛡️ Read-Only Verified</span>`
    : `<span class="badge badge-danger">⛔ Blocked: ${escHtml((res.safety?.violations || []).join('; '))}</span>`;

  badgesEl.innerHTML = `
    ${safeBadge}
    <span class="badge badge-info">Translator: ${escHtml(res.translator || 'local')}</span>
    <span class="badge badge-info">Matched Nodes: ${(res.highlight_node_ids || []).length}</span>
  `;

  // Ensure Author nodes are visible if query highlighted authors
  const hasAuthors = (res.highlight_node_ids || []).some((id) => id.startsWith('author:'));
  if (hasAuthors && !state.activeEntities.has('Author')) {
    state.activeEntities.add('Author');
    state.activeRelations.add('AUTHORED');
    await refreshGraph();
  }

  // Highlight matching subgraph on interactive canvas
  if (res.ok && res.highlight_node_ids?.length > 0) {
    graphCanvas.setHighlight(res.highlight_node_ids, res.highlight_edge_ids || []);
  } else {
    graphCanvas.clearHighlight();
  }

  // Linked Papers Cards
  const papers = res.linked_papers || [];
  document.getElementById('qr-papers-count').textContent = String(papers.length);
  papersPane.innerHTML =
    papers.length > 0
      ? papers
          .map(
            (p) => `
        <div class="paper-mini-card" data-focus-paper="${escHtml(p.id)}">
          <div class="paper-mini-title">${escHtml(p.title)}</div>
          <div class="paper-mini-sub">${p.year} · ${escHtml(p.venue)} · ${(p.citations_count || 0).toLocaleString()} citations</div>
          <div class="quick-chips" style="margin-top:6px;">
            ${(p.methods || []).slice(0, 3).map((m) => `<span class="badge badge-info" style="font-size:10px;">${escHtml(m)}</span>`).join('')}
          </div>
        </div>`
          )
          .join('')
      : `<div style="font-size:12.5px; color:var(--text-secondary);">No paper nodes matched this query.</div>`;

  papersPane.querySelectorAll('[data-focus-paper]').forEach((el) => {
    el.addEventListener('click', () => {
      const pid = el.dataset.focusPaper;
      graphCanvas.focusNode(pid);
      openNodeInspector(pid);
    });
  });

  // Records Table
  const records = res.records || [];
  document.getElementById('qr-records-count').textContent = String(records.length);
  if (records.length === 0) {
    tablePane.innerHTML = `<div style="font-size:12.5px; color:var(--text-secondary);">No tabular records returned.</div>`;
  } else {
    const cols = Object.keys(records[0]);
    tablePane.innerHTML = `
      <table class="records-table">
        <thead><tr>${cols.map((c) => `<th>${escHtml(c)}</th>`).join('')}</tr></thead>
        <tbody>
          ${records
            .map(
              (r) =>
                `<tr>${cols
                  .map((c) => {
                    const val = Array.isArray(r[c]) ? r[c].join(', ') : r[c];
                    return `<td>${escHtml(val)}</td>`;
                  })
                  .join('')}</tr>`
            )
            .join('')}
        </tbody>
      </table>
    `;
  }
}

// ---------------------------------------------------------------------------
// Slide-Over Node Inspector Drawer
// ---------------------------------------------------------------------------

async function openNodeInspector(nodeId) {
  state.selectedNodeId = nodeId;
  try {
    const data = await apiFetch(`/api/node/${encodeURIComponent(nodeId)}`);
    const node = data.node;
    const drawer = document.getElementById('inspector-drawer');

    const pill = document.getElementById('insp-type');
    pill.textContent = node.type;
    pill.style.background = node.color || '#6366f1';
    document.getElementById('insp-title').textContent = node.label;

    const body = document.getElementById('inspector-body');
    let html = '';

    // Metadata tiles
    if (node.type === 'Paper') {
      html += `
        <div class="meta-grid">
          <div class="meta-tile"><span>Year</span><strong>${node.year || '—'}</strong></div>
          <div class="meta-tile"><span>Venue</span><strong>${escHtml(node.venue || 'arXiv')}</strong></div>
          <div class="meta-tile"><span>Citations</span><strong>${(node.citations_count || 0).toLocaleString()}</strong></div>
          <div class="meta-tile"><span>PageRank</span><strong>${((node.pagerank || 0) * 100).toFixed(2)}</strong></div>
          <div class="meta-tile"><span>Degree</span><strong>${node.degree || 0}</strong></div>
          <div class="meta-tile"><span>Cluster</span><strong>#${(node.community ?? 0) + 1}</strong></div>
        </div>
      `;
    } else {
      html += `
        <div class="meta-grid">
          <div class="meta-tile"><span>Entity Type</span><strong>${escHtml(node.type)}</strong></div>
          <div class="meta-tile"><span>Connections</span><strong>${node.degree || 0}</strong></div>
          <div class="meta-tile"><span>PageRank</span><strong>${((node.pagerank || 0) * 100).toFixed(2)}</strong></div>
        </div>
      `;
    }

    // Action Buttons
    html += `
      <div class="inspector-actions">
        <button class="btn-secondary" id="insp-ego-btn">🎯 Focus 1-Hop Ego</button>
        <button class="btn-secondary" id="insp-path-btn">🧭 Find Path From Here</button>
        ${node.url ? `<a class="btn-secondary" href="${escHtml(node.url)}" target="_blank" rel="noopener" style="text-decoration:none;">↗ Open Paper</a>` : ''}
      </div>
    `;

    // Abstract
    if (node.abstract) {
      html += `
        <div>
          <div style="font-size:11px; text-transform:uppercase; font-weight:700; color:var(--text-muted); margin-bottom:6px;">Abstract</div>
          <div class="abstract-box">${escHtml(node.abstract)}</div>
        </div>
      `;
    }

    // Keyphrases
    if (node.keyphrases && node.keyphrases.length > 0) {
      html += `
        <div class="neighbor-group">
          <h4>MMR Extracted Keyphrases</h4>
          <div class="neighbor-list">
            ${node.keyphrases.map((kp) => `<span class="badge badge-info">${escHtml(kp)}</span>`).join('')}
          </div>
        </div>
      `;
    }

    // Grouped Neighbors
    const relLabels = {
      USES: '⚙️ Uses Methods',
      ADDRESSES: '💡 Addresses Concepts',
      EVALUATED_ON: '💾 Evaluated On Datasets',
      AUTHORED: '👤 Authors / Papers',
      CITES: '📚 Cites Papers',
      CITES_BY: '🔁 Cited By Papers',
      SIMILAR_TO: '✨ Semantically Similar Papers',
    };

    for (const [relKey, items] of Object.entries(data.neighbors || {})) {
      if (!items || items.length === 0) continue;
      html += `
        <div class="neighbor-group">
          <h4><span>${relLabels[relKey] || relKey}</span><span>${items.length}</span></h4>
          <div class="neighbor-list">
            ${items
              .map(
                (it) => `
              <button class="neighbor-chip" data-nav-node="${escHtml(it.id)}" data-nav-type="${escHtml(it.type)}">
                <span class="dot" style="background:${it.color}"></span>
                <span>${escHtml(it.label)}</span>
                ${it.score != null ? `<span class="sim-score-pill">${(it.score * 100).toFixed(0)}%</span>` : ''}
              </button>`
              )
              .join('')}
          </div>
        </div>
      `;
    }

    body.innerHTML = html;
    drawer.classList.add('open');

    // Bind neighbor click navigation
    body.querySelectorAll('[data-nav-node]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const nid = btn.dataset.navNode;
        const ntype = btn.dataset.navType;
        if (!state.activeEntities.has(ntype)) {
          state.activeEntities.add(ntype);
          if (ntype === 'Author') state.activeRelations.add('AUTHORED');
          await refreshGraph();
        }
        graphCanvas.focusNode(nid);
        openNodeInspector(nid);
      });
    });

    // Focus 1-hop ego network
    document.getElementById('insp-ego-btn').addEventListener('click', () => {
      graphCanvas.setHighlight(data.ego_node_ids || [nodeId], []);
      showToast(`Focused 1-hop neighborhood (${(data.ego_node_ids || []).length} nodes)`);
    });

    // Jump to Path Finder with this node preselected as Start
    document.getElementById('insp-path-btn').addEventListener('click', () => {
      document.getElementById('path-source-select').value = nodeId;
      switchView('pathfinder');
    });
  } catch (err) {
    console.error(err);
  }
}

function closeNodeInspector() {
  document.getElementById('inspector-drawer').classList.remove('open');
  state.selectedNodeId = null;
}

// ---------------------------------------------------------------------------
// Path Finder View
// ---------------------------------------------------------------------------

function populatePathSelects() {
  const srcSel = document.getElementById('path-source-select');
  const tgtSel = document.getElementById('path-target-select');
  const grouped = {};
  for (const n of state.allNodesForSelect) {
    if (!grouped[n.type]) grouped[n.type] = [];
    grouped[n.type].push(n);
  }
  const optionsHtml = Object.entries(grouped)
    .map(
      ([type, list]) =>
        `<optgroup label="${type} (${list.length})">${list
          .map((n) => `<option value="${escHtml(n.id)}">${escHtml(n.label)}</option>`)
          .join('')}</optgroup>`
    )
    .join('');

  srcSel.innerHTML = optionsHtml;
  tgtSel.innerHTML = optionsHtml;

  // Sensible default pair
  if (srcSel.querySelector('option[value="method:transformer"]')) {
    srcSel.value = 'method:transformer';
  }
  if (tgtSel.querySelector('option[value="concept:traffic-prediction"]')) {
    tgtSel.value = 'concept:traffic-prediction';
  }
}

function bindPathFinder() {
  document.getElementById('btn-find-path').addEventListener('click', () => {
    const s = document.getElementById('path-source-select').value;
    const t = document.getElementById('path-target-select').value;
    runPathSearch(s, t);
  });

  document.querySelectorAll('[data-path-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const [s, t] = btn.dataset.pathPreset.split('|');
      document.getElementById('path-source-select').value = s;
      document.getElementById('path-target-select').value = t;
      runPathSearch(s, t);
    });
  });
}

async function runPathSearch(sourceId, targetId) {
  const area = document.getElementById('path-result-area');
  try {
    const res = await apiFetch(
      `/api/path?source=${encodeURIComponent(sourceId)}&target=${encodeURIComponent(targetId)}`
    );
    if (!res.found) {
      area.innerHTML = `<div class="badge badge-danger">${escHtml(res.error || 'No path found.')}</div>`;
      return;
    }

    let chainHtml = `<div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px;">
      <div><strong>Shortest Research Path Found</strong> <span class="badge badge-safe" style="margin-left:8px;">${res.hops} hop${res.hops === 1 ? '' : 's'}</span></div>
      <button class="btn-primary" id="btn-show-path-on-canvas">🕸️ Highlight Path on Graph Canvas</button>
    </div><div class="path-chain">`;

    res.steps.forEach((step, idx) => {
      const n = step.node;
      chainHtml += `
        <div class="path-node-card" data-path-jump="${escHtml(n.id)}">
          <div style="display:flex; align-items:center; gap:6px; margin-bottom:4px;">
            <span class="dot" style="background:${n.color}"></span>
            <span style="font-size:10.5px; font-weight:700; text-transform:uppercase; color:var(--text-muted);">${escHtml(n.type)}</span>
          </div>
          <div style="font-size:13px; font-weight:700; line-height:1.3;">${escHtml(n.label)}</div>
        </div>
      `;
      if (step.relation_to_next) {
        const dirArrow = step.relation_to_next.direction === 'forward' ? '──▶' : '◀──';
        chainHtml += `
          <div class="path-arrow">
            <span>:${escHtml(step.relation_to_next.type)}</span>
            <span>${dirArrow}</span>
          </div>
        `;
      }
    });
    chainHtml += `</div>`;
    area.innerHTML = chainHtml;

    document.getElementById('btn-show-path-on-canvas').addEventListener('click', async () => {
      // Make sure all types in path are active
      for (const s of res.steps) {
        state.activeEntities.add(s.node.type);
        if (s.node.type === 'Author') state.activeRelations.add('AUTHORED');
      }
      await refreshGraph();
      switchView('explorer');
      setTimeout(() => {
        graphCanvas.setHighlight(res.node_ids, res.edge_ids || []);
      }, 80);
    });
  } catch (err) {
    area.innerHTML = `<div class="badge badge-danger">Error: ${escHtml(err.message)}</div>`;
  }
}

// ---------------------------------------------------------------------------
// Ingest Papers View (OpenAlex Live + Custom Abstract)
// ---------------------------------------------------------------------------

function bindIngestControls() {
  // OpenAlex Search
  const runOA = async () => {
    const q = document.getElementById('openalex-query').value.trim();
    if (!q) return;
    const wrap = document.getElementById('openalex-results');
    wrap.innerHTML = `<p style="font-size:13px; color:var(--text-secondary);">Searching OpenAlex scholarly database…</p>`;
    try {
      const res = await apiFetch(`/api/openalex/search?q=${encodeURIComponent(q)}&limit=6`);
      if (!res.ok || !res.results.length) {
        wrap.innerHTML = `<div class="badge badge-danger" style="white-space:normal; padding:8px 12px;">${escHtml(res.error || 'No papers returned.')}</div>`;
        return;
      }
      wrap.innerHTML = res.results
        .map(
          (p, i) => `
        <div class="oa-card">
          <h4>${escHtml(p.title)}</h4>
          <div style="font-size:11.5px; color:var(--text-muted);">${p.year} · ${escHtml(p.venue)} · ${p.citations_count.toLocaleString()} citations · ${escHtml(p.authors.slice(0, 3).join(', '))}</div>
          <p>${escHtml(p.abstract.slice(0, 220))}…</p>
          <button class="btn-primary" data-oa-ingest="${i}" style="padding:6px 12px; font-size:12px;">➕ Extract &amp; Add to Graph</button>
        </div>`
        )
        .join('');

      wrap.querySelectorAll('[data-oa-ingest]').forEach((btn) => {
        btn.addEventListener('click', async () => {
          const item = res.results[Number(btn.dataset.oaIngest)];
          btn.disabled = true;
          btn.textContent = 'Ingesting…';
          try {
            const added = await apiFetch('/api/ingest', {
              method: 'POST',
              body: JSON.stringify(item),
            });
            btn.textContent = '✓ Added to Graph';
            await Promise.all([loadFullNodeIndex(), refreshGraph()]);
            showToast(`Ingested "${item.title.slice(0, 36)}…" (+${added.extraction.methods.length} methods, +${added.extraction.concepts.length} concepts)`);
          } catch (err) {
            btn.disabled = false;
            btn.textContent = 'Retry';
            showToast(`Error: ${err.message}`);
          }
        });
      });
    } catch (err) {
      wrap.innerHTML = `<div class="badge badge-danger">${escHtml(err.message)}</div>`;
    }
  };

  document.getElementById('btn-openalex-search').addEventListener('click', runOA);
  document.getElementById('openalex-query').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') runOA();
  });

  // Load Sample Paper into Custom Form
  document.getElementById('btn-load-sample-paper').addEventListener('click', () => {
    document.getElementById('ing-title').value =
      'ST-LLM: Large Language Models for Spatio-Temporal Traffic Prediction';
    document.getElementById('ing-authors').value = 'Chenxi Liu, Sun Yang, Qianxiong Xu, Cheng Long';
    document.getElementById('ing-year').value = '2025';
    document.getElementById('ing-venue').value = 'ICDE';
    document.getElementById('ing-abstract').value =
      'Urban traffic forecasting relies heavily on Graph Neural Networks and Spatial-Temporal Graph Convolutional Networks. We introduce ST-LLM, which aligns spatial-temporal traffic embeddings with a partially frozen Large Language Model using Low-Rank Adaptation and multi-head self-attention. Evaluated on METR-LA, PEMS-BAY, and NYCTaxi benchmarks, ST-LLM achieves strong zero-shot traffic prediction generalization.';
  });

  // Preview NLP Extraction
  document.getElementById('btn-preview-nlp').addEventListener('click', async () => {
    const title = document.getElementById('ing-title').value.trim();
    const abstract = document.getElementById('ing-abstract').value.trim();
    if (!title || !abstract) {
      showToast('Enter a title and abstract first (or click Load Sample)');
      return;
    }
    const res = await apiFetch('/api/extract-preview', {
      method: 'POST',
      body: JSON.stringify({ title, abstract }),
    });
    renderExtractionPreview(res);
  });

  // Submit Custom Ingest
  document.getElementById('btn-ingest-submit').addEventListener('click', async () => {
    const title = document.getElementById('ing-title').value.trim();
    const abstract = document.getElementById('ing-abstract').value.trim();
    const authors = document
      .getElementById('ing-authors')
      .value.split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const year = Number(document.getElementById('ing-year').value) || 2025;
    const venue = document.getElementById('ing-venue').value.trim() || 'arXiv';

    if (!title || abstract.length < 15) {
      showToast('Please provide a title and an abstract (at least 15 characters).');
      return;
    }

    try {
      const added = await apiFetch('/api/ingest', {
        method: 'POST',
        body: JSON.stringify({ title, abstract, authors, year, venue, category: 'User Ingested' }),
      });
      renderExtractionPreview(added.extraction);
      await Promise.all([loadFullNodeIndex(), refreshGraph()]);
      showToast('Paper ingested and semantically linked in the knowledge graph!');
      setTimeout(() => {
        switchView('explorer');
        graphCanvas.focusNode(added.paper.id);
        openNodeInspector(added.paper.id);
      }, 650);
    } catch (err) {
      showToast(`Ingest failed: ${err.message}`);
    }
  });
}

function renderExtractionPreview(ext) {
  const box = document.getElementById('nlp-preview-box');
  const pills = (arr, color) =>
    arr.length
      ? arr.map((x) => `<span class="badge" style="background:${color}22; color:${color}; border:1px solid ${color}55;">${escHtml(x)}</span>`).join(' ')
      : '<span style="font-size:12px; color:var(--text-muted);">None detected</span>';

  const resHtml = ext.resolutions?.length
    ? `<div style="margin-top:8px; font-size:11.5px; color:var(--text-secondary);"><strong>Entity Resolution:</strong> ${ext.resolutions
        .map((r) => `<code>${escHtml(r.raw)}</code> → <strong>${escHtml(r.canonical)}</strong>`)
        .join(' · ')}</div>`
    : '';

  box.innerHTML = `
    <div style="background:var(--bg-elevated); border:1px solid var(--border-subtle); border-radius:12px; padding:12px 14px;">
      <div style="font-size:12px; font-weight:700; margin-bottom:8px;">✨ Extracted Entities &amp; Normalizations</div>
      <div style="margin-bottom:6px;"><span style="font-size:11px; color:var(--text-muted); display:inline-block; width:74px;">Methods:</span> ${pills(ext.methods, ENTITY_COLORS.Method)}</div>
      <div style="margin-bottom:6px;"><span style="font-size:11px; color:var(--text-muted); display:inline-block; width:74px;">Concepts:</span> ${pills(ext.concepts, ENTITY_COLORS.Concept)}</div>
      <div style="margin-bottom:6px;"><span style="font-size:11px; color:var(--text-muted); display:inline-block; width:74px;">Datasets:</span> ${pills(ext.datasets, ENTITY_COLORS.Dataset)}</div>
      <div><span style="font-size:11px; color:var(--text-muted); display:inline-block; width:74px;">Keyphrases:</span> ${pills(ext.keyphrases || [], '#94a3b8')}</div>
      ${resHtml}
    </div>
  `;
}

// ---------------------------------------------------------------------------
// Analytics & Schema Export View
// ---------------------------------------------------------------------------

async function loadAnalyticsView() {
  try {
    const [data, cypherText] = await Promise.all([
      apiFetch('/api/analytics'),
      apiFetch('/api/export/cypher'),
    ]);
    state.cypherExportText = cypherText;

    const s = data.stats;
    document.getElementById('analytics-kpis').innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Research Papers</div><div class="kpi-value">${s.entity_counts.Paper || 0}</div><div class="kpi-sub">${s.min_year} – ${s.max_year} corpus span</div></div>
      <div class="kpi-card"><div class="kpi-label">Total Graph Nodes</div><div class="kpi-value">${s.total_nodes}</div><div class="kpi-sub">${s.communities_count} modularity clusters</div></div>
      <div class="kpi-card"><div class="kpi-label">Typed Relationships</div><div class="kpi-value">${s.total_edges}</div><div class="kpi-sub">${s.relation_counts.SIMILAR_TO || 0} semantic SIMILAR_TO links</div></div>
      <div class="kpi-card"><div class="kpi-label">Entity Resolutions</div><div class="kpi-value">${s.resolutions_count}</div><div class="kpi-sub">Normalized acronyms &amp; aliases</div></div>
    `;

    // Top Papers Table
    document.getElementById('analytics-top-papers').innerHTML = `
      <table class="records-table">
        <thead><tr><th>Paper</th><th>Year</th><th>Citations</th><th>PageRank</th></tr></thead>
        <tbody>
          ${data.top_papers
            .map(
              (p) => `
            <tr style="cursor:pointer;" data-open-paper="${escHtml(p.id)}">
              <td><strong>${escHtml(p.title)}</strong><div style="font-size:11px; color:var(--text-muted);">${escHtml(p.venue)} · ${escHtml(p.category)}</div></td>
              <td>${p.year}</td>
              <td>${p.citations_count.toLocaleString()}</td>
              <td style="font-family:var(--font-mono); color:var(--accent-hover);">${(p.pagerank * 100).toFixed(2)}</td>
            </tr>`
            )
            .join('')}
        </tbody>
      </table>
    `;
    document.querySelectorAll('[data-open-paper]').forEach((row) => {
      row.addEventListener('click', () => {
        switchView('explorer');
        graphCanvas.focusNode(row.dataset.openPaper);
        openNodeInspector(row.dataset.openPaper);
      });
    });

    // Horizontal Bars for Methods & Datasets
    const renderBars = (list, colorGrad) => {
      const max = Math.max(...list.map((x) => x.count), 1);
      return list
        .slice(0, 7)
        .map(
          (x) => `
        <div class="bar-row">
          <div class="bar-label-row"><span>${escHtml(x.name)}</span><strong style="font-family:var(--font-mono);">${x.count}</strong></div>
          <div class="bar-track"><div class="bar-fill" style="width:${(x.count / max) * 100}%; background:${colorGrad};"></div></div>
        </div>`
        )
        .join('');
    };

    document.getElementById('analytics-methods-bars').innerHTML = renderBars(
      data.top_methods,
      'linear-gradient(90deg, #ec4899, #8b5cf6)'
    );
    document.getElementById('analytics-datasets-bars').innerHTML = renderBars(
      data.top_datasets,
      'linear-gradient(90deg, #06b6d4, #6366f1)'
    );

    // Method x Concept Co-occurrence
    document.getElementById('analytics-cooccurrence').innerHTML = `
      <table class="records-table">
        <thead><tr><th>Method</th><th>Concept / Task</th><th>Papers</th></tr></thead>
        <tbody>
          ${data.method_concept_matrix
            .slice(0, 10)
            .map(
              (r) =>
                `<tr><td>${escHtml(r.method)}</td><td>${escHtml(r.concept)}</td><td style="font-family:var(--font-mono); font-weight:700;">${r.count}</td></tr>`
            )
            .join('')}
        </tbody>
      </table>
    `;

    // Entity Resolution Audit Log
    document.getElementById('analytics-resolutions').innerHTML = `
      <table class="records-table">
        <thead><tr><th>Raw Mention</th><th>Canonical Entity</th><th>Type</th></tr></thead>
        <tbody>
          ${data.entity_resolutions
            .map(
              (r) =>
                `<tr><td style="font-family:var(--font-mono); font-size:11.5px;">${escHtml(r.raw)}</td><td><strong>${escHtml(r.canonical)}</strong></td><td><span class="badge badge-info">${escHtml(r.entity_type)}</span></td></tr>`
            )
            .join('')}
        </tbody>
      </table>
    `;

    // Cypher Export Preview
    document.getElementById('cypher-export-preview').textContent =
      cypherText.slice(0, 2600) + (cypherText.length > 2600 ? '\n\n// ... (click Copy or Download for full script)' : '');
  } catch (err) {
    console.error(err);
  }
}

document.getElementById('btn-copy-cypher-export').addEventListener('click', async () => {
  if (!state.cypherExportText) return;
  await navigator.clipboard.writeText(state.cypherExportText);
  showToast('Copied full Neo4j Cypher script to clipboard!');
});

document.getElementById('btn-download-cypher-export').addEventListener('click', () => {
  if (!state.cypherExportText) return;
  const blob = new Blob([state.cypherExportText], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'graphscholar_neo4j_export.cypher';
  a.click();
  showToast('Downloaded graphscholar_neo4j_export.cypher');
});

// ---------------------------------------------------------------------------
// External Connections Modal (Gemini + Neo4j AuraDB)
// ---------------------------------------------------------------------------

function bindConnectionsModal() {
  const modal = document.getElementById('connections-modal');
  document.getElementById('btn-connections').addEventListener('click', () => modal.classList.add('open'));
  document.getElementById('btn-close-modal').addEventListener('click', () => modal.classList.remove('open'));
  modal.addEventListener('click', (e) => {
    if (e.target === modal) modal.classList.remove('open');
  });

  document.getElementById('btn-save-gemini').addEventListener('click', async () => {
    const key = document.getElementById('cfg-gemini-key').value.trim();
    const res = await apiFetch('/api/settings/gemini', {
      method: 'POST',
      body: JSON.stringify({ api_key: key }),
    });
    document.getElementById('cfg-gemini-status').textContent = res.gemini_configured
      ? '✅ Gemini API key saved! Natural language queries will use Gemini Text-to-Cypher.'
      : 'ℹ️ Cleared Gemini key — using local schema-aware compiler.';
    showToast(res.gemini_configured ? 'Gemini API enabled' : 'Reverted to local NL compiler');
  });

  document.getElementById('btn-connect-neo4j').addEventListener('click', async () => {
    const uri = document.getElementById('cfg-neo4j-uri').value.trim();
    const username = document.getElementById('cfg-neo4j-user').value.trim() || 'neo4j';
    const password = document.getElementById('cfg-neo4j-pass').value;
    const statusEl = document.getElementById('cfg-neo4j-status');
    statusEl.textContent = 'Connecting to Neo4j…';
    const res = await apiFetch('/api/settings/neo4j/connect', {
      method: 'POST',
      body: JSON.stringify({ uri, username, password }),
    });
    if (res.connected) {
      statusEl.textContent = `✅ Connected to ${res.uri}`;
      showToast('Connected to Neo4j AuraDB!');
      loadHealth();
    } else {
      statusEl.textContent = `❌ Connection failed: ${res.error}`;
    }
  });

  document.getElementById('btn-sync-neo4j').addEventListener('click', async () => {
    const statusEl = document.getElementById('cfg-neo4j-status');
    const res = await apiFetch('/api/settings/neo4j/sync', { method: 'POST' });
    if (res.synced) {
      statusEl.textContent = `✅ Synced ${res.nodes} nodes and ${res.edges} edges to Neo4j!`;
      showToast('Graph synced to Neo4j!');
    } else {
      statusEl.textContent = `⚠️ ${res.error}`;
    }
  });

  document.getElementById('btn-disconnect-neo4j').addEventListener('click', async () => {
    await apiFetch('/api/settings/neo4j/disconnect', { method: 'POST' });
    document.getElementById('cfg-neo4j-status').textContent = 'ℹ️ Switched back to Local NetworkX Engine.';
    loadHealth();
    showToast('Using Local Graph Engine');
  });
}
