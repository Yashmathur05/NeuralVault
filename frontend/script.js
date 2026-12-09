// ════════════════════════════════════════════════════════════
//  CONSTANTS & STATE
// ════════════════════════════════════════════════════════════
const API = window.location.protocol === 'file:' ? 'http://localhost:8080' : window.location.origin;
const DIMS = 16;
const COL = {
  cs: '#00e5ff',
  math: '#a78bfa',
  food: '#fbbf24',
  sports: '#34d399',
  doc: '#4ade80',
  default: '#94a3b8',
};
const DIM_COL = [
  '#00e5ff', '#00e5ff', '#00e5ff', '#00e5ff',
  '#a78bfa', '#a78bfa', '#a78bfa', '#a78bfa',
  '#fbbf24', '#fbbf24', '#fbbf24', '#fbbf24',
  '#34d399', '#34d399', '#34d399', '#34d399',
];

let allItems = [];
let pcaPoints = [];
let hitIds = new Set();
let queryPt = null;
let hoverItem = null;
let pulse = 0;
let selAlgo = 'hnsw';
let activeCategory = 'all';
let searchResults = [];

// ════════════════════════════════════════════════════════════
//  TABS & CATEGORY FILTER
// ════════════════════════════════════════════════════════════
function switchTab(name) {
  const names = ['search', 'docs', 'rag'];
  document.querySelectorAll('.tab').forEach((t, i) => {
    t.classList.toggle('on', names[i] === name);
  });
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('on'));
  document.getElementById('tab-' + name).classList.add('on');
  if (name === 'docs') {
    loadDocList();
    checkOllamaStatus();
  }
}

function setCategoryFilter(cat) {
  activeCategory = activeCategory === cat ? 'all' : cat;
  document.querySelectorAll('#categoryLegend .leg-row').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.cat === activeCategory);
  });
  const resetBtn = document.getElementById('resetCatBtn');
  const hud = document.getElementById('filterHud');
  if (activeCategory === 'all') {
    resetBtn.style.display = 'none';
    hud.textContent = 'All Categories';
  } else {
    resetBtn.style.display = 'inline';
    hud.textContent = `Filter: ${activeCategory.toUpperCase()}`;
  }
}

function setAlgo(el) {
  document.querySelectorAll('.algo-btn').forEach(b => b.classList.remove('on'));
  el.classList.add('on');
  selAlgo = el.dataset.algo;
  document.querySelectorAll('.algo-ind').forEach(b => b.classList.remove('active'));
  const ind = document.getElementById('ind-' + selAlgo);
  if (ind) ind.classList.add('active');
}

// ════════════════════════════════════════════════════════════
//  TEXT → 16D DEMO EMBEDDING
// ════════════════════════════════════════════════════════════
const KW = {
  cs: ['algorithm', 'data', 'tree', 'graph', 'array', 'linked', 'hash', 'stack', 'queue', 'sort', 'binary', 'dynamic', 'programming', 'recursion', 'complexity', 'pointer', 'node', 'search', 'insert', 'bfs', 'dfs', 'heap', 'trie'],
  math: ['calculus', 'matrix', 'probability', 'theorem', 'integral', 'derivative', 'linear', 'algebra', 'equation', 'function', 'prime', 'modular', 'combinatorics', 'permutation', 'eigenvalue', 'statistics', 'proof'],
  food: ['food', 'pizza', 'sushi', 'ramen', 'pasta', 'recipe', 'cook', 'eat', 'restaurant', 'dish', 'ingredient', 'flavor', 'spice', 'noodle', 'bread', 'croissant', 'taco', 'fish', 'rice', 'soup'],
  sports: ['sport', 'basketball', 'football', 'tennis', 'chess', 'swim', 'game', 'play', 'score', 'team', 'athlete', 'competition', 'match', 'tournament', 'olympic', 'dribble', 'tackle', 'serve'],
};

function textToEmbedding(text) {
  const words = text.toLowerCase().split(/\s+/);
  const scores = { cs: 0, math: 0, food: 0, sports: 0 };
  for (const w of words) {
    if (!w) continue;
    for (const [cat, kws] of Object.entries(KW)) {
      for (const kw of kws) {
        if (w.includes(kw) || kw.startsWith(w)) {
          scores[cat] += 0.35;
          break;
        }
      }
    }
  }
  const mx = Math.max(...Object.values(scores), 0.01);
  const norm = v => Math.min((v / mx) * 0.88, 0.94);
  const jitter = () => (Math.random() - 0.5) * 0.04;
  const emb = new Array(16).fill(0.08);
  const fill = (idx, score) => {
    if (score < 0.01) return;
    const base = norm(score);
    emb[idx] = Math.max(0.05, base + jitter());
    emb[idx + 1] = Math.max(0.05, base + jitter());
    emb[idx + 2] = Math.max(0.05, base * 0.92 + jitter());
    emb[idx + 3] = Math.max(0.05, base * 0.87 + jitter());
  };
  fill(0, scores.cs);
  fill(4, scores.math);
  fill(8, scores.food);
  fill(12, scores.sports);
  return emb;
}

// ════════════════════════════════════════════════════════════
//  2D PCA PROJECTION
// ════════════════════════════════════════════════════════════
function pca2D(embs) {
  const n = embs.length;
  const d = embs[0].length;
  if (n < 2) return embs.map(() => [0, 0]);
  const mean = new Array(d).fill(0);
  for (const e of embs) {
    for (let i = 0; i < d; i++) mean[i] += e[i] / n;
  }
  const X = embs.map(e => e.map((v, i) => v - mean[i]));

  function powerIter(mat, excl) {
    // Deterministic seed vector for stable projection across refreshes
    let v = new Array(d).fill(0).map((_, idx) => Math.sin(idx + 1.37));
    if (excl) {
      const dot = v.reduce((s, vi, i) => s + vi * excl[i], 0);
      v = v.map((vi, i) => vi - dot * excl[i]);
    }
    let nrm = Math.sqrt(v.reduce((s, vi) => s + vi * vi, 0)) || 1;
    v = v.map(vi => vi / nrm);

    for (let it = 0; it < 200; it++) {
      const Xv = mat.map(xi => xi.reduce((s, xij, j) => s + xij * v[j], 0));
      const nv = new Array(d).fill(0);
      for (let k = 0; k < n; k++) {
        for (let j = 0; j < d; j++) nv[j] += mat[k][j] * Xv[k];
      }
      if (excl) {
        const dot = nv.reduce((s, vi, i) => s + vi * excl[i], 0);
        for (let i = 0; i < d; i++) nv[i] -= dot * excl[i];
      }
      nrm = Math.sqrt(nv.reduce((s, vi) => s + vi * vi, 0));
      if (nrm < 1e-10) break;
      const prev = v.slice();
      v = nv.map(vi => vi / nrm);
      if (v.reduce((s, vi, i) => s + (vi - prev[i]) ** 2, 0) < 1e-12) break;
    }
    return v;
  }

  const pc1 = powerIter(X, null);
  const pc2 = powerIter(X, pc1);
  return X.map(x => [
    x.reduce((s, v, i) => s + v * pc1[i], 0),
    x.reduce((s, v, i) => s + v * pc2[i], 0),
  ]);
}

// ════════════════════════════════════════════════════════════
//  SCATTER PLOT RENDERER
// ════════════════════════════════════════════════════════════
const sc = document.getElementById('scatter');
const ctx = sc.getContext('2d');
let bounds = { minX: -1, maxX: 1, minY: -1, maxY: 1 };

function resize() {
  const r = sc.parentElement.getBoundingClientRect();
  sc.width = r.width;
  sc.height = r.height;
}
window.addEventListener('resize', resize);

function w2c(wx, wy) {
  const P = 70;
  const W = sc.width;
  const H = sc.height;
  const rx = bounds.maxX - bounds.minX || 1;
  const ry = bounds.maxY - bounds.minY || 1;
  return [
    P + ((wx - bounds.minX) / rx) * (W - 2 * P),
    H - P - ((wy - bounds.minY) / ry) * (H - 2 * P),
  ];
}

function drawFrame() {
  ctx.clearRect(0, 0, sc.width, sc.height);
  ctx.fillStyle = '#060913';
  ctx.fillRect(0, 0, sc.width, sc.height);

  // Subtle coordinate grid
  ctx.strokeStyle = '#111932';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 8; i++) {
    const tx = 70 + (i / 8) * (sc.width - 140);
    const ty = 70 + (i / 8) * (sc.height - 140);
    ctx.beginPath(); ctx.moveTo(tx, 70); ctx.lineTo(tx, sc.height - 70); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(70, ty); ctx.lineTo(sc.width - 70, ty); ctx.stroke();
  }

  ctx.fillStyle = '#334169';
  ctx.font = '11px JetBrains Mono, monospace';
  ctx.fillText('PC₁ →', sc.width / 2 - 24, sc.height - 20);
  ctx.save();
  ctx.translate(22, sc.height / 2 + 24);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('PC₂ →', 0, 0);
  ctx.restore();

  if (queryPt && hitIds.size > 0) {
    const [qx, qy] = w2c(queryPt.x, queryPt.y);
    for (const pt of pcaPoints) {
      if (!hitIds.has(pt.item.id)) continue;
      const [px, py] = w2c(pt.x, pt.y);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.28)';
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(px, py); ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  for (const pt of pcaPoints) {
    const [cx, cy] = w2c(pt.x, pt.y);
    const col = COL[pt.item.category] || COL.default;
    const isHit = hitIds.has(pt.item.id);
    const dimmed = activeCategory !== 'all' && pt.item.category !== activeCategory;
    const r = isHit ? 10 : 7;

    ctx.save();
    ctx.globalAlpha = dimmed ? 0.16 : 1.0;

    if (isHit) {
      const pr = r + 7 + Math.sin(pulse) * 3.5;
      ctx.beginPath();
      ctx.arc(cx, cy, pr, 0, 2 * Math.PI);
      ctx.strokeStyle = col + '77';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    const grd = ctx.createRadialGradient(cx, cy, 0, cx, cy, r * 3);
    grd.addColorStop(0, col + (isHit ? 'cc' : '88'));
    grd.addColorStop(1, 'transparent');
    ctx.beginPath(); ctx.arc(cx, cy, r * 3, 0, 2 * Math.PI);
    ctx.fillStyle = grd; ctx.fill();

    ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI);
    ctx.fillStyle = col; ctx.fill();

    if (hoverItem && hoverItem.id === pt.item.id) {
      ctx.beginPath();
      ctx.arc(cx, cy, r + 5, 0, 2 * Math.PI);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
    ctx.restore();
  }

  if (queryPt) {
    const [qx, qy] = w2c(queryPt.x, queryPt.y);
    ctx.save();
    ctx.translate(qx, qy);
    ctx.shadowColor = '#ffffff';
    ctx.shadowBlur = 18;
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = (i * Math.PI) / 5 - Math.PI / 2;
      const rr = i % 2 === 0 ? 13 : 5;
      if (i === 0) ctx.moveTo(Math.cos(a) * rr, Math.sin(a) * rr);
      else ctx.lineTo(Math.cos(a) * rr, Math.sin(a) * rr);
    }
    ctx.closePath();
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.restore();
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '11px JetBrains Mono, monospace';
    ctx.fillText('query', qx + 16, qy + 4);
  }

  if (!pcaPoints.length) {
    ctx.fillStyle = '#334169';
    ctx.font = '13px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Connecting to NeuralVault…', sc.width / 2, sc.height / 2);
    ctx.textAlign = 'left';
  }

  pulse += 0.05;
  requestAnimationFrame(drawFrame);
}

sc.addEventListener('mousemove', e => {
  const rect = sc.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  hoverItem = null;
  let best = 18;
  for (const pt of pcaPoints) {
    const [cx, cy] = w2c(pt.x, pt.y);
    const d = Math.hypot(mx - cx, my - cy);
    if (d < best) {
      best = d;
      hoverItem = pt.item;
    }
  }
  const tip = document.getElementById('tip');
  if (hoverItem) {
    const col = COL[hoverItem.category] || COL.default;
    tip.style.display = 'block';
    tip.style.left = `${e.clientX + 14}px`;
    tip.style.top = `${e.clientY - 8}px`;
    tip.innerHTML = `<span style="color:${col};font-weight:600">[${hoverItem.category.toUpperCase()}] #${hoverItem.id}</span><br>${escapeHtml(hoverItem.metadata)}`;
  } else {
    tip.style.display = 'none';
  }
});

sc.addEventListener('mouseleave', () => {
  hoverItem = null;
  document.getElementById('tip').style.display = 'none';
});

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

// ════════════════════════════════════════════════════════════
//  DEMO VECTOR ENDPOINTS
// ════════════════════════════════════════════════════════════
async function loadItems() {
  try {
    const r = await fetch(`${API}/items`);
    allItems = await r.json();
    if (allItems.length >= 2) {
      const coords = pca2D(allItems.map(v => v.embedding));
      pcaPoints = allItems.map((item, i) => ({ x: coords[i][0], y: coords[i][1], item }));
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const p of pcaPoints) {
        x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x);
        y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y);
      }
      const px = (x1 - x0) * 0.18 || 0.1;
      const py = (y1 - y0) * 0.18 || 0.1;
      bounds = { minX: x0 - px, maxX: x1 + px, minY: y0 - py, maxY: y1 + py };
    } else if (allItems.length === 1) {
      pcaPoints = [{ x: 0, y: 0, item: allItems[0] }];
      bounds = { minX: -1, maxX: 1, minY: -1, maxY: 1 };
    } else {
      pcaPoints = [];
    }
    document.getElementById('statsLabel').textContent = `${allItems.length} vectors · ${DIMS}D`;
  } catch (_) {}
}

async function runSearch() {
  const text = document.getElementById('qInput').value.trim();
  if (!text) return;
  const emb = textToEmbedding(text);
  const k = parseInt(document.getElementById('kSlider').value, 10);
  const metric = document.getElementById('metric').value;
  const url = `${API}/search?v=${emb.join(',')}&k=${k}&metric=${metric}&algo=${selAlgo}`;

  try {
    const r = await fetch(url);
    const data = await r.json();
    if (data.error) {
      alert(data.error);
      return;
    }
    searchResults = data.results || [];
    hitIds = new Set(searchResults.map(res => res.id));

    const us = data.latencyUs || 0;
    document.getElementById('latBig').textContent = us < 1000 ? `${us} μs` : `${(us / 1000).toFixed(2)} ms`;
    document.getElementById('latSub').textContent = `${selAlgo.toUpperCase()} · ${metric} · k=${k}`;

    if (searchResults.length > 0) {
      let sx = 0, sy = 0, sw = 0;
      for (let i = 0; i < Math.min(3, searchResults.length); i++) {
        const pt = pcaPoints.find(p => p.item.id === searchResults[i].id);
        if (pt) {
          const w = 1 / (i + 1);
          sx += pt.x * w;
          sy += pt.y * w;
          sw += w;
        }
      }
      if (sw > 0) {
        queryPt = {
          x: sx / sw + (Math.random() - 0.5) * 0.015,
          y: sy / sw + (Math.random() - 0.5) * 0.015,
        };
      }
    }

    renderResults(searchResults);
    drawVecChart(emb);
  } catch (_) {
    alert('Cannot reach NeuralVault backend.');
  }
}

document.getElementById('qInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') runSearch();
});

function renderResults(results) {
  const box = document.getElementById('results');
  if (!results || !results.length) {
    box.innerHTML = '<div class="empty-msg">No matching vectors found.</div>';
    return;
  }
  box.innerHTML = results.map((r, i) => {
    const col = COL[r.category] || COL.default;
    return `
      <div class="rcard" onmouseenter="hoverItem={id:${r.id}}" onmouseleave="hoverItem=null">
        <div class="rrank">#${i + 1} NEAREST · ID ${r.id}</div>
        <div class="rmeta">${escapeHtml(r.metadata)}</div>
        <div class="rfoot">
          <span class="rcat" style="background:${col}18;color:${col};border:1px solid ${col}44">${escapeHtml(r.category.toUpperCase())}</span>
          <span class="rdist">dist: ${Number(r.distance).toFixed(5)}</span>
          <button type="button" class="del" onclick="deleteItem(${r.id})">✕</button>
        </div>
      </div>`;
  }).join('');
}

function drawVecChart(emb) {
  const vc = document.getElementById('vecCvs');
  const W = vc.parentElement.clientWidth - 24;
  vc.width = Math.max(220, W);
  const vx = vc.getContext('2d');
  vx.clearRect(0, 0, vc.width, 82);
  vx.fillStyle = '#060913';
  vx.fillRect(0, 0, vc.width, 82);

  const bw = (vc.width - 8) / DIMS;
  for (let i = 0; i < DIMS; i++) {
    const h = Math.min(1, Math.max(0, emb[i])) * 58;
    const x = 4 + i * bw;
    const col = DIM_COL[i];
    vx.shadowColor = col;
    vx.shadowBlur = 5;
    vx.fillStyle = col + 'bb';
    vx.fillRect(x + 1.5, 65 - h, Math.max(2, bw - 3), h);
  }
  vx.shadowBlur = 0;
  vx.font = '9px JetBrains Mono, monospace';
  vx.textAlign = 'center';
  [['CS', 0], ['MATH', 4], ['FOOD', 8], ['SPORT', 12]].forEach(([lbl, gi], idx) => {
    vx.fillStyle = Object.values(COL)[idx] + '99';
    vx.fillText(lbl, 4 + (gi + 2) * bw, 77);
  });
  vx.textAlign = 'left';
}

async function runBenchmark() {
  const text = document.getElementById('qInput').value.trim() || 'binary tree algorithm';
  const emb = textToEmbedding(text);
  const k = parseInt(document.getElementById('kSlider').value, 10);
  const metric = document.getElementById('metric').value;
  try {
    const r = await fetch(`${API}/benchmark?v=${emb.join(',')}&k=${k}&metric=${metric}`);
    const d = await r.json();
    document.getElementById('benchSec').style.display = 'block';
    const mx = Math.max(d.bruteforceUs, d.kdtreeUs, d.hnswUs, 1);
    document.getElementById('benchBars').innerHTML = [
      { lbl: 'Brute Force', us: d.bruteforceUs, col: '#fb7185' },
      { lbl: 'KD-Tree', us: d.kdtreeUs, col: '#38bdf8' },
      { lbl: 'HNSW', us: d.hnswUs, col: '#a78bfa' },
    ].map(({ lbl, us, col }) => {
      const pct = Math.max((us / mx) * 100, 3);
      const disp = us < 1000 ? `${us} μs` : `${(us / 1000).toFixed(2)} ms`;
      return `
        <div class="brow">
          <div class="blabel"><span style="color:${col}">${lbl}</span><span style="color:var(--muted)">${disp}</span></div>
          <div class="btrack"><div class="bfill" style="width:${pct}%;background:${col}"></div></div>
        </div>`;
    }).join('');
  } catch (_) {}
}

async function loadHNSW() {
  try {
    const r = await fetch(`${API}/hnsw-info`);
    const d = await r.json();
    document.getElementById('hnswMeta').textContent =
      `M=${d.m || 16} · ef=${d.efConstruction || 200} · top=L${Math.max(0, d.topLayer)}`;
    const maxN = d.nodesPerLayer[0] || 1;
    document.getElementById('layers').innerHTML = d.nodesPerLayer.map((cnt, lyr) => {
      const pct = Math.max((cnt / maxN) * 100, 3);
      const edg = d.edgesPerLayer[lyr] || 0;
      return `
        <div class="lrow">
          <div class="lnum">L${lyr}</div>
          <div class="ltrack"><div class="lfill" style="width:${pct}%"></div></div>
          <div class="lcount">${cnt}n · ${edg}e</div>
        </div>`;
    }).join('') || '<div class="empty-msg">Empty graph</div>';
  } catch (_) {}
}

async function addVector() {
  const meta = document.getElementById('addMeta').value.trim();
  const cat = document.getElementById('addCat').value;
  if (!meta) return;
  const emb = textToEmbedding(`${meta} ${cat}`);
  try {
    const r = await fetch(`${API}/insert`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ metadata: meta, category: cat, embedding: emb }),
    });
    if (r.ok) {
      document.getElementById('addMeta').value = '';
      await loadItems();
      await loadHNSW();
    }
  } catch (_) {}
}

async function deleteItem(id) {
  try {
    await fetch(`${API}/delete/${id}`, { method: 'DELETE' });
    searchResults = searchResults.filter(r => r.id !== id);
    hitIds.delete(id);
    renderResults(searchResults);
    await loadItems();
    await loadHNSW();
  } catch (_) {}
}

// ════════════════════════════════════════════════════════════
//  DOCUMENT MANAGEMENT
// ════════════════════════════════════════════════════════════
document.getElementById('docText').addEventListener('input', e => {
  const words = e.target.value.trim() ? e.target.value.trim().split(/\s+/).length : 0;
  const chunks = words === 0 ? 0 : (words <= 250 ? 1 : Math.ceil((words - 30) / 220));
  document.getElementById('chunkInfo').textContent =
    `Chunking: 250 words / 30 overlap · ${words} words (~${chunks} chunk${chunks === 1 ? '' : 's'})`;
});

document.getElementById('docFile').addEventListener('change', async e => {
  const file = e.target.files?.[0];
  if (!file) return;
  const text = await file.text();
  if (!document.getElementById('docTitle').value.trim()) {
    document.getElementById('docTitle').value = file.name.replace(/\.[^.]+$/, '');
  }
  const ta = document.getElementById('docText');
  ta.value = text;
  ta.dispatchEvent(new Event('input'));
  e.target.value = '';
});

async function checkOllamaStatus() {
  try {
    const r = await fetch(`${API}/status`);
    const d = await r.json();
    const badge = document.getElementById('ollamaBadge');
    const box = document.getElementById('ollamaStatus');
    if (d.ollamaAvailable) {
      badge.className = 'badge ok';
      badge.textContent = 'OLLAMA ONLINE';
      box.className = 'ollama-status ok';
      box.innerHTML =
        `<span style="color:var(--green);font-weight:600">● Online</span><br>` +
        `Embed Model: <code>${escapeHtml(d.embedModel)}</code><br>` +
        `LLM Model: <code>${escapeHtml(d.genModel)}</code><br>` +
        `Doc Embedding Dims: <span style="color:var(--text)">${d.docDims || '(set on first insert)'}</span><br>` +
        `Indexed Chunks: <span style="color:var(--text)">${d.docCount}</span>`;
    } else {
      badge.className = 'badge err';
      badge.textContent = 'OLLAMA OFFLINE';
      box.className = 'ollama-status err';
      box.innerHTML =
        `<span style="color:var(--red);font-weight:600">● Offline</span><br><br>` +
        `To enable real embeddings &amp; RAG:<br>` +
        `<span style="color:var(--muted)">1. Install Ollama from ollama.com<br>` +
        `2. <code>ollama pull ${escapeHtml(d.embedModel)}</code><br>` +
        `3. <code>ollama pull ${escapeHtml(d.genModel)}</code></span>`;
    }
  } catch (_) {}
}

async function insertDocument() {
  const title = document.getElementById('docTitle').value.trim();
  const text = document.getElementById('docText').value.trim();
  const btn = document.getElementById('insertDocBtn');
  const status = document.getElementById('insertStatus');

  if (!title || !text) {
    status.innerHTML = '<span style="color:var(--food)">⚠ Please provide both a title and text.</span>';
    return;
  }

  btn.disabled = true;
  btn.textContent = 'Embedding…';
  status.innerHTML = '<span style="color:var(--muted)">Calling Ollama nomic-embed-text…</span>';

  try {
    const r = await fetch(`${API}/doc/insert`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, text }),
    });
    const d = await r.json();
    if (d.error) {
      status.innerHTML = `<span style="color:var(--red)">✗ ${escapeHtml(d.error)}</span>`;
    } else {
      status.innerHTML = `<span style="color:var(--green)">✓ Inserted ${d.chunks} chunk(s) · ${d.dims}D embeddings</span>`;
      document.getElementById('docTitle').value = '';
      document.getElementById('docText').value = '';
      document.getElementById('docText').dispatchEvent(new Event('input'));

      // Reflect document topic on the 2D PCA map
      const emb16 = textToEmbedding(`${title} ${text}`);
      fetch(`${API}/insert`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ metadata: title, category: 'doc', embedding: emb16 }),
      }).then(() => loadItems().then(loadHNSW));

      loadDocList();
      checkOllamaStatus();
    }
  } catch (_) {
    status.innerHTML = '<span style="color:var(--red)">✗ Server error while embedding document.</span>';
  }

  btn.disabled = false;
  btn.textContent = '⚡ EMBED & INSERT';
}

async function loadDocList() {
  try {
    const r = await fetch(`${API}/doc/list`);
    const docs = await r.json();
    document.getElementById('docCountLabel').textContent = docs.length;
    const listEl = document.getElementById('docList');
    if (!docs.length) {
      listEl.innerHTML = '<div class="empty-msg">No documents yet. Insert some above.</div>';
      return;
    }
    listEl.innerHTML = docs.map(d => `
      <div class="dcard">
        <div class="dcard-title">${escapeHtml(d.title)}</div>
        <div class="dcard-preview">${escapeHtml(d.preview)}</div>
        <div class="dcard-foot">
          <span class="dcard-words">${d.words} words</span>
          <button type="button" class="del" onclick="deleteDoc(${d.id})">✕</button>
        </div>
      </div>`).join('');
  } catch (_) {}
}

async function deleteDoc(id) {
  try {
    await fetch(`${API}/doc/delete/${id}`, { method: 'DELETE' });
    loadDocList();
    checkOllamaStatus();
  } catch (_) {}
}

// ════════════════════════════════════════════════════════════
//  RAG — ASK AI
// ════════════════════════════════════════════════════════════
document.getElementById('ragQuestion').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.ctrlKey) askAI();
});

async function askAI() {
  const question = document.getElementById('ragQuestion').value.trim();
  if (!question) return;
  const k = parseInt(document.getElementById('ragK').value, 10);
  const btn = document.getElementById('askBtn');
  btn.disabled = true;
  btn.textContent = 'Thinking…';

  const history = document.getElementById('chatHistory');
  history.innerHTML = '';

  const qDiv = document.createElement('div');
  qDiv.className = 'chat-q';
  qDiv.textContent = question;
  history.appendChild(qDiv);

  const thinkDiv = document.createElement('div');
  thinkDiv.className = 'thinking';
  thinkDiv.innerHTML = '<div class="spinner"></div>Retrieving context &amp; generating answer…';
  history.appendChild(thinkDiv);
  history.scrollTop = history.scrollHeight;

  // Update scatter plot highlights in parallel
  fetch(`${API}/doc/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, k }),
  })
    .then(res => res.json())
    .then(data => {
      if (data.contexts && data.contexts.length > 0) {
        hitIds = new Set();
        let sx = 0, sy = 0, sw = 0;
        data.contexts.forEach((c, i) => {
          const pt = pcaPoints.find(
            p => p.item.category === 'doc' && c.title.startsWith(p.item.metadata)
          );
          if (pt) {
            hitIds.add(pt.item.id);
            const w = 1 / (i + 1);
            sx += pt.x * w;
            sy += pt.y * w;
            sw += w;
          }
        });
        if (sw > 0) {
          queryPt = {
            x: sx / sw + (Math.random() - 0.5) * 0.015,
            y: sy / sw + (Math.random() - 0.5) * 0.015,
          };
        }
      } else {
        hitIds = new Set();
        const emb16 = textToEmbedding(question);
        fetch(`${API}/search?v=${emb16.join(',')}&k=3&metric=cosine&algo=hnsw`)
          .then(res2 => res2.json())
          .then(data2 => {
            if (data2.results && data2.results.length > 0) {
              let sx = 0, sy = 0, sw = 0;
              for (let i = 0; i < Math.min(3, data2.results.length); i++) {
                const pt = pcaPoints.find(p => p.item.id === data2.results[i].id);
                if (pt) {
                  const w = 1 / (i + 1);
                  sx += pt.x * w;
                  sy += pt.y * w;
                  sw += w;
                }
              }
              if (sw > 0) {
                queryPt = {
                  x: sx / sw + (Math.random() - 0.5) * 0.015,
                  y: sy / sw + (Math.random() - 0.5) * 0.015,
                };
              }
            }
          })
          .catch(() => {});
      }
    })
    .catch(() => {});

  try {
    const r = await fetch(`${API}/doc/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, k }),
    });
    const d = await r.json();
    thinkDiv.remove();

    const aDiv = document.createElement('div');
    aDiv.className = 'chat-a';

    if (d.error) {
      aDiv.innerHTML =
        `<div class="chat-a-label" style="color:var(--red)">ERROR</div>` +
        `<div class="chat-a-text" style="color:var(--red)">${escapeHtml(d.error)}</div>`;
      history.appendChild(aDiv);
    } else {
      const ctxHtml = (d.contexts || []).map((c, i) => `
        <span class="ctx-chip" onclick="toggleCtx(${i})">#${i + 1} ${escapeHtml(c.title)} · ${Number(c.distance).toFixed(3)}</span>
        <div class="ctx-expand" id="ctx-${i}">${escapeHtml(c.text)}</div>`
      ).join('');

      aDiv.innerHTML =
        `<div class="chat-a-label">🤖 ${escapeHtml(d.model || 'llama3.2')}</div>` +
        `<div class="chat-a-text" id="typeTarget"></div>` +
        `<div class="chat-ctx">` +
          `<div class="chat-ctx-label">RETRIEVED CONTEXT (${(d.contexts || []).length} chunks)</div>` +
          `${ctxHtml || '<span class="empty-msg">No matching document chunks retrieved.</span>'}` +
        `</div>`;
      history.appendChild(aDiv);

      const target = aDiv.querySelector('#typeTarget');
      target.classList.add('typing');
      const full = d.answer || '';
      let i = 0;
      const timer = setInterval(() => {
        if (i >= full.length) {
          clearInterval(timer);
          target.classList.remove('typing');
          return;
        }
        target.textContent += full.slice(i, i + 3);
        i += 3;
        history.scrollTop = history.scrollHeight;
      }, 18);
    }
  } catch (_) {
    thinkDiv.remove();
    const err = document.createElement('div');
    err.className = 'chat-a';
    err.innerHTML =
      '<div class="chat-a-label" style="color:var(--red)">ERROR</div>' +
      '<div class="chat-a-text" style="color:var(--red)">Server error — is the NeuralVault backend running?</div>';
    history.appendChild(err);
  }

  document.getElementById('ragQuestion').value = '';
  btn.disabled = false;
  btn.textContent = '🤖 ASK AI';
  history.scrollTop = history.scrollHeight;
}

function toggleCtx(i) {
  const el = document.getElementById('ctx-' + i);
  if (!el) return;
  el.style.display = el.style.display === 'block' ? 'none' : 'block';
}

// ════════════════════════════════════════════════════════════
//  BOOT
// ════════════════════════════════════════════════════════════
resize();
drawFrame();
loadItems().then(loadHNSW);
checkOllamaStatus();
