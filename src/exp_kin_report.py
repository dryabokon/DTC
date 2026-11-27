# One page about the KIN profiles (runs/profiles/profiles.json, from exp_kin_profiles.py) and a benchmark run, built with
# the `report` skill (github skills-for-agents/skills/report: light / dark theme, verdict, KPIs, tables, tabs) so it looks
# like every other report. Tab "Overview": benchmark + which features separate the target in which video + findings;
# one tab per video: trajectories, feature scatter, what KIN showed, the picked track (crops + features over time).
#
#   python src/exp_kin_report.py [--bench runs/bench_x86/0018] [--skills ../skills-for-agents/skills/report]
#   -> runs/profiles/index.html (opens from disk) and runs/profiles/artifact.html (the same without <html>/<head>)
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = {'speed': 'скорость в кадре', 'rel_speed': 'скорость отн. фона', 'turn': 'поворот (со знаком)', 'abs_turn': '|поворот|',
        'straight': 'прямолинейность', 'accel': 'ускорение', 'amp': 'яркость', 'size': 'диаметр'}


# ----------------------------------------------------------------------------------------------------------------------
def short(seq):
    n = seq.split('/')[-1]
    return n.replace('synth_small_', 'synth ') if n.startswith('synth_') else re.sub(r'^(small_0\d)_.*$', r'\1', n)


def auc_cell(a):
    if a is None:
        return {'text': '—', 'status': 'neutral', 'pill': False}
    d = abs(a - 0.5)
    s = 'good' if d >= 0.3 else 'warn' if d >= 0.15 else 'neutral'
    return {'text': f'{a:.2f} {"↑" if a > 0.5 else "↓"}' if d >= 0.15 else f'{a:.2f}', 'status': s, 'pill': d >= 0.15}


# ----------------------------------------------------------------------------------------------------------------------
def spec(P, bench, bench_id):
    seqs = [p['seq'] for p in P]
    real = [p for p in P if p['kind'] == 'real']
    M = bench['models']
    models = [m for m in ('KIN', 'NANO', 'VIT', 'NCCM') if m in M]
    rows = []
    for s in seqs:
        b = bench['by_sequence'].get(s, {})
        f1 = {m: (b.get(m) or {}).get('f1') for m in models}
        best = max((v for v in f1.values() if v is not None), default=None)
        rows.append([short(s), 'синт' if s.startswith('synth') else 'реал'] +
                    [{'text': '—' if f1[m] is None else f'{f1[m]:.3f}', 'status': 'good' if f1[m] == best else 'neutral',
                      'pill': f1[m] == best} for m in models])
    rows.append(['все 7', ''] + [{'text': f"{M[m]['f1']:.3f}", 'status': 'good' if m == 'KIN' else 'neutral', 'pill': m == 'KIN'} for m in models])
    rows.append(['мс на кадр', ''] + [f"{M[m]['ms']}" for m in models])

    def mean_real(m):
        v = [bench['by_sequence'][p['seq']][m]['f1'] for p in real if bench['by_sequence'].get(p['seq'], {}).get(m, {}).get('f1') is not None]
        return sum(v) / len(v) if v else None
    syn4 = bench['by_sequence'].get('synth/synth_small_04_crossings', {})
    auc_rows = [[FEAT[k]] + [auc_cell(p['auc'].get(k)) for p in P] for k in FEAT]
    fmt = lambda ds, k: ', '.join(f"{short(d['seq'])} {d['auc'][k]:.2f}" for d in ds if d['auc'].get(k) is not None)
    syn = [p for p in P if p['kind'] == 'synth']
    findings = [
        {'status': 'good', 'title': 'Пересечения двойников KIN проходит: трек каждого объекта несёт своё направление через слияние',
         'sub': 'трекер', 'right': f"synth 04: {syn4.get('KIN', {}).get('f1', '—')} против {syn4.get('NANO', {}).get('f1', '—')}", 'open': True,
         'checks': [{'ok': True, 'text': 'NANO, VIT и NCCM уходят на первого же пересекателя (кадр 41) и ведут его до края кадра'},
                    {'ok': True, 'text': 'KIN: ноль ложных боксов на синтетике, 20 кадров воздержания после шума'}]},
        {'status': 'bad', 'title': 'Скорость отделяет цель в синтетике и ломается на реальных видео', 'sub': 'признак',
         'right': 'AUC speed', 'open': True,
         'checks': [{'ok': True, 'text': 'синтетика: цель быстрее всех', 'detail': fmt(syn, 'speed')},
                    {'ok': False, 'text': 'реальные: в small_01 и small_03 цель МЕДЛЕННЕЕ остальных пятен', 'detail': fmt(real, 'speed')}],
         'text': 'Это свойство моего генератора, а не закон. Сравнивать нужно с профилем этой цели, никакое общее правило «быстрое = цель» не годится.'},
        {'status': 'good', 'title': 'На реальных видео цель отличает яркость', 'sub': 'признак', 'right': 'AUC amp', 'open': True,
         'checks': [{'ok': True, 'text': 'реальные: цель ярче фонового мусора', 'detail': fmt(real, 'amp')},
                    {'ok': True, 'text': 'синтетика: двойники по построению такие же яркие', 'detail': fmt(syn, 'amp')}],
         'text': 'Сейчас яркость участвует только в пороге детектора, а в выборе своего почти нет. Первый кандидат в профиль.'},
        {'status': 'warn', 'title': 'Скорость относительно фона пока ничего не даёт', 'sub': 'признак', 'right': 'AUC rel_speed',
         'checks': [{'ok': False, 'text': 'реальные', 'detail': fmt(real, 'rel_speed')}],
         'text': 'Сдвиг камеры оценивается по всему кадру; на небе без текстуры это ненадёжно. Проверить отдельно, прежде чем выбрасывать.'},
        {'status': 'warn', 'title': 'Трек цели на реальных видео рвётся на куски', 'sub': 'трекер',
         'right': ', '.join(f"{short(d['seq'])}: {sum(t['label'] == 'target' for t in d['tracks'])}" for d in real),
         'text': 'Тряска камеры и слияния. Это слабость трекера, а не выбора, и, вероятно, главный резерв на small_01, где KIN проигрывает NANO.'},
    ]
    tabs = [{'title': 'Сводка', 'id': 'overview', 'sections': [
        {'title': f'Бенчмарк {bench_id}', 'note': 'F1 по всему треку цели, x86; лучшая модель в строке выделена', 'blocks': [
            {'type': 'table', 'columns': ['видео', ''] + models, 'num': list(range(3, 3 + len(models))), 'rows': rows}]},
        {'title': 'Что отличает цель', 'note': 'AUC по окнам в 1 с: 0.5 = бесполезен, ↑ у цели выше, ↓ у цели ниже; зелёный = разделяет',
         'blocks': [{'type': 'table', 'columns': ['признак'] + [short(s) for s in seqs], 'num': list(range(2, 2 + len(seqs))), 'rows': auc_rows}]},
        {'title': 'Выводы', 'blocks': [{'type': 'items', 'items': findings}]}]}]
    for i, p in enumerate(P):
        tabs.append({'title': short(p['seq']), 'id': f'v{i}', 'note': 'синт' if p['kind'] == 'synth' else 'реал',
                     'sections': [{'title': p['seq'], 'note': '', 'blocks': [{'type': 'html', 'html': f"<div class='kv-view' data-v='{i}'></div>"}]}]})
    tabs[-1]['sections'].append({'title': '', 'blocks': [{'type': 'html', 'html': VIEWER.replace('__DATA__', json.dumps(P, separators=(',', ':')).replace('</', '<\\/'))}]})
    km, nm = M.get('KIN', {}), M.get('NANO', {})
    best_old = max((M[m]['f1'] for m in models if m != 'KIN'), default=0)
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {'title': 'Профили треков KIN', 'lang': 'ru', 'crumbs': [{'text': 'runs'}, {'text': 'profiles'}],
            'meta': [datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), f'DTC {commit} + рабочее дерево', f'бенчмарк {bench_id}', f'{len(P)} видео'],
            'verdict': {'status': 'warn', 'text': f"KIN F1 {km.get('f1')} против {best_old:.3f}; на small_01 хуже NANO"},
            'kpis': [{'label': 'KIN F1, все 7', 'value': km.get('f1'), 'status': 'good', 'hint': f'лучшая старая {best_old:.3f}'},
                     {'label': 'synth 04 crossings', 'value': syn4.get('KIN', {}).get('f1'), 'status': 'good', 'hint': f"NANO {syn4.get('NANO', {}).get('f1')}"},
                     {'label': 'реальные, среднее', 'value': f"{mean_real('KIN'):.3f}", 'status': 'warn', 'hint': f"NANO {mean_real('NANO'):.3f}"},
                     {'label': 'мс на кадр', 'value': km.get('ms'), 'status': 'good', 'hint': f"NANO {nm.get('ms')}, CPU x86"}],
            'tabs': tabs}


# ----------------------------------------------------------------------------------------------------------------------
VIEWER = r"""
<style>
:root, html[data-theme="light"] { --c-target:#d2481c; --c-crosser:#2f7fbf; --c-twin:#8a4fc7; --c-ghost:#c2338a; --c-static:#6b7a2c;
  --c-drifter:#1d8f84; --c-blinker:#9a8a2a; --c-dim:#8c8c8c; --c-streaker:#3c5aa8; --c-other:#7d8a99; --c-none:#b9bfbb; }
html[data-theme="dark"] { --c-target:#ff6a3d; --c-crosser:#5aa9e6; --c-twin:#b48ae6; --c-ghost:#ec6fb4; --c-static:#a7b85a;
  --c-drifter:#45c2b5; --c-blinker:#d1bf55; --c-dim:#a4a4a4; --c-streaker:#7d98e0; --c-other:#8e9aa8; --c-none:#59605c; }
.kv-view { display: grid; gap: 10px; }
.kv-top { display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: center; font-size: 12.5px; color: var(--muted); }
.kv-top label { display: inline-flex; gap: 4px; align-items: center; cursor: pointer; color: var(--text); }
.kv-sw { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
.kv-grid { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr) minmax(0, .9fr); gap: 10px; align-items: start; }
@media (max-width: 1100px) { .kv-grid { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
@media (max-width: 700px) { .kv-grid { grid-template-columns: minmax(0, 1fr); } }
.kv-card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; min-width: 0; }
.kv-card h3 { font-size: 12px; font-weight: 650; margin: 0 0 6px; display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
.kv-card h3 .c { font-weight: 400; color: var(--muted); }
.kv-card canvas { display: block; width: 100%; }
.kv-card select { max-width: 42%; min-width: 0; font: 12px inherit; color: var(--text); background: var(--surface); border: 1px solid var(--line); border-radius: 5px; }
.kv-row { display: flex; gap: 8px; align-items: center; font-size: 12px; color: var(--muted); margin-top: 4px; }
.kv-row input[type=range] { flex: 1; min-width: 0; }
.kv-crops { display: flex; flex-wrap: wrap; gap: 6px; }
.kv-crops figure { margin: 0; text-align: center; }
.kv-crops img { width: 64px; height: 64px; image-rendering: pixelated; border: 1px solid var(--line); border-radius: 4px; background: #000; display: block; }
.kv-crops figcaption { font-size: 10.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.kv-dl { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1px 10px; font-size: 12px; margin: 6px 0 0; }
.kv-dl div { display: flex; justify-content: space-between; gap: 6px; border-bottom: 1px solid var(--line); padding: 1px 0; }
.kv-dl span { color: var(--muted); } .kv-dl b { font-weight: 600; font-variant-numeric: tabular-nums; }
.kv-charts { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 8px; }
.kv-charts .t { font-size: 11.5px; color: var(--muted); }
.kv-tip { position: fixed; pointer-events: none; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 5px 8px;
  font-size: 12px; z-index: 30; box-shadow: 0 4px 14px rgba(0,0,0,.18); font-variant-numeric: tabular-nums; }
</style>
<div class="kv-tip" id="kvtip" hidden></div>
<script type="application/json" id="kvdata">__DATA__</script>
<script>
(function () {
const DATA = JSON.parse(document.getElementById('kvdata').textContent);
const FEAT = {speed:['скорость в кадре','px/кадр'], rel_speed:['скорость отн. фона','px/кадр'], turn:['поворот (знак = направление)','рад/кадр'],
  abs_turn:['|поворот|','рад/кадр'], straight:['прямолинейность за 1 с','1 = прямая'], accel:['ускорение','px/кадр²'], amp:['яркость','отклик DoG'], size:['диаметр','px']};
const FI = {speed:3, rel_speed:4, turn:5, abs_turn:6, straight:7, accel:8, amp:9, size:10};
const LABELS = ['target','crosser','twin','ghost','static','drifter','blinker','dim','streaker','other','none'];
const LN = {target:'цель', crosser:'пересекатель', twin:'близнец', ghost:'призрак', static:'неподвижный', drifter:'дрейфер', blinker:'мигалка',
  dim:'тусклое', streaker:'пролётчик', other:'другое', none:'ни на ком'};
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const col = l => css('--c-' + (LABELS.includes(l) ? l : 'other'));
const S = {};      // per video: state
let cur = null;

function state(i) {
  if (S[i]) return S[i];
  const V = DATA[i], tg = V.tracks.find(t => t.label === 'target');
  const best = Object.keys(FEAT).sort((a, b) => Math.abs((V.auc[b] ?? .5) - .5) - Math.abs((V.auc[a] ?? .5) - .5));
  const img = new Image(); img.onload = () => { if (cur === i) drawMap(); }; img.src = 'data:image/jpeg;base64,' + V.bg;
  return S[i] = {V, img, sel: tg || V.tracks[0], hidden: new Set(), frame: tg ? Math.round((tg.f0 + tg.f1) / 2) : V.frames[0], sx: best[0], sy: best[1], built: false};
}

function build(i) {
  const st = state(i), V = st.V, root = document.querySelector(`.kv-view[data-v="${i}"]`);
  if (!root || st.built) return; st.built = true; st.root = root;
  const cnt = {}; V.tracks.forEach(t => cnt[t.label] = (cnt[t.label] || 0) + 1);
  const opts = Object.keys(FEAT).map(k => `<option value="${k}">${FEAT[k][0]}</option>`).join('');
  root.innerHTML = `
  <div class="kv-top"><span>${V.w}×${V.h} · кадры ${V.frames[0]}–${V.frames[1]} · треков ${V.tracks.length} · окна 1 с: цель ${V.windows.target}, остальные ${V.windows.other}</span>
    <span class="kv-leg"></span></div>
  <div class="kv-grid">
    <div class="kv-card"><h3>Траектории <span class="c">линия = вся жизнь трека, кружок = где он на кадре; клик = выбрать</span></h3>
      <canvas class="map"></canvas>
      <div class="kv-row">кадр <input type="range" class="fr" min="${V.frames[0]}" max="${V.frames[1]}" value="${st.frame}" aria-label="Кадр"><b class="frn"></b></div></div>
    <div class="kv-card"><h3>Треки в признаках <span class="c">точка = трек (медиана), размер = длина</span></h3>
      <div class="kv-row">x <select class="sx">${opts}</select> y <select class="sy">${opts}</select></div>
      <canvas class="sc"></canvas></div>
    <div class="kv-card"><h3 class="dt"></h3><div class="kv-crops"></div><div class="kv-dl"></div></div>
  </div>
  <div class="kv-card"><h3>Что показывал KIN <span class="c">цвет = метка трека под боксом, пусто = бокса нет</span></h3><canvas class="kin"></canvas></div>
  <div class="kv-card"><h3>Признаки во времени <span class="c">выбранный трек (толстая линия) и цель (тонкая)</span></h3><div class="kv-charts"></div></div>`;
  const leg = root.querySelector('.kv-leg');
  for (const l of LABELS.filter(l => cnt[l])) {
    const lab = document.createElement('label'); const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = true; cb.id = `kv${i}-${l}`;
    cb.onchange = () => { cb.checked ? st.hidden.delete(l) : st.hidden.add(l); drawAll(); };
    lab.append(cb); lab.insertAdjacentHTML('beforeend', `<span class="kv-sw" style="background:${col(l)}"></span>${LN[l] || l} ${cnt[l]}`); leg.append(lab);
  }
  const sx = root.querySelector('.sx'), sy = root.querySelector('.sy'); sx.value = st.sx; sy.value = st.sy; sx.id = `kv${i}-sx`; sy.id = `kv${i}-sy`;
  sx.onchange = () => { st.sx = sx.value; drawSc(); }; sy.onchange = () => { st.sy = sy.value; drawSc(); };
  const fr = root.querySelector('.fr'); fr.id = `kv${i}-fr`; fr.oninput = () => { st.frame = +fr.value; drawMap(); };
  for (const [cls, fn] of [['.map', nearMap], ['.sc', nearSc]]) {
    const c = root.querySelector(cls);
    c.addEventListener('pointermove', e => tip(e, fn(e)));
    c.addEventListener('pointerleave', () => document.getElementById('kvtip').hidden = true);
    c.addEventListener('click', e => { const t = fn(e); if (!t) return; st.sel = t;
      if (t.f0 > st.frame || t.f1 < st.frame) { st.frame = Math.round((t.f0 + t.f1) / 2); fr.value = st.frame; } drawAll(); });
  }
}

function fit(c, aspect, hpx) {
  const w = c.clientWidth || 300, dpr = devicePixelRatio || 1, h = aspect ? Math.round(w * aspect) : hpx;
  c.style.height = h + 'px'; c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); return [g, w, h];
}
const vis = (st, t) => !st.hidden.has(t.label);
function drawAll() { drawMap(); drawSc(); drawKin(); detail(); }

function drawMap() {
  const st = S[cur], V = st.V, c = st.root.querySelector('.map'), [g, w, h] = fit(c, V.h / V.w), k = w / V.w; c._k = k;
  st.root.querySelector('.frn').textContent = st.frame;
  g.fillStyle = '#000'; g.fillRect(0, 0, w, h);
  if (st.img.complete) { g.globalAlpha = .55; g.drawImage(st.img, 0, 0, w, h); g.globalAlpha = 1; }
  const T = V.tracks.filter(t => vis(st, t)).sort((a, b) => (a === st.sel) - (b === st.sel) || (a.label === 'target') - (b.label === 'target'));
  for (const t of T) {
    g.beginPath(); t.pts.forEach((p, j) => j ? g.lineTo(p[1] * k, p[2] * k) : g.moveTo(p[1] * k, p[2] * k));
    g.strokeStyle = col(t.label); g.globalAlpha = t === st.sel ? 1 : (t.label === 'target' ? .9 : .55);
    g.lineWidth = t === st.sel ? 3 : (t.label === 'target' ? 2 : 1.1); g.stroke(); g.globalAlpha = 1;
  }
  for (const t of T) { const p = t.pts.find(q => Math.abs(q[0] - st.frame) <= 1); if (!p) continue;
    g.beginPath(); g.arc(p[1] * k, p[2] * k, t === st.sel ? 7 : 5, 0, 7); g.lineWidth = 2; g.strokeStyle = col(t.label); g.stroke(); }
}

function range(v) { v = v.filter(Number.isFinite); if (!v.length) return [0, 1]; let a = Math.min(...v), b = Math.max(...v); if (a === b) { a -= 1; b += 1; } const p = (b - a) * .06; return [a - p, b + p]; }
function ticks(a, b, n) { const s = Math.pow(10, Math.floor(Math.log10((b - a) / n))); const m = [1, 2, 5, 10].find(m => (b - a) / (s * m) <= n) * s;
  const o = []; for (let x = Math.ceil(a / m) * m; x <= b + 1e-9; x += m) o.push(+x.toFixed(6)); return o; }
function axes(g, w, h, L, B, xs, ys, xl, yl) {
  g.strokeStyle = css('--line'); g.fillStyle = css('--muted'); g.font = '10.5px ui-monospace, Consolas, monospace'; g.lineWidth = 1;
  const X = v => L + (v - xs[0]) / (xs[1] - xs[0]) * (w - L - 6), Y = v => h - B - (v - ys[0]) / (ys[1] - ys[0]) * (h - B - 6);
  for (const t of ticks(...xs, 5)) { g.beginPath(); g.moveTo(X(t), 6); g.lineTo(X(t), h - B); g.stroke(); g.textAlign = 'center'; g.fillText(t, X(t), h - B + 12); }
  for (const t of ticks(...ys, 4)) { g.beginPath(); g.moveTo(L, Y(t)); g.lineTo(w - 6, Y(t)); g.stroke(); g.textAlign = 'right'; g.fillText(t, L - 3, Y(t) + 3); }
  if (xl) { g.textAlign = 'center'; g.fillText(xl, L + (w - L) / 2, h - 1); }
  if (yl) { g.save(); g.translate(9, (h - B) / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText(yl, 0, 0); g.restore(); }
  return [X, Y];
}

function drawSc() {
  const st = S[cur], V = st.V, c = st.root.querySelector('.sc'), [g, w, h] = fit(c, .82);
  const T = V.tracks.filter(t => vis(st, t));
  const [X, Y] = axes(g, w, h, 40, 26, range(T.map(t => t.summary[st.sx])), range(T.map(t => t.summary[st.sy])), FEAT[st.sx].join(', '), FEAT[st.sy][0]);
  c._p = [];
  for (const t of T.slice().sort((a, b) => (a.label === 'target') - (b.label === 'target') || (a === st.sel) - (b === st.sel))) {
    const x = t.summary[st.sx], y = t.summary[st.sy]; if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    const r = Math.max(3, Math.min(9, Math.sqrt(t.n) / 2.3)), px = X(x), py = Y(y);
    g.beginPath(); g.arc(px, py, r, 0, 7); g.fillStyle = col(t.label); g.globalAlpha = t.label === 'target' ? .95 : .7; g.fill(); g.globalAlpha = 1;
    if (t === st.sel) { g.lineWidth = 2; g.strokeStyle = css('--text'); g.stroke(); }
    c._p.push([px, py, t]);
  }
}

function drawKin() {
  const st = S[cur], V = st.V, c = st.root.querySelector('.kin'), [g, w, h] = fit(c, null, 40), f0 = V.frames[0], f1 = V.frames[1], X = f => (f - f0) / (f1 - f0) * w;
  g.fillStyle = css('--fill'); g.fillRect(0, 4, w, 20);
  const by = Object.fromEntries(V.tracks.map(t => [t.id, t]));
  for (const [a, b, id] of V.kin) { if (id === -1) continue; const t = by[id]; g.fillStyle = t ? col(t.label) : col('none'); g.fillRect(X(a), 4, Math.max(1, X(b + 1) - X(a)), 20); }
  g.fillStyle = css('--muted'); g.font = '10.5px ui-monospace, Consolas, monospace';
  g.textAlign = 'left'; g.fillText(f0, 0, h - 2); g.textAlign = 'right'; g.fillText(f1, w, h - 2);
}

function detail() {
  const st = S[cur], V = st.V, t = st.sel, r = st.root; if (!t) return;
  r.querySelector('.dt').innerHTML = `<span class="kv-sw" style="background:${col(t.label)}"></span>Трек ${t.id}: ${LN[t.label] || t.label} <span class="c">кадры ${t.f0}–${t.f1}, ${t.n} набл., метка верна в ${Math.round(t.purity * 100)}%</span>`;
  r.querySelector('.kv-crops').innerHTML = t.crops.map(c => `<figure><img alt="кадр ${c.f}" src="data:image/png;base64,${c.png}"><figcaption>${c.f}</figcaption></figure>`).join('') || '<span class="muted">нет вырезок</span>';
  const f = v => v == null ? '—' : (+v).toFixed(Math.abs(v) < 1 ? 3 : 2);
  r.querySelector('.kv-dl').innerHTML = Object.keys(FEAT).map(k => `<div><span>${FEAT[k][0]}</span><b>${f(t.summary[k])}</b></div>`).join('');
  const box = r.querySelector('.kv-charts'); box.innerHTML = '';
  const tg = V.tracks.filter(x => x.label === 'target' && x !== t), all = [t, ...tg];
  for (const k of ['speed', 'abs_turn', 'straight', 'amp', 'size', 'rel_speed']) {
    const d = document.createElement('div'); d.innerHTML = `<div class="t">${FEAT[k][0]}, ${FEAT[k][1]}</div>`; const c = document.createElement('canvas'); d.append(c); box.append(d);
    const [g, w, h] = fit(c, null, 120), i = FI[k];
    const [X, Y] = axes(g, w, h, 36, 16, range(all.flatMap(x => x.pts.map(p => p[0]))), range(all.flatMap(x => x.pts.map(p => p[i]))), '', '');
    const line = (tr, cl, lw, a) => { g.beginPath(); let on = false;
      for (const p of tr.pts) { if (p[i] == null) { on = false; continue; } on ? g.lineTo(X(p[0]), Y(p[i])) : g.moveTo(X(p[0]), Y(p[i])); on = true; }
      g.strokeStyle = cl; g.lineWidth = lw; g.globalAlpha = a; g.stroke(); g.globalAlpha = 1; };
    tg.forEach(x => line(x, col('target'), 1.1, .5)); line(t, col(t.label), 2, 1);
  }
}

function nearMap(e) { const st = S[cur], c = st.root.querySelector('.map'), b = c.getBoundingClientRect(), k = c._k, mx = e.clientX - b.left, my = e.clientY - b.top;
  let best = null, bd = 12; for (const t of st.V.tracks.filter(t => vis(st, t))) for (const p of t.pts) { const d = Math.hypot(p[1] * k - mx, p[2] * k - my); if (d < bd) { bd = d; best = t; } } return best; }
function nearSc(e) { const c = S[cur].root.querySelector('.sc'), b = c.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
  let best = null, bd = 14; for (const [x, y, t] of c._p || []) { const d = Math.hypot(x - mx, y - my); if (d < bd) { bd = d; best = t; } } return best; }
function tip(e, t) { const el = document.getElementById('kvtip'); if (!t) { el.hidden = true; return; }
  el.hidden = false; el.style.left = Math.min(e.clientX + 12, innerWidth - 230) + 'px'; el.style.top = (e.clientY + 12) + 'px';
  el.innerHTML = `трек ${t.id} · ${LN[t.label] || t.label} · кадры ${t.f0}–${t.f1}<br>скорость ${t.summary.speed ?? '—'} · |поворот| ${t.summary.abs_turn ?? '—'}<br>яркость ${t.summary.amp ?? '—'} · диаметр ${t.summary.size ?? '—'}`; }

function show(id) { const m = /^v(\d+)$/.exec(id || ''); if (!m) return; cur = +m[1]; build(cur); requestAnimationFrame(drawAll); }
document.addEventListener('report:tab', e => show(e.detail.id));
document.addEventListener('report:theme', () => { if (cur !== null) drawAll(); });
if (window.matchMedia) matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (cur !== null) setTimeout(drawAll, 50); });
new MutationObserver(() => { if (cur !== null) drawAll(); }).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
addEventListener('resize', () => { if (cur !== null) drawAll(); });
show(location.hash.slice(5));
})();
</script>
"""


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default=os.path.join(REPO, 'runs', 'bench_x86', '0018'))
    ap.add_argument('--skills', default=os.path.join(os.path.dirname(REPO), 'skills-for-agents', 'skills', 'report'))
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.skills, 'scripts'))
    import report                                                        # noqa: E402  (the report skill)
    out = os.path.join(REPO, 'runs', 'profiles')
    P = json.load(open(os.path.join(out, 'profiles.json'), encoding='utf-8'))
    bench = json.load(open(os.path.join(a.bench, 'results.json'), encoding='utf-8'))
    page = report.render(spec(P, bench, os.path.basename(a.bench.rstrip('/\\'))))
    with open(os.path.join(out, 'index.html'), 'w', encoding='utf-8', newline='\n') as fo:
        fo.write(page)
    head = re.search(r'<head>(.*?)</head>', page, re.S).group(1)              # artifact: no <html>/<head>/<body> of its own
    body = re.search(r'<body>(.*)</body>', page, re.S).group(1)
    keep = ''.join(re.findall(r'<title>.*?</title>|<style>.*?</style>|<script>.*?</script>', head, re.S))
    with open(os.path.join(out, 'artifact.html'), 'w', encoding='utf-8', newline='\n') as fo:
        fo.write(keep + body)
    print(os.path.join(out, 'index.html'), round(len(page) / 1e6, 2), 'MB')
