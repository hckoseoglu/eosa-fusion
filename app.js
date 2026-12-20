/* Demo page of src/demo/build_site.py: draws every example from window.DEMO (data.js).  No libraries. */
(function () {
  'use strict';
  var D = window.DEMO;
  var NS = 'http://www.w3.org/2000/svg';
  var FS = D.frame_s;
  var HF = Math.round(D.horizon_ms / 1000 / FS);
  var tip = document.getElementById('tip');
  var players = [];
  var COLOR = { audio: 'c-audio', text: 'c-text', fusion: 'c-fusion', text_d0: 'c-text', text_d480: 'c-text-delay' };
  var MODEL_ORDER = ['audio', 'text', 'fusion', 'text_d0', 'text_d480'];

  // ------------------------------------------------------------------ helpers
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, cls, anchor) {
    var t = el('text', { x: x, y: y, 'class': cls || '', 'text-anchor': anchor || 'start' }, parent);
    t.textContent = s;
    return t;
  }
  function h(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function fmtClock(t) {
    var m = Math.floor(t / 60), s = t - 60 * m;
    return m + ':' + (s < 10 ? '0' : '') + s.toFixed(1);
  }
  function fmtRel(t) {
    var v = Math.round(t * 100) / 100;
    if (Math.abs(v) < 0.005) return 'at the end of the turn';
    return v < 0 ? (-v).toFixed(2) + ' s before the end' : v.toFixed(2) + ' s after the end';
  }
  var measureCtx = document.createElement('canvas').getContext('2d');
  function textW(s, px, weight) {
    measureCtx.font = (weight || 400) + ' ' + px + 'px system-ui, -apple-system, "Segoe UI", sans-serif';
    return measureCtx.measureText(s).width;
  }
  function lanes(items, nLanes, gap) {   // greedy: items {x0, x1} sorted by x0 -> lane index (or -1)
    var right = [];
    for (var i = 0; i < nLanes; i++) right.push(-1e9);
    items.forEach(function (it) {
      it.lane = -1;
      for (var l = 0; l < nLanes; l++) if (it.x0 >= right[l] + gap) { it.lane = l; right[l] = it.x1; break; }
    });
    return items;
  }
  function showTip(nodes, cx, cy) {
    tip.replaceChildren.apply(tip, nodes);
    tip.hidden = false;
    var r = tip.getBoundingClientRect();
    var x = cx + 14, y = cy + 14;
    if (x + r.width > window.innerWidth - 8) x = cx - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = cy - r.height - 14;
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = Math.max(8, y) + 'px';
  }
  function hideTip() { tip.hidden = true; }

  // ------------------------------------------------------------------ theme
  (function theme() {
    var btn = document.getElementById('theme');
    var root = document.documentElement;
    function current() {
      var t = root.getAttribute('data-theme');
      if (t) return t;
      return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }
    function label() { btn.textContent = current() === 'dark' ? 'Light mode' : 'Dark mode'; }
    try { var saved = localStorage.getItem('epa-demo-theme'); if (saved) root.setAttribute('data-theme', saved); } catch (e) { /* no storage */ }
    label();
    btn.addEventListener('click', function () {
      var next = current() === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('epa-demo-theme', next); } catch (e) { /* no storage */ }
      label();
    });
    if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', label);
  })();

  // ------------------------------------------------------------------ the key: two small sketches, on time and too early
  (function howto() {
    var box = document.getElementById('howto-fig');
    var W = 640, Hh = 132, gap = 40, pw = (W - gap) / 2;
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + Hh, role: 'img' }, box);
    var curves = {
      on: [0.04, 0.05, 0.05, 0.06, 0.07, 0.08, 0.08, 0.1, 0.12, 0.11, 0.12, 0.14, 0.16, 0.2, 0.26, 0.5, 0.68, 0.8, 0.86, 0.9],
      early: [0.04, 0.05, 0.08, 0.14, 0.3, 0.52, 0.36, 0.2, 0.14, 0.12, 0.12, 0.14, 0.18, 0.24, 0.32, 0.52, 0.66, 0.78, 0.84, 0.88]
    };
    [['on', 'On time', 15], ['early', 'Too early: wasted work', 5]].forEach(function (spec, i) {
      var x0 = i * (pw + gap), n = 20, end = 20, y0 = 26, y1 = 104, thr = 0.4;
      function X(f) { return x0 + f / n * pw; }
      function Y(p) { return y1 - p * (y1 - y0); }
      el('rect', { x: X(end - HF), y: y0 - 4, width: X(end) - X(end - HF), height: y1 - y0 + 4, 'class': 'win' }, svg);
      el('rect', { x: X(end - HF), y: y0 - 4, width: X(end - HF + 2) - X(end - HF), height: y1 - y0 + 4, 'class': 'ontime' }, svg);
      el('line', { x1: x0, x2: X(end), y1: y1, y2: y1, 'class': 'axisline' }, svg);
      el('line', { x1: X(end), x2: X(end), y1: y0 - 4, y2: y1, 'class': 'endline' }, svg);
      el('line', { x1: x0, x2: X(end), y1: Y(thr), y2: Y(thr), 'class': 'thr s-text' }, svg);
      var p = curves[spec[0]], d = '';
      p.forEach(function (v, f) { d += (f ? 'L' : 'M') + X(f).toFixed(1) + ' ' + Y(v).toFixed(1) + 'H' + X(f + 1).toFixed(1); });
      el('path', { d: d, 'class': 'curve s-text' }, svg);
      var ff = spec[2];
      el('circle', { cx: X(ff + 0.5), cy: Y(p[ff]), r: 5, 'class': 'fire f-text' }, svg);
      txt(svg, x0, 12, spec[1], 'outlab');
      txt(svg, x0, Y(thr) - 5, 'threshold', 'muted');
      txt(svg, (X(end - HF) + X(end)) / 2, y1 + 15, 'last 480 ms', 'muted', 'middle');
      txt(svg, X(end), y1 + 15, '', 'muted');
      txt(svg, X(end), y0 - 8, 'end', 'muted', 'end');
    });
  })();

  // ------------------------------------------------------------------ one example
  function buildExample(ex, idx, host) {
    var sec = h('section', 'example', host);
    sec.id = ex.type;
    h('p', 'ex-sentence', sec, ex.sentence);

    var player = h('div', 'player', sec);
    var btn = h('button', 'play', player);
    btn.type = 'button';
    var clock = h('span', 'clock', player, '0:00.0 / ' + fmtClock(ex.clip_len_s));
    var q = h('q', 'transcript', player, ex.transcript);
    q.setAttribute('lang', 'en');

    var models = MODEL_ORDER.filter(function (m) { return ex.curves[m]; });
    var legend = h('div', 'legend', sec);
    models.forEach(function (m) {
      var c = ex.curves[m], it = h('span', 'item', legend);
      h('span', 'key key-' + m, it);
      h('span', 'name', it, D.models[m].label);
      h('b', 'out out-' + c.outcome.kind, it, c.outcome.label);
    });

    var wrap = h('div', 'figwrap', sec);
    var scroller = h('div', 'figscroll', wrap);
    h('p', 'scrollhint', wrap, 'Scroll sideways to see the whole turn.');

    var audio = new Audio();
    audio.preload = 'auto';
    // load the whole clip into memory: a server without range requests (python -m http.server) gives a stream that cannot seek
    if (window.fetch && location.protocol !== 'file:') {
      fetch(ex.clip).then(function (r) { if (!r.ok) throw new Error(r.status); return r.blob(); })
        .then(function (b) { audio.src = URL.createObjectURL(b); })
        .catch(function () { audio.src = ex.clip; });
    } else audio.src = ex.clip;
    var st = { t: null, hover: null, raf: 0 };   // t: cursor time (s) or null = idle (everything shown)
    var api = { stop: function () { audio.pause(); } };
    players.push(api);

    function setBtn() {
      btn.replaceChildren();
      var ic = el('svg', { viewBox: '0 0 14 14', 'aria-hidden': 'true' }, btn);
      if (audio.paused) el('path', { d: 'M3 1.5v11l9.5-5.5z' }, ic);
      else { el('rect', { x: 2.5, y: 1.5, width: 3.2, height: 11, rx: 0.8 }, ic); el('rect', { x: 8.3, y: 1.5, width: 3.2, height: 11, rx: 0.8 }, ic); }
      btn.appendChild(document.createTextNode(audio.paused ? 'Play' : 'Pause'));
      btn.setAttribute('aria-label', (audio.paused ? 'Play' : 'Pause') + ' example ' + (idx + 1));
    }
    function playFrom(t) {
      players.forEach(function (p) { if (p !== api) p.stop(); });
      function go() {
        audio.currentTime = t;
        update(t);
        var pr = audio.play();
        if (pr && pr.catch) pr.catch(function () { /* blocked or interrupted */ });
      }
      if (audio.readyState >= 1) go(); else audio.addEventListener('loadedmetadata', go, { once: true });
    }
    setBtn();
    btn.addEventListener('click', function () {
      if (audio.paused) {
        var t = (st.t === null || audio.ended || audio.currentTime >= ex.clip_len_s - 0.05) ? 0 : audio.currentTime;
        playFrom(t);
      } else audio.pause();
    });
    audio.addEventListener('play', function () { setBtn(); tick(); });
    audio.addEventListener('pause', function () { setBtn(); cancelAnimationFrame(st.raf); if (!audio.ended) update(audio.currentTime); });
    audio.addEventListener('ended', function () { setBtn(); cancelAnimationFrame(st.raf); update(null); });
    function tick() {
      update(audio.currentTime);
      if (!audio.paused) st.raf = requestAnimationFrame(tick);
    }

    var G = null;

    function draw() {
      var avail = scroller.clientWidth || 800;
      var minW = Math.max(520, Math.round(ex.n_frames * 5.6));
      var W = Math.max(avail, minW);
      scroller.classList.toggle('scrolls', W > avail + 1);
      scroller.replaceChildren();
      var padL = 6, padR = 10;
      function X(t) { return padL + t / ex.clip_len_s * (W - padL - padR); }
      function XF(f) { return X(f * FS); }
      var svg = el('svg', { 'class': 'fig', width: W, tabindex: 0, role: 'img',
        'aria-label': 'Example ' + (idx + 1) + ': the audio, the words the text model receives, and each model’s probability over time.' }, scroller);
      var defs = el('defs', {}, svg);
      var cid = 'rv' + idx;
      var clipRect = el('rect', { x: 0, y: 0, width: W, height: 4000 }, el('clipPath', { id: cid }, defs));
      var bg = el('g', {}, svg), mid = el('g', {}, svg), top = el('g', {}, svg);
      var stick = el('g', { 'class': 'stick' });
      var gated = [], ghosts = [];
      var s0 = ex.turn_frames[0], s1 = ex.turn_frames[1], wf = ex.window_first, tEnd = ex.end_s;
      function streamed(build) {
        var ghost = el('g', { opacity: 0.2 }, mid);
        build(ghost);
        build(el('g', { 'clip-path': 'url(#' + cid + ')' }, mid));
        ghosts.push(ghost);
      }
      function rowLabel(y, s) { txt(stick, padL, y, s, 'rowlab'); }

      var y = 22;
      // --- audio: the user dark, the system light behind it
      rowLabel(y - 6, 'audio: caller, with the assistant in grey');
      var wh = 44, wmid = y + 4 + wh / 2;
      function wavePath(env, mid0, half) {
        var r = ex.wave.rate, n = env.length, up = 'M' + X(0) + ' ' + mid0, dn = '', maxv = 1e-6, i;
        for (i = 0; i < n; i++) maxv = Math.max(maxv, env[i]);
        var sc = half / maxv;
        for (i = 0; i < n; i++) up += 'L' + X(i / r).toFixed(1) + ' ' + (mid0 - Math.max(0.4, env[i] * sc)).toFixed(1);
        for (i = n - 1; i >= 0; i--) dn += 'L' + X(i / r).toFixed(1) + ' ' + (mid0 + Math.max(0.4, env[i] * sc)).toFixed(1);
        return up + dn + 'Z';
      }
      var sysP = wavePath(ex.wave.system, wmid, wh / 2 * 0.6), userP = wavePath(ex.wave.user, wmid, wh / 2);
      streamed(function (g) { el('path', { d: sysP, 'class': 'wave-sys' }, g); el('path', { d: userP, 'class': 'wave-user' }, g); });
      y = wmid + wh / 2 + 14;

      // --- the words, in the frame they reach the text model
      var tokenAt = {};
      ex.streams.forEach(function (sm) {
        y += 12;
        rowLabel(y, ex.streams.length > 1 ? (sm.delay_ms ? 'words, ' + sm.delay_ms + ' ms late' : 'words, no delay') : 'words the text model has received');
        var map = {}; tokenAt[sm.delay_ms] = map;
        var words = [];
        sm.events.forEach(function (ev) {
          var f = ex.stream_first_frame + ev.f;
          if (ev.kind !== 'word') return;
          (map[f] = map[f] || []).push(ev.w);
          var c = XF(f + 1), tw = textW(ev.w, 12.5, 500);
          words.push({ w: ev.w, f: f, c: c, x0: c - tw, x1: c });
        });
        (sm.after || []).forEach(function (ev) {
          var f = ex.stream_first_frame + ev.f;
          if (f >= ex.n_frames) return;
          (map[f] = map[f] || []).push(ev.w + ' (too late)');
          var c = XF(f + 1), tw = textW(ev.w, 12.5, 500);
          words.push({ w: ev.w, f: f, c: c, x0: c - tw, x1: c, late: true });
        });
        words.sort(function (a, b) { return a.x0 - b.x0; });
        lanes(words, 2, 6);
        var base = y + 40;
        el('line', { x1: XF(s0), x2: XF(s1 + 1), y1: base, y2: base, 'class': 'axisline' }, bg);
        var firstLate = null;
        words.forEach(function (it) {
          var g = el('g', {}, mid);
          var ty = base - 8 - (it.lane < 0 ? 1 : it.lane) * 15;
          if (it.lane >= 0) txt(g, it.c - 1, ty, it.w, it.late ? 'word after' : 'word', 'end');
          el('circle', { cx: it.c, cy: base, r: 3, 'class': it.late ? 'arrive after' : 'arrive' + (sm.delay_ms ? ' late' : '') }, g);
          if (it.late && firstLate === null) firstLate = it;
          gated.push([g, (it.f + 1) * FS]);
        });
        if (firstLate) {      // the simple marker: these words come after the turn has ended, the model never sees them
          var lg = el('g', {}, top);
          txt(lg, X(tEnd) + 6, base + 14, 'too late', 'latelab');
          gated.push([lg, (firstLate.f + 1) * FS]);
        }
        y = base + 22;
      });

      // --- the models' output
      y += 26;
      rowLabel(y - 10, 'probability that the turn ends within 480 ms');
      var py0 = y, ph = 150, py1 = py0 + ph;
      var pmax = 0;
      models.forEach(function (m) { pmax = Math.max(pmax, ex.curves[m].thr); for (var f = s0; f <= s1; f++) pmax = Math.max(pmax, ex.curves[m].p[f]); });
      var ymax = Math.min(1, Math.ceil(pmax * 1.08 / 0.25) * 0.25);
      function Y(p) { return py1 - p / ymax * ph; }
      el('line', { x1: padL, x2: W - padR, y1: py1, y2: py1, 'class': 'axisline' }, bg);
      el('line', { x1: padL, x2: W - padR, y1: py0, y2: py0, 'class': 'gridline' }, bg);
      txt(top, W - padR, py0 + 12, ymax.toFixed(ymax < 1 ? 2 : 0), 'tick', 'end');
      txt(top, W - padR, py1 - 4, '0', 'tick', 'end');
      models.forEach(function (m) {
        var c = ex.curves[m], d = '';
        for (var f = s0; f <= s1; f++) d += (f === s0 ? 'M' : 'L') + XF(f).toFixed(1) + ' ' + Y(c.p[f]).toFixed(1) + 'H' + XF(f + 1).toFixed(1);
        el('line', { x1: XF(s0), x2: XF(s1 + 1), y1: Y(c.thr), y2: Y(c.thr), 'class': 'thr s-' + m }, bg);
        streamed(function (g) { el('path', { d: d, 'class': 'curve s-' + m }, g); });
        var o = c.outcome;
        if (o.first !== null && o.first !== undefined) {
          var gm = el('g', {}, top);
          el('circle', { cx: XF(o.first + 0.5), cy: Y(c.p[o.first]), r: 5.5, 'class': 'fire f-' + m }, gm);
          gated.push([gm, (o.first + 1) * FS]);
        }
      });

      // x axis: whole seconds before / after the end of the turn
      var axY = py1 + 18;
      for (var v = Math.ceil(-tEnd); v <= Math.floor(ex.clip_len_s - tEnd) + 1e-6; v += 1) {
        var tx = X(tEnd + v);
        if (tx < padL + 4 || tx > W - padR - 4) continue;
        txt(top, tx, axY, v === 0 ? 'end' : (v < 0 ? '−' + (-v) + ' s' : '+' + v + ' s'), 'tick', 'middle');
      }

      // window across the whole figure, end of turn
      var yTop = 8, Htot = axY + 8;
      var win = el('rect', { x: XF(wf), y: yTop, width: XF(s1 + 1) - XF(wf), height: py1 - yTop, 'class': 'win' });
      var ot = el('rect', { x: XF(wf), y: yTop, width: XF(wf + D.collar + 1) - XF(wf), height: py1 - yTop, 'class': 'ontime' });
      bg.insertBefore(ot, bg.firstChild);
      bg.insertBefore(win, bg.firstChild);
      el('line', { x1: X(tEnd), x2: X(tEnd), y1: yTop, y2: py1, 'class': 'endline' }, top);
      svg.setAttribute('height', Htot);
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + Htot);

      var cursor = el('line', { x1: 0, x2: 0, y1: yTop, y2: py1, 'class': 'cursor', visibility: 'hidden' }, top);
      var cross = el('line', { x1: 0, x2: 0, y1: yTop, y2: py1, 'class': 'cross', visibility: 'hidden' }, top);
      svg.appendChild(stick);
      var hit = el('rect', { x: 0, y: 0, width: W, height: Htot, 'class': 'hit' }, svg);

      function timeAt(clientX) {
        var r = svg.getBoundingClientRect();
        return Math.max(0, Math.min(ex.clip_len_s - 0.01, (clientX - r.left - padL) / (W - padL - padR) * ex.clip_len_s));
      }
      function tipFor(f) {
        var rows = [h('div', 't-h', null, fmtRel((f + 1) * FS - tEnd))];
        if (f >= s0 && f <= s1) {
          models.forEach(function (m) {
            var c = ex.curves[m], p = c.p[f], r = h('div', 't-row');
            var k = h('span', 'lk', r); k.style.background = 'var(--' + COLOR[m] + ')';
            h('b', null, r, p.toFixed(2));
            h('span', null, r, D.models[m].label + (p > c.thr ? ' · above its threshold' : ''));
            rows.push(r);
          });
          ex.streams.forEach(function (sm) {
            var w = (tokenAt[sm.delay_ms] || {})[f];
            if (w) rows.push(h('div', 't-row', null, (ex.streams.length > 1 ? (sm.delay_ms ? 'with delay: ' : 'no delay: ') : 'new word: ') + '“' + w.join(' ') + '”'));
          });
        } else rows.push(h('div', 't-row', null, 'Outside the user’s turn.'));
        return rows;
      }
      function hover(f, cx, cy) {
        st.hover = f;
        cross.setAttribute('x1', XF(f + 0.5)); cross.setAttribute('x2', XF(f + 0.5));
        cross.setAttribute('visibility', 'visible');
        showTip(tipFor(f), cx, cy);
      }
      hit.addEventListener('pointermove', function (e) { hover(Math.min(ex.n_frames - 1, Math.floor(timeAt(e.clientX) / FS)), e.clientX, e.clientY); });
      hit.addEventListener('pointerleave', function () { cross.setAttribute('visibility', 'hidden'); hideTip(); st.hover = null; });
      hit.addEventListener('pointerdown', function (e) { e.preventDefault(); });   // a mouse click does not focus the figure
      hit.addEventListener('click', function (e) { playFrom(timeAt(e.clientX)); });
      svg.addEventListener('keydown', function (e) {
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          var f = st.hover === null ? s0 : st.hover + (e.key === 'ArrowLeft' ? -1 : 1);
          f = Math.max(0, Math.min(ex.n_frames - 1, f));
          var r = svg.getBoundingClientRect();
          hover(f, r.left + XF(f + 0.5), r.top + py0);
          e.preventDefault();
        } else if (e.key === 'Enter') { playFrom(st.hover === null ? 0 : st.hover * FS); e.preventDefault(); }
        else if (e.key === ' ') { btn.click(); e.preventDefault(); }
        else if (e.key === 'Escape') { cross.setAttribute('visibility', 'hidden'); hideTip(); }
      });
      svg.addEventListener('blur', function () { cross.setAttribute('visibility', 'hidden'); hideTip(); st.hover = null; });

      scroller.onscroll = function () { stick.setAttribute('transform', 'translate(' + scroller.scrollLeft + ' 0)'); };
      if (W > avail + 1) scroller.scrollLeft = Math.max(0, X(tEnd) + 0.25 * avail - avail);   // narrow screen: show the end of the turn
      scroller.onscroll();
      G = { X: X, clipRect: clipRect, cursor: cursor, gated: gated, ghosts: ghosts, W: W };
      update(st.t);
    }

    function update(t) {
      st.t = t;
      if (!G) return;
      var idle = t === null;
      clock.textContent = fmtClock(idle ? 0 : t) + ' / ' + fmtClock(ex.clip_len_s);
      G.clipRect.setAttribute('width', idle ? G.W : Math.max(0, G.X(t)));
      G.ghosts.forEach(function (g) { g.setAttribute('visibility', idle ? 'hidden' : 'visible'); });
      G.cursor.setAttribute('visibility', idle ? 'hidden' : 'visible');
      if (!idle) { G.cursor.setAttribute('x1', G.X(t)); G.cursor.setAttribute('x2', G.X(t)); }
      for (var i = 0; i < G.gated.length; i++) {
        if (idle || t >= G.gated[i][1] - 1e-6) G.gated[i][0].classList.remove('future');
        else G.gated[i][0].classList.add('future');
      }
    }

    if (scroller.clientWidth > 0) draw();
    if (window.ResizeObserver) {
      var lastW = scroller.clientWidth;
      new ResizeObserver(function () {
        if (Math.abs(scroller.clientWidth - lastW) > 2) { lastW = scroller.clientWidth; draw(); }
      }).observe(scroller);
    } else draw();
    sec.setAttribute('role', 'tabpanel');
    sec.setAttribute('aria-labelledby', 'tab-' + ex.type);
    return sec;
  }

  var host = document.getElementById('examples');
  var bar = document.getElementById('tabs');
  var tabs = [], secs = [];
  D.examples.forEach(function (ex, i) {
    Object.keys(ex.curves).forEach(function (m) { ex.curves[m].thr = D.models[m].thr; });
    var b = h('button', 'tab', bar);
    b.type = 'button';
    b.id = 'tab-' + ex.type;
    b.setAttribute('role', 'tab');
    b.setAttribute('aria-controls', ex.type);
    h('span', 'tab-num', b, String(i + 1));
    b.appendChild(document.createTextNode(ex.title));
    tabs.push(b);
    secs.push(buildExample(ex, i, host));
  });
  function select(i, focus) {
    players.forEach(function (p) { p.stop(); });
    tabs.forEach(function (b, j) {
      b.setAttribute('aria-selected', j === i ? 'true' : 'false');
      b.tabIndex = j === i ? 0 : -1;
      secs[j].hidden = j !== i;
    });
    if (focus) tabs[i].focus();
    try { history.replaceState(null, '', '#' + D.examples[i].type); } catch (e) { /* file:// */ }
  }
  tabs.forEach(function (b, i) {
    b.addEventListener('click', function () { select(i); });
    b.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        select((i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length, true);
        e.preventDefault();
      }
    });
  });
  var start = D.examples.findIndex(function (ex) { return '#' + ex.type === location.hash; });
  select(start < 0 ? 0 : start);
})();
