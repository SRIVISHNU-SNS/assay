(() => {
  'use strict';

  const $ = (s, c = document) => c.querySelector(s);
  const $$ = (s, c = document) => Array.from(c.querySelectorAll(s));
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const nf = new Intl.NumberFormat('en-US');

  // -----------------------------
  // Number counters (tabular, settle on the exact value)
  // -----------------------------
  function fmtNum(v, dec) {
    const parts = (dec ? v.toFixed(dec) : String(Math.round(v))).split('.');
    return nf.format(parseInt(parts[0], 10)) + (parts[1] ? '.' + parts[1] : '');
  }
  function runCounters(root) {
    if (!root) return;
    $$('[data-count]', root).forEach((el) => {
      const target = parseFloat(el.dataset.count);
      const dec = parseInt(el.dataset.dec || '0', 10);
      const dur = parseInt(el.dataset.dur || '900', 10);
      const delay = parseInt(el.dataset.delay || '0', 10);
      if (calm) { el.textContent = fmtNum(target, dec); return; }
      if (el._raf) cancelAnimationFrame(el._raf);
      el.textContent = fmtNum(0, dec);
      const t0 = performance.now() + delay;
      const tick = (now) => {
        const t = Math.max(0, Math.min(1, (now - t0) / dur));
        const e = 1 - Math.pow(1 - t, 3);
        el.textContent = fmtNum(target * e, dec);
        if (t < 1) el._raf = requestAnimationFrame(tick);
        else { el.textContent = fmtNum(target, dec); el._raf = 0; }
      };
      el._raf = requestAnimationFrame(tick);
    });
  }

  // -----------------------------
  // Header state (wine over hero)
  // -----------------------------
  const bar = $('[data-bar]');
  const hero = document.querySelector('.st');
  function syncBar() {
    if (!bar) return;
    const threshold = hero ? Math.max(40, hero.offsetHeight - bar.offsetHeight - 1) : 80;
    const onWine = window.scrollY < threshold;
    bar.classList.toggle('bar-on-wine', onWine);
  }
  window.addEventListener('scroll', syncBar, { passive: true });
  window.addEventListener('resize', syncBar);

  // -----------------------------
  // Reveal on scroll (hero items animate in on load)
  // -----------------------------
  const revealEls = $$('[data-reveal]');
  const loadEls = revealEls.filter(el => el.getAttribute('data-reveal') === 'load');
  const scrollEls = revealEls.filter(el => el.getAttribute('data-reveal') !== 'load');
  requestAnimationFrame(() => requestAnimationFrame(() => {
    loadEls.forEach(el => el.classList.add('is-visible'));
    runCounters($('.st'));
  }));
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          e.target.classList.add('is-visible');
          io.unobserve(e.target);
        }
      }
    }, { threshold: 0.1, rootMargin: '0px 0px -36px 0px' });
    scrollEls.forEach(el => io.observe(el));
  } else {
    scrollEls.forEach(el => el.classList.add('is-visible'));
  }

  // -----------------------------
  // Mobile menu
  // -----------------------------
  const menu = $('[data-menu]');
  const rooms = $('#site-rooms');
  if (menu && rooms) {
    const setMenu = (open) => {
      menu.setAttribute('aria-expanded', String(open));
      rooms.classList.toggle('is-open', open);
      document.body.classList.toggle('menu-open', open);
    };
    menu.addEventListener('click', () => {
      setMenu(menu.getAttribute('aria-expanded') !== 'true');
    });
    rooms.addEventListener('click', (e) => {
      if (e.target.closest('a')) setMenu(false);
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && rooms.classList.contains('is-open')) {
        setMenu(false);
        menu.focus();
      }
    });
    window.addEventListener('resize', () => {
      if (window.innerWidth > 980 && rooms.classList.contains('is-open')) setMenu(false);
    });
  }

  // -----------------------------
  // Copy prompt buttons
  // -----------------------------
  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); document.body.removeChild(ta); return true; }
      catch { document.body.removeChild(ta); return false; }
    }
  }

  $$('[data-copy]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const text = btn.getAttribute('data-copy') || '';
      const label = btn.querySelector('[data-sp-label]') || btn.querySelector('.sp-label');
      const ok = await copyText(text);
      if (label) {
        const old = label.textContent;
        label.textContent = ok ? 'Copied' : 'Copy failed';
        setTimeout(() => { label.textContent = old; }, 1400);
      }
    });
  });

  $$('[data-copy-target]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const sel = btn.getAttribute('data-copy-target');
      const target = sel ? document.querySelector(sel) : null;
      const text = target ? target.textContent.trim() : '';
      const label = btn.querySelector('.prompt-copy-label') || btn;
      const ok = await copyText(text);
      const old = label.textContent;
      label.textContent = ok ? 'Copied' : 'Copy failed';
      setTimeout(() => { label.textContent = old; }, 1400);
    });
  });

  // -----------------------------
  // Bench tabs
  // -----------------------------
  const bench = $('[data-bn]');
  if (bench) {
    const tabs = $$('.bn-tab[data-bn-tab]', bench);
    const panels = $$('.bn-panel[data-bn-panel]', bench);
    const dwell = 9000;
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let idx = Math.max(0, tabs.findIndex(t => t.classList.contains('is-on')));
    let timer = null;
    let paused = false;
    let inView = true;

    function show(i, user = false) {
      idx = (i + tabs.length) % tabs.length;
      tabs.forEach((t, j) => {
        const on = j === idx;
        t.classList.toggle('is-on', on);
        t.setAttribute('aria-selected', String(on));
        t.setAttribute('tabindex', on ? '0' : '-1');
      });
      panels.forEach((p, j) => {
        const on = j === idx;
        p.classList.toggle('is-on', on);
        p.toggleAttribute('inert', !on);
        p.setAttribute('aria-hidden', String(!on));
      });
      if (user) restart();
    }
    function restart() {
      clearTimeout(timer);
      if (paused || !inView || calm) return;
      timer = setTimeout(() => { show(idx + 1); restart(); }, dwell);
    }
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => show(i, true));
      t.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowDown' || e.key === 'ArrowRight') { e.preventDefault(); show(i + 1, true); tabs[idx].focus(); }
        else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') { e.preventDefault(); show(i - 1, true); tabs[idx].focus(); }
        else if (e.key === 'Home') { e.preventDefault(); show(0, true); tabs[idx].focus(); }
        else if (e.key === 'End') { e.preventDefault(); show(tabs.length - 1, true); tabs[idx].focus(); }
      });
    });
    bench.addEventListener('mouseenter', () => { paused = true; clearTimeout(timer); });
    bench.addEventListener('mouseleave', () => { paused = false; restart(); });
    bench.addEventListener('focusin', () => { paused = true; clearTimeout(timer); });
    bench.addEventListener('focusout', () => { paused = false; restart(); });
    if ('IntersectionObserver' in window) {
      new IntersectionObserver((entries) => {
        for (const e of entries) {
          inView = e.isIntersecting;
          if (inView) restart(); else clearTimeout(timer);
        }
      }, { threshold: 0.2 }).observe(bench);
    }
    show(idx);
    restart();
  }

  // -----------------------------
  // How-it-works flow (timed, pausable, clickable)
  // -----------------------------
  (function flowChoreo() {
    const flow = $('[data-flow]');
    if (!flow) return;
    const tabs = $$('[data-flow-tab]', flow);
    const panels = $$('[data-flow-panel]', flow);
    const segs = $$('[data-flow-seg]', flow);
    const num = $('[data-flow-num]', flow);
    if (!tabs.length || !panels.length) return;
    if (calm) {
      const hint = $('.flow-hint', flow);
      if (hint) hint.textContent = 'Click a step or use the arrow keys to move through the audit.';
    }
    let idx = 0;
    let live = false;
    let started = false;

    function armProgress() {
      segs.forEach((s) => {
        const bar = s.firstElementChild;
        if (bar) bar.classList.remove('is-run');
      });
      if (!live || calm) return;
      const bar = segs[idx] && segs[idx].firstElementChild;
      if (bar) { void bar.offsetWidth; bar.classList.add('is-run'); }
    }

    function apply(i) {
      idx = (i + tabs.length) % tabs.length;
      tabs.forEach((t, j) => {
        const on = j === idx;
        t.classList.toggle('is-on', on);
        t.setAttribute('aria-selected', String(on));
        t.setAttribute('tabindex', on ? '0' : '-1');
      });
      panels.forEach((p, j) => {
        const on = j === idx;
        p.classList.toggle('is-on', on);
        p.toggleAttribute('inert', !on);
        p.setAttribute('aria-hidden', String(!on));
      });
      segs.forEach((s, j) => {
        s.classList.toggle('is-on', j === idx);
        s.classList.toggle('is-done', j < idx);
        const bar = s.firstElementChild;
        if (bar) bar.classList.remove('is-run');
      });
      if (num) num.textContent = String(idx + 1).padStart(2, '0');
      armProgress();
    }

    function show(i, replay) {
      if (replay) {
        panels.forEach((p) => p.classList.remove('is-on'));
        void flow.offsetWidth;
      }
      apply(i);
      if (live) runCounters(panels[idx]);
    }

    function setLive(v) {
      if (live === v) return;
      live = v;
      flow.classList.toggle('is-live', live);
      if (live) {
        if (!started) { started = true; show(idx, true); }
        else armProgress();
      } else {
        segs.forEach((s) => {
          const bar = s.firstElementChild;
          if (bar) bar.classList.remove('is-run');
        });
      }
    }

    tabs.forEach((t, i) => {
      t.addEventListener('click', () => show(i, true));
      t.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowDown' || e.key === 'ArrowRight') { e.preventDefault(); show(i + 1, true); tabs[idx].focus(); }
        else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') { e.preventDefault(); show(i - 1, true); tabs[idx].focus(); }
        else if (e.key === 'Home') { e.preventDefault(); show(0, true); tabs[idx].focus(); }
        else if (e.key === 'End') { e.preventDefault(); show(tabs.length - 1, true); tabs[idx].focus(); }
      });
    });

    flow.addEventListener('animationend', (e) => {
      if (e.animationName === 'seg-fill' && !calm && live) show(idx + 1, false);
    });

    if ('IntersectionObserver' in window) {
      new IntersectionObserver((entries) => {
        for (const e of entries) setLive(e.isIntersecting && !document.hidden);
      }, { threshold: 0.22 }).observe(flow);
    } else {
      setLive(true);
    }
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        segs.forEach((s) => {
          const bar = s.firstElementChild;
          if (bar) bar.classList.remove('is-run');
        });
      } else if (live) {
        armProgress();
      }
    });

    apply(0);
  })();

  // -----------------------------
  // Bound calculator (drag rails + presets)
  // -----------------------------
  (function calculator() {
    const root = $('[data-calc]');
    if (!root) return;

    // --- special functions / statistics ---
    function lnGamma(z) {
      const p = [
        676.5203681218851, -1259.1392167224028, 771.32342877765313,
        -176.61502916214059, 12.507343278686905, -0.13857109526572012,
        9.9843695780195716e-6, 1.5056327351493116e-7
      ];
      if (z < 0.5) return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - lnGamma(1 - z);
      z -= 1;
      let x = 0.99999999999980993;
      for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
      const t = z + p.length - 0.5;
      return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
    }
    function lnChoose(n, k) {
      if (k < 0 || k > n) return -Infinity;
      if (k === 0 || k === n) return 0;
      return lnGamma(n + 1) - lnGamma(k + 1) - lnGamma(n - k + 1);
    }
    function hypergeomPMF(W, d, n, k) {
      const lnP = lnChoose(d, k) + lnChoose(W - d, n - k) - lnChoose(W, n);
      return Math.exp(lnP);
    }
    function hypergeomLowerTail(W, d, n, z) {
      if (z < 0) return 0;
      const maxK = Math.min(n, d);
      if (z >= maxK) return 1;
      let s = 0;
      for (let k = 0; k <= z && k <= maxK; k++) s += hypergeomPMF(W, d, n, k);
      return Math.min(1, Math.max(0, s));
    }
    function hypergeomUpper(W, n, z, delta) {
      if (z < 0 || z > n) return null;
      if (n > W) return null;
      if (W > 1000000 || n > 2000) return null;
      if (z === n) return W;
      let lo = 0, hi = W, ans = 0;
      while (lo <= hi) {
        const mid = Math.floor((lo + hi) / 2);
        const tail = hypergeomLowerTail(W, mid, n, z);
        if (tail > delta) { ans = mid; lo = mid + 1; } else { hi = mid - 1; }
      }
      return ans;
    }
    function betacf(a, b, x) {
      const MAXIT = 200, EPS = 3e-14, FPMIN = 1e-300;
      let qab = a + b, qap = a + 1, qam = a - 1;
      let c = 1;
      let d = 1 - qab * x / qap;
      if (Math.abs(d) < FPMIN) d = FPMIN;
      d = 1 / d;
      let h = d;
      for (let m = 1; m <= MAXIT; m++) {
        const m2 = 2 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
        c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
        d = 1 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
        c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
        d = 1 / d;
        const del = d * c;
        h *= del;
        if (Math.abs(del - 1.0) < EPS) break;
      }
      return h;
    }
    function regIncBeta(x, a, b) {
      if (x <= 0) return 0;
      if (x >= 1) return 1;
      const bt = Math.exp(lnGamma(a + b) - lnGamma(a) - lnGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
      if (x < (a + 1) / (a + b + 2)) return bt * betacf(a, b, x) / a;
      return 1 - bt * betacf(b, a, 1 - x) / b;
    }
    function binomCDF(n, p, k) {
      if (k < 0) return 0;
      if (k >= n) return 1;
      return regIncBeta(1 - p, n - k, k + 1);
    }
    function binomUpper(n, z, delta) {
      if (z >= n) return 1;
      if (z < 0) return 0;
      let lo = 0, hi = 1;
      for (let i = 0; i < 90; i++) {
        const mid = (lo + hi) / 2;
        const cdf = binomCDF(n, mid, z);
        if (cdf > delta) lo = mid; else hi = mid;
      }
      return (lo + hi) / 2;
    }

    // --- state + elements ---
    const state = { k: 6382, s: 2, n: 366, z: 9, budget: 5, alpha: 0.05, note: '' };
    const out = {
      bound: $('#bound-value'),
      binom: $('#binom-value'),
      verdict: $('[data-calc-verdict]', root),
      line: $('#delta-status'),
      wrong: $('#calc-wrong'),
      sampled: $('#calc-sampled'),
      pop: $('#calc-pop'),
      note: $('#calc-note'),
      gaugeFill: $('#gauge-fill'),
      gaugeBudget: $('#gauge-budget'),
      gaugeMax: $('#gauge-max'),
      caseLabel: $('[data-calc-case]', root)
    };

    const fmt = (key, v) => {
      if (key === 'k' || key === 'n' || key === 'z') return Math.round(v).toLocaleString('en-US');
      if (key === 'budget') return Number(v).toFixed(1) + '%';
      return String(v);
    };

    const drags = {};
    $$('.bnd-drag', root).forEach(el => {
      const key = el.getAttribute('data-drag');
      if (!key) return;
      drags[key] = {
        key, el,
        min: Number(el.getAttribute('data-min')),
        max: Number(el.getAttribute('data-max')),
        step: Number(el.getAttribute('data-step')) || 1,
        scale: el.getAttribute('data-scale') || 'linear',
        out: $('[data-drag-out]', el),
        rail: $('[data-drag-rail]', el),
        maxLabel: $('[data-drag-max]', el)
      };
    });

    let raf = 0;
    function requestRender() {
      if (raf) return;
      raf = requestAnimationFrame(() => { raf = 0; render(); });
    }

    function toFrac(d, v) {
      if (d.scale === 'log') {
        const lmin = Math.log(d.min), lmax = Math.log(d.max);
        if (lmax === lmin) return 0;
        return (Math.log(Math.max(v, d.min)) - lmin) / (lmax - lmin);
      }
      return d.max === d.min ? 0 : (v - d.min) / (d.max - d.min);
    }
    function fromFrac(d, f) {
      let v;
      if (d.scale === 'log') v = Math.exp(Math.log(d.min) + f * (Math.log(d.max) - Math.log(d.min)));
      else v = d.min + f * (d.max - d.min);
      v = Math.round(v / d.step) * d.step;
      v = Math.max(d.min, Math.min(d.max, v));
      return Number(v.toFixed(6));
    }

    function paintDrag(key, v) {
      const d = drags[key];
      if (!d) return;
      const clamped = Math.max(d.min, Math.min(d.max, v));
      d.el.setAttribute('aria-valuenow', String(clamped));
      d.el.setAttribute('aria-valuetext', fmt(key, clamped));
      const p = Math.max(0, Math.min(1, toFrac(d, clamped)));
      d.el.style.setProperty('--p', p.toFixed(4));
      if (d.out) d.out.textContent = fmt(key, clamped);
      if (d.maxLabel && key === 'z') d.maxLabel.textContent = Math.round(d.max).toLocaleString('en-US');
    }

    function clearCase() {
      $$('.case-btn', root).forEach(b => b.classList.remove('is-on'));
      if (out.caseLabel) out.caseLabel.textContent = 'Custom design';
      state.note = 'Custom design, computed live with the exact finite-population hypergeometric bound (no replacement).';
    }

    function applyValue(key, raw) {
      let v = Number(raw);
      if (!Number.isFinite(v)) return;
      if (key === 'k') {
        state.k = Math.max(10, Math.min(10000, Math.round(v)));
        const nMax = Math.min(2000, state.k);
        drags.n.max = nMax;
        if (state.n > nMax) { state.n = nMax; paintDrag('n', state.n); }
        drags.z.max = state.n;
        if (state.z > state.n) { state.z = state.n; paintDrag('z', state.z); }
        paintDrag('k', state.k);
      } else if (key === 'n') {
        const nMax = Math.min(2000, state.k);
        state.n = Math.max(1, Math.min(nMax, Math.round(v)));
        drags.z.max = state.n;
        if (state.z > state.n) { state.z = state.n; paintDrag('z', state.z); }
        paintDrag('n', state.n);
      } else if (key === 'z') {
        state.z = Math.max(0, Math.min(state.n, Math.round(v)));
        paintDrag('z', state.z);
      } else if (key === 'budget') {
        state.budget = Math.max(0.5, Math.min(25, Math.round(v * 10) / 10));
        paintDrag('budget', state.budget);
      }
      clearCase();
      requestRender();
    }

    // pointer drag + keyboard
    Object.values(drags).forEach(d => {
      let active = false;
      const fromEvent = (e) => {
        const rect = d.rail.getBoundingClientRect();
        const f = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        applyValue(d.key, fromFrac(d, f));
      };
      d.el.addEventListener('pointerdown', (e) => {
        if (e.button !== undefined && e.button !== 0) return;
        if (!e.target.closest('[data-drag-rail]')) return;
        active = true;
        d.el.classList.add('is-drag');
        if (d.el.setPointerCapture) { try { d.el.setPointerCapture(e.pointerId); } catch {} }
        fromEvent(e);
        e.preventDefault();
      });
      d.el.addEventListener('pointermove', (e) => { if (active) fromEvent(e); });
      const stop = () => { active = false; d.el.classList.remove('is-drag'); };
      d.el.addEventListener('pointerup', stop);
      d.el.addEventListener('pointercancel', stop);
      d.el.addEventListener('lostpointercapture', stop);
      d.el.addEventListener('keydown', (e) => {
        const cur = d.key === 'budget' ? state.budget : state[d.key];
        let next = cur;
        const page = Math.max(d.step, (d.max - d.min) * 0.08);
        if (e.key === 'ArrowRight' || e.key === 'ArrowUp') next = cur + d.step;
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') next = cur - d.step;
        else if (e.key === 'Home') next = d.min;
        else if (e.key === 'End') next = d.max;
        else if (e.key === 'PageUp') next = cur + page;
        else if (e.key === 'PageDown') next = cur - page;
        else return;
        e.preventDefault();
        applyValue(d.key, next);
      });
    });

    function syncAlpha() {
      $$('[data-alpha]', root).forEach(btn => {
        const on = Math.abs(Number(btn.getAttribute('data-alpha')) - state.alpha) < 1e-9;
        btn.classList.toggle('is-on', on);
        btn.setAttribute('aria-pressed', String(on));
      });
    }
    $$('[data-alpha]', root).forEach(btn => {
      btn.addEventListener('click', () => {
        state.alpha = Number(btn.getAttribute('data-alpha'));
        syncAlpha();
        clearCase();
        render();
      });
    });

    const cases = {
      'or1-k2s2': { k: 6382, s: 2, n: 366, z: 9, budget: 5, alpha: 0.05,
        label: 'OpenR1 · K=2,S=2 · 400 labels',
        note: 'OpenR1 demo, kept stratum: 366 of 400 blind labels are here, with 9 wrong. Proxy boxed-answer labels, not human gold labels.' },
      'or1-k2s1': { k: 590, s: 1, n: 34, z: 8, budget: 5, alpha: 0.05,
        label: 'OpenR1 · K=2,S=1 · 590 traces',
        note: 'OpenR1 demo, dropped stratum: 8 wrong in 34 blind labels puts this bound over budget.' },
      'whole': { k: 500, s: 1, n: 500, z: 25, budget: 5, alpha: 0.05,
        label: 'Whole stratum · all 500 audited',
        note: 'When n = K every trace is audited, so the upper bound equals the observed wrong rate.' },
      'counterexample': { k: 29, s: 1, n: 3, z: 2, budget: 10, alpha: 0.1,
        label: 'Counterexample · 29 traces, 3 labels',
        note: 'Small-population case: 2 wrong in 3 blind labels at α 0.10 per stratum.' },
      'zero wrongs': { k: 1000, s: 1, n: 100, z: 0, budget: 5, alpha: 0.05,
        label: 'Zero wrongs · 1,000 traces, 100 labels',
        note: 'Seeing no wrong labels still leaves a floor on the bound: a small sample can miss rare errors.' },
      'all wrong': { k: 200, s: 1, n: 40, z: 40, budget: 5, alpha: 0.05,
        label: 'All wrong audited · 200 traces, 40 labels',
        note: 'Every audited trace was wrong, so the bound reaches 100%.' }
    };

    function applyCase(key) {
      const c = cases[key];
      if (!c) return;
      state.k = c.k; state.s = c.s; state.n = c.n; state.z = c.z;
      state.budget = c.budget; state.alpha = c.alpha; state.note = c.note;
      drags.n.max = Math.min(2000, state.k);
      drags.z.max = state.n;
      paintDrag('k', state.k);
      paintDrag('n', state.n);
      paintDrag('z', state.z);
      paintDrag('budget', state.budget);
      syncAlpha();
      $$('.case-btn', root).forEach(b => b.classList.toggle('is-on', b.getAttribute('data-preset') === key));
      if (out.caseLabel) out.caseLabel.textContent = c.label;
      render();
    }
    $$('.case-btn', root).forEach(btn => {
      btn.addEventListener('click', () => applyCase(btn.getAttribute('data-preset')));
    });

    function niceMax(v) {
      if (v <= 0) return 1;
      if (v >= 100) return 100;
      const mag = Math.pow(10, Math.floor(Math.log10(v)));
      const norm = v / mag;
      const step = norm <= 1.2 ? 1.2 : norm <= 1.5 ? 1.5 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 3 ? 3 : norm <= 4 ? 4 : norm <= 5 ? 5 : norm <= 6 ? 6 : norm <= 8 ? 8 : 10;
      return step * mag;
    }

    function render() {
      const W = Math.floor(state.k);
      const n = Math.max(1, Math.min(Math.floor(state.n), W));
      const z = Math.max(0, Math.min(Math.floor(state.z), n));
      const budgetPct = state.budget;
      const alpha = state.alpha;
      const dCount = hypergeomUpper(W, n, z, alpha);
      const bound = dCount == null ? null : dCount / W;
      const boundPct = bound == null ? NaN : bound * 100;
      const binPct = binomUpper(n, z, alpha) * 100;
      const pass = Number.isFinite(boundPct) && boundPct <= budgetPct + 1e-9;

      if (out.bound) out.bound.textContent = Number.isFinite(boundPct) ? boundPct.toFixed(4) : '—';
      if (out.binom) out.binom.textContent = Number.isFinite(binPct) ? binPct.toFixed(4) : '—';
      if (out.wrong) out.wrong.textContent = z.toLocaleString('en-US');
      if (out.sampled) out.sampled.textContent = n.toLocaleString('en-US');
      if (out.pop) out.pop.textContent = W.toLocaleString('en-US');
      if (out.verdict) {
        out.verdict.textContent = pass ? 'CERTIFIES' : 'OVER BUDGET';
        out.verdict.classList.toggle('is-pass', pass);
        out.verdict.classList.toggle('is-over', !pass);
      }
      if (out.line) {
        const bTxt = Number.isFinite(boundPct) ? boundPct.toFixed(2) : '—';
        out.line.textContent = pass
          ? `${bTxt}% ≤ ${budgetPct.toFixed(2)}% budget`
          : `${bTxt}% > ${budgetPct.toFixed(2)}% budget`;
      }
      if (out.gaugeFill && Number.isFinite(boundPct)) {
        const scaleMax = niceMax(Math.min(100, Math.max(boundPct, budgetPct) * 1.15));
        const bLeft = Math.max(0, Math.min(100, (budgetPct / scaleMax) * 100));
        out.gaugeFill.style.setProperty('--w', Math.max(0, Math.min(100, (boundPct / scaleMax) * 100)).toFixed(2) + '%');
        if (out.gaugeBudget) out.gaugeBudget.style.setProperty('--budget', bLeft.toFixed(2) + '%');
        if (out.gaugeMax) out.gaugeMax.textContent = (scaleMax % 1 === 0 ? scaleMax.toFixed(0) : scaleMax.toFixed(1)) + '%';
      }
      if (out.note) {
        const suffix = ` Tail α ${alpha} per stratum.`;
        out.note.textContent = (state.note || '') + suffix;
      }
      window.__assay_last = { W, n, z, S: state.s, alpha, dCount, boundPct, binPct, budgetPct };
    }

    // initial paint
    paintDrag('k', state.k);
    paintDrag('n', state.n);
    paintDrag('z', state.z);
    paintDrag('budget', state.budget);
    syncAlpha();
    applyCase('or1-k2s2');
  })();

  // Initial bar sync after layout
  syncBar();
})();
