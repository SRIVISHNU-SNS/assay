"""A single-file, offline rater app generated with every audit design.

Raters get a browser page instead of a spreadsheet. It shows the same blinded
items, one at a time, with keyboard shortcuts, autosave in the browser, notes
and confidence, and a one-click export of a ``sheet.csv`` that
``assay ingest`` accepts unchanged. The page is self-contained: no server, no
network, no build step, and no key, stratum, or real trace id.
"""

from __future__ import annotations

import hashlib
import html
import json

from assay.audit import Design


def _text(value) -> str:
    if value is None:
        return ""
    try:
        import pandas as pd

        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _session_id(items: list[dict]) -> str:
    h = hashlib.sha256()
    for item in items:
        h.update((item["id"] + "\n").encode("utf-8"))
    return h.hexdigest()[:12]


def rater_items(design: Design) -> list[dict]:
    """The blinded items the rater app may show, and nothing private."""
    responses = design.responses
    items: list[dict] = []
    for row in design.sheet.itertuples(index=False):
        blind = str(row.trace_id)
        response = ""
        response_file = getattr(row, "response_file", None)
        if response_file is not None and str(response_file) in responses:
            response = responses[str(response_file)]
        elif response_file is not None:
            name = str(response_file).split("/")[-1]
            response = responses.get(name, "")
        elif hasattr(row, "response_tail"):
            response = _text(row.response_tail)
        items.append(
            {
                "id": blind,
                "problem": _text(getattr(row, "problem", "")),
                "reference": _text(getattr(row, "reference", "")),
                "response": _text(response),
            }
        )
    return items


def rater_html(design: Design) -> str:
    """Render the complete offline rater page for one design."""
    items = rater_items(design)
    payload = json.dumps(
        {"session": _session_id(items), "items": items}, ensure_ascii=False
    ).replace("</", "<\\/")
    return _TEMPLATE.replace("__ASSAY_PAYLOAD__", payload)


_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>assay · blind rater</title>
<style>
  :root {
    --ink: #1C0911;
    --wine: #6B1136;
    --paper: #F7EEEA;
    --bone: #FFF6F3;
    --line: rgba(28, 9, 17, 0.16);
    --muted: rgba(28, 9, 17, 0.62);
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body {
    background: var(--paper);
    color: var(--ink);
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Arial, sans-serif;
    line-height: 1.55;
  }
  header {
    display: flex; align-items: baseline; justify-content: space-between; gap: 16px;
    padding: 22px clamp(16px, 4vw, 48px) 18px;
    border-bottom: 1px solid var(--line);
  }
  .wordmark {
    font-family: "Instrument Serif", Georgia, "Times New Roman", serif;
    font-size: 30px; letter-spacing: -0.025em; color: var(--ink);
  }
  .wordmark .mark { color: var(--wine); margin-right: 2px; }
  .kicker { color: var(--muted); font-size: 13px; letter-spacing: 0.04em; text-transform: uppercase; }
  main { max-width: 1080px; margin: 0 auto; padding: 26px clamp(16px, 4vw, 48px) 64px; }
  .progress-row { display: flex; align-items: center; gap: 14px; margin-bottom: 18px; }
  .progress {
    flex: 1; height: 7px; background: rgba(107, 17, 54, 0.12); border-radius: 0;
    overflow: hidden;
  }
  .progress > span { display: block; height: 100%; width: 0; background: var(--wine); }
  .count { font-variant-numeric: tabular-nums; color: var(--muted); font-size: 14px; white-space: nowrap; }
  .grid { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(280px, 0.65fr); gap: 22px; align-items: start; }
  .card { background: var(--bone); border: 1px solid var(--line); padding: clamp(16px, 2.4vw, 26px); }
  .card h2 { margin: 0 0 10px; font-size: 13px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
  .prompt, .response { white-space: pre-wrap; word-break: break-word; margin: 0; font: inherit; }
  .prompt { font-size: 17px; }
  .response { font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace; font-size: 13.5px; max-height: 44vh; overflow: auto; padding: 14px; background: var(--paper); border: 1px solid var(--line); }
  .reference { margin-top: 14px; padding: 12px 14px; border-left: 3px solid var(--wine); background: var(--paper); white-space: pre-wrap; word-break: break-word; }
  .label-row { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-top: 8px; }
  button {
    font: inherit; border: 1px solid var(--ink); background: transparent; color: var(--ink);
    border-radius: 0; padding: 11px 12px; cursor: pointer;
  }
  button:hover { background: rgba(28, 9, 17, 0.06); }
  button.primary { background: var(--wine); border-color: var(--wine); color: var(--bone); }
  button.primary:hover { background: #57102c; }
  button.selected { background: var(--ink); border-color: var(--ink); color: var(--bone); }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  .label-row button { font-weight: 600; }
  .label-row small { display: block; font-weight: 400; color: var(--muted); font-size: 11px; margin-top: 2px; }
  .label-row button.selected small { color: rgba(255, 246, 243, 0.72); }
  .nav { display: flex; gap: 8px; justify-content: space-between; margin-top: 18px; }
  .side { display: grid; gap: 14px; }
  label.field { display: grid; gap: 5px; font-size: 13px; color: var(--muted); }
  select, textarea, input[type="text"] {
    font: inherit; color: var(--ink); background: var(--paper); border: 1px solid var(--line);
    border-radius: 0; padding: 9px 10px; width: 100%;
  }
  textarea { min-height: 110px; resize: vertical; }
  .hint { color: var(--muted); font-size: 12.5px; }
  .hint kbd {
    font: 11px ui-monospace, Consolas, monospace; border: 1px solid var(--line);
    padding: 1px 4px; background: var(--paper); color: var(--ink);
  }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .toolbar button { padding: 8px 10px; font-size: 13px; }
  .status { min-height: 20px; color: var(--muted); font-size: 13px; margin-top: 8px; }
  .warn { color: var(--wine); }
  .done { border-color: var(--wine); }
  @media (max-width: 820px) {
    .grid { grid-template-columns: 1fr; }
    .response { max-height: none; }
  }
</style>
</head>
<body>
<header>
  <div class="wordmark"><span class="mark">[•]</span> assay</div>
  <div class="kicker">Blind rater · one item at a time</div>
</header>
<main>
  <div class="progress-row">
    <div class="progress" aria-hidden="true"><span id="bar"></span></div>
    <div class="count" id="count">0 / 0 labelled</div>
  </div>
  <div class="grid">
    <section class="card" id="item-card">
      <h2 id="item-heading">Item</h2>
      <p class="prompt" id="problem"></p>
      <div class="reference" id="reference-wrap" hidden>
        <strong>Reference answer</strong>
        <div id="reference"></div>
      </div>
      <h2 style="margin-top:18px">Response</h2>
      <pre class="response" id="response"></pre>
    </section>
    <aside class="side">
      <section class="card">
        <h2>Your label</h2>
        <div class="label-row" id="labels">
          <button data-label="1"><span>Correct</span><small>1</small></button>
          <button data-label="0"><span>Wrong</span><small>0</small></button>
          <button data-label="UNCERTAIN"><span>Uncertain</span><small>U</small></button>
        </div>
        <div class="nav">
          <button id="prev">← Previous</button>
          <button id="next">Next →</button>
        </div>
        <div class="status" id="status"></div>
      </section>
      <section class="card">
        <h2>Notes</h2>
        <label class="field">Confidence
          <select id="confidence">
            <option value="">—</option>
            <option value="high">high</option>
            <option value="medium">medium</option>
            <option value="low">low</option>
          </select>
        </label>
        <label class="field" style="margin-top:10px">Notes
          <textarea id="notes" placeholder="Optional. Suspected key errors, ambiguity, tool use…"></textarea>
        </label>
      </section>
      <section class="card">
        <h2>Finish</h2>
        <p class="hint">Your work autosaves in this browser. Export when every item is labelled, then send the CSV back to the organizer. Do not rename or delete ids.</p>
        <div class="toolbar">
          <button class="primary" id="export">Download sheet.csv</button>
          <button id="clear">Clear saved work</button>
        </div>
        <div class="status" id="export-status"></div>
      </section>
      <section class="card">
        <h2>Keyboard</h2>
        <p class="hint"><kbd>1</kbd> correct · <kbd>0</kbd> wrong · <kbd>U</kbd> uncertain · <kbd>←</kbd>/<kbd>→</kbd> move · <kbd>J</kbd>/<kbd>K</kbd> move</p>
      </section>
    </aside>
  </div>
</main>
<script>
const PAYLOAD = __ASSAY_PAYLOAD__;
const ITEMS = PAYLOAD.items;
const STORE = "assay-rater-" + PAYLOAD.session;
const EMPTY = { index: 0, answers: {}, confidence: {}, notes: {} };
let state = load();

function load() {
  try {
    const raw = localStorage.getItem(STORE);
    if (!raw) return JSON.parse(JSON.stringify(EMPTY));
    const saved = JSON.parse(raw);
    return {
      index: Math.min(Math.max(0, Number(saved.index) || 0), Math.max(0, ITEMS.length - 1)),
      answers: saved.answers || {},
      confidence: saved.confidence || {},
      notes: saved.notes || {},
    };
  } catch (err) {
    return JSON.parse(JSON.stringify(EMPTY));
  }
}

function save() {
  try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (err) {}
}

function labelledCount() {
  return ITEMS.reduce((n, item) => n + (state.answers[item.id] ? 1 : 0), 0);
}

function render() {
  const item = ITEMS[state.index];
  const total = ITEMS.length;
  const done = labelledCount();
  document.getElementById("count").textContent = done + " / " + total + " labelled";
  document.getElementById("bar").style.width = (total ? (done / total) * 100 : 0) + "%";
  document.getElementById("item-heading").textContent = "Item " + (state.index + 1) + " of " + total + " · " + item.id;
  document.getElementById("problem").textContent = item.problem || "(no problem text in this packet)";
  const refWrap = document.getElementById("reference-wrap");
  if (item.reference) {
    refWrap.hidden = false;
    document.getElementById("reference").textContent = item.reference;
  } else {
    refWrap.hidden = true;
    document.getElementById("reference").textContent = "";
  }
  document.getElementById("response").textContent = item.response || "(no response text in this packet)";
  document.querySelectorAll("#labels button").forEach((button) => {
    button.classList.toggle("selected", state.answers[item.id] === button.dataset.label);
  });
  document.getElementById("confidence").value = state.confidence[item.id] || "";
  document.getElementById("notes").value = state.notes[item.id] || "";
  document.getElementById("prev").disabled = state.index === 0;
  document.getElementById("next").disabled = state.index >= total - 1;
  document.getElementById("item-card").classList.toggle("done", Boolean(state.answers[item.id]));
  const missing = total - done;
  const status = document.getElementById("status");
  status.textContent = state.answers[item.id]
    ? "Saved as " + state.answers[item.id] + "."
    : (missing ? missing + " item(s) still need a label." : "");
  status.classList.toggle("warn", !state.answers[item.id]);
}

function setLabel(label) {
  const item = ITEMS[state.index];
  state.answers[item.id] = label;
  save();
  render();
  if (state.index < ITEMS.length - 1) {
    setTimeout(() => { state.index += 1; save(); render(); }, 120);
  }
}

function move(delta) {
  state.index = Math.min(Math.max(0, state.index + delta), ITEMS.length - 1);
  save();
  render();
}

document.querySelectorAll("#labels button").forEach((button) => {
  button.addEventListener("click", () => setLabel(button.dataset.label));
});
document.getElementById("prev").addEventListener("click", () => move(-1));
document.getElementById("next").addEventListener("click", () => move(1));
document.getElementById("confidence").addEventListener("change", (event) => {
  const item = ITEMS[state.index];
  if (event.target.value) state.confidence[item.id] = event.target.value;
  else delete state.confidence[item.id];
  save();
});
document.getElementById("notes").addEventListener("input", (event) => {
  const item = ITEMS[state.index];
  if (event.target.value) state.notes[item.id] = event.target.value;
  else delete state.notes[item.id];
  save();
});

document.addEventListener("keydown", (event) => {
  const tag = (event.target.tagName || "").toLowerCase();
  if (tag === "textarea" || tag === "select" || tag === "input") return;
  const key = event.key.toLowerCase();
  if (key === "1") { event.preventDefault(); setLabel("1"); }
  else if (key === "0") { event.preventDefault(); setLabel("0"); }
  else if (key === "u" || key === "?") { event.preventDefault(); setLabel("UNCERTAIN"); }
  else if (key === "arrowleft" || key === "k") { event.preventDefault(); move(-1); }
  else if (key === "arrowright" || key === "j") { event.preventDefault(); move(1); }
});

function csvEscape(value) {
  const text = String(value == null ? "" : value);
  if (/[",\\n\\r]/.test(text)) return '"' + text.replace(/"/g, '""') + '"';
  return text;
}

document.getElementById("export").addEventListener("click", () => {
  const rows = [["trace_id", "rater_label", "confidence", "notes"]];
  for (const item of ITEMS) {
    rows.push([
      item.id,
      state.answers[item.id] || "",
      state.confidence[item.id] || "",
      state.notes[item.id] || "",
    ]);
  }
  const text = rows.map((row) => row.map(csvEscape).join(",")).join("\\r\\n") + "\\r\\n";
  const blob = new Blob([text], { type: "text/csv;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "sheet.csv";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  const missing = ITEMS.length - labelledCount();
  document.getElementById("export-status").textContent = missing
    ? "Exported. " + missing + " item(s) are still blank; ingest will flag them."
    : "Exported all " + ITEMS.length + " labels.";
});

document.getElementById("clear").addEventListener("click", () => {
  if (!confirm("Clear all saved labels in this browser?")) return;
  state = JSON.parse(JSON.stringify(EMPTY));
  save();
  render();
  document.getElementById("export-status").textContent = "";
});

render();
</script>
</body>
</html>
"""


def rater_page(design: Design) -> str:
    """Alias kept for callers that prefer a page-oriented name."""
    return rater_html(design)


def escape_text(value) -> str:
    """Small helper for callers that need escaped item text."""
    return html.escape(_text(value))
