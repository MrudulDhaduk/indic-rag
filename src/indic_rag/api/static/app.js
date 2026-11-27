"use strict";
// Everything from the network is inserted with textContent / DOM nodes, never innerHTML:
// the answer text is model output and the snippets are scraped PDF text.

const $ = (id) => document.getElementById(id);
const form = $("ask-form"), button = $("ask-button");

const EXAMPLES = [
  "Is Aadhaar mandatory for KYC?",
  "How many free ATM transactions do I get each month?",
  "What is the maximum fee an investment adviser can charge?",
  "क्या केवाईसी के लिए आधार संख्या अनिवार्य है?",
  "ओम्बड्समैन के अधिनिर्णय के खिलाफ अपील की समय सीमा क्या है?",
];
const citeTarget = new Map();  // [n] -> id of the list item that shows its page
const REASONS = {
  no_sources: "No passage in the documents matched the question.",
  low_retrieval_confidence: "The closest passages were not relevant enough to answer from.",
  model_abstained: "The retrieved passages do not contain the answer.",
  no_valid_citation: "The draft answer did not cite the sources, so it was withheld.",
  unsupported_claim: "The draft answer contained figures not found in its sources, so it was withheld.",
};
const BADGES = {
  answered: "Answered from the documents",
  refused: "Can't answer from the documents",
  error: "Something went wrong",
};

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}

function pageLabel(c) {
  return c.page_start === c.page_end ? `p. ${c.page_start}` : `pp. ${c.page_start}–${c.page_end}`;
}
function pageUrl(c) {
  // PDF open parameter: browsers jump to the page
  return `${c.source_url}#page=${c.page_start}`;
}

function sourceItem(c, withSnippet) {
  const link = el("a", { href: pageUrl(c), target: "_blank", rel: "noopener noreferrer",
                         text: `${c.title} · ${c.regulator} · ${pageLabel(c)}` });
  link.className = "src-title";
  const li = el("li", { id: `src-${c.n}` }, link);
  if (withSnippet && c.snippet) li.append(el("div", { class: "src-snippet", text: c.snippet + "…" }));
  return li;
}

function renderSources(sources) {
  const list = $("source-list");
  list.replaceChildren(...sources.map((c) => sourceItem(c, true)));
  $("sources-count").textContent = `Passages retrieved (${sources.length})`;
  $("sources-panel").hidden = sources.length === 0;
}

// [1] or [1][3] in the answer become small buttons that jump to the passage
function renderAnswerText(text, citations) {
  const box = $("answer-text");
  box.replaceChildren();
  const known = new Set(citations.map((c) => c.n));
  let last = 0;
  for (const m of text.matchAll(/\[(\d+)\]/g)) {
    box.append(text.slice(last, m.index));
    const n = Number(m[1]);
    if (known.has(n)) {
      const b = el("button", { type: "button", text: String(n), "aria-label": `Show source ${n}` });
      b.addEventListener("click", () => flash(citeTarget.get(n) || `cite-${n}`));
      box.append(el("sup", { class: "cite" }, b));
    } else {
      box.append(m[0]);
    }
    last = m.index + m[0].length;
  }
  box.append(text.slice(last));
}

function flash(id) {
  const li = $(id);
  if (!li) return;
  li.scrollIntoView({ behavior: "smooth", block: "center" });
  li.classList.add("flash");
  setTimeout(() => li.classList.remove("flash"), 1500);
}

function renderFinal(a, httpStatus) {
  const status = a.status || (httpStatus >= 500 ? "error" : "refused");
  $("answer-card").hidden = false;
  const badge = $("badge");
  badge.textContent = BADGES[status] || status;
  badge.className = `badge ${status}`;
  const t = a.timings_ms || {};
  const total = Object.values(t).reduce((x, y) => x + y, 0);
  $("meta").textContent = `${a.request_id || ""}${total ? ` · ${(total / 1000).toFixed(1)} s` : ""}`;

  const citations = a.citations || [];
  renderAnswerText(a.answer || "", citations);
  if (status === "refused" && a.refusal_reason && REASONS[a.refusal_reason]) {
    $("answer-text").append(el("div", { class: "reason", text: REASONS[a.refusal_reason] }));
  }
  if (status === "error") {
    $("answer-text").append(el("div", { class: "reason",
      text: "The answer service is temporarily unavailable (it may be rate-limited). Try again in a minute." }));
  }
  for (const w of a.warnings || []) $("answer-text").append(el("div", { class: "reason", text: `Note: ${w}` }));

  // Two passages from the same page are one citation for a reader: group them, keep every
  // [n] pointing at the group.
  const groups = new Map();
  for (const c of citations) {
    const key = `${c.source_url}#${c.page_start}-${c.page_end}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(c);
  }
  citeTarget.clear();
  const list = $("citation-list");
  list.replaceChildren(...[...groups.values()].map((group) => {
    const li = sourceItem(group[0], false);
    li.id = `cite-${group[0].n}`;
    li.value = group[0].n;
    if (group.length > 1) {
      li.querySelector("a").append(` [${group.map((c) => c.n).join(", ")}]`);
    }
    for (const c of group) {
      citeTarget.set(c.n, li.id);
      li.append(el("div", { class: "src-snippet", text: c.snippet + "…" }));
    }
    return li;
  }));
  $("citations").hidden = citations.length === 0;
}

function setStatus(text) {
  const s = $("status");
  s.textContent = text;
  s.hidden = !text;
}

// Minimal SSE reader for fetch(): events are separated by a blank line.
async function* events(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      let name = "message", data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) name = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) yield { name, data: JSON.parse(data) };
    }
  }
}

async function ask(question, regulator) {
  button.disabled = true;
  $("answer-card").hidden = true;
  $("sources-panel").hidden = true;
  setStatus("Searching the documents…");
  let finished = false;
  try {
    const res = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, regulator: regulator || null }),
    });
    if (!res.ok) {
      let detail = `${res.status}`;
      try { detail = (await res.json()).detail || detail; } catch (_) { /* not JSON */ }
      const retry = res.headers.get("Retry-After");
      throw new Error(res.status === 429 ? `Too many questions — wait ${retry || 60} s.` : detail);
    }
    for await (const ev of events(res)) {
      if (ev.name === "sources") {
        renderSources(ev.data);
      } else if (ev.name === "status") {
        setStatus(`Reading ${ev.data.passages} passages…`);
      } else if (ev.name === "final") {
        renderFinal(ev.data, ev.data.http_status);
        finished = true;
      } else if (ev.name === "error") {
        throw new Error("The server failed while answering.");
      }
    }
    if (!finished) throw new Error("The connection closed before the answer arrived.");
    setStatus("");
  } catch (err) {
    setStatus("");
    renderFinal({ status: "error", answer: String(err.message || err), citations: [], warnings: [] }, 500);
    $("answer-text").querySelector(".reason")?.remove();
  } finally {
    button.disabled = false;
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("question").value.trim();
  if (q) ask(q, $("regulator").value);
});
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) form.requestSubmit();
});
for (const q of EXAMPLES) {
  const chip = el("button", { type: "button", class: "chip", text: q });
  chip.addEventListener("click", () => { $("question").value = q; $("question").focus(); });
  $("examples").append(chip);
}
