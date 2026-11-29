// Result renderers: one per mode. Each takes the result JSON (a live answer, or one
// stored in the chat database) and RETURNS a list of cards; the caller decides where
// they go (a chat bubble).
//
// Safety rule: elements are built with textContent. LLM / API text is never inserted
// as HTML, except Markdown answers, and only after DOMPurify has sanitized them.
"use strict";

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c instanceof Node ? c : document.createTextNode(c ?? ""));
  return node;
}

function list(items) {
  return items?.length ? el("ul", {}, ...items.map((t) => el("li", {}, t))) : el("p", { class: "meta" }, "—");
}

const section = (text) => el("h2", { class: "section" }, text);
const shortId = (p) => (p.openalex_id || "").split("/").pop();

// --- Markdown + math, rendered safely -------------------------------------------
// 1) math is cut out first (Markdown would eat the backslashes in \( \) and \[ \])
// 2) [W123] citations become links (verified) or red "unverified" marks
// 3) marked turns Markdown into HTML, KaTeX renders the math back in
// 4) DOMPurify removes scripts, event handlers, javascript: links, ...
// If a library failed to load, the answer is shown as plain text (still readable).
function renderMarkdown(md, verifiedIds, mislabeledIds = new Set()) {
  if (!window.marked || !window.DOMPurify) return el("p", { class: "answer" }, md);
  const math = [];
  const stash = (tex, display) => { math.push({ tex, display }); return `KATEXMATH${math.length - 1}END`; };
  const src = md
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => stash(t, true))
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, t) => stash(t, true))
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, t) => stash(t, false))
    // "[W1]" and, as a safety net (the server normalizes these), "[W1, W2; W3]":
    // every ID gets its own link or red mark, so none can hide inside a list.
    .replace(/\[(W\d{4,}(?:\s*[,;]\s*W\d{4,})*)\]/g, (_, ids) => ids.split(/\s*[,;]\s*/).map((id) => !verifiedIds.has(id)
      ? `<span class="cite unverified" title="Not among the papers given">[${id} unverified]</span>`
      : mislabeledIds.has(id)
        ? `<a class="cite mislabeled" href="https://openalex.org/${id}" title="The label next to this ID doesn't match the paper (see below)">[${id} ⚠]</a>`
        : `<a class="cite" href="https://openalex.org/${id}">[${id}]</a>`).join(" "));
  let html = marked.parse(src, { gfm: true });
  html = html.replace(/KATEXMATH(\d+)END/g, (_, i) => {
    const { tex, display } = math[Number(i)];
    if (!window.katex) return el("code", {}, tex).outerHTML;  // escaped text
    return katex.renderToString(tex, { displayMode: display, throwOnError: false, trust: false });
  });
  const box = el("div", { class: "md" });
  box.innerHTML = DOMPurify.sanitize(html);
  for (const a of box.querySelectorAll("a[href]")) { a.target = "_blank"; a.rel = "noopener noreferrer"; }
  return box;
}

function paperItem(p) {
  const href = p.doi || p.openalex_id;
  return el("li", {},
    el("a", { href, target: "_blank", rel: "noopener" }, p.title || "(untitled)"),
    el("span", { class: "meta" },
      ` · ${p.year ?? "?"} · cited by ${(p.cited_by_count ?? 0).toLocaleString()} · ${shortId(p)}`));
}

// Sources + grounding warnings, shared by the agent and deep-research views.
// Real IDs with a wrong year or title next to them are built as text, never as HTML.
function sourcesCard(r, heading) {
  const sources = (r.sources || []).map(paperItem);
  const notes = [];
  if (!sources.length) notes.push(el("p", { class: "meta" },
    "The answer cites no retrieved papers: treat it as general background, not as sourced claims."));
  if (r.unverified_ids?.length) notes.push(el("p", { class: "warn" },
    `Unverified: ${r.unverified_ids.join(", ")}. These IDs weren't among the papers given, so they may be wrong or invented.`));
  for (const m of r.mislabeled || []) {
    const real = `"${m.title}"${m.year ? ` (${m.year})` : ""}`;
    const said = m.reason === "year" ? `written as ${m.written}` : `labelled "${m.written}"`;
    notes.push(el("p", { class: "warn" }, `⚠ ${m.paper_id}: ${said}, but this ID is ${real}.`));
  }
  return el("div", { class: "card" },
    section(`${heading} (${sources.length})`),
    sources.length ? el("ul", {}, ...sources) : el("span"), ...notes);
}

function renderSearch(r) {
  const s = r.summary, w = r.recent_window;
  return [
    el("div", { class: "card" },
      el("p", { class: "answer" }, s.answer),
      el("p", { class: "meta" },
        `Query: ${r.query_plan.search_query} · Recent = ${w.from_year}–present (${w.source}: ${w.explanation})`)),
    el("div", { class: "card" },
      section("Foundational findings"), list(s.foundational_findings),
      section("Recent developments"), list(s.recent_developments),
      section("How the field evolved"), el("p", {}, s.evolution_of_the_field || "—"),
      section("Gaps & cautions"), el("p", {}, s.gaps_or_cautions || "—")),
    el("div", { class: "card" },
      section(`Reading list (${r.papers.length} of ${r.unique_candidates} candidates)`),
      el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {},
          el("th", {}, "Year"), el("th", {}, "Title"), el("th", { class: "num" }, "Cited by"), el("th", {}, "Why"))),
        el("tbody", {}, ...r.papers.map((p) => {
          const href = p.doi || p.openalex_id;
          const title = href ? el("a", { href, target: "_blank", rel: "noopener" }, p.title || "(untitled)")
                             : (p.title || "(untitled)");
          return el("tr", {},
            el("td", {}, String(p.year ?? "")),
            el("td", {}, title, el("div", { class: "meta" }, [p.authors?.slice(0, 3).join(", "), p.venue].filter(Boolean).join(" · "))),
            el("td", { class: "num" }, (p.cited_by_count ?? 0).toLocaleString()),
            el("td", {}, ...p.retrieval_reasons.map((x) => el("span", { class: `tag ${x}` }, x.replaceAll("_", " ")))));
        }))))),
  ];
}

function renderAgent(r) {
  const verified = new Set((r.sources || []).map(shortId));
  const mislabeledIds = new Set((r.mislabeled || []).map((m) => m.paper_id));
  return [
    el("div", { class: "card" }, renderMarkdown(r.answer, verified, mislabeledIds)),
    sourcesCard(r, "Sources · checked against tool results"),
  ];
}

// Deep research: title + intro, one card per section (with ITS papers), connections,
// open problems, then all sources. A section's citations are checked against that
// section's own papers, so its links use only those IDs.
function renderDeep(r) {
  const mislabeledIds = new Set((r.mislabeled || []).map((m) => m.paper_id));
  const allIds = new Set(r.sections.flatMap((s) => s.papers.map(shortId)));
  const cards = [
    el("div", { class: "card" },
      renderMarkdown(`# ${r.title}\n\n${r.introduction}`, allIds, mislabeledIds),
      el("p", { class: "meta" },
        `${r.paper_count} unique papers · ${r.sections.length} sections, each researched separately`)),
  ];
  for (const s of r.sections) {
    const heading = `## ${s.index + 1}. ${s.aspect || s.question}`;
    const body = [renderMarkdown(`${heading}\n\n${s.text}`, new Set(s.papers.map(shortId)), mislabeledIds)];
    if (s.error) body.push(el("p", { class: "warn" }, `This section couldn't be written: ${s.error}`));
    if (s.key_points?.length) body.push(section("Key points"), list(s.key_points));
    body.push(el("p", { class: "meta" }, `Searched as: ${s.question}`));
    if (s.papers.length) body.push(el("details", {},
      el("summary", {}, `Papers for this section (${s.papers.length})`),
      el("ul", {}, ...s.papers.map(paperItem))));
    cards.push(el("div", { class: "card" }, ...body));
  }
  const frame = [
    r.connections && `## How the parts connect\n\n${r.connections}`,
    r.open_problems?.length && `## Open problems\n\n${r.open_problems.map((p) => `- ${p}`).join("\n")}`,
  ].filter(Boolean).join("\n\n");
  if (frame) cards.push(el("div", { class: "card" }, renderMarkdown(frame, allIds, mislabeledIds)));
  cards.push(sourcesCard(r, "Cited papers · checked against each section's papers"));
  return cards;
}

const RENDERERS = { search: renderSearch, agent: renderAgent, deep: renderDeep };
