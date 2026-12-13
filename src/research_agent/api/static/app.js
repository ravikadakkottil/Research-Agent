// Chat page: login -> sidebar with your conversations -> one thread per conversation.
//
//   GET  /auth/me                          logged in?  (401 -> login screen)
//   GET  /api/conversations                sidebar
//   GET  /api/conversations/{id}           open one: every message WITH its stored result,
//                                          re-rendered by render.js (no LLM call)
//   GET  /api/conversations/{id}/stream    one turn: live steps, then the saved messages
//
// The open conversation is in the URL (#c/<id>), so a refresh keeps it.
"use strict";

const $ = (id) => document.getElementById(id);
const MODE_NAMES = { search: "Pipeline", agent: "Agent", deep: "Deep research" };
const HINTS = {
  search: "One focused topic: a 12-paper reading list + summary (~10 s).",
  agent: "The LLM picks its own tools: specific lookups, “who cites X”.",
  deep: "Broad question → 2-3 researched sections. 1-2 min, ~20-25k tokens.",
};

const state = {
  user: null,
  conversations: [],
  currentId: null,      // null = a new chat, created on the first message
  run: null,            // { source, convId, pending } while an answer is streaming
};

// --- small helpers -------------------------------------------------------------

class NotLoggedIn extends Error {}

async function api(path, { method = "GET", body } = {}) {
  const response = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (response.status === 401) { showLogin(); throw new NotLoggedIn(); }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join("; ") : data.detail;
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return data;
}

const storage = {  // per-browser conveniences only (last mode); may be unavailable
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* ignore */ } },
};

function scrollToBottom() { $("thread").scrollTop = $("thread").scrollHeight; }

function setHash(id) {  // replaceState: no history entry, no hashchange event
  history.replaceState(null, "", id ? `#c/${id}` : location.pathname);
}

function showHint() { $("mode-hint").textContent = HINTS[$("mode").value]; }

// --- login ---------------------------------------------------------------------

function showLogin() {
  stopRun();
  stopSpeaking();
  stopRecording();
  state.user = null;
  $("app").hidden = true;
  $("login").hidden = false;
  $("email").focus();
}

$("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("login-error").textContent = "";
  try {
    state.user = await api("/auth/login", { method: "POST", body: { email: $("email").value } });
    await showApp();
  } catch (err) {
    if (!(err instanceof NotLoggedIn)) $("login-error").textContent = err.message;
  }
});

$("logout").addEventListener("click", async () => {
  if (!confirmLeave()) return;
  await fetch("/auth/logout", { method: "POST" });
  state.conversations = [];
  state.currentId = null;
  setHash(null);
  showLogin();
});

async function showApp() {
  $("login").hidden = true;
  $("app").hidden = false;
  $("who").textContent = state.user.email;
  $("who").title = state.user.email;
  await loadConversations();
  const fromUrl = location.hash.match(/^#c\/([0-9a-f]+)$/)?.[1];
  if (fromUrl) await openConversation(fromUrl); else newChat();
}

// --- sidebar -------------------------------------------------------------------

async function loadConversations() {
  state.conversations = await api("/api/conversations");
  renderSidebar();
}

function dayGroup(iso) {
  const days = (Date.now() - new Date(iso).getTime()) / 86_400_000;
  const today = new Date(iso).toDateString() === new Date().toDateString();
  return today ? "Today" : days < 7 ? "Previous 7 days" : days < 30 ? "Previous 30 days" : "Older";
}

function renderSidebar() {
  const nodes = [];
  let lastGroup = null;
  for (const c of state.conversations) {  // already newest first (server)
    const group = dayGroup(c.updated_at);
    if (group !== lastGroup) { nodes.push(el("div", { class: "group" }, group)); lastGroup = group; }
    const link = el("a", { href: `#c/${c.id}`, title: c.title }, c.title);
    link.addEventListener("click", (e) => { e.preventDefault(); navigate(c.id); });
    const rename = el("button", { class: "icon", type: "button", title: "Rename", "aria-label": "Rename" }, "✎");
    rename.addEventListener("click", () => renameConversation(c));
    const remove = el("button", { class: "icon", type: "button", title: "Delete", "aria-label": "Delete" }, "🗑");
    remove.addEventListener("click", () => deleteConversation(c));
    nodes.push(el("div", { class: `conv${c.id === state.currentId ? " active" : ""}` },
      link, el("span", { class: "actions" }, rename, remove)));
  }
  if (!nodes.length) nodes.push(el("p", { class: "meta group" }, "No conversations yet."));
  $("conversations").replaceChildren(...nodes);
}

async function renameConversation(c) {
  const title = prompt("Rename conversation", c.title)?.trim();
  if (!title || title === c.title) return;
  const updated = await api(`/api/conversations/${c.id}`, { method: "PATCH", body: { title } });
  Object.assign(c, updated);
  if (c.id === state.currentId) $("chat-title").textContent = updated.title;
  renderSidebar();
}

async function deleteConversation(c) {
  if (!confirm(`Delete “${c.title}” and all its messages?`)) return;
  if (state.run?.convId === c.id) stopRun();
  await api(`/api/conversations/${c.id}`, { method: "DELETE" });
  state.conversations = state.conversations.filter((x) => x.id !== c.id);
  if (c.id === state.currentId) newChat(); else renderSidebar();
}

// --- navigation ----------------------------------------------------------------

// Leaving a running answer closes its stream, and the server then stops the job
// (saved as "interrupted"). Ask first.
function confirmLeave() {
  if (!state.run) return true;
  if (!confirm("An answer is still running. Leave and stop it?")) return false;
  stopRun();
  return true;
}

async function navigate(id) {
  closeMenu();
  if (id === state.currentId) return;
  if (!confirmLeave()) return;
  await openConversation(id);
}

function newChat() {
  stopSpeaking();
  setVoiceStatus("");
  state.currentId = null;
  setHash(null);
  $("chat-title").textContent = "New chat";
  $("thread").replaceChildren($("empty") || emptyState());
  $("empty").hidden = false;
  renderSidebar();
  $("question").focus();
}

function emptyState() {
  return el("div", { id: "empty", class: "empty" },
    el("h2", {}, "What do you want to research?"),
    el("p", { class: "meta" }, "Ask a question, then follow up: “only the ones after 2022”, “who cites the second paper?”"));
}

async function openConversation(id) {
  let detail;
  try {
    detail = await api(`/api/conversations/${id}`);
  } catch (err) {
    if (err instanceof NotLoggedIn) return;
    newChat();  // deleted, or not yours (404)
    return;
  }
  stopSpeaking();
  setVoiceStatus("");
  state.currentId = id;
  setHash(id);
  $("chat-title").textContent = detail.conversation.title;
  $("thread").replaceChildren(...detail.messages.map(renderMessage));
  const lastUser = [...detail.messages].reverse().find((m) => m.role === "user");
  if (lastUser?.mode) { $("mode").value = lastUser.mode; showHint(); }  // continue in the same mode
  renderSidebar();
  scrollToBottom();
}

// --- messages ------------------------------------------------------------------

function renderMessage(m) {
  if (m.role === "user") {
    return el("div", { class: "msg user" },
      el("span", { class: "meta label" }, MODE_NAMES[m.mode] || ""),
      el("div", { class: "bubble" }, m.content));
  }
  if (m.status === "ok" && m.result && RENDERERS[m.mode]) {
    const label = [MODE_NAMES[m.mode]];
    if (m.standalone) label.push(`follow-up searched as “${m.standalone}”`);
    let cards;
    try { cards = RENDERERS[m.mode](m.result); } catch { cards = [el("div", { class: "card" }, m.content)]; }
    const head = el("div", { class: "msg-head" }, el("span", { class: "meta label" }, label.join(" · ")));
    const convId = state.currentId;
    if (tts.supported && m.id && convId) {
      head.append(listenButton("🔊 Listen", async () => (await speechFor(convId, m.id)).summary));
      if (m.mode === "deep") addSectionButtons(cards, m, convId);
    }
    return el("div", { class: "msg assistant" }, head, ...cards);
  }
  // failed / interrupted: the error text that was saved with the turn
  return el("div", { class: `msg assistant ${m.status}` },
    el("span", { class: "meta label" }, MODE_NAMES[m.mode] || ""),
    el("div", { class: "card" }, el("p", { class: "error answer" }, m.content)));
}

// --- voice: answers read aloud (the browser's own voice: free, no quota) --------
//
// The server prepares the text (/speech: citations, math and tables removed; deep reports
// as a short summary + each section in full). The browser speaks it sentence by
// sentence: long utterances get cut off in some browsers, and short ones can be stopped.

const tts = { supported: "speechSynthesis" in window, button: null, voice: null };
const speechCache = new Map();  // message id -> {summary, sections}: fetched once

function pickVoice() {
  const voices = speechSynthesis.getVoices().filter((v) => v.lang?.toLowerCase().startsWith("en"));
  return voices.find((v) => /natural|neural|online|google/i.test(v.name))  // the better voices
    || voices.find((v) => v.default) || voices[0] || null;
}

async function speechFor(convId, messageId) {
  if (!speechCache.has(messageId)) {
    speechCache.set(messageId, await api(`/api/conversations/${convId}/messages/${messageId}/speech`));
  }
  return speechCache.get(messageId);
}

function sentences(text) {
  return (text.match(/[^.!?…]+[.!?…]+["')\]]*|[^.!?…]+$/g) || []).map((s) => s.trim()).filter(Boolean);
}

function stopSpeaking() {
  if (!tts.supported) return;
  const button = tts.button;
  tts.button = null;  // first: the cancelled utterances' "end" events then find nothing to reset
  speechSynthesis.cancel();
  if (button) { button.textContent = button.dataset.label; button.classList.remove("playing"); }
}

// One button = one text to read. Pressing it again (or another one) stops the reading.
function listenButton(label, getTexts, extraClass = "") {
  const button = el("button", { class: `link listen ${extraClass}`, type: "button", "data-label": label }, label);
  button.addEventListener("click", async () => {
    const wasPlaying = tts.button === button;
    stopSpeaking();
    if (wasPlaying) return;
    let texts;
    try { texts = await getTexts(); } catch (err) {
      if (!(err instanceof NotLoggedIn)) setVoiceStatus(`Couldn't prepare the answer for reading: ${err.message}`);
      return;
    }
    const parts = texts.flatMap(sentences);
    if (!parts.length) return;
    tts.voice ||= pickVoice();
    tts.button = button;
    button.textContent = "⏹ Stop";
    button.classList.add("playing");
    parts.forEach((part, i) => {
      const u = new SpeechSynthesisUtterance(part);
      u.lang = "en";
      u.rate = Number($("rate").value) || 1;
      if (tts.voice) u.voice = tts.voice;
      if (i === parts.length - 1) u.onend = () => { if (tts.button === button) stopSpeaking(); };
      speechSynthesis.speak(u);
    });
  });
  return button;
}

// Deep reports: a "▶ Read section" button on each section card (renderDeep returns the
// intro card first, then one card per section, in report order).
function addSectionButtons(cards, m, convId) {
  (m.result.sections || []).forEach((s, i) => {
    const card = cards[i + 1];
    if (!card || !s.text) return;
    card.prepend(listenButton("▶ Read section", async () => {
      const spoken = (await speechFor(convId, m.id)).sections.find((x) => x.index === s.index);
      return spoken ? [spoken.text] : [];
    }, "section-listen"));
  });
}

// --- voice: spoken questions (Groq Whisper on the server) ------------------------
//
// Click 🎤, speak, click ■ (or stop after 60 s). The clip goes to /api/transcribe and the
// TEXT lands in the input box: check it, then press Send. Never sent automatically,
// because a misheard term would waste a whole research run.

const MAX_RECORDING_MS = 60_000;
const rec = { recorder: null, chunks: [], timer: null };

function setVoiceStatus(text, isError = false) {
  $("voice-status").textContent = text;
  $("voice-status").className = `meta voice-status${isError ? " error" : ""}`;
}

function setMic(mode) {  // idle | recording | busy
  $("mic").textContent = mode === "recording" ? "■" : mode === "busy" ? "…" : "🎤";
  $("mic").classList.toggle("recording", mode === "recording");
  $("mic").disabled = mode === "busy";
  $("mic").title = mode === "recording" ? "Stop recording" : "Speak your question (click again to stop)";
}

async function startRecording() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    setVoiceStatus("No microphone access: allow it in the browser (the icon in the address bar).", true);
    return;
  }
  const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"]
    .find((t) => MediaRecorder.isTypeSupported?.(t)) || "";
  const recorder = new MediaRecorder(stream, type ? { mimeType: type } : {});
  rec.chunks = [];
  recorder.ondataavailable = (e) => { if (e.data.size) rec.chunks.push(e.data); };
  recorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());  // the browser's "recording" dot goes off
    clearInterval(rec.timer);
    sendRecording(recorder.mimeType || type || "audio/webm");
  };
  recorder.start();
  rec.recorder = recorder;
  const started = Date.now();
  setMic("recording");
  setVoiceStatus("Listening… click ■ when you're done.");
  rec.timer = setInterval(() => {
    const ms = Date.now() - started;
    setVoiceStatus(`Listening… ${Math.floor(ms / 1000)} s (click ■ when you're done)`);
    if (ms >= MAX_RECORDING_MS) stopRecording();
  }, 250);
}

function stopRecording() {
  if (rec.recorder?.state === "recording") rec.recorder.stop();
  rec.recorder = null;
}

async function sendRecording(mimeType) {
  const blob = new Blob(rec.chunks, { type: mimeType });
  rec.chunks = [];
  if (blob.size < 1500) { setMic("idle"); setVoiceStatus("That was too short. Try again.", true); return; }
  setMic("busy");
  setVoiceStatus("Transcribing…");
  const ext = mimeType.includes("mp4") ? "mp4" : mimeType.includes("ogg") ? "ogg" : "webm";
  const form = new FormData();
  form.append("audio", blob, `question.${ext}`);
  if (state.currentId) form.append("conversation_id", state.currentId);  // hint words
  try {
    const response = await fetch("/api/transcribe", { method: "POST", body: form });
    if (response.status === 401) { showLogin(); return; }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
    const q = $("question");
    q.value = q.value.trim() ? `${q.value.trim()} ${data.text}` : data.text;
    autoGrow();
    q.focus();
    setVoiceStatus("Check the text (edit it if a term was misheard), then press Send.");
  } catch (err) {
    setVoiceStatus(`Couldn't transcribe: ${err.message}`, true);
  } finally {
    setMic("idle");
  }
}

$("mic").addEventListener("click", () => (rec.recorder ? stopRecording() : startRecording()));

function pendingMessage(mode) {
  const status = el("summary", {}, `${MODE_NAMES[mode]} · running…`);
  const log = el("pre", { class: "log" });
  const box = el("details", { open: "" }, status, log);
  const node = el("div", { class: "msg assistant" }, el("div", { class: "card" }, box));
  return { node, status, log, box };
}

// --- sending a message ---------------------------------------------------------

function setRunning(running) {
  $("send").textContent = running ? "Stop" : "Send";
  $("send").type = running ? "button" : "submit";
  $("mode").disabled = running;
}

function stopRun(note = "Stopped. The question is kept in the history.") {
  const run = state.run;
  if (!run) return;
  run.source.close();  // IMPORTANT: otherwise EventSource auto-reconnects and re-runs the turn
  state.run = null;
  run.pending.status.textContent = note;
  run.pending.status.className = "error";
  setRunning(false);
}

$("send").addEventListener("click", (e) => {
  if (state.run) { e.preventDefault(); stopRun(); }
});

$("composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.run || $("send").disabled) return;
  const question = $("question").value.trim();
  const mode = $("mode").value;
  if (question.length < 3) return;

  if (!state.currentId) {  // first message of a new chat: create it now
    let conversation;
    $("send").disabled = true;  // a quick double Enter must not create two chats
    try {
      conversation = await api("/api/conversations", { method: "POST", body: {} });
    } catch (err) {
      if (!(err instanceof NotLoggedIn)) alert(err.message);
      return;
    } finally {
      $("send").disabled = false;
    }
    conversation.title = question.length > 60 ? `${question.slice(0, 59)}…` : question;
    state.conversations.unshift(conversation);
    state.currentId = conversation.id;
    setHash(conversation.id);
    $("chat-title").textContent = conversation.title;
    renderSidebar();
  }
  $("empty")?.remove();

  $("question").value = "";
  setVoiceStatus("");
  autoGrow();
  $("thread").append(renderMessage({ role: "user", mode, content: question }));
  const pending = pendingMessage(mode);
  $("thread").append(pending.node);
  scrollToBottom();

  const convId = state.currentId;
  const params = new URLSearchParams({ question, mode, use_cache: String(!$("fresh").checked) });
  // Server-Sent Events: one long response, the server pushes events as they happen.
  const source = new EventSource(`/api/conversations/${convId}/stream?${params}`);
  state.run = { source, convId, pending };
  setRunning(true);

  const finish = () => { source.close(); state.run = null; setRunning(false); };

  source.addEventListener("step", (ev) => {
    pending.log.textContent += JSON.parse(ev.data) + "\n";
    pending.log.scrollTop = pending.log.scrollHeight;
  });
  source.addEventListener("result", (ev) => {
    finish();
    const { conversation, message } = JSON.parse(ev.data);
    const done = renderMessage(message);
    pending.status.textContent = "Done · show steps";
    pending.box.open = false;
    pending.node.replaceWith(done);
    done.prepend(pending.box);  // keep the step log, collapsed, above the answer
    done.scrollIntoView({ block: "start" });
    updateConversation(conversation);
  });
  source.addEventListener("failure", (ev) => {
    finish();
    const { status, detail } = JSON.parse(ev.data);
    pending.status.textContent = `Error ${status}: ${detail}`;
    pending.status.className = "error";
    loadConversations();  // the failure is saved too; refresh order / title
  });
  source.onerror = () => {
    if (state.run?.source !== source) return;
    finish();
    pending.status.textContent = "Connection lost. Is the server running?";
    pending.status.className = "error";
  };
});

function updateConversation(conversation) {
  state.conversations = [conversation, ...state.conversations.filter((c) => c.id !== conversation.id)];
  if (conversation.id === state.currentId) $("chat-title").textContent = conversation.title;
  renderSidebar();
}

// --- composer ------------------------------------------------------------------

function autoGrow() {
  const q = $("question");
  q.style.height = "auto";
  q.style.height = `${Math.min(q.scrollHeight + 2, 200)}px`;
}

$("question").addEventListener("input", autoGrow);
// A click anywhere in the input box (not on its buttons) puts the cursor in the text.
document.querySelector(".input-box").addEventListener("click", (e) => {
  if (!e.target.closest("button")) $("question").focus();
});
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!state.run && !$("send").disabled) $("composer").requestSubmit();
  }
});
$("mode").addEventListener("change", () => { storage.set("mode", $("mode").value); showHint(); });
$("rate").addEventListener("change", () => storage.set("rate", $("rate").value));  // next reading
$("new-chat").addEventListener("click", () => { closeMenu(); if (confirmLeave()) newChat(); });

window.addEventListener("beforeunload", (e) => { if (state.run) { e.preventDefault(); e.returnValue = ""; } });

// --- phone layout: the sidebar slides in -----------------------------------------

function closeMenu() { $("app").classList.remove("menu-open"); $("backdrop").hidden = true; }
$("menu").addEventListener("click", () => { $("app").classList.add("menu-open"); $("backdrop").hidden = false; });
$("backdrop").addEventListener("click", closeMenu);

// --- start ---------------------------------------------------------------------

(async function boot() {
  const savedMode = storage.get("mode");
  if (savedMode && MODE_NAMES[savedMode]) $("mode").value = savedMode;
  showHint();
  // Voice controls only where the browser can do them (no mic API -> no 🎤 button).
  $("mic").hidden = !(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);
  if (tts.supported) {
    $("rate-box").hidden = false;
    const savedRate = storage.get("rate");
    if (savedRate && [...$("rate").options].some((o) => o.value === savedRate)) $("rate").value = savedRate;
    speechSynthesis.addEventListener?.("voiceschanged", () => { tts.voice = pickVoice(); });
  }
  const response = await fetch("/auth/me");
  if (response.ok) { state.user = await response.json(); await showApp(); } else showLogin();
})();
