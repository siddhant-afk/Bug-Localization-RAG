const $ = (id) => document.getElementById(id);
const NAMES = { dense: "Embeddings", bm25: "BM25" };
let repos = [];
let result = null;   // last search response
let exampleId = null; // example behind the last search, if its text was unedited
let fix = null;      // revealed fix for that example
let investigation = { state: "idle" }; // idle, loading, done or error
let searched = null; // repo and text behind the last search
let latest = 0;      // ignores replies to searches that were superseded

// Text always goes in as text nodes, never as HTML: issues and code are untrusted.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const current = () => repos.find((r) => r.repo === $("repo").value);
const system = () => document.querySelector("input[name=system]:checked").value;

function blobUrl(path, match) {
  const lines = match ? `#L${match.start}-L${match.end}` : "";
  return `https://github.com/${result.repo}/blob/${result.commit}/${path.split("/").map(encodeURIComponent).join("/")}${lines}`;
}

function link(href, props, ...children) {
  return el("a", { href, target: "_blank", rel: "noreferrer", ...props }, ...children);
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

function chooseRepo() {
  const repo = current();
  $("snapshot").textContent = `${repo.files} source files, as of ${repo.date}.`;
  $("example").replaceChildren(
    el("option", { value: "", textContent: "None, I'll paste my own" }),
    ...repo.examples.map((e) => el("option", { value: e.id, textContent: e.text.split("\n")[0] })));
}

const isFixed = (path, name) => fix?.functions.some(([p, n]) => p === path && n === name) ?? false;

// quoted is an optional [first, last] range of lines, counted from 0, to highlight.
function renderSnippet(path, match, quoted) {
  const whole = match.kind === "function" || match.kind === "method";
  const pre = el("pre", { tabIndex: 0 }, ...match.code.split("\n").map((line, i) => {
    const row = el("div", { textContent: line || " " });
    if (whole) row.dataset.n = match.start + i; // outlines skip lines, so they aren't numbered
    if (quoted && i >= quoted[0] && i <= quoted[1]) row.className = "quoted";
    return row;
  }));
  return el("div", { className: "snippet" }, pre,
    el("p", {}, link(blobUrl(path, match), { textContent: "Open these lines on GitHub" })));
}

function renderMatch(path, match, open) {
  const label = { class: "class outline", module: "top-level code" }[match.kind] ?? match.kind;
  const name = match.kind === "module" ? "module" : match.name;
  const summary = el("summary", {}, el("code", { textContent: name }),
    el("small", { textContent: `${label}, lines ${match.start}–${match.end}` }));
  if (isFixed(path, match.name)) summary.append(el("span", { className: "badge", textContent: "Actual fix" }));
  return el("details", { open }, summary, renderSnippet(path, match));
}

// Shows `code` spans; everything stays text.
function withCode(text) {
  return text.split(/`([^`]+)`/).map((part, i) => (i % 2 ? el("code", { textContent: part }) : part));
}

function renderPick(pick) {
  const head = el("div", { className: "head" }, el("span", { className: "name", textContent: pick.name }));
  if (isFixed(pick.path, pick.name)) head.append(el("span", { className: "badge", textContent: "Actual fix" }));
  else if (fix?.files.includes(pick.path)) head.append(el("span", { className: "badge partial", textContent: "Right file, but the fix changed other code" }));
  else if (fix) head.append(el("span", { className: "badge partial", textContent: "Not in the fix" }));
  head.append(el("span", { className: "other", textContent: `Search rank ${pick.search_rank}` }));
  const code = renderSnippet(pick.path, pick, pick.quote_lines);
  const item = el("li", { className: "pick" }, head,
    el("div", { className: "where" }, link(blobUrl(pick.path, pick), { className: "path", textContent: `${pick.path}, lines ${pick.start}–${pick.end}` })),
    el("p", { className: "reason" }, ...withCode(pick.reason)));
  if (!pick.quote_lines) item.append(el("p", { className: "warn", textContent: `Quote not found in this function: ${pick.quote}` }));
  item.append(code);
  return item;
}

const STEPS = {
  wait: "Waiting for another investigation to finish",
  search: "Searching the code",
  investigate: "Reading 20 functions",
  check_quotes: "Checking its quotes against the code",
  ask_again: "Asking again, because a quoted line wasn't in the code",
  search_again: "None of those fit, so searching again",
};

function renderPanel() {
  const { state, answer, error } = investigation;
  $("panel").hidden = state === "idle";
  $("investigate").hidden = !result?.dense || state === "done";
  $("investigate").disabled = state === "loading";
  $("investigate").textContent = state === "loading" ? "Investigating…" : "Investigate";
  const picks = answer?.picks ?? [];
  const status = {
    error,
    done: answer?.missing ? "None of the functions it read looks like the cause. " : picks.length ? "" : "It didn't pick any function.",
  }[state] ?? "";
  $("panel-status").replaceChildren(status, ...(answer?.missing ? ["Look for this instead: ", ...withCode(answer.missing)] : []));
  $("panel-status").classList.toggle("error", state === "error");
  const steps = investigation.steps ?? [];
  $("steps").replaceChildren(...steps.map(({ step, detail }, i) => el("li", { className: state === "loading" && i === steps.length - 1 ? "current" : "" },
    STEPS[step] ?? step, ...(detail ? [": ", ...withCode(detail)] : []))));
  $("panel-note").hidden = picks.length === 0;
  $("picks").replaceChildren(...picks.map(renderPick));
  // Bring each quoted line into view inside its own snippet, without moving the page.
  $("picks").querySelectorAll("pre").forEach((pre) => {
    const row = pre.querySelector(".quoted");
    if (row) pre.scrollTop = row.offsetTop - pre.offsetTop - pre.clientHeight / 3;
  });
}

function renderFile(file, i, chosen) {
  const cut = file.path.lastIndexOf("/") + 1;
  const isFix = fix?.files.includes(file.path);
  const other = chosen === "dense" ? "bm25" : "dense";
  const head = el("div", { className: "head" },
    link(blobUrl(file.path), { className: "path" }, file.path.slice(0, cut), el("b", { textContent: file.path.slice(cut) })));
  if (isFix) head.append(el("span", { className: "badge", textContent: "Fixed file" }));
  if (result[other]) {
    const rank = file.ranks[other];
    head.append(el("span", { className: "other", textContent: rank ? `${NAMES[other]} rank ${rank}` : `Not found by ${NAMES[other]}` }));
  }
  return el("li", { className: isFix ? "file fixed" : "file" },
    el("div", { className: "rank", textContent: i + 1 }),
    el("div", {}, head, ...file.matches.map((m, j) => renderMatch(file.path, m, i === 0 && j === 0))));
}

function render() {
  const chosen = system();
  const files = result[chosen] ?? [];
  $("toolbar").hidden = false;
  $("caveat").hidden = files.length === 0;
  $("reveal").hidden = !exampleId || fix !== null;
  $("results").replaceChildren(...files.map((f, i) => renderFile(f, i, chosen)));
  if (result.warning) setStatus(result.warning, true);
  else if (files.length) setStatus(`Top ${files.length} files in ${result.repo}, best match first.`);
  else setStatus("No file matched this text. Try adding error messages or function names.");

  renderPanel();
  $("fix").hidden = !fix;
  if (fix) {
    const position = files.findIndex((f) => fix.files.includes(f.path)) + 1;
    $("fix").replaceChildren("The real fix changed ", el("code", { textContent: fix.files.join(", ") }),
      position ? `, ranked ${position} here. ` : ", which isn't in this top 10. ",
      ...(fix.functions.length ? ["Changed functions: ", ...fix.functions.flatMap(([, n], i) => [i ? ", " : "", el("code", { textContent: n })]), ". "]
        : ["It didn't change any function that existed. "]),
      link(fix.url, { textContent: "View the fix" }));
  }
}

async function send(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "That didn't work. Check the server log.");
  }
  return response;
}

const request = async (url, options) => (await send(url, options)).json();

// Calls onEvent for each line of JSON as it arrives.
async function readEvents(url, body, onEvent) {
  const response = await send(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let text = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const lines = (text + value).split("\n");
    text = lines.pop();
    lines.forEach((line) => onEvent(JSON.parse(line)));
  }
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const id = ++latest;
  const text = $("text").value.trim();
  if (!text) return setStatus("Paste an issue first.", true);
  const example = current().examples.find((e) => e.id === $("example").value && e.text === text);
  $("submit").disabled = true;
  $("submit").textContent = "Searching…";
  try {
    const reply = await request("/api/search", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo: $("repo").value, text }),
    });
    if (id !== latest) return;
    result = reply;
    exampleId = example?.id ?? null;
    fix = null;
    investigation = { state: "idle" };
    searched = { repo: reply.repo, text };
    const dense = document.querySelector("input[value=dense]");
    dense.disabled = !result.dense;
    if (!result.dense) document.querySelector("input[value=bm25]").checked = true;
    render();
    if (matchMedia("(max-width: 820px)").matches) $("output").scrollIntoView();
  } catch (error) {
    if (id === latest) setStatus(error instanceof TypeError ? "Can't reach the demo server. Is it still running?" : error.message, true);
  } finally {
    $("submit").disabled = false;
    $("submit").textContent = "Find files";
  }
});

$("reveal").addEventListener("click", async () => {
  const id = exampleId;
  try {
    const reply = await request(`/api/examples/${encodeURIComponent(id)}/fix`);
    if (id === exampleId) { fix = reply; render(); }
  } catch (error) {
    setStatus(error.message, true);
  }
});

$("investigate").addEventListener("click", async () => {
  if (investigation.state === "loading") return;
  const mine = (investigation = { state: "loading", steps: [] });
  renderPanel();
  try {
    await readEvents("/api/investigate", searched, (event) => {
      if (event.error) throw new Error(event.error);
      if (event.result) mine.answer = event.result;
      else mine.steps.push(event);
      if (investigation === mine) renderPanel();
    });
    if (!mine.answer) throw new Error("The investigator stopped before it finished. Try again.");
    mine.state = "done";
  } catch (error) {
    mine.state = "error";
    mine.error = error instanceof TypeError ? "Can't reach the demo server. Is it still running?" : error.message;
  }
  if (investigation === mine) renderPanel(); // a newer search replaced it otherwise
});

$("repo").addEventListener("change", () => { chooseRepo(); $("text").value = ""; });
$("example").addEventListener("change", () => {
  $("text").value = current().examples.find((e) => e.id === $("example").value)?.text ?? "";
});
document.querySelectorAll("input[name=system]").forEach((i) => i.addEventListener("change", () => result && render()));

request("/api/repos").then((data) => {
  repos = data.repos;
  // A textarea turns CRLF into LF, so do the same here to recognise unedited examples.
  repos.forEach((r) => r.examples.forEach((e) => { e.text = e.text.replaceAll("\r\n", "\n"); }));
  $("text").maxLength = data.max_chars;
  $("limits").hidden = !data.public;
  $("repo").replaceChildren(...repos.map((r) => el("option", { value: r.repo, textContent: r.repo })));
  chooseRepo();
}).catch(() => setStatus("Can't load the repositories. Is the demo server running?", true));
