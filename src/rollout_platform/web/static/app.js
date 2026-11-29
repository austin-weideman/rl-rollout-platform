const view = document.getElementById("view");
const crumbs = document.getElementById("crumbs");
const POLL_MS = 3000;
const ROLLOUT_PAGE = 100;
const BAR_STATUSES = ["passed", "failed", "errors", "cancelled", "running", "queued"];
const BAR_CLASS = { passed: "passed", failed: "failed", errors: "error", cancelled: "cancelled", running: "running", queued: "queued" };
let pollTimer = null;
let catalog = null;

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path, options) => {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || response.statusText);
  return response.json();
};
const time = (iso) => (iso ? new Date(iso).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "–");
const pct = (x) => (x == null ? "–" : `${Math.round(100 * x)}%`);
const num = (x, digits = 0) => (x == null ? "–" : Number(x).toFixed(digits));
const usd = (x) => (x == null ? "–" : `$${Number(x).toFixed(x < 1 ? 4 : 2)}`);
const duration = (start, end) => {
  if (!start) return "–";
  const seconds = Math.max(0, Math.round(((end ? new Date(end) : new Date()) - new Date(start)) / 1000));
  return seconds < 60 ? `${seconds}s` : seconds < 3600 ? `${Math.floor(seconds / 60)}m ${seconds % 60}s` : `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
};
const isActive = (s) => s.queued + s.running > 0;
const withFailed = (s) => ({ ...s, failed: s.graded - s.passed });
const bar = (s) => `<div class="bar">${BAR_STATUSES.map((k) => `<span class="${BAR_CLASS[k]}" style="width:${(100 * (s[k] || 0)) / (s.rollouts || 1)}%"></span>`).join("")}</div>`;
const STATUS_COLOR = { passed: "var(--passed)", failed: "var(--failed)", error: "var(--error)", running: "var(--running)", queued: "var(--queued)", cancelled: "var(--cancelled)" };
const rolloutState = (r) => (r.status === "graded" ? (r.reward === 1 ? "passed" : "failed") : r.status);
const badge = (state) => `<span class="badge" style="background:${STATUS_COLOR[state]}">${esc(state)}</span>`;
const pretty = (raw) => { if (raw == null) return ""; if (typeof raw !== "string") return JSON.stringify(raw, null, 2); try { return JSON.stringify(JSON.parse(raw), null, 2); } catch { return raw; } };

function poll(render, active) {
  clearTimeout(pollTimer);
  if (active) pollTimer = setTimeout(() => render().catch(showError), POLL_MS);
}

function showError(e) {
  view.innerHTML = `<div class="panel form-error">${esc(e.message)}</div>`;
}

// Jobs page

async function renderJobs() {
  crumbs.innerHTML = "";
  catalog = catalog || (await api("/api/catalog"));
  view.innerHTML = `
    <div class="panel"><h2>Start a job</h2>${jobForm()}</div>
    <div class="panel"><h2>Jobs</h2><div id="jobs"></div><div class="pager" id="more"></div></div>`;
  wireJobForm();
  await loadJobs(null, true);
}

function jobForm() {
  const d = catalog.defaults;
  const families = catalog.families.map((f) => `
    <fieldset><legend>${esc(f.name)}</legend>
      ${f.levels.map((l) => `<label><input type="checkbox" name="task" value="${esc(f.name)}:${esc(l)}" checked>${esc(l)}</label>`).join("")}
    </fieldset>`).join("");
  return `
    <form class="job" id="job-form">
      <div class="tasks">${families}</div>
      <label>Seeds<input name="seeds" value="${esc(d.seeds)}" placeholder="1-3,7" required></label>
      <label>Attempts per task<input type="number" name="attempts_per_task" value="${d.attempts_per_task}" min="1" max="${catalog.limits.attempts_per_task}" required></label>
      <label>Model<input name="model" value="${esc(d.model)}" list="models" required><datalist id="models">${catalog.models.map((m) => `<option value="${esc(m)}">`).join("")}</datalist></label>
      <label>Max turns<input type="number" name="max_turns" value="${d.max_turns}" min="1" max="${catalog.limits.max_turns}" required></label>
      <label>Runs on<select name="backend">${catalog.backends.map((b) => `<option>${esc(b)}</option>`).join("")}</select></label>
      <label>Name<input name="name" placeholder="optional"></label>
      <div class="footer"><button>Start job</button><span class="muted" id="job-size"></span><span class="form-error" id="form-error"></span></div>
    </form>`;
}

function seedCount(text) {
  let count = 0;
  for (const part of text.replace(/\s/g, "").split(",")) {
    const [a, b] = part.split("-").map(Number);
    if (!Number.isInteger(a) || (b !== undefined && !Number.isInteger(b))) return null;
    count += b === undefined ? 1 : Math.max(0, b - a + 1);
  }
  return count;
}

function wireJobForm() {
  const form = document.getElementById("job-form");
  const size = () => {
    const tasks = form.querySelectorAll("input[name=task]:checked").length * (seedCount(form.seeds.value) ?? 0);
    document.getElementById("job-size").textContent = `${tasks} tasks × ${form.attempts_per_task.value || 0} = ${tasks * (form.attempts_per_task.value || 0)} rollouts`;
  };
  form.oninput = size;
  size();
  form.onsubmit = async (event) => {
    event.preventDefault();
    const button = form.querySelector("button");
    button.disabled = true;
    try {
      const body = {
        name: form.name.value, backend: form.backend.value, model: form.model.value, seeds: form.seeds.value,
        tasks: [...form.querySelectorAll("input[name=task]:checked")].map((i) => i.value),
        attempts_per_task: Number(form.attempts_per_task.value), max_turns: Number(form.max_turns.value),
      };
      const job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      location.hash = `#/jobs/${job.id}`;
    } catch (e) {
      document.getElementById("form-error").textContent = e.message;
      button.disabled = false;
    }
  };
}

async function loadJobs(before, replace) {
  const page = await api(`/api/jobs?limit=50${before ? `&before=${encodeURIComponent(before)}` : ""}`);
  const container = document.getElementById("jobs");
  if (!container) return;
  const rows = page.jobs.map((j) => {
    const s = withFailed(j);
    return `<tr class="link" onclick="location.hash='#/jobs/${j.id}'">
      <td><b>${esc(j.name)}</b> <span class="muted mono">${j.id}</span></td>
      <td>${time(j.created_at)}</td><td class="mono">${esc(j.model)}</td><td>${esc(j.backend)}</td>
      <td>${bar(s)}</td><td class="num">${s.graded + s.errors + s.cancelled}/${s.rollouts}</td>
      <td class="num">${pct(j.pass_rate)}</td><td class="num">${s.errors}</td><td class="num">${usd(j.cost_usd)}</td></tr>`;
  }).join("");
  const header = `<tr><th>Job</th><th>Started</th><th>Model</th><th>Runs on</th><th>Progress</th><th class="num">Done</th><th class="num">Pass rate</th><th class="num">Errors</th><th class="num">Cost</th></tr>`;
  if (replace) container.innerHTML = page.jobs.length ? `<table>${header}${rows}</table>` : `<div class="empty">No jobs yet.</div>`;
  else container.querySelector("table").insertAdjacentHTML("beforeend", rows);
  const more = document.getElementById("more");
  more.innerHTML = page.next ? `<button class="secondary">Load more</button>` : "";
  if (page.next) more.querySelector("button").onclick = () => loadJobs(page.next, false);
}

// Job page

const jobState = { id: null, taskId: null, result: "all", offset: 0 };

async function renderJob(id) {
  if (jobState.id !== id) Object.assign(jobState, { id, taskId: null, result: "all", offset: 0 });
  const [detail, page] = await Promise.all([
    api(`/api/jobs/${id}`),
    api(`/api/jobs/${id}/rollouts?result=${jobState.result}&limit=${ROLLOUT_PAGE}&offset=${jobState.offset}${jobState.taskId ? `&task_id=${encodeURIComponent(jobState.taskId)}` : ""}`),
  ]);
  if (location.hash !== `#/jobs/${id}`) return;
  const scroll = window.scrollY;
  const { job, groups } = detail;
  const s = withFailed(detail.summary);
  const active = isActive(s);
  const noSignal = groups.filter((g) => g.no_signal).length;
  crumbs.innerHTML = `/ <a href="#/jobs/${id}">${esc(job.name)}</a>`;
  view.innerHTML = `
    <div class="page-title">
      <div><h1>${esc(job.name)} <span class="muted mono">${job.id}</span></h1>
        <p>${esc(job.model)} · ${esc(job.backend)} · ${job.attempts_per_task} attempts per task · ${job.max_turns} max turns · started ${time(job.created_at)}</p></div>
      <div class="actions">
        <a class="button secondary" href="/api/jobs/${id}/export">Download results</a>
        ${active ? `<button class="danger" id="cancel">Cancel job</button>` : ""}
      </div>
    </div>
    <div class="panel">
      <div class="stats">
        <div class="stat"><b>${pct(s.pass_rate)}</b><span>pass rate</span></div>
        <div class="stat"><b>${num(s.mean_score, 2)}</b><span>mean score</span></div>
        <div class="stat"><b>${s.graded + s.errors + s.cancelled}/${s.rollouts}</b><span>rollouts done</span></div>
        <div class="stat"><b>${s.errors}</b><span>infrastructure errors</span></div>
        <div class="stat"><b>${noSignal}/${groups.length}</b><span>tasks with no signal</span></div>
        <div class="stat"><b>${usd(s.cost_usd)}</b><span>model cost</span></div>
        <div class="stat"><b>${duration(job.created_at, active ? null : s.last_finished_at)}</b><span>duration</span></div>
      </div>
      <div style="margin-top:14px">${bar(s)}</div>
    </div>
    <div class="columns">
      <div>
        <div class="panel"><h2>Tasks</h2>${groupsTable(groups)}</div>
        <div class="panel"><h2>Rollouts${jobState.taskId ? ` for <span class="mono">${esc(jobState.taskId)}</span> <button class="secondary" id="clear-task">Show all tasks</button>` : ""}</h2>
          ${resultTabs()}${rolloutsTable(page)}</div>
      </div>
      <div class="panel">${failurePanel(detail)}</div>
    </div>`;
  window.scrollTo(0, scroll);
  wireJobPage(id, page);
  poll(() => renderJob(id), active);
}

function groupsTable(groups) {
  return `<table><tr><th>Task</th><th class="num">Pass rate</th><th class="num">Mean score</th><th class="num">Tool calls</th><th class="num">Graded</th><th class="num">Errors</th><th></th></tr>
    ${groups.map((g) => `<tr class="link ${g.task_id === jobState.taskId ? "selected" : ""}" data-task="${esc(g.task_id)}">
      <td class="mono">${esc(g.task_id)}</td><td class="num">${pct(g.pass_rate)}</td><td class="num">${num(g.mean_score, 2)}</td>
      <td class="num">${num(g.mean_tool_calls)}</td><td class="num">${g.graded}/${g.rollouts}</td><td class="num">${g.errors}</td>
      <td>${g.no_signal ? `<span class="flag">no signal</span>` : ""}</td></tr>`).join("")}</table>`;
}

function resultTabs() {
  return `<div class="tabs">${["all", "passed", "failed", "error", "active"].map((r) => `<button class="${r === jobState.result ? "on" : ""}" data-result="${r}">${r}</button>`).join("")}</div>`;
}

function rolloutsTable(page) {
  if (!page.rollouts.length) return `<div class="empty">No rollouts match.</div>`;
  const rows = page.rollouts.map((r) => `<tr class="link" onclick="location.hash='#/rollouts/${r.id}'">
    <td class="mono">${esc(r.task_id)}</td><td class="num">${r.attempt}</td><td>${badge(rolloutState(r))}</td>
    <td class="num">${num(r.score, 2)}</td><td>${esc(r.agent_stop || "")}</td><td class="num">${num(r.tool_calls)}</td>
    <td class="num">${r.executions}</td><td class="num">${usd(r.cost_usd)}</td><td class="num">${duration(r.started_at, r.finished_at)}</td></tr>`).join("");
  const last = Math.min(page.offset + ROLLOUT_PAGE, page.total);
  return `<table><tr><th>Task</th><th class="num">Attempt</th><th>Result</th><th class="num">Score</th><th>Agent stop</th><th class="num">Tool calls</th><th class="num">Executions</th><th class="num">Cost</th><th class="num">Duration</th></tr>${rows}</table>
    <div class="pager"><span class="muted">${page.offset + 1}–${last} of ${page.total}</span>
      <button class="secondary" id="prev" ${page.offset === 0 ? "disabled" : ""}>Previous</button>
      <button class="secondary" id="next" ${last >= page.total ? "disabled" : ""}>Next</button></div>`;
}

function countList(title, rows, key, valueKey) {
  if (!rows.length) return "";
  return `<h3>${title}</h3><div class="counts">${rows.map((r) => `<span class="mono">${esc(r[key] ?? "none")}</span><span class="num">${r[valueKey]}</span>`).join("")}</div>`;
}

function failurePanel(detail) {
  const body = countList("Failed criteria (rollouts)", detail.failed_criteria, "kind", "rollouts")
    + countList("Failed rollouts by agent stop", detail.failed_by_agent_stop, "agent_stop", "rollouts")
    + countList("Infrastructure failures (executions)", detail.infra_failures, "stage", "executions");
  return `<h2>Failures</h2>${body || `<div class="empty">No failures yet.</div>`}`;
}

function wireJobPage(id, page) {
  const rerender = () => renderJob(id).catch(showError);
  document.getElementById("cancel")?.addEventListener("click", async () => {
    if (!confirm("Cancel every queued and running rollout in this job?")) return;
    await api(`/api/jobs/${id}/cancel`, { method: "POST" });
    rerender();
  });
  view.querySelectorAll("tr[data-task]").forEach((row) => (row.onclick = () => {
    jobState.taskId = row.dataset.task === jobState.taskId ? null : row.dataset.task;
    jobState.offset = 0;
    rerender();
  }));
  document.getElementById("clear-task")?.addEventListener("click", () => { jobState.taskId = null; jobState.offset = 0; rerender(); });
  view.querySelectorAll("button[data-result]").forEach((b) => (b.onclick = () => { jobState.result = b.dataset.result; jobState.offset = 0; rerender(); }));
  document.getElementById("prev")?.addEventListener("click", () => { jobState.offset = Math.max(0, jobState.offset - ROLLOUT_PAGE); rerender(); });
  document.getElementById("next")?.addEventListener("click", () => { jobState.offset += ROLLOUT_PAGE; rerender(); });
}

// Rollout page

const rolloutPage = { id: null, execution: null };

async function renderRollout(id) {
  const { rollout: r, executions } = await api(`/api/rollouts/${id}`);
  if (rolloutPage.id !== id) Object.assign(rolloutPage, { id, execution: null });
  const execution = rolloutPage.execution ?? executions.at(-1)?.number ?? null;
  const events = execution ? (await api(`/api/rollouts/${id}/executions/${execution}/trajectory`)).events : [];
  if (location.hash !== `#/rollouts/${id}`) return;
  const state = rolloutState(r);
  const active = r.status === "queued" || r.status === "running";
  crumbs.innerHTML = `/ <a href="#/jobs/${r.job_id}">${esc(r.job_name)}</a> / <span class="mono">${esc(r.task_id)}</span> attempt ${r.attempt}`;
  const open = new Set([...view.querySelectorAll("details[open]")].map((d) => d.dataset.key));
  const scroll = window.scrollY;
  view.innerHTML = `
    <div class="page-title"><div>
      <h1>${badge(state)} <span class="mono">${esc(r.task_id)}</span> attempt ${r.attempt}</h1>
      <p>${esc(r.model)} · ${esc(r.backend)} · rollout <span class="mono">${r.id}</span></p></div></div>
    <div class="panel"><div class="stats">
      <div class="stat"><b>${num(r.reward)}</b><span>reward</span></div>
      <div class="stat"><b>${num(r.score, 2)}</b><span>score</span></div>
      <div class="stat"><b>${esc(r.agent_stop || "–")}</b><span>agent stop</span></div>
      <div class="stat"><b>${num(r.turns)}/${r.max_turns}</b><span>turns</span></div>
      <div class="stat"><b>${num(r.tool_calls)}</b><span>tool calls</span></div>
      <div class="stat"><b>${usd(r.cost_usd)}</b><span>model cost</span></div>
      <div class="stat"><b>${duration(r.started_at, r.finished_at)}</b><span>duration</span></div>
    </div>${r.error ? `<pre style="margin-top:12px">${esc(r.error)}</pre>` : ""}</div>
    <div class="columns">
      <div class="panel">
        <h2>Trajectory</h2>
        ${executionTabs(executions, execution)}
        <div class="trajectory">${trajectoryHtml(events)}</div>
      </div>
      <div>
        <div class="panel"><h2>Instruction</h2><div class="instruction">${esc(r.instruction)}</div></div>
        <div class="panel"><h2>Grade</h2>${criteriaHtml(r.criteria)}</div>
      </div>
    </div>`;
  view.querySelectorAll("details[data-key]").forEach((d) => (d.open = open.has(d.dataset.key)));
  window.scrollTo(0, scroll);
  view.querySelectorAll("button[data-execution]").forEach((b) => (b.onclick = () => {
    rolloutPage.execution = Number(b.dataset.execution);
    renderRollout(id).catch(showError);
  }));
  poll(() => renderRollout(id), active);
}

function executionTabs(executions, selected) {
  if (!executions.length) return `<div class="empty">Waiting for a supervisor to start this rollout.</div>`;
  const label = (e) => `Execution ${e.number}: ${e.outcome ? e.outcome.replace("_", " ") : "running"}${e.failure_stage ? ` (${e.failure_stage})` : ""}`;
  const failure = executions.find((e) => e.number === selected)?.failure_reason;
  return `<div class="tabs">${executions.map((e) => `<button class="${e.number === selected ? "on" : ""}" data-execution="${e.number}">${esc(label(e))}</button>`).join("")}</div>
    ${failure ? `<pre style="margin-bottom:10px">${esc(failure)}</pre>` : ""}`;
}

function criteriaHtml(criteria) {
  if (!criteria) return `<div class="empty">Not graded.</div>`;
  const ordered = [...criteria].sort((a, b) => a.passed - b.passed);
  return `<ul class="criteria">${ordered.map((c) => `<li><span class="mark ${c.passed ? "ok" : "bad"}">${c.passed ? "✓" : "✗"}</span>
    <div><div>${esc(c.name)}</div>${!c.passed && c.detail ? `<div class="detail">${esc(c.detail)}</div>` : ""}</div></li>`).join("")}</ul>`;
}

function callHtml(key, name, args, result) {
  const bad = result && !result.ok;
  return `<details class="call ${bad ? "bad" : ""}" data-key="${esc(key)}"><summary><span class="mono">${esc(name)}</span><span class="args mono">${esc(typeof args === "string" ? args : JSON.stringify(args))}</span>
    ${bad ? `<span class="flag">error</span>` : ""}</summary>
    <pre>${esc(pretty(args))}</pre>${result ? `<pre>${esc(pretty(result.content))}</pre>` : `<pre class="muted">No result recorded.</pre>`}</details>`;
}

function trajectoryHtml(events) {
  if (!events.length) return `<div class="empty">No events yet.</div>`;
  const results = Object.fromEntries(events.filter((e) => e.kind === "tool_result" && e.call_id).map((e) => [e.call_id, e]));
  return events.map((e) => {
    switch (e.kind) {
      case "start":
        return `<div class="turn"><div class="who">${e.agent ? `scripted agent ${esc(e.agent)}` : esc(e.model)}</div></div>`;
      case "model_output":
        return `<div class="turn"><div class="who">Turn ${e.turn}</div>${e.content ? `<div class="message">${esc(e.content)}</div>` : ""}
          ${e.tool_calls.map((c) => callHtml(c.id, c.name, c.arguments, results[c.id])).join("")}</div>`;
      case "tool_result":
        return e.call_id ? "" : callHtml(e.sequence_number, e.name, e.args, e);
      case "agent_stop":
        return `<div class="turn"><div class="who">Agent stopped: ${esc(e.stop)} after ${e.turns} turns and ${e.tool_calls} tool calls</div>
          ${e.final_message ? `<div class="message">${esc(e.final_message)}</div>` : ""}</div>`;
      default:
        return "";
    }
  }).join("");
}

// Routing

function route() {
  clearTimeout(pollTimer);
  window.scrollTo(0, 0);
  const [, page, id] = location.hash.split("/");
  const render = page === "jobs" && id ? () => renderJob(id) : page === "rollouts" && id ? () => renderRollout(id) : renderJobs;
  render().catch(showError);
}

window.addEventListener("hashchange", route);
route();
