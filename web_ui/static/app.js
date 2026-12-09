// SO-101 web UI: sends commands to web_ui/server.py and shows the robot state
const $ = (id) => document.getElementById(id);

const TABLE_CENTER = [200, 0, 0];    // centre of the drawings on the table (mm)
const SKETCH_AREA = [80, 60];        // mm, same as SKETCH_AREA in server.py
const CAMERAS = {
  iso: { azimuth: 200, elevation: -35, distance: 0.65 },
  front: { azimuth: 180, elevation: -12, distance: 0.7 },
  side: { azimuth: 270, elevation: -12, distance: 0.7 },
  top: { azimuth: 180, elevation: -89, distance: 0.6 },
};

const ui = { task: "square", step: 5 };
const st = {
  connected: null, job: null, msg: 0, trail: [], trailId: -1, planId: -1, plan: null,
  tool: null, resultsVer: -1, results: [], planKey: null, simOk: [],
  sketch: [],   // lines drawn by hand for the Sketch task, [[u, v], ...] in mm
};

// ---------------------------------------------------------------- helpers

async function api(path, body) {
  const opts = body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

let toastTimer;
function toast(text, err = false) {
  const t = $("toast");
  t.textContent = text;
  t.className = "toast show" + (err ? " err" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = "toast"), err ? 5000 : 2500);
}

// ask : yes/no question in the page (the browser can block confirm() pop-ups of a page)
function ask(text, okText = "OK") {
  const dlg = $("askDialog");
  $("askText").textContent = text;
  $("askOk").textContent = okText;
  dlg.showModal();
  $("askOk").focus();
  return new Promise((done) => {
    $("askOk").onclick = () => { dlg.close(); done(true); };
    $("askCancel").onclick = () => { dlg.close(); done(false); };
    dlg.oncancel = () => done(false);   // Esc
  });
}

async function act(path, body, okText) {
  try {
    const r = await api(path, body);
    if (okText) toast(okText);
    poll();
    return r;
  } catch (e) {
    toast(e.message, true);
    throw e;
  }
}

function segButtons(id, attr, onPick) {
  $(id).querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => {
      $(id).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      onPick(b.dataset[attr]);
    }));
}

const num = (id) => ($(id).value === "" ? null : Number($(id).value));

// ---------------------------------------------------------------- connection

const DEFAULT_ID = "group5_arm";   // calibration id of our arm

async function loadPorts() {
  const { ports, ids } = await api("/api/ports");
  const idSel = $("robotId");
  const oldId = idSel.value;
  idSel.innerHTML = ids.length ? "" : "<option value=''>no calibration found, run lerobot-calibrate</option>";
  ids.forEach((id) => idSel.add(new Option(id, id)));
  if (ids.includes(oldId)) idSel.value = oldId;
  else if (ids.includes(DEFAULT_ID)) idSel.value = DEFAULT_ID;
  const sel = $("port");
  const old = sel.value;
  sel.innerHTML = ports.length ? "" : "<option value=''>no port found, plug in the arm</option>";
  ports.forEach((p) => sel.add(new Option(p, p)));
  if (ports.includes(old)) sel.value = old;
}
$("refreshPorts").onclick = loadPorts;
loadPorts().catch(() => {});

$("connectBtn").onclick = async () => {
  if (!await ask("Connect to the SO-101?\n\nThe arm holds its current pose. Nothing moves until you press HOME or Run.", "Connect")) return;
  act("/api/connect", { port: $("port").value, id: $("robotId").value }, "Robot connected");
};
$("disconnectBtn").onclick = async () => {
  if (!await ask("The arm goes back to its rest pose, then the torque is switched off. Continue?", "Disconnect")) return;
  act("/api/disconnect", {});
};
$("torqueBtn").onclick = async () => {
  const on = $("torqueBtn").dataset.torque === "off";
  if (!on && !await ask("Switch the torque OFF?\n\nHold the arm, it will go limp.", "Torque off")) return;
  act("/api/torque", { on });
};
$("restBtn").onclick = () => act("/api/rest", {});
$("touchAdd").onclick = () => act("/api/touch", { action: "add" });
$("touchFit").onclick = () => act("/api/touch", { action: "fit" });
$("panZero").onclick = () => act("/api/touch", { action: "pan_zero" });
$("touchClear").onclick = () => act("/api/touch", { action: "clear" });

// ---------------------------------------------------------------- task

function taskBody() {
  return {
    task: ui.task, word: $("word").value, pen_length: num("penLength") || 0,
    lift: num("lift"), speed: num("speed"),
    strokes: ui.task === "sketch" ? st.sketch : undefined,
  };
}

function updateTaskForm() {
  $("wordField").classList.toggle("hidden", ui.task !== "text");
  $("sketchTools").classList.toggle("hidden", ui.task !== "sketch");
  canvas.classList.toggle("sketch", ui.task === "sketch");
  drawPlane();
}

segButtons("tasks", "task", (t) => { ui.task = t; updateTaskForm(); preview(true); });
["word", "penLength", "lift"].forEach((id) => $(id).addEventListener("change", () => preview(true)));
$("speed").addEventListener("input", () => ($("speedVal").textContent = $("speed").value));
$("speed").addEventListener("change", () => {
  if (st.connected) api("/api/settings", { speed: num("speed") }).catch(() => {});
  preview(true);   // the speed is part of what was simulated
});

// preview : plan the task (nothing moves), the plan is drawn in both views
async function preview(quiet = false) {
  const info = $("planInfo");
  info.className = "planinfo";
  info.textContent = "planning …";
  st.planKey = null;
  try {
    const plan = await api("/api/plan", taskBody());
    st.planKey = plan.key;
    info.className = "planinfo ok";
    info.textContent = `✓ reachable · about ${plan.time} s (HOME → task → HOME)`;
    poll();
    return true;
  } catch (e) {
    info.className = "planinfo err";
    info.textContent = "✗ " + e.message;
    if (!quiet) toast(e.message, true);
    return false;
  }
}

$("simBtn").onclick = () => act("/api/simulate", taskBody());
$("runBtn").onclick = async () => {
  if (!await ask("Run the task on the REAL robot?\n\nThe arm goes to HOME, draws, and returns to HOME.\n" +
      "Keep the area clear. STOP / Space holds the arm.", "Run on robot")) return;
  act("/api/run", taskBody());
};

// ---------------------------------------------------------------- manual control

segButtons("stepSeg", "step", (s) => (ui.step = Number(s)));
const JOG = { "x+": [1, 0, 0], "x-": [-1, 0, 0], "y+": [0, 1, 0], "y-": [0, -1, 0], "z+": [0, 0, 1], "z-": [0, 0, -1] };
function jog(dir) {
  if (!st.connected) return toast("connect first", true);
  if (st.job) return;
  act("/api/move", { kind: "jog", xyz: JOG[dir].map((v) => v * ui.step) }).catch(() => {});
}
document.querySelectorAll("[data-jog]").forEach((b) => (b.onclick = () => jog(b.dataset.jog)));
$("homeBtn").onclick = () => act("/api/home", {}).catch(() => {});
$("gotoLine").onclick = () => act("/api/move", { kind: "goto", xyz: [num("gx"), num("gy"), num("gz")] }).catch(() => {});
$("gotoJoint").onclick = () => act("/api/move", { kind: "joint", xyz: [num("gx"), num("gy"), num("gz")] }).catch(() => {});
$("downToggle").onchange = (e) => act("/api/down", { on: e.target.checked }).catch(() => (e.target.checked = !e.target.checked));
$("stopBtn").onclick = () => api("/api/stop", {}).then(() => toast("STOP")).catch(() => {});
$("clearTrail").onclick = () => api("/api/clear", {});

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  const k = e.key.toLowerCase();
  if ($("askDialog").open) {   // a question is open: Esc answers Cancel, Enter OK, no jogging
    if (k === " ") { e.preventDefault(); $("stopBtn").click(); }
    return;
  }
  if (k === " " || k === "escape") { e.preventDefault(); $("stopBtn").click(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  const map = { w: "x+", s: "x-", a: "y+", d: "y-", r: "z+", f: "z-" };
  if (map[k]) jog(map[k]);
  else if (k === "h") $("homeBtn").click();
});

// ---------------------------------------------------------------- 3D view

const cam = { ...CAMERAS.iso };
let camTimer;
function sendCamera() {
  clearTimeout(camTimer);
  camTimer = setTimeout(() => api("/api/camera", cam).catch(() => {}), 30);
}
segButtons("camSeg", "cam", (c) => { Object.assign(cam, CAMERAS[c]); sendCamera(); });

(function frameLoop() {
  const img = $("frame");
  const next = () => setTimeout(() => (img.src = "/api/frame.jpg?" + Date.now()), 40);
  img.onload = next;
  img.onerror = () => setTimeout(next, 1000);
  next();
  let drag = null;
  img.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; img.setPointerCapture(e.pointerId); });
  img.addEventListener("pointermove", (e) => {
    if (!drag) return;
    cam.azimuth -= (e.clientX - drag.x) * 0.4;
    cam.elevation = Math.max(-89, Math.min(-2, cam.elevation - (e.clientY - drag.y) * 0.3));
    drag = { x: e.clientX, y: e.clientY };
    sendCamera();
  });
  img.addEventListener("pointerup", () => (drag = null));
  img.addEventListener("wheel", (e) => {
    e.preventDefault();
    cam.distance = Math.max(0.25, Math.min(1.6, cam.distance * (e.deltaY > 0 ? 1.08 : 0.93)));
    sendCamera();
  }, { passive: false });
})();

// ---------------------------------------------------------------- 2D plane view

const canvas = $("plane2d");
const ctx = canvas.getContext("2d");
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function project(p, view) {
  const d = [p[0] - view.origin[0], p[1] - view.origin[1], p[2] - view.origin[2]];
  const dot = (a) => d[0] * a[0] + d[1] * a[1] + d[2] * a[2];
  const n = [view.u[1] * view.v[2] - view.u[2] * view.v[1], view.u[2] * view.v[0] - view.u[0] * view.v[2],
             view.u[0] * view.v[1] - view.u[1] * view.v[0]];
  return [dot(view.u), dot(view.v), dot(n)];
}

function drawPlane() {
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const sketching = ui.task === "sketch";
  // while sketching only the plan of the sketch is shown (an empty sketch has no plan)
  const plan = st.plan && (!sketching || st.plan.task === "sketch") ? st.plan : null;
  const view = plan ? plan.view : { origin: TABLE_CENTER, u: [0, 1, 0], v: [-1, 0, 0] };
  $("planeNote").textContent = sketching ? "draw in the dashed area, seen from the front" : "table, seen from the front";

  // fit the plan (or the sketch area) into the canvas
  const [AU, AV] = SKETCH_AREA;
  let pts = sketching ? [[-AU, -AV], [AU, AV]] : plan ? plan.paths.flat().map((p) => project(p, view)) : [];
  if (!pts.length) pts = [[-50, -50], [50, 50]];
  let [u0, u1, v0, v1] = [Infinity, -Infinity, Infinity, -Infinity];
  pts.forEach(([u, v]) => { u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v); });
  const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
  const span = Math.max(u1 - u0, (v1 - v0) * W / H, 60) * 1.35;
  const s = W / span;
  const X = (u) => W / 2 + (u - cu) * s;
  const Y = (v) => H / 2 - (v - cv) * s;
  planeMap = { cu, cv, s, W, H };

  // grid (10 mm)
  ctx.lineWidth = 1;
  const g0 = Math.floor((cu - W / 2 / s) / 10) * 10, g1 = cu + W / 2 / s;
  for (let u = g0; u <= g1; u += 10) {
    ctx.strokeStyle = u % 50 === 0 ? css("--muted") + "55" : css("--line");
    ctx.beginPath(); ctx.moveTo(X(u), 0); ctx.lineTo(X(u), H); ctx.stroke();
  }
  const h0 = Math.floor((cv - H / 2 / s) / 10) * 10, h1 = cv + H / 2 / s;
  for (let v = h0; v <= h1; v += 10) {
    ctx.strokeStyle = v % 50 === 0 ? css("--muted") + "55" : css("--line");
    ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(W, Y(v)); ctx.stroke();
  }
  ctx.fillStyle = css("--muted");
  ctx.font = "20px -apple-system, sans-serif";
  ctx.fillText("grid 10 mm", 14, H - 14);

  // planned path
  ctx.lineJoin = ctx.lineCap = "round";
  if (plan) {
    ctx.strokeStyle = css("--green") + "aa";
    ctx.lineWidth = 7;
    plan.paths.forEach((path) => {
      ctx.beginPath();
      path.forEach((p, i) => { const [u, v] = project(p, view); i ? ctx.lineTo(X(u), Y(v)) : ctx.moveTo(X(u), Y(v)); });
      ctx.stroke();
    });
  }

  // sketch: dashed area and the lines drawn by hand
  if (sketching) {
    ctx.strokeStyle = css("--muted");
    ctx.lineWidth = 2;
    ctx.setLineDash([10, 8]);
    ctx.strokeRect(X(-AU), Y(AV), 2 * AU * s, 2 * AV * s);
    ctx.setLineDash([]);
    ctx.fillStyle = css("--muted");
    ctx.fillText("robot", W / 2 - 22, 24);   // v points to the robot (up in this view)
    ctx.strokeStyle = css("--ink");
    ctx.lineWidth = 3;
    st.sketch.forEach((line) => {
      ctx.beginPath();
      line.forEach(([u, v], i) => (i ? ctx.lineTo(X(u), Y(v)) : ctx.moveTo(X(u), Y(v))));
      if (line.length === 1) ctx.arc(X(line[0][0]), Y(line[0][1]), 2, 0, 7);
      ctx.stroke();
    });
  }

  // drawn trail
  ctx.strokeStyle = css("--red");
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  let pen = false;
  st.trail.forEach((p) => {
    if (!p) { pen = false; return; }
    const [u, v] = project(p, view);
    pen ? ctx.lineTo(X(u), Y(v)) : ctx.moveTo(X(u), Y(v));
    pen = true;
  });
  ctx.stroke();

  // tool
  if (st.tool) {
    const [u, v, n] = project(st.tool, view);
    const onPaper = Math.abs(n) < 2;
    ctx.strokeStyle = ctx.fillStyle = css("--blue");
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(X(u), Y(v), 9, 0, 7);
    onPaper ? ctx.fill() : ctx.stroke();
    if (plan) ctx.fillText(onPaper ? "pen down" : `pen up ${n.toFixed(0)} mm`, X(u) + 14, Y(v) + 6);
  }
}

// ---------------------------------------------------------------- sketch (draw with the mouse)

let planeMap = null;   // canvas scale of the last drawPlane, to turn mouse positions into mm
let pen = null;        // the line being drawn
try { st.sketch = JSON.parse(localStorage.getItem("sketch")) || []; } catch (e) {}

function sketchPoint(e) {
  const r = canvas.getBoundingClientRect();
  const { cu, cv, s, W, H } = planeMap;
  const u = cu + ((e.clientX - r.left) * W / r.width - W / 2) / s;
  const v = cv - ((e.clientY - r.top) * H / r.height - H / 2) / s;
  const clamp = (x, a) => Math.round(Math.max(-a, Math.min(a, x)) * 10) / 10;
  return [clamp(u, SKETCH_AREA[0]), clamp(v, SKETCH_AREA[1])];
}

function sketchChanged() {
  try { localStorage.setItem("sketch", JSON.stringify(st.sketch)); } catch (e) {}
  drawPlane();
  if (st.sketch.length) preview(true);
  else { st.planKey = null; $("planInfo").className = "planinfo"; $("planInfo").textContent = "draw something in the Drawing card"; }
}

canvas.addEventListener("pointerdown", (e) => {
  if (ui.task !== "sketch" || st.job || !planeMap) return;
  canvas.setPointerCapture(e.pointerId);
  pen = [sketchPoint(e)];
  st.sketch.push(pen);
  drawPlane();
});
canvas.addEventListener("pointermove", (e) => {
  if (!pen) return;
  const p = sketchPoint(e), last = pen[pen.length - 1];
  if (Math.hypot(p[0] - last[0], p[1] - last[1]) < 1.5) return;   // a point every 1.5 mm is enough
  pen.push(p);
  drawPlane();
});
const penUp = () => {
  if (!pen) return;
  if (pen.length < 2) st.sketch.pop();   // a click without moving is not a line
  pen = null;
  sketchChanged();
};
canvas.addEventListener("pointerup", penUp);
canvas.addEventListener("pointercancel", penUp);
$("sketchUndo").onclick = () => { st.sketch.pop(); sketchChanged(); };
$("sketchClear").onclick = () => { st.sketch = []; sketchChanged(); };

// ---------------------------------------------------------------- state polling

function renderJoints(s) {
  const box = $("joints");
  if (!box.children.length) {
    box.innerHTML = s.joint_names.map((n, i) => `
      <div class="joint">
        <div class="jtop"><span>${n}</span><b id="jv${i}">—</b></div>
        <div class="jbar"><div class="zero" style="left:${(-s.limits_deg[i][0]) / (s.limits_deg[i][1] - s.limits_deg[i][0]) * 100}%"></div><div class="mark" id="jm${i}"></div></div>
        <div class="jlim"><span>${s.limits_deg[i][0]}°</span><span>${s.limits_deg[i][1]}°</span></div>
      </div>`).join("");
  }
  s.joint_names.forEach((_, i) => {
    const q = s.q_deg ? s.q_deg[i] : null;
    const [lo, hi] = s.limits_deg[i];
    $("jv" + i).textContent = q === null ? "—" : q.toFixed(1) + "°";
    const m = $("jm" + i);
    m.style.display = q === null ? "none" : "block";
    if (q !== null) {
      m.style.left = Math.max(0, Math.min(100, (q - lo) / (hi - lo) * 100)) + "%";
      m.classList.toggle("near", q - lo < 5 || hi - q < 5);
    }
  });
}

function renderLog(messages) {
  if (!messages.length) return;
  const log = $("log");
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
  messages.forEach((m) => {
    const div = document.createElement("div");
    div.className = m.level;
    div.innerHTML = `<span class="t">${m.t}</span>`;
    div.append(m.text);
    log.append(div);
  });
  st.msg = messages[messages.length - 1].id;
  if (atBottom) log.scrollTop = log.scrollHeight;
}

// ---------------------------------------------------------------- history of task runs

const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

function renderResults() {
  const filter = $("historyFilter").value;
  const today = new Date().toISOString().slice(0, 10);
  const rows = st.results.filter((r) => filter === "all" || (filter === "video" ? r.video : r.mode === filter));
  $("historyN").textContent = `${st.results.length} runs`;
  $("results").querySelector("tbody").innerHTML = rows.length ? rows.map((r) => `
    <tr data-run="${esc(r.run || "")}" class="${r.run ? "clickable" : ""}">
    <td class="num">${r.date && r.date !== today ? esc(r.date.slice(5)) + " " : ""}${esc((r.time || "").slice(0, 5))}</td>
    <td>${esc(r.task)} <span class="tag ${r.mode}">${r.mode === "real" ? "robot" : "sim"}</span>${r.status === "stopped" ? ' <span class="stopped">stopped</span>' : ""}</td>
    <td class="num">${r.time_s}</td><td class="num">${r.path_rms_mm}</td><td class="num">${r.path_max_mm}</td>
    <td>${r.video ? "🎥" : ""}</td></tr>`).join("")
    : `<tr><td colspan="6" style="color:var(--muted)">no runs yet</td></tr>`;
}
$("historyFilter").onchange = renderResults;

$("results").onclick = (e) => {
  const tr = e.target.closest("tr[data-run]");
  const run = tr && st.results.find((r) => r.run === tr.dataset.run);
  if (run) openRun(run);
};

function openRun(r) {
  $("runTitle").textContent = `${r.task} · ${r.mode} · ${r.date || ""} ${r.time || ""}`;
  const video = $("runVideo");
  video.classList.toggle("hidden", !r.video);
  video.src = r.video || "";
  $("runVideoLink").classList.toggle("hidden", !r.video);
  $("runVideoLink").href = r.video || "#";
  $("runFigure").src = r.figure;
  $("runCsv").href = r.csv;
  const set = r.settings || {};
  $("runInfo").textContent = `status ${r.status} · time ${r.time_s} s · path rms ${r.path_rms_mm} mm, max ${r.path_max_mm} mm` +
    (set.lift_mm !== undefined ? ` · pen ${set.pen_mm ?? "-"} mm · pen lift ${set.lift_mm} mm · speed ${set.speed_mm_s} mm/s` : "");
  $("runDelete").onclick = async () => {
    if (!await ask("Delete this run (figure, CSV and video)?", "Delete")) return;
    try { await api("/api/history/delete", { run: r.run }); $("runDialog").close(); } catch (err) { toast(err.message, true); }
  };
  $("runDialog").showModal();
}
$("runClose").onclick = () => $("runDialog").close();
$("runDialog").addEventListener("close", () => { $("runVideo").pause(); $("runVideo").removeAttribute("src"); });

function renderStatus(s) {
  const connected = s.connected, busy = !!s.job;
  const badge = $("modeBadge");
  badge.className = "badge " + (s.simulating ? "sim" : connected ? "real" : "off") + (busy ? " busy" : "");
  badge.textContent = s.simulating ? "SIMULATION" : connected ? "ROBOT CONNECTED" : "NOT CONNECTED";
  $("jobText").textContent = busy ? `running: ${s.job}` : !connected ? "simulate a task, or connect the robot" :
    s.torque ? "idle" : "torque off";

  $("connectBtn").disabled = connected;
  $("disconnectBtn").disabled = !connected || busy;
  $("robotTools").classList.toggle("hidden", !connected);
  $("torqueBtn").dataset.torque = s.torque ? "on" : "off";
  $("torqueBtn").textContent = s.torque ? "Torque off" : "Torque on";
  $("torqueBtn").disabled = busy;
  $("restBtn").disabled = busy || !s.torque;
  $("touchN").textContent = s.touches;
  $("touchFit").disabled = busy || s.touches < 6;
  ["touchAdd", "touchClear", "panZero"].forEach((id) => ($(id).disabled = busy));
  $("offsetText").textContent = s.offsets_deg ?
    "offsets (deg): " + s.offsets_deg.map((v) => v.toFixed(2)).join("  ") : "offsets: —";

  // the robot runs a task only after the user simulated it with the same settings
  const checked = !!st.planKey && (s.sim_ok || []).includes(st.planKey);
  $("simBtn").disabled = busy || !st.planKey;
  $("simBtn").textContent = checked ? "✓ Simulated" : "1. Simulate";
  $("simBtn").classList.toggle("done", checked);
  $("runBtn").disabled = !connected || busy || !s.torque || !checked;
  $("runBtn").title = !checked ? "simulate the task first (same settings)" : !connected ? "connect the robot first" : "";
  document.querySelectorAll("[data-jog], #homeBtn, #gotoLine, #gotoJoint, #downToggle").forEach(
    (b) => (b.disabled = !connected || busy || !s.torque));
  $("downToggle").checked = s.down;
  $("viewNote").textContent = s.simulating ? "simulation" : connected ? "digital twin of the robot" : "MuJoCo";

  $("toolReadout").textContent = s.tool_mm ?
    `x ${s.tool_mm[0].toFixed(1)}  y ${s.tool_mm[1].toFixed(1)}  z ${s.tool_mm[2].toFixed(1)} mm` : "—";
  $("progressBar").style.width = s.progress === null ? (busy ? "100%" : "0") : (s.progress * 100).toFixed(1) + "%";
  $("progressBar").style.opacity = s.progress === null && busy ? 0.3 : 1;
  $("segmentText").textContent = s.segment || (busy ? s.job : "—");
  $("progressText").textContent = s.progress === null ? "" : Math.round(s.progress * 100) + " %";
}

let polling = false;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    const s = await api(`/api/state?msg=${st.msg}&trail=${st.trail.length}&trail_id=${st.trailId}&plan=${st.planId}&results=${st.resultsVer}`);
    if (s.trail_id !== st.trailId || s.trail_from === 0) { st.trail = []; st.trailId = s.trail_id; }
    st.trail.push(...s.trail);
    if (s.plan_id !== st.planId) { st.plan = s.plan || st.plan; st.planId = s.plan_id; }
    st.tool = s.tool_mm;
    if (s.connected && !st.connected) api("/api/settings", { speed: num("speed") }).catch(() => {});
    st.connected = s.connected;
    st.job = s.job;
    renderStatus(s);
    renderJoints(s);
    renderLog(s.messages);
    if (s.results) { st.results = s.results; st.resultsVer = s.results_ver; renderResults(); }
    recordRuns(s.run_id);
    drawPlane();
  } catch (e) {
    $("jobText").textContent = "server not reachable";
  } finally {
    polling = false;
  }
}

updateTaskForm();
drawPlane();
poll().then(() => { if (!st.job && !st.plan) preview(true); });
setInterval(poll, 150);

// ---------------------------------------------------------------- camera (webcam of this computer)

const webcam = { stream: null };

async function startCamera(deviceId) {
  stopCamera();
  try {
    webcam.stream = await navigator.mediaDevices.getUserMedia({
      video: deviceId ? { deviceId: { exact: deviceId } } : { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (e) {
    if (deviceId) return startCamera();   // saved camera unplugged: use the default one
    $("camHint").textContent = `Camera not available: ${e.message}`;
    return;
  }
  $("camVideo").srcObject = webcam.stream;
  $("camFrame").classList.remove("hidden");
  $("camBtn").textContent = "Stop camera";
  // labels are only known after the permission was given
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const current = webcam.stream.getVideoTracks()[0].getSettings().deviceId;
  const sel = $("camDevice");
  sel.innerHTML = "";
  devices.forEach((d, i) => sel.add(new Option(d.label || `camera ${i + 1}`, d.deviceId)));
  sel.value = current;
  sel.classList.toggle("hidden", devices.length < 2);
}

function stopCamera() {
  if (webcam.stream) webcam.stream.getTracks().forEach((t) => t.stop());
  webcam.stream = null;
  $("camVideo").srcObject = null;
  $("camFrame").classList.add("hidden");
  $("camBtn").textContent = "Start camera";
}

// the camera starts with the page, unless it was switched off last time
const camSaved = (key, value) => { try { value === undefined ? localStorage.removeItem(key) : localStorage.setItem(key, value); } catch (e) {} };
const camLoad = (key) => { try { return localStorage.getItem(key); } catch (e) { return null; } };
$("camBtn").onclick = () => {
  if (webcam.stream) { stopCamera(); camSaved("camOff", "1"); } else { camSaved("camOff"); startCamera(camLoad("camDevice") || undefined); }
};
$("camDevice").onchange = () => { camSaved("camDevice", $("camDevice").value); startCamera($("camDevice").value); };
if (camLoad("camOff") !== "1" && navigator.mediaDevices) startCamera(camLoad("camDevice") || undefined);

// recording: while the server runs a task (run_id set) the camera is recorded,
// afterwards the video is uploaded to the history folder of that run

const rec = { recorder: null, run: null, chunks: [], type: "" };

try { $("recordRuns").checked = localStorage.getItem("recordRuns") !== "0"; } catch (e) {}
$("recordRuns").onchange = () => { try { localStorage.setItem("recordRuns", $("recordRuns").checked ? "1" : "0"); } catch (e) {} };

async function recordRuns(runId) {
  if (runId && !rec.run && $("recordRuns").checked && window.MediaRecorder) {
    rec.run = runId;   // set first, so the next poll does not start a second recording
    if (!webcam.stream) await startCamera();
    if (!webcam.stream) return;   // no camera: run without video
    const type = ["video/webm;codecs=vp9", "video/webm", "video/mp4"].find((t) => MediaRecorder.isTypeSupported(t)) || "";
    rec.chunks = [];
    rec.recorder = new MediaRecorder(webcam.stream, { mimeType: type, videoBitsPerSecond: 2.5e6 });
    rec.type = rec.recorder.mimeType || type;
    rec.recorder.ondataavailable = (e) => e.data.size && rec.chunks.push(e.data);
    rec.recorder.start(1000);
    $("recBadge").classList.remove("hidden");
  } else if (!runId && rec.run) {
    const run = rec.run, recorder = rec.recorder;
    rec.run = null;
    rec.recorder = null;
    $("recBadge").classList.add("hidden");
    if (!recorder) return;
    await new Promise((done) => { recorder.onstop = done; recorder.stop(); });
    const blob = new Blob(rec.chunks, { type: rec.type });
    const ext = rec.type.includes("mp4") ? "mp4" : "webm";
    try {
      const res = await fetch(`/api/video?run=${encodeURIComponent(run)}&ext=${ext}`, { method: "POST", body: blob });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.statusText);
    } catch (err) {
      toast(`video not saved: ${err.message}`, true);
    }
  }
}

// ---------------------------------------------------------------- card layout
// every card can be shown / hidden (Cards menu) and moved by holding its title,
// the layout is remembered in this browser

const columns = [...document.querySelectorAll(".layout > .col")];
const cards = [...document.querySelectorAll(".card[data-card]")];
const COL_WIDTH = { left: 340, right: 320 };   // default widths of the side columns (px)
const cardById = (id) => cards.find((c) => c.dataset.card === id);
const cardTitle = (c) => c.querySelector("h2").firstChild.textContent.trim();
const DEFAULT_LAYOUT = { cols: columns.map((col) => [...col.children].filter((c) => c.dataset.card).map((c) => c.dataset.card)), hidden: [] };

function currentLayout() {
  return {
    widths: widths(),
    cols: columns.map((col) => [...col.children].filter((c) => c.dataset.card).map((c) => c.dataset.card)),
    hidden: cards.filter((c) => c.classList.contains("closed")).map((c) => c.dataset.card),
  };
}

function saveLayout() {
  try { localStorage.setItem("layout", JSON.stringify(currentLayout())); } catch (e) {}
}

function applyLayout(layout) {
  layout.cols.forEach((ids, i) => ids.forEach((id) => cardById(id) && columns[i] && columns[i].append(cardById(id))));
  cards.forEach((c) => c.classList.toggle("closed", layout.hidden.includes(c.dataset.card)));
  setWidths(layout.widths || COL_WIDTH);
  $("camVideo").play().catch(() => {});   // moving the video element can pause it
  $("cardsList").innerHTML = cards.map((c) => `<label class="check"><input type="checkbox" data-show="${c.dataset.card}"
    ${c.classList.contains("closed") ? "" : "checked"}> ${cardTitle(c)}</label>`).join("");
}

try { applyLayout(JSON.parse(localStorage.getItem("layout")) || DEFAULT_LAYOUT); } catch (e) { applyLayout(DEFAULT_LAYOUT); }

$("cardsBtn").onclick = () => $("cardsMenu").classList.toggle("hidden");
document.addEventListener("click", (e) => {
  if (!e.target.closest(".cardmenu")) $("cardsMenu").classList.add("hidden");
});
$("cardsList").onchange = (e) => {
  cardById(e.target.dataset.show).classList.toggle("closed", !e.target.checked);
  saveLayout();
  drawPlane();
};
$("cardsReset").onclick = () => { applyLayout(DEFAULT_LAYOUT); saveLayout(); drawPlane(); };

// hold the title for 0.4 s, then drag the card to another place (also into another column)
const move = { press: null, card: null, gap: null, dx: 0, dy: 0 };

cards.forEach((card) => {
  const title = card.querySelector("h2");
  title.classList.add("handle");
  title.title = "hold to move this card";
  title.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    move.press = { card, x: e.clientX, y: e.clientY, timer: setTimeout(() => startMove(e), 400) };
    title.classList.add("pressing");
  });
});

function endPress() {
  if (!move.press) return;
  clearTimeout(move.press.timer);
  move.press.card.querySelector("h2").classList.remove("pressing");
  move.press = null;
}

function startMove(e) {
  const card = move.press.card;
  endPress();
  const r = card.getBoundingClientRect();
  move.gap = document.createElement("div");
  move.gap.className = "cardgap";
  move.gap.style.height = r.height + "px";
  card.before(move.gap);
  Object.assign(card.style, { left: r.left + "px", top: r.top + "px", width: r.width + "px" });
  card.classList.add("moving");
  document.body.classList.add("moving-card");
  move.card = card;
  move.dx = e.clientX - r.left;
  move.dy = e.clientY - r.top;
}

window.addEventListener("pointermove", (e) => {
  if (move.press && Math.hypot(e.clientX - move.press.x, e.clientY - move.press.y) > 6) endPress();
  if (!move.card) return;
  e.preventDefault();
  move.card.style.left = e.clientX - move.dx + "px";
  move.card.style.top = e.clientY - move.dy + "px";
  // column under the pointer (or the nearest), then the place between its cards
  let col = columns[0], best = Infinity;
  columns.forEach((c) => {
    const r = c.getBoundingClientRect();
    const d = e.clientX < r.left ? r.left - e.clientX : e.clientX > r.right ? e.clientX - r.right : 0;
    if (d < best) { best = d; col = c; }
  });
  const before = [...col.children].find((c) => c.dataset.card && c !== move.card && !c.classList.contains("closed") &&
    e.clientY < c.getBoundingClientRect().top + c.offsetHeight / 2);
  if (before) { if (move.gap.nextSibling !== before) col.insertBefore(move.gap, before); }
  else if (col.lastElementChild !== move.gap) col.append(move.gap);
});

function stopMove() {
  endPress();
  if (!move.card) return;
  move.gap.replaceWith(move.card);
  move.card.classList.remove("moving");
  move.card.style.cssText = "";
  document.body.classList.remove("moving-card");
  move.card = move.gap = null;
  $("camVideo").play().catch(() => {});
  saveLayout();
  drawPlane();
}
window.addEventListener("pointerup", stopMove);
window.addEventListener("pointercancel", stopMove);

// column width: hold the line between two columns and drag it, double-click resets it
function widths() {
  const style = $("frame").closest(".layout").style;
  return { left: parseInt(style.getPropertyValue("--left-w")) || COL_WIDTH.left,
           right: parseInt(style.getPropertyValue("--right-w")) || COL_WIDTH.right };
}

function setWidths(w) {
  const style = $("frame").closest(".layout").style;
  style.setProperty("--left-w", w.left + "px");
  style.setProperty("--right-w", w.right + "px");
}

document.querySelectorAll(".colsizer").forEach((sizer) => {
  const side = sizer.dataset.side;
  sizer.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    sizer.setPointerCapture(e.pointerId);
    sizer.classList.add("active");
    document.body.classList.add("sizing");
    const start = widths(), x0 = e.clientX;
    sizer.onpointermove = (ev) => {
      const dx = ev.clientX - x0;
      const w = { ...start };
      const other = side === "left" ? start.right : start.left;
      const most = Math.min(700, window.innerWidth - other - 300 - 80);   // the middle column keeps 300 px
      w[side] = Math.round(Math.min(Math.max(side === "left" ? start.left + dx : start.right - dx, 240), most));
      setWidths(w);
    };
    sizer.onpointerup = sizer.onpointercancel = () => {
      sizer.onpointermove = sizer.onpointerup = sizer.onpointercancel = null;
      sizer.classList.remove("active");
      document.body.classList.remove("sizing");
      saveLayout();
      drawPlane();
    };
  });
  sizer.addEventListener("dblclick", () => {
    setWidths({ ...widths(), [side]: COL_WIDTH[side] });
    saveLayout();
    drawPlane();
  });
});
