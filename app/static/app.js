const BASE_PATH = window.VOICE_MEETING_BASE || (window.location.pathname.startsWith("/voice-meeting") ? "/voice-meeting" : "");
const api = (path) => `${BASE_PATH}${path}`;

const authView = document.querySelector("#authView");
const appView = document.querySelector("#appView");
const loginForm = document.querySelector("#loginForm");
const registerForm = document.querySelector("#registerForm");
const authStatus = document.querySelector("#authStatus");
const currentUserEl = document.querySelector("#currentUser");
const logoutButton = document.querySelector("#logoutButton");

const form = document.querySelector("#uploadForm");
const fileInput = document.querySelector("#audioFile");
const statusEl = document.querySelector("#status");
const warningsEl = document.querySelector("#warnings");
const minutesEl = document.querySelector("#minutes");
const transcriptEl = document.querySelector("#transcript");
const metaEl = document.querySelector("#meta");
const exportsEl = document.querySelector("#exports");
const docxExportEl = document.querySelector("#docxExport");
const minutesExportEl = document.querySelector("#minutesExport");
const transcriptExportEl = document.querySelector("#transcriptExport");
const submitButton = document.querySelector("#uploadButton");
const jobListEl = document.querySelector("#jobList");
const refreshJobsButton = document.querySelector("#refreshJobs");
const jobStageEl = document.querySelector("#jobStage");
const jobProgressEl = document.querySelector("#jobProgress");
const progressBarEl = document.querySelector("#progressBar");
const personForm = document.querySelector("#personForm");
const peopleListEl = document.querySelector("#peopleList");
const refreshPeopleButton = document.querySelector("#refreshPeople");
const peopleNamesEl = document.querySelector("#peopleNames");
const speakerEditorEl = document.querySelector("#speakerEditor");

let authToken = localStorage.getItem("voiceMeetingToken") || "";
let currentUser = null;
let currentJobId = "";
let pollTimer = null;
let voiceprintPeople = [];

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
    document.querySelectorAll(".content").forEach((item) => item.classList.remove("active"));
    tab.classList.add("active");
    document.querySelector(`#${tab.dataset.target}`).classList.add("active");
  });
});

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = Object.fromEntries(new FormData(loginForm).entries());
  await authenticate("/api/auth/login", payload);
});

registerForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = Object.fromEntries(new FormData(registerForm).entries());
  await authenticate("/api/auth/register", payload);
});

logoutButton.addEventListener("click", async () => {
  try {
    await authedFetch("/api/auth/logout", { method: "POST" });
  } catch (_) {
    // Local cleanup still matters if the server session is already gone.
  }
  localStorage.removeItem("voiceMeetingToken");
  localStorage.removeItem("voiceMeetingLastJob");
  authToken = "";
  currentUser = null;
  stopPolling();
  renderAuth();
});

refreshJobsButton.addEventListener("click", () => loadJobs());
refreshPeopleButton.addEventListener("click", () => loadPeople());

personForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = Object.fromEntries(new FormData(personForm).entries());
  try {
    const response = await authedFetch("/api/voiceprints/people", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "添加失败");
    personForm.reset();
    await loadPeople();
  } catch (error) {
    setStatus(error.message);
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    setStatus("请先选择一个音频文件。");
    return;
  }

  const body = new FormData();
  body.append("file", file);
  setBusy(true);
  setStatus("正在上传音频。上传完成后可关闭页面，任务会在后台继续处理。");
  warningsEl.innerHTML = "";
  exportsEl.hidden = true;

  try {
    const response = await authedFetch("/api/jobs", { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "上传失败");
    }
    currentJobId = payload.job_id;
    localStorage.setItem("voiceMeetingLastJob", currentJobId);
    updateProgress(payload);
    history.pushState({}, "", `${BASE_PATH}/jobs/${currentJobId}`);
    await loadJobs();
    startPolling(currentJobId);
  } catch (error) {
    setStatus(error.message);
    setBusy(false);
  }
});

boot();

async function boot() {
  if (!authToken) {
    renderAuth();
    return;
  }
  try {
    const response = await authedFetch("/api/auth/me");
    if (!response.ok) {
      throw new Error("not authenticated");
    }
    currentUser = await response.json();
    renderApp();
    await loadPeople();
    await loadJobs();
    const jobFromUrl = jobIdFromPath();
    const lastJob = jobFromUrl || localStorage.getItem("voiceMeetingLastJob");
    if (lastJob) {
      selectJob(lastJob);
    }
  } catch (_) {
    localStorage.removeItem("voiceMeetingToken");
    authToken = "";
    renderAuth();
  }
}

async function authenticate(path, payload) {
  authStatus.textContent = "正在登录...";
  try {
    const response = await fetch(api(path), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || "认证失败");
    }
    authToken = result.token;
    currentUser = result.user;
    localStorage.setItem("voiceMeetingToken", authToken);
    authStatus.textContent = "";
    renderApp();
    await loadPeople();
    await loadJobs();
  } catch (error) {
    authStatus.textContent = error.message;
  }
}

function renderAuth() {
  authView.hidden = false;
  appView.hidden = true;
}

function renderApp() {
  authView.hidden = true;
  appView.hidden = false;
  currentUserEl.textContent = currentUser ? `${currentUser.username} (${currentUser.role})` : "-";
  setStatus("可以上传音频，或从历史任务中恢复进度。");
}

async function loadJobs() {
  const response = await authedFetch("/api/jobs");
  if (!response.ok) {
    return;
  }
  const jobs = await response.json();
  renderJobs(jobs);
  return jobs;
}

async function loadPeople() {
  const response = await authedFetch("/api/voiceprints/people");
  if (!response.ok) return;
  voiceprintPeople = await response.json();
  renderPeople();
}

function renderPeople() {
  peopleListEl.innerHTML = "";
  peopleNamesEl.innerHTML = "";
  voiceprintPeople.forEach((person) => {
    const option = document.createElement("option");
    option.value = person.name;
    peopleNamesEl.appendChild(option);

    const item = document.createElement("div");
    item.className = "person-item";
    item.innerHTML = `
      <div>
        <strong>${escapeHtml(person.name)}</strong>
        <small>${person.sample_count ? `${person.sample_count} 个样本` : "未上传样本"}</small>
      </div>
      <form class="sample-form">
        <input type="file" accept=".mp3,.wav,.m4a,.aac,.flac,.ogg,audio/*" />
        <button class="secondary small" type="submit">上传样本</button>
        <small class="sample-status">先选择 20-60 秒本人讲话音频</small>
      </form>
    `;
    const sampleForm = item.querySelector(".sample-form");
    const input = sampleForm.querySelector("input");
    const button = sampleForm.querySelector("button");
    const sampleStatus = sampleForm.querySelector(".sample-status");
    input.addEventListener("change", () => {
      if (input.files.length) {
        sampleStatus.textContent = input.files[0].name;
        button.textContent = "开始上传";
      }
    });
    sampleForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (!input.files.length) {
        sampleStatus.textContent = "请先选择音频文件";
        input.click();
        return;
      }
      const body = new FormData();
      body.append("file", input.files[0]);
      setStatus(`正在为 ${person.name} 提取声纹。`);
      sampleStatus.textContent = "上传并提取声纹中...";
      button.disabled = true;
      try {
        const response = await authedFetch(`/api/voiceprints/people/${person.id}/samples`, {
          method: "POST",
          body,
        });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.detail || "声纹样本上传失败。");
        }
        setStatus(`${person.name} 的声纹样本已保存。`);
        await loadPeople();
      } catch (error) {
        sampleStatus.textContent = error.message;
        setStatus(error.message);
      } finally {
        button.disabled = false;
      }
    });
    peopleListEl.appendChild(item);
  });
  if (!voiceprintPeople.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "还没有人员";
    peopleListEl.appendChild(empty);
  }
}

function renderJobs(jobs) {
  jobListEl.innerHTML = "";
  if (!jobs.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "暂无任务";
    jobListEl.appendChild(empty);
    return;
  }
  jobs.forEach((job) => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = `job-item ${job.id === currentJobId ? "active" : ""}`;
    item.innerHTML = `
      <strong>${escapeHtml(job.filename)}</strong>
      <span>${labelStatus(job.status)} · ${job.progress}%</span>
      <small>${escapeHtml(job.message || job.error || "")}</small>
    `;
    item.addEventListener("click", () => {
      history.pushState({}, "", `${BASE_PATH}/jobs/${job.id}`);
      selectJob(job.id);
    });
    jobListEl.appendChild(item);
  });
}

async function selectJob(jobId) {
  currentJobId = jobId;
  localStorage.setItem("voiceMeetingLastJob", currentJobId);
  await loadJob(jobId);
  startPolling(jobId);
  await loadJobs();
}

async function loadJob(jobId) {
  const response = await authedFetch(`/api/jobs/${jobId}`);
  const payload = await response.json();
  if (!response.ok) {
    setStatus(payload.detail || "无法读取任务。");
    return null;
  }
  updateProgress(payload);
  renderResult(payload);
  setBusy(payload.status === "queued" || payload.status === "running");
  return payload;
}

function startPolling(jobId) {
  stopPolling();
  pollTimer = window.setInterval(async () => {
    const payload = await loadJob(jobId);
    await loadJobs();
    if (!payload || ["succeeded", "failed"].includes(payload.status)) {
      stopPolling();
      setBusy(false);
    }
  }, 2500);
}

function stopPolling() {
  if (pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}

function renderResult(payload) {
  minutesEl.textContent = payload.meeting_minutes || "";
  transcriptEl.textContent = payload.transcript_text || "";
  renderSpeakerEditor(payload);
  metaEl.textContent = JSON.stringify(
    {
      job_id: payload.id,
      filename: payload.filename,
      status: payload.status,
      stage: payload.stage,
      progress: payload.progress,
      metadata: payload.metadata,
      error: payload.error,
    },
    null,
    2
  );
  warningsEl.innerHTML = "";
  exportsEl.hidden = payload.status !== "succeeded";
  if (payload.status === "succeeded") {
    docxExportEl.href = api(`/api/jobs/${payload.id}/exports/minutes.docx`);
    minutesExportEl.href = api(`/api/jobs/${payload.id}/exports/minutes.md`);
    transcriptExportEl.href = api(`/api/jobs/${payload.id}/exports/transcript.txt`);
  }
  (payload.warnings || []).forEach((warning) => {
    const item = document.createElement("div");
    item.className = "warning";
    item.textContent = warning;
    warningsEl.appendChild(item);
  });
}

function renderSpeakerEditor(payload) {
  speakerEditorEl.innerHTML = "";
  speakerEditorEl.hidden = payload.status !== "succeeded";
  if (payload.status !== "succeeded") return;

  const speakerIds = uniqueSpeakerIds(payload.transcript_segments || []);
  if (!speakerIds.length) {
    speakerEditorEl.hidden = true;
    return;
  }
  const labels = payload.metadata?.voiceprint?.speaker_labels || {};
  const scores = payload.metadata?.voiceprint?.speaker_scores || {};
  const title = document.createElement("div");
  title.className = "section-title speaker-title";
  title.innerHTML = "<h2>说话人命名</h2><span>自动声纹匹配后可人工校正</span>";
  speakerEditorEl.appendChild(title);

  const grid = document.createElement("div");
  grid.className = "speaker-grid";
  speakerIds.forEach((speakerId) => {
    const label = labels[speakerId]?.label || displaySpeakerName(payload.transcript_segments, speakerId);
    const confidence = labels[speakerId]?.confidence;
    const bestScore = scores[speakerId];
    const row = document.createElement("form");
    row.className = "speaker-row";
    const candidateHtml = confidence
      ? `<span class="score-chip">声纹 ${Number(confidence).toFixed(3)}</span>`
      : bestScore
        ? `<button class="candidate-button" type="button" data-label="${escapeHtml(bestScore.best_label)}">最高 ${escapeHtml(bestScore.best_label)} ${Number(bestScore.best_score).toFixed(3)}</button>`
        : `<span class="score-chip">手动/未识别</span>`;
    row.innerHTML = `
      <strong>${escapeHtml(speakerId)}</strong>
      <input name="label" list="peopleNames" value="${escapeHtml(label)}" />
      <button class="secondary small" type="submit">保存</button>
      <div class="speaker-score">${candidateHtml}</div>
    `;
    const candidateButton = row.querySelector(".candidate-button");
    if (candidateButton) {
      candidateButton.addEventListener("click", () => {
        row.querySelector("input").value = candidateButton.dataset.label || "";
        row.requestSubmit();
      });
    }
    row.addEventListener("submit", async (event) => {
      event.preventDefault();
      const value = row.querySelector("input").value.trim();
      if (!value) return;
      const saveButton = row.querySelector('button[type="submit"]');
      saveButton.disabled = true;
      saveButton.textContent = "保存中";
      const response = await authedFetch(`/api/jobs/${payload.id}/speaker-label`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ speaker: speakerId, label: value }),
      });
      const result = await response.json();
      if (!response.ok) {
        setStatus(result.detail || "说话人命名保存失败。");
        saveButton.disabled = false;
        saveButton.textContent = "保存";
        return;
      }
      setStatus("说话人命名已更新，导出 Word 会同步使用新名称。");
      renderResult(result);
      await loadJobs();
    });
    grid.appendChild(row);
  });
  speakerEditorEl.appendChild(grid);
}

function uniqueSpeakerIds(segments) {
  const ids = [];
  segments.forEach((segment) => {
    const id = segment.speaker_id || segment.speaker;
    if (id && !ids.includes(id)) ids.push(id);
  });
  return ids;
}

function displaySpeakerName(segments, speakerId) {
  const segment = segments.find((item) => (item.speaker_id || item.speaker) === speakerId);
  return segment?.speaker || speakerId;
}

function updateProgress(payload) {
  const progress = Number(payload.progress || 0);
  jobStageEl.textContent = stageLabel(payload.stage, payload.status);
  jobProgressEl.textContent = `${progress}%`;
  progressBarEl.style.width = `${Math.max(0, Math.min(progress, 100))}%`;
  if (payload.status === "failed") {
    setStatus(payload.error || "处理失败。");
  } else {
    setStatus(payload.message || "任务处理中。");
  }
}

function setBusy(isBusy) {
  submitButton.disabled = isBusy;
  submitButton.textContent = isBusy ? "处理中..." : "开始处理";
}

function setStatus(message) {
  statusEl.textContent = message;
}

function authedFetch(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (authToken) {
    headers.set("Authorization", `Bearer ${authToken}`);
  }
  return fetch(api(path), { ...options, headers });
}

function jobIdFromPath() {
  const match = window.location.pathname.match(/\/jobs\/([a-f0-9]{32})/);
  return match ? match[1] : "";
}

function stageLabel(stage, status) {
  if (status === "succeeded") return "完成";
  if (status === "failed") return "失败";
  const labels = {
    queued: "排队中",
    preparing: "准备中",
    converting: "音频转码中",
    asr: "ASR 转写中",
    diarization: "说话人整理中",
    voiceprint: "声纹匹配中",
    minutes: "纪要生成中",
    exporting: "生成 Word 中",
    done: "完成",
  };
  return labels[stage] || "处理中";
}

function labelStatus(status) {
  const labels = {
    queued: "排队中",
    running: "处理中",
    succeeded: "完成",
    failed: "失败",
  };
  return labels[status] || status;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
