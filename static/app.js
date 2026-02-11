// Frontend controller: import docs, manage KB, persist chat history, and run chat workflow.

const chatBox = document.getElementById("chat-box");
const msgTemplate = document.getElementById("msg-template");
const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const urlForm = document.getElementById("url-form");
const urlInput = document.getElementById("url-input");
const urlTitleInput = document.getElementById("url-title-input");
const statusBox = document.getElementById("import-status");
const healthBadge = document.getElementById("health-badge");
const retrievalBadge = document.getElementById("retrieval-badge");
const docList = document.getElementById("doc-list");
const refreshBtn = document.getElementById("refresh-docs");
const historyList = document.getElementById("history-list");
const refreshHistoryBtn = document.getElementById("refresh-history");
const ingestSessionBtn = document.getElementById("ingest-session");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const modelSelect = document.getElementById("model-select");
const retrievalModeSelect = document.getElementById("retrieval-mode-select");
const topkSelect = document.getElementById("topk-select");
const sendBtn = document.getElementById("send-btn");
const sourcesList = document.getElementById("sources-list");

const ASSISTANT_ROLE = "ASSISTANT";
const SESSION_KEY = "acho_session_id";
const DEFAULT_GREETING =
  "你好，我已接入离线索引和在线会话链路。你可以切换 Hybrid / Offline / Online 模式提问。";

let healthInfo = null;
let currentSessionId = localStorage.getItem(SESSION_KEY) || "";
const modelMetaById = new Map();

function setStatus(text) {
  statusBox.textContent = text;
}

function saveSessionId(sessionId) {
  currentSessionId = sessionId || "";
  if (currentSessionId) {
    localStorage.setItem(SESSION_KEY, currentSessionId);
  } else {
    localStorage.removeItem(SESSION_KEY);
  }
  syncIngestButtonState();
}

function syncIngestButtonState() {
  ingestSessionBtn.disabled = !currentSessionId;
}

function formatTime(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString();
}

function shortText(text, maxLen = 58) {
  const value = String(text || "").trim();
  if (value.length <= maxLen) return value;
  return `${value.slice(0, maxLen)}...`;
}

function renderRetrievalBadge(retrieval = null) {
  if (!retrieval || !retrieval.engine) {
    retrievalBadge.textContent = "检索: -";
    return;
  }

  const mode = retrieval.mode || "hybrid";
  const queryCount = Array.isArray(retrieval.queries) ? retrieval.queries.length : 0;
  const offlineCount = retrieval.offline_status ? retrieval.offline_status.offline_chunk_count : "-";

  retrievalBadge.textContent = `检索 ${mode} | 扩展 ${queryCount} | 离线 ${offlineCount}`;
}

function appendMessage(role, text, roleLabel = null) {
  const node = msgTemplate.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  node.querySelector(".role").textContent = roleLabel || (role === "user" ? "YOU" : ASSISTANT_ROLE);
  node.querySelector(".text").textContent = text;
  chatBox.appendChild(node);
  chatBox.scrollTop = chatBox.scrollHeight;
  return node;
}

function clearMessages() {
  chatBox.innerHTML = "";
}

function resolveAssistantLabel(modelId) {
  if (!modelId) return ASSISTANT_ROLE;
  const modelMeta = modelMetaById.get(modelId);
  if (!modelMeta) return ASSISTANT_ROLE;
  return `${ASSISTANT_ROLE} · ${modelMeta.label}`;
}

function renderChatMessages(messages) {
  clearMessages();
  if (!messages || messages.length === 0) {
    appendMessage("assistant", DEFAULT_GREETING, ASSISTANT_ROLE);
    return;
  }

  messages.forEach((message) => {
    const role = String(message.role || "").toLowerCase() === "user" ? "user" : "assistant";
    const content = String(message.content || "").trim();
    if (!content) return;

    const roleLabel = role === "assistant" ? resolveAssistantLabel(message.model_id) : "YOU";
    appendMessage(role, content, roleLabel);
  });
}

function renderSources(items) {
  sourcesList.innerHTML = "";
  if (!items || items.length === 0) {
    const li = document.createElement("li");
    li.className = "source-item";
    li.textContent = "本次未检索到可引用片段。";
    sourcesList.appendChild(li);
    return;
  }

  items.forEach((item) => {
    const li = document.createElement("li");
    li.className = "source-item";

    const title = document.createElement("div");
    title.className = "source-title";
    title.textContent = `[${item.index}] ${item.title}`;

    const meta = document.createElement("div");
    meta.className = "source-snippet";
    meta.textContent = `${item.source_type}: ${item.source}`;

    const snippet = document.createElement("div");
    snippet.className = "source-snippet";
    snippet.textContent = item.snippet;

    li.appendChild(title);
    li.appendChild(meta);
    li.appendChild(snippet);
    sourcesList.appendChild(li);
  });
}

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `请求失败: ${response.status}`;
    try {
      const body = await response.json();
      if (body && body.detail) {
        message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // Ignore parse errors and keep status text fallback.
    }
    throw new Error(message);
  }
  return response.json();
}

function renderHealthBadge() {
  if (!healthInfo) {
    healthBadge.textContent = "连接中...";
    return;
  }

  const defaultMeta = modelMetaById.get(healthInfo.default_model_id);
  const activeMeta = modelMetaById.get(modelSelect.value);

  const defaultLabel = defaultMeta ? defaultMeta.label : healthInfo.default_model_id || "unknown";
  const activeLabel = activeMeta ? activeMeta.label : defaultLabel;

  const offlineChunkCount = healthInfo.retrieval ? healthInfo.retrieval.offline_chunk_count : "-";
  healthBadge.textContent = `模型 ${activeLabel} | 默认 ${defaultLabel} | 离线 ${offlineChunkCount}`;
}

function autoResizeInput() {
  questionInput.style.height = "auto";
  const nextHeight = Math.min(questionInput.scrollHeight, 220);
  questionInput.style.height = `${nextHeight}px`;
}

async function loadHealth() {
  try {
    healthInfo = await fetchJSON("/api/health");
    renderHealthBadge();
  } catch (err) {
    healthBadge.textContent = `连接异常: ${err.message}`;
  }
}

async function loadModels() {
  try {
    const data = await fetchJSON("/api/models");
    const items = data.items || [];

    modelMetaById.clear();
    modelSelect.innerHTML = "";

    items.forEach((item) => {
      modelMetaById.set(item.id, item);
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = item.configured ? item.label : `${item.label} (未配置)`;
      modelSelect.appendChild(option);
    });

    const defaultModelId = data.default_model_id;
    if (defaultModelId && modelMetaById.has(defaultModelId)) {
      modelSelect.value = defaultModelId;
    }

    renderHealthBadge();
  } catch (err) {
    modelSelect.innerHTML = "";
    const option = document.createElement("option");
    option.value = "retrieval-only";
    option.textContent = `加载模型失败: ${err.message}`;
    modelSelect.appendChild(option);
    healthBadge.textContent = `模型加载异常: ${err.message}`;
  }
}

function createDocItem(doc) {
  const li = document.createElement("li");
  li.className = "doc-item";

  const title = document.createElement("div");
  title.className = "doc-title";
  title.textContent = doc.title;

  const meta = document.createElement("div");
  meta.className = "doc-meta";
  meta.textContent = `${doc.source_type} | chunks: ${doc.chunk_count} | ${formatTime(doc.created_at)}`;

  const source = document.createElement("div");
  source.className = "doc-meta";
  source.textContent = doc.source;

  const actions = document.createElement("div");
  actions.className = "doc-actions";

  const delBtn = document.createElement("button");
  delBtn.type = "button";
  delBtn.textContent = "删除";
  delBtn.dataset.docId = String(doc.id);

  actions.appendChild(delBtn);
  li.appendChild(title);
  li.appendChild(meta);
  li.appendChild(source);
  li.appendChild(actions);
  return li;
}

async function loadDocuments() {
  docList.innerHTML = "";
  try {
    const data = await fetchJSON("/api/documents");
    const docs = data.items || [];
    if (docs.length === 0) {
      const li = document.createElement("li");
      li.className = "doc-item";
      li.textContent = "还没有文档，先导入一个吧。";
      docList.appendChild(li);
      return;
    }

    docs.forEach((doc) => {
      docList.appendChild(createDocItem(doc));
    });
  } catch (err) {
    const li = document.createElement("li");
    li.className = "doc-item";
    li.textContent = `加载失败: ${err.message}`;
    docList.appendChild(li);
  }
}

async function deleteDocument(docId) {
  const data = await fetchJSON(`/api/documents/${docId}`, { method: "DELETE" });
  if (data && data.retrieval) {
    renderRetrievalBadge({
      mode: retrievalModeSelect.value,
      engine: "rebuild-after-delete",
      offline_status: data.retrieval,
      queries: [],
    });
    if (healthInfo) {
      healthInfo.retrieval = data.retrieval;
      renderHealthBadge();
    }
  }
  await loadDocuments();
}

function createHistoryItem(session) {
  const li = document.createElement("li");
  li.className = "history-item";
  li.dataset.sessionId = session.session_id;
  li.dataset.sessionTitle = session.title || "";

  const title = document.createElement("div");
  title.className = "history-title";
  title.textContent = session.title || `会话 ${session.session_id.slice(0, 8)}`;

  const meta = document.createElement("div");
  meta.className = "history-meta";
  meta.textContent = `${session.message_count || 0} 条 | 更新 ${formatTime(session.updated_at)}`;

  const preview = document.createElement("div");
  preview.className = "history-preview";
  preview.textContent = shortText(session.last_preview || "暂无内容");

  li.appendChild(title);
  li.appendChild(meta);
  li.appendChild(preview);
  return li;
}

function markActiveHistoryItem() {
  const items = historyList.querySelectorAll(".history-item");
  items.forEach((item) => {
    const isActive = item.dataset.sessionId === currentSessionId;
    item.classList.toggle("active", isActive);
  });
}

async function loadHistorySessions() {
  historyList.innerHTML = "";
  try {
    const data = await fetchJSON("/api/history/sessions?limit=40");
    const sessions = data.items || [];

    if (sessions.length === 0) {
      const li = document.createElement("li");
      li.className = "history-item";
      li.textContent = "还没有聊天记录。";
      historyList.appendChild(li);
      markActiveHistoryItem();
      return;
    }

    sessions.forEach((session) => {
      historyList.appendChild(createHistoryItem(session));
    });
    markActiveHistoryItem();
  } catch (err) {
    const li = document.createElement("li");
    li.className = "history-item";
    li.textContent = `加载聊天记录失败: ${err.message}`;
    historyList.appendChild(li);
  }
}

async function loadSessionMessages(sessionId) {
  if (!sessionId) return;
  const data = await fetchJSON(`/api/history/sessions/${sessionId}?limit=300`);
  const messages = data.messages || [];
  saveSessionId(sessionId);
  renderChatMessages(messages);
  markActiveHistoryItem();
  setStatus(`已加载会话 ${sessionId}，消息 ${data.message_count || messages.length} 条。`);
}

async function ingestCurrentSession() {
  if (!currentSessionId) {
    setStatus("当前没有可入库的会话，请先发起聊天。");
    return;
  }

  ingestSessionBtn.disabled = true;
  try {
    const activeItem = historyList.querySelector(".history-item.active");
    const baseTitle = activeItem && activeItem.dataset.sessionTitle ? activeItem.dataset.sessionTitle : "";
    const title = baseTitle && baseTitle !== "新会话" ? baseTitle : `会话记录-${currentSessionId}`;

    const data = await fetchJSON(`/api/history/sessions/${currentSessionId}/ingest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    });

    renderRetrievalBadge({
      mode: "offline",
      engine: "rebuild-after-ingest",
      offline_status: data.retrieval,
      queries: [],
    });

    if (healthInfo) {
      healthInfo.retrieval = data.retrieval;
      renderHealthBadge();
    }

    setStatus(`会话已入库: 文档#${data.document_id}，切块 ${data.chunk_count}。`);
    await Promise.all([loadDocuments(), loadHistorySessions()]);
  } catch (err) {
    setStatus(`会话入库失败: ${err.message}`);
  } finally {
    syncIngestButtonState();
  }
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const files = Array.from(fileInput.files || []);
  if (files.length === 0) {
    setStatus("请先选择至少一个文件。");
    return;
  }

  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));

  setStatus("正在导入文件...");

  try {
    const data = await fetchJSON("/api/import/files", {
      method: "POST",
      body: formData,
    });

    const importedCount = data.imported ? data.imported.length : 0;
    const failedCount = data.failed ? data.failed.length : 0;
    setStatus(`导入完成: 成功 ${importedCount} 个, 失败 ${failedCount} 个。`);

    if (data.retrieval && healthInfo) {
      healthInfo.retrieval = data.retrieval;
      renderHealthBadge();
    }

    fileInput.value = "";
    await loadDocuments();
  } catch (err) {
    setStatus(`导入失败: ${err.message}`);
  }
});

urlForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const url = urlInput.value.trim();
  const title = urlTitleInput.value.trim();
  if (!url) {
    setStatus("请填写 URL。");
    return;
  }

  setStatus("正在抓取并导入网页...");

  try {
    const data = await fetchJSON("/api/import/url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, title: title || null }),
    });

    setStatus("网页导入成功。");

    if (data.retrieval && healthInfo) {
      healthInfo.retrieval = data.retrieval;
      renderHealthBadge();
    }

    urlInput.value = "";
    urlTitleInput.value = "";
    await loadDocuments();
  } catch (err) {
    setStatus(`URL 导入失败: ${err.message}`);
  }
});

docList.addEventListener("click", async (event) => {
  const target = event.target;
  if (!(target instanceof HTMLButtonElement)) {
    return;
  }

  const docId = target.dataset.docId;
  if (!docId) {
    return;
  }

  target.disabled = true;
  try {
    await deleteDocument(docId);
    setStatus(`文档 ${docId} 已删除。`);
  } catch (err) {
    setStatus(`删除失败: ${err.message}`);
  } finally {
    target.disabled = false;
  }
});

refreshBtn.addEventListener("click", async () => {
  refreshBtn.disabled = true;
  try {
    await loadDocuments();
  } finally {
    refreshBtn.disabled = false;
  }
});

refreshHistoryBtn.addEventListener("click", async () => {
  refreshHistoryBtn.disabled = true;
  try {
    await loadHistorySessions();
  } finally {
    refreshHistoryBtn.disabled = false;
  }
});

historyList.addEventListener("click", async (event) => {
  if (!(event.target instanceof Element)) {
    return;
  }
  const item = event.target.closest(".history-item");
  if (!(item instanceof HTMLElement)) {
    return;
  }

  const sessionId = item.dataset.sessionId;
  if (!sessionId) {
    return;
  }

  try {
    await loadSessionMessages(sessionId);
    renderSources([]);
  } catch (err) {
    setStatus(`加载会话失败: ${err.message}`);
  }
});

ingestSessionBtn.addEventListener("click", async () => {
  await ingestCurrentSession();
});

modelSelect.addEventListener("change", () => {
  renderHealthBadge();
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

questionInput.addEventListener("input", autoResizeInput);

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const question = questionInput.value.trim();
  if (!question) {
    return;
  }

  const topk = Number(topkSelect.value || "5");
  const modelId = modelSelect.value || null;
  const retrievalMode = retrievalModeSelect.value || "hybrid";
  const selectedModel = modelMetaById.get(modelId);
  const assistantRoleLabel = selectedModel ? `${ASSISTANT_ROLE} · ${selectedModel.label}` : ASSISTANT_ROLE;

  appendMessage("user", question);
  questionInput.value = "";
  autoResizeInput();

  sendBtn.disabled = true;
  const pendingMsg = appendMessage("assistant", "思考中...", assistantRoleLabel);

  try {
    const data = await fetchJSON("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: topk,
        model_id: modelId,
        session_id: currentSessionId || null,
        retrieval_mode: retrievalMode,
      }),
    });

    if (data.session_id) {
      saveSessionId(data.session_id);
    }

    const usedLabel = data.model && data.model.label ? data.model.label : selectedModel ? selectedModel.label : "未知模型";
    pendingMsg.querySelector(".role").textContent = `${ASSISTANT_ROLE} · ${usedLabel}`;
    pendingMsg.querySelector(".text").textContent = data.answer || "无回答";

    renderRetrievalBadge(data.retrieval || null);
    renderSources(data.sources || []);

    if (data.retrieval && data.retrieval.offline_status && healthInfo) {
      healthInfo.retrieval = data.retrieval.offline_status;
      renderHealthBadge();
    }

    await loadHistorySessions();
  } catch (err) {
    pendingMsg.querySelector(".text").textContent = `请求失败: ${err.message}`;
    renderSources([]);
  } finally {
    sendBtn.disabled = false;
  }
});

async function bootstrap() {
  renderRetrievalBadge(null);
  syncIngestButtonState();
  autoResizeInput();

  await Promise.all([loadHealth(), loadModels(), loadDocuments(), loadHistorySessions()]);

  if (currentSessionId) {
    try {
      await loadSessionMessages(currentSessionId);
      return;
    } catch (err) {
      saveSessionId("");
      setStatus(`恢复上次会话失败: ${err.message}`);
    }
  }

  renderChatMessages([]);
}

bootstrap();
