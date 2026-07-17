const $ = (selector) => document.querySelector(selector);
let fileId = "";
let knowledgeId = "";
let conversationId = "";

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(error.detail || "请求失败");
  }
  return response.json();
}

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

async function newConversation() {
  const conversation = await api("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: `研究对话 ${new Date().toLocaleDateString()}` }),
  });
  conversationId = conversation.id;
  $("#messages").innerHTML = "";
  await loadConversations();
}

async function loadConversations() {
  const list = await api("/api/conversations");
  $("#conversations").innerHTML = list.map((item) => `<button data-id="${item.id}">${escapeHtml(item.title)}</button>`).join("");
  document.querySelectorAll(".history button").forEach((button) => { button.onclick = () => openConversation(button.dataset.id); });
}

async function loadKnowledge() {
  const list = await api("/api/knowledge");
  const ready = list.filter((item) => item.status === "ready");
  $("#knowledgeSelect").innerHTML = '<option value="">不使用知识库</option>' + ready.map((item) => `<option value="${item.id}">${escapeHtml(item.filename)} · ${item.chunk_count} 个片段</option>`).join("");
  if (ready.some((item) => item.id === knowledgeId)) $("#knowledgeSelect").value = knowledgeId;
}

async function openConversation(id) {
  conversationId = id;
  const conversation = await api(`/api/conversations/${id}`);
  $("#messages").innerHTML = "";
  conversation.messages.forEach((message) => addMessage(message.role, message.content, message.metadata));
}

function escapeHtml(value) {
  const element = document.createElement("div");
  element.textContent = value ?? "";
  return element.innerHTML;
}

function addMessage(role, text, metadata = {}) {
  const box = document.createElement("div");
  box.className = `message ${role}`;
  box.textContent = text;
  if (role === "assistant") {
    const details = [];
    if (metadata.route) details.push(`LangGraph 路由：${metadata.route}`);
    (metadata.tool_trace || []).forEach((trace) => details.push(`工具：${trace.tool}`));
    if (metadata.sources?.length) details.push(`引用：${metadata.sources.map((source) => source.filename).join("、")}`);
    if (details.length) {
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = details.join(" · ");
      box.appendChild(meta);
    }
    (metadata.charts || []).forEach((path) => {
      const image = document.createElement("img");
      image.className = "chart";
      image.src = `/${path.replaceAll("\\", "/").replace(/^\//, "")}`;
      box.appendChild(image);
    });
    if (metadata.report_path) {
      const link = document.createElement("a");
      link.className = "report";
      link.target = "_blank";
      link.href = `/${metadata.report_path.replaceAll("\\", "/").replace(/^\//, "")}`;
      link.textContent = "查看 Markdown 分析报告 ↗";
      box.appendChild(link);
    }
  }
  $("#messages").appendChild(box);
  $("#messages").scrollTop = $("#messages").scrollHeight;
  return box;
}

async function pollKnowledge(id, target) {
  for (let attempt = 0; attempt < 180; attempt += 1) {
    const item = await api(`/api/knowledge/${id}`);
    if (item.status === "ready") return item;
    if (item.status === "failed") throw new Error("文档索引失败，请检查文件内容或后端日志");
    target.textContent = `正在建立向量索引… ${attempt + 1}s`;
    await wait(1000);
  }
  throw new Error("索引超时，请稍后从知识库列表检查状态");
}

async function upload(input, type) {
  if (!input.files[0]) return;
  const target = type === "csv" ? $("#csvName") : $("#kbName");
  target.textContent = type === "csv" ? "正在读取 CSV…" : "正在上传文档…";
  const data = new FormData();
  data.append("file", input.files[0]);
  try {
    const result = await api(type === "csv" ? "/api/upload" : "/api/knowledge", { method: "POST", body: data });
    if (type === "csv") {
      fileId = result.file_id;
      target.textContent = `✓ ${result.filename} · ${result.preview.row_count} 行`;
    } else {
      const indexed = await pollKnowledge(result.knowledge_id, target);
      knowledgeId = indexed.id;
      target.textContent = `✓ ${indexed.filename} · ${indexed.chunk_count} 个片段`;
      await loadKnowledge();
      $("#knowledgeSelect").value = knowledgeId;
    }
    updateContext();
  } catch (error) {
    target.textContent = `上传失败：${error.message}`;
    input.value = "";
  }
}

function updateContext() {
  const state = [];
  if (fileId) state.push("✓ CSV 数据已就绪");
  if (knowledgeId) state.push("✓ RAG 知识库已就绪");
  $("#contextBar").textContent = state.join(" · ") || "尚未选择数据源";
}

async function streamChat(payload, onEvent) {
  const response = await fetch("/api/chat/stream", { method: "POST", headers: { "Content-Type": "application/json", Accept: "text/event-stream" }, body: JSON.stringify(payload) });
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || response.statusText);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop();
    for (const block of blocks) {
      const event = block.match(/^event: (.+)$/m)?.[1];
      const dataLine = block.match(/^data: (.+)$/m)?.[1];
      if (event && dataLine) onEvent(event, JSON.parse(dataLine));
    }
    if (done) break;
  }
}

$("#chatForm").onsubmit = async (event) => {
  event.preventDefault();
  const question = $("#question").value.trim();
  if (!question) return;
  if (!fileId && !knowledgeId) return alert("请先上传 CSV 或选择知识库");
  if (!conversationId) await newConversation();
  addMessage("user", question);
  $("#question").value = "";
  $("#send").disabled = true;
  const progress = addMessage("assistant", "正在启动 LangGraph 工作流…");
  try {
    await streamChat({ question, file_id: fileId, knowledge_id: knowledgeId || null, conversation_id: conversationId }, (name, data) => {
      if (name === "route") progress.textContent = `已选择 ${data.route.toUpperCase()} 路径…`;
      if (name === "tool") progress.textContent = `正在执行工具：${data.tool}…`;
      if (name === "retrieval") progress.textContent = `已检索 ${data.source_count} 条相关证据，正在生成回答…`;
      if (name === "error") throw new Error(data.detail);
      if (name === "result") { progress.remove(); addMessage("assistant", data.answer, data); }
    });
    await loadConversations();
  } catch (error) {
    progress.textContent = `请求失败：${error.message}`;
  } finally {
    $("#send").disabled = false;
  }
};

$("#csvFile").onchange = (event) => upload(event.target, "csv");
$("#kbFile").onchange = (event) => upload(event.target, "kb");
$("#knowledgeSelect").onchange = (event) => { knowledgeId = event.target.value; updateContext(); };
$("#newChat").onclick = newConversation;
document.querySelectorAll(".chips button").forEach((button) => { button.onclick = () => { $("#question").value = button.textContent; $("#question").focus(); }; });
Promise.all([loadConversations(), loadKnowledge()]).catch(console.error);
