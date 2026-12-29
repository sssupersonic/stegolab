"use strict";

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function prettyNumber(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "-";
  }
  return Number(value).toFixed(digits);
}

function asPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "-";
  }
  return `${(Number(value) * 100).toFixed(2)}%`;
}

async function fileToPayload(file) {
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("读取图片失败，请重新选择文件。"));
    reader.readAsDataURL(file);
  });
  return {
    image_base64: dataUrl,
    filename: file.name,
  };
}

async function requestJson(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: {
      "content-type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  const text = await response.text();
  let data = null;

  try {
    data = text ? JSON.parse(text) : {};
  } catch (_error) {
    data = { detail: text || "服务返回了非 JSON 内容。" };
  }

  if (!response.ok) {
    throw new Error(data.detail || data.error || data.message || `请求失败（${response.status}）。`);
  }
  return data;
}

function setPreview(file, imageEl, emptyEl) {
  if (!file) {
    imageEl.hidden = true;
    imageEl.removeAttribute("src");
    emptyEl.hidden = false;
    return;
  }

  const objectUrl = URL.createObjectURL(file);
  imageEl.onload = () => URL.revokeObjectURL(objectUrl);
  imageEl.src = objectUrl;
  imageEl.hidden = false;
  emptyEl.hidden = true;
}

function setFeedback(element, message, tone) {
  if (!message) {
    element.hidden = true;
    element.textContent = "";
    element.classList.remove("is-error");
    return;
  }
  element.hidden = false;
  element.textContent = message;
  element.classList.toggle("is-error", tone === "error");
}

function renderProbabilityMap(probabilityMap) {
  const entries = Object.entries(probabilityMap || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
  if (!entries.length) {
    return "";
  }

  const rows = entries
    .map(([label, score]) => {
      const width = Math.max(0, Math.min(100, Number(score) * 100));
      return `
        <div class="probability-row">
          <strong>${escapeHtml(label)}</strong>
          <div class="probability-bar"><span style="width:${width}%"></span></div>
          <span>${asPercent(score)}</span>
        </div>
      `;
    })
    .join("");

  return `<div class="probability-list">${rows}</div>`;
}

function renderAnalyzeResult(result) {
  return `
    <h3>分析结果</h3>
    <div class="metric-grid">
      <div class="metric-item"><span class="metric-label">预测标签</span><span class="metric-value">${escapeHtml(result.predicted_label)}</span></div>
      <div class="metric-item"><span class="metric-label">预测置信度</span><span class="metric-value">${asPercent(result.confidence)}</span></div>
      <div class="metric-item"><span class="metric-label">Presence score</span><span class="metric-value">${prettyNumber(result.presence_score)}</span></div>
      <div class="metric-item"><span class="metric-label">Family score</span><span class="metric-value">${prettyNumber(result.family_score)}</span></div>
      <div class="metric-item"><span class="metric-label">Algorithm confidence</span><span class="metric-value">${prettyNumber(result.algorithm_confidence)}</span></div>
      <div class="metric-item"><span class="metric-label">Joint confidence</span><span class="metric-value">${prettyNumber(result.joint_confidence)}</span></div>
      <div class="metric-item"><span class="metric-label">允许提取</span><span class="metric-value">${result.can_attempt_extract ? "是" : "否"}</span></div>
      <div class="metric-item"><span class="metric-label">拒识原因</span><span class="metric-value">${escapeHtml(result.gate_reason || "none")}</span></div>
    </div>
    ${renderProbabilityMap(result.probability_map)}
  `;
}

function renderExtractResult(result) {
  const content = result.payload_valid
    ? escapeHtml(result.extracted_text || "(empty)")
    : "协议校验未通过，本次不展示正文。";

  return `
    <h3>提取结果</h3>
    <div class="metric-grid">
      <div class="metric-item"><span class="metric-label">预测标签</span><span class="metric-value">${escapeHtml(result.predicted_label)}</span></div>
      <div class="metric-item"><span class="metric-label">预测置信度</span><span class="metric-value">${asPercent(result.confidence)}</span></div>
      <div class="metric-item"><span class="metric-label">有效载荷</span><span class="metric-value">${result.payload_valid ? "有效" : "无效"}</span></div>
      <div class="metric-item"><span class="metric-label">校验算法</span><span class="metric-value">${escapeHtml(result.validated_algorithm || "-")}</span></div>
      <div class="metric-item"><span class="metric-label">校验来源</span><span class="metric-value">${escapeHtml(result.validation_source || "-")}</span></div>
      <div class="metric-item"><span class="metric-label">提取字节数</span><span class="metric-value">${escapeHtml(result.extracted_bytes)}</span></div>
      <div class="metric-item"><span class="metric-label">允许提取</span><span class="metric-value">${result.can_attempt_extract ? "是" : "否"}</span></div>
      <div class="metric-item"><span class="metric-label">拒识原因</span><span class="metric-value">${escapeHtml(result.gate_reason || "none")}</span></div>
    </div>
    <div class="text-output">${content}</div>
    <div class="text-output">错误信息: ${escapeHtml(result.error || "none")}</div>
    <div class="text-output">Hex preview: ${escapeHtml(result.hex_preview || "none")}</div>
    ${renderProbabilityMap(result.probability_map)}
  `;
}

function renderWarnings(warnings) {
  if (!warnings || !warnings.length) {
    return "";
  }
  return `
    <div class="text-output">
      ${warnings.map((item) => `- ${escapeHtml(item)}`).join("<br />")}
    </div>
  `;
}

function renderEmbedResult(result) {
  const dataUrl = `data:${result.stego_mime_type};base64,${result.stego_image_base64}`;

  return `
    <h3>嵌入结果</h3>
    <div class="metric-grid">
      <div class="metric-item"><span class="metric-label">算法</span><span class="metric-value">${escapeHtml(result.algorithm)}</span></div>
      <div class="metric-item"><span class="metric-label">payload bytes</span><span class="metric-value">${escapeHtml(result.payload_bytes)}</span></div>
      <div class="metric-item"><span class="metric-label">stored payload bytes</span><span class="metric-value">${escapeHtml(result.stored_payload_bytes)}</span></div>
      <div class="metric-item"><span class="metric-label">capacity bytes</span><span class="metric-value">${escapeHtml(result.capacity_bytes)}</span></div>
      <div class="metric-item"><span class="metric-label">message capacity</span><span class="metric-value">${escapeHtml(result.message_capacity_bytes)}</span></div>
      <div class="metric-item"><span class="metric-label">PSNR</span><span class="metric-value">${prettyNumber(result.psnr, 3)}</span></div>
      <div class="metric-item"><span class="metric-label">SSIM</span><span class="metric-value">${prettyNumber(result.ssim, 4)}</span></div>
      <div class="metric-item"><span class="metric-label">quantization</span><span class="metric-value">${escapeHtml(result.quantization_step ?? "-")}</span></div>
      <div class="metric-item"><span class="metric-label">repetition</span><span class="metric-value">${escapeHtml(result.repetition ?? "-")}</span></div>
    </div>
    <div class="text-output">嵌入后回读文本: ${escapeHtml(result.recovered_text || "")}</div>
    ${renderWarnings(result.warnings)}
    <div class="image-output">
      <img src="${dataUrl}" alt="Stego output preview" />
      <div class="form-actions">
        <a class="secondary-link" download="${escapeHtml(result.stego_filename)}" href="${dataUrl}">下载结果 PNG</a>
      </div>
    </div>
  `;
}

function setActiveTab(targetId) {
  document.querySelectorAll(".tab-button").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.tabTarget === targetId);
  });
  document.querySelectorAll("[data-tab-panel]").forEach((panel) => {
    panel.classList.toggle("is-active", panel.id === targetId);
  });
}

async function refreshHealth() {
  const pill = $("health-pill");
  const detail = $("health-detail");
  pill.textContent = "正在检查";
  pill.className = "status-pill status-pending";
  detail.textContent = "等待服务响应。";

  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `Health check failed (${response.status})`);
    }
    pill.textContent = "在线";
    pill.className = "status-pill status-online";
    detail.textContent = `模型已加载，presence threshold ${prettyNumber(data.presence_threshold, 2)}，family threshold ${prettyNumber(data.family_threshold, 2)}。`;
  } catch (error) {
    pill.textContent = "离线";
    pill.className = "status-pill status-offline";
    detail.textContent = error.message;
  }
}

async function handleAnalyze(event) {
  event.preventDefault();
  const file = $("analyze-file").files[0];
  const resultEl = $("analyze-result");
  if (!file) {
    setFeedback($("analyze-feedback"), "请先选择一张图片。", "error");
    resultEl.hidden = true;
    return;
  }

  setFeedback($("analyze-feedback"), "正在分析，请稍候...", "info");
  resultEl.hidden = true;

  try {
    const payload = await fileToPayload(file);
    const result = await requestJson("/api/analyze", payload);
    setFeedback($("analyze-feedback"), "", "info");
    resultEl.innerHTML = renderAnalyzeResult(result);
    resultEl.hidden = false;
  } catch (error) {
    setFeedback($("analyze-feedback"), error.message, "error");
    resultEl.hidden = true;
  }
}

async function handleExtract(event) {
  event.preventDefault();
  const file = $("extract-file").files[0];
  const resultEl = $("extract-result");
  if (!file) {
    setFeedback($("extract-feedback"), "请先选择一张图片。", "error");
    resultEl.hidden = true;
    return;
  }

  setFeedback($("extract-feedback"), "正在提取，请稍候...", "info");
  resultEl.hidden = true;

  try {
    const payload = await fileToPayload(file);
    const result = await requestJson("/api/extract", payload);
    setFeedback($("extract-feedback"), "", "info");
    resultEl.innerHTML = renderExtractResult(result);
    resultEl.hidden = false;
  } catch (error) {
    setFeedback($("extract-feedback"), error.message, "error");
    resultEl.hidden = true;
  }
}

async function handleEmbed(event) {
  event.preventDefault();
  const file = $("embed-file").files[0];
  const message = $("embed-message").value.trim();
  const resultEl = $("embed-result");
  if (!file) {
    setFeedback($("embed-feedback"), "请先选择一张原图。", "error");
    resultEl.hidden = true;
    return;
  }
  if (!message) {
    setFeedback($("embed-feedback"), "请输入要嵌入的文本。", "error");
    resultEl.hidden = true;
    return;
  }

  setFeedback($("embed-feedback"), "正在嵌入，请稍候...", "info");
  resultEl.hidden = true;

  try {
    const payload = await fileToPayload(file);
    payload.algorithm = $("embed-algorithm").value;
    payload.message = message;
    payload.quantization_step = Number($("embed-quantization").value || 40);
    payload.repetition = Number($("embed-repetition").value || 7);
    const result = await requestJson("/api/embed", payload);
    setFeedback($("embed-feedback"), "", "info");
    resultEl.innerHTML = renderEmbedResult(result);
    resultEl.hidden = false;
  } catch (error) {
    setFeedback($("embed-feedback"), error.message, "error");
    resultEl.hidden = true;
  }
}

function attachPreview(inputId, imageId, emptyId) {
  const input = $(inputId);
  input.addEventListener("change", () => {
    setPreview(input.files[0], $(imageId), $(emptyId));
  });
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".tab-button").forEach((button) => {
    button.addEventListener("click", () => setActiveTab(button.dataset.tabTarget));
  });

  attachPreview("analyze-file", "analyze-preview", "analyze-empty");
  attachPreview("extract-file", "extract-preview", "extract-empty");
  attachPreview("embed-file", "embed-preview", "embed-empty");

  $("analyze-form").addEventListener("submit", handleAnalyze);
  $("extract-form").addEventListener("submit", handleExtract);
  $("embed-form").addEventListener("submit", handleEmbed);

  refreshHealth();
});
