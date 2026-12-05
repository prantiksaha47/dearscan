const state = {
  files: [],
  activeFileIdx: -1,
  blocks: [],
  selectedBlockIdx: -1,
  showBoxes: true,
  sellers: [],
  overview: null,
  selectedSellerCode: "",
};

const el = (id) => document.getElementById(id);

function showToast(msg) {
  const t = el("toast");
  t.textContent = msg;
  t.style.display = "none";
  void t.offsetWidth;
  t.style.display = "block";
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    t.style.display = "none";
  }, 2800);
}

function pulseKpi(id, text) {
  const node = el(id);
  if (node.textContent !== String(text)) {
    node.textContent = text;
    node.classList.remove("kpi-pop");
    void node.offsetWidth;
    node.classList.add("kpi-pop");
  }
}

function activeDrawDate() {
  return el("activeDateInput").value.trim() || "01-12-2026";
}

function weekdayFromDateStr(dStr) {
  const m = /^(\d{1,2})[-./](\d{1,2})[-./](\d{4})$/.exec((dStr || "").trim());
  if (!m) return "Sunday";
  const dt = new Date(Number(m[3]), Number(m[2]) - 1, Number(m[1]));
  if (Number.isNaN(dt.getTime())) return "Sunday";
  return dt.toLocaleDateString("en-US", { weekday: "long" });
}

function activeDayName() {
  return el("dayNameInput").value.trim() || weekdayFromDateStr(activeDrawDate());
}

function syncExportLabels() {
  const dn = activeDayName();
  el("topExportXlsxBtn").textContent = `Export ${dn}.xlsx`;
  el("exportDespatchXlsxBtn").textContent = `Export ${dn}.xlsx`;
}

const DEFAULT_GEMINI_MODELS = [
  "gemini-3.8-flash",
  "gemini-3.5-flash",
  "gemini-3-flash-preview",
  "gemini-3-pro-preview",
  "gemini-2.5-flash",
  "gemini-2.5-pro",
  "gemini-2.0-flash",
];
const OPENAI_MODELS = ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"];
const OPENROUTER_MODELS = [
  "google/gemini-2.5-flash",
  "qwen/qwen2.5-vl-72b-instruct:free",
  "openai/gpt-4o-mini",
];
const GROQ_MODELS = [
  "meta-llama/llama-4-scout-17b-16e-instruct",
  "meta-llama/llama-4-maverick-17b-128e-instruct",
];
const LOCAL_MODELS = ["rapidocr-onnx-v4"];

function getSelectedModel() {
  if (el("modelSelect").value === "__custom__") {
    return el("modelCustomInput").value.trim() || "gemini-3.8-flash";
  }
  return el("modelSelect").value.trim();
}

function populateModelDropdown(models, preferred) {
  const sel = el("modelSelect");
  const list = Array.from(new Set(models.filter(Boolean)));
  sel.innerHTML =
    list.map((m) => `<option value="${m}">${m}</option>`).join("") +
    `<option value="__custom__">Custom model ID...</option>`;

  if (preferred && list.includes(preferred)) {
    sel.value = preferred;
    el("modelCustomInput").style.display = "none";
  } else if (preferred && preferred !== "__custom__") {
    sel.value = "__custom__";
    el("modelCustomInput").value = preferred;
    el("modelCustomInput").style.display = "inline-block";
  } else if (list.length) {
    sel.value = list[0];
    el("modelCustomInput").style.display = "none";
  }
}

function loadSavedSettings() {
  el("providerSelect").value = localStorage.getItem("dear_provider") || "gemini";
  let savedModel = localStorage.getItem("dear_model") || "gemini-3.8-flash";
  if (savedModel === "gemini-2.5-flash") {
    savedModel = "gemini-3.8-flash";
    localStorage.setItem("dear_model", savedModel);
  }
  el("baseUrlInput").value = localStorage.getItem("dear_base_url") || "https://api.openai.com/v1";
  const p = el("providerSelect").value;
  el("apiKeyInput").value = localStorage.getItem(`dear_key_${p}`) || localStorage.getItem("dear_api_key") || "";
  el("activeDateInput").value = localStorage.getItem("dear_active_date") || "01-12-2026";
  el("optTimeoutSec").value = localStorage.getItem("dear_timeout_sec") || "120";
  el("dayNameInput").value = weekdayFromDateStr(el("activeDateInput").value);
  syncExportLabels();
  syncProviderUI(savedModel);
}

function syncProviderUI(preferredModel = null) {
  const p = el("providerSelect").value;
  localStorage.setItem("dear_provider", p);
  el("baseUrlGroup").style.display = p === "custom" ? "flex" : "none";
  el("refreshModelsBtn").style.display = p === "gemini" ? "inline" : "none";

  // Load engine-specific saved API key so switching Gemini <-> Groq <-> OpenRouter keeps keys separate
  const savedKey = localStorage.getItem(`dear_key_${p}`);
  if (p === "local") {
    el("apiKeyInput").value = "";
  } else if (savedKey !== null) {
    el("apiKeyInput").value = savedKey;
  } else if (p === "gemini") {
    el("apiKeyInput").value = localStorage.getItem("dear_api_key") || "";
  } else {
    el("apiKeyInput").value = "";
  }
  el("apiKeyInput").disabled = p === "local";

  const placeholders = {
    gemini: "Gemini API key (AIza...)",
    local: "No API key needed (100% Offline)",
    openai: "OpenAI API key (sk-...)",
    openrouter: "OpenRouter API key (sk-or-...)",
    groq: "Groq API key (gsk_...)",
    custom: "API key (if required)",
  };
  el("apiKeyInput").placeholder = placeholders[p] || "Paste key (saved locally)";

  const cur = preferredModel || getSelectedModel();
  if (p === "gemini") {
    const pref = cur.startsWith("gemini") && !cur.includes("-image") ? cur : "gemini-3.8-flash";
    populateModelDropdown(state.geminiModels || DEFAULT_GEMINI_MODELS, pref);
  } else if (p === "local") {
    populateModelDropdown(LOCAL_MODELS, LOCAL_MODELS[0]);
  } else if (p === "openai") {
    el("baseUrlInput").value = "https://api.openai.com/v1";
    const pref = cur.startsWith("gpt-") ? cur : "gpt-4o-mini";
    populateModelDropdown(OPENAI_MODELS, pref);
  } else if (p === "openrouter") {
    el("baseUrlInput").value = "https://openrouter.ai/api/v1";
    const pref = OPENROUTER_MODELS.includes(cur) ? cur : OPENROUTER_MODELS[0];
    populateModelDropdown(OPENROUTER_MODELS, pref);
  } else if (p === "groq") {
    el("baseUrlInput").value = "https://api.groq.com/openai/v1";
    const pref = GROQ_MODELS.includes(cur) ? cur : GROQ_MODELS[0];
    populateModelDropdown(GROQ_MODELS, pref);
  } else {
    populateModelDropdown(["__custom__"], cur);
    el("modelSelect").value = "__custom__";
    el("modelCustomInput").value = cur;
    el("modelCustomInput").style.display = "inline-block";
  }
}

async function refreshGeminiModels(showFeedback = false) {
  if (el("providerSelect").value !== "gemini") return;
  const key = el("apiKeyInput").value.trim();
  const headers = key ? { "X-API-Key": key } : {};
  try {
    const res = await fetch("/api/gemini-models", { headers });
    if (!res.ok) {
      if (showFeedback) showToast("Could not fetch models — check API key");
      return;
    }
    const data = await res.json();
    const models = data.models || [];
    if (models.length) {
      state.geminiModels = models;
      const cur = getSelectedModel();
      const chosen = models.includes(cur) ? cur : models[0];
      populateModelDropdown(models, chosen);
      localStorage.setItem("dear_model", getSelectedModel());
      if (showFeedback) showToast(`Loaded ${models.length} Gemini models`);
    } else if (showFeedback) {
      showToast("Enter your Gemini API key first to load all models");
    }
  } catch {
    if (showFeedback) showToast("Could not load Gemini models");
  }
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const p = el("providerSelect").value;
    const hasEnv =
      (p === "gemini" && data.has_env_gemini_key) ||
      (p !== "gemini" && data.has_env_openai_key);
    el("envKeyBadge").style.display = hasEnv ? "inline-block" : "none";
  } catch {
    // ignore
  }
}

function setBanner(msg, isError = false) {
  const b = el("bannerAlert");
  if (!msg) {
    b.style.display = "none";
    b.textContent = "";
    return;
  }
  b.textContent = msg;
  b.className = "banner-alert" + (isError ? " error" : "");
  b.style.display = "block";
}

// ---------------- Sellers & Stock Overview ----------------

async function refreshSellers() {
  const res = await fetch("/api/sellers");
  const data = await res.json();
  let sellers = data.sellers || [];

  // Restore permanent seller directory from localStorage if server DB is empty
  if (!sellers.length) {
    try {
      const cached = JSON.parse(localStorage.getItem("dearscan_sellers_v1") || "[]");
      if (Array.isArray(cached) && cached.length) {
        const restoreRes = await fetch("/api/sellers/bulk", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(cached),
        });
        if (restoreRes.ok) {
          const restored = await restoreRes.json();
          sellers = restored.sellers || [];
        }
      }
    } catch {
      // ignore
    }
  } else {
    localStorage.setItem("dearscan_sellers_v1", JSON.stringify(sellers));
  }

  state.sellers = sellers;
  renderSellerDropdowns();
}

function renderSellerDropdowns() {
  const opts = state.sellers.length
    ? state.sellers
        .map((s) => `<option value="${s.seller_code}">${s.seller_code} — ${s.stockist_name}</option>`)
        .join("")
    : `<option value="">-- Create Seller first --</option>`;

  const prev = el("sellerSelect").value;
  el("sellerSelect").innerHTML = opts;
  if (prev && state.sellers.some((s) => s.seller_code === prev)) {
    el("sellerSelect").value = prev;
  }

  const syncSweepSelect = (selectEl) => {
    const prevVal = selectEl.value;
    selectEl.innerHTML = opts;
    if (prevVal && state.sellers.some((s) => s.seller_code === prevVal)) {
      selectEl.value = prevVal;
    } else if (state.sellers.some((s) => s.seller_code === "MS")) {
      selectEl.value = "MS";
    }
  };
  syncSweepSelect(el("sweepSellerSelect"));
  syncSweepSelect(el("topSweepSellerSelect"));

  el("saveToSellerBtn").disabled = !state.blocks.length || !el("sellerSelect").value;
  const hasRem = Boolean(state.overview && state.overview.remaining_items && state.overview.remaining_items.length);
  el("topSweepBtn").disabled = !hasRem || !el("topSweepSellerSelect").value;
}

async function refreshOverview() {
  const dt = encodeURIComponent(activeDrawDate());
  const res = await fetch(`/api/purchase?draw_date=${dt}`);
  const data = await res.json();
  state.overview = data.overview;

  const dl = el("dateSuggestions");
  dl.innerHTML = (data.available_dates || []).map((d) => `<option value="${d}"></option>`).join("");
  renderDayChips(data.dates_summary || []);

  const ov = state.overview;
  const pill = el("stockPill");
  if (ov.stock_lines > 0) {
    pill.className = "stock-pill ok";
    pill.textContent = `Stock (${ov.draw_date}): ${ov.stock_unique_nos} nos (${ov.stock_qty} qty) · Dispatched: ${ov.dispatched_qty} · Left: ${ov.remaining_qty}`;
  } else {
    pill.className = "stock-pill";
    pill.textContent = `No purchase stock for ${ov.draw_date}`;
  }

  el("despatchCountBadge").textContent = ov.dispatched_lines;
  el("despatchDateLabel").textContent = ov.draw_date;
  el("sweepDateLabel").textContent = ov.draw_date;

  pulseKpi("ovStockQty", ov.stock_qty);
  pulseKpi("ovDispLines", ov.dispatched_lines);
  pulseKpi("ovDispUniq", ov.dispatched_unique_nos);
  pulseKpi("ovDispQty", ov.dispatched_qty);
  pulseKpi("ovRemQty", ov.remaining_qty);

  const hasRem = Boolean(ov.remaining_items && ov.remaining_items.length);
  el("topSweepBtn").disabled = !hasRem || !el("topSweepSellerSelect").value;

  renderDespatchView();
}

function renderDayChips(datesSummary) {
  const bar = el("dayChipsBar");
  if (!datesSummary || !datesSummary.length) {
    bar.style.display = "none";
    bar.innerHTML = "";
    return;
  }
  bar.style.display = "flex";
  const cur = activeDrawDate();
  bar.innerHTML = `<span class="muted" style="font-size:11.5px; margin-right:2px;">Loaded Days:</span>`;
  datesSummary.forEach((d) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "day-chip" + (d.draw_date === cur ? " active" : "");
    const label = d.day_short ? `${d.day_short} ${d.draw_date.slice(0, 5)}` : d.draw_date;
    btn.innerHTML = `<span>${label}</span><span class="chip-qty">${d.remaining_qty}/${d.stock_qty}</span>`;
    btn.title = `${d.day_full || ""} ${d.draw_date}: Stock ${d.stock_qty}, Dispatched ${d.dispatched_qty}, Left ${d.remaining_qty}`;
    btn.onclick = async () => {
      el("activeDateInput").value = d.draw_date;
      localStorage.setItem("dear_active_date", d.draw_date);
      el("dayNameInput").value = d.day_full || weekdayFromDateStr(d.draw_date);
      syncExportLabels();
      await refreshOverview();
      if (state.blocks.length) await revalidateOnServer();
    };
    bar.appendChild(btn);
  });
}

function renderDespatchView() {
  const ov = state.overview;
  if (!ov) return;

  const tbody = el("sellerSummaryTbody");
  if (!ov.sellers.length) {
    tbody.innerHTML = `<tr class="empty-row"><td colspan="6">No sellers yet. Click <strong>+ New Seller</strong> or <strong>Import Sellers CSV</strong>.</td></tr>`;
  } else {
    tbody.innerHTML = "";
    ov.sellers.forEach((s, idx) => {
      const tr = document.createElement("tr");
      tr.className = "row-enter";
      tr.style.animationDelay = `${Math.min(idx * 25, 220)}ms`;
      if (s.seller_code === state.selectedSellerCode) tr.classList.add("selected");
      tr.style.cursor = "pointer";
      tr.onclick = () => {
        state.selectedSellerCode = s.seller_code;
        renderDespatchView();
      };
      tr.innerHTML = `
        <td><strong>${s.seller_code}</strong></td>
        <td>${s.stockist_name}</td>
        <td>${s.lines}</td>
        <td>${s.unique_nos}</td>
        <td><strong>${s.qty}</strong></td>
        <td><button class="btn btn-xs btn-ghost del-seller-btn" data-code="${s.seller_code}" title="Delete seller">✕</button></td>
      `;
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll(".del-seller-btn").forEach((btn) => {
      btn.onclick = async (e) => {
        e.stopPropagation();
        const code = btn.dataset.code;
        if (!window.confirm(`Permanently remove Seller '${code}' from your seller list?`)) return;
        const r = await fetch(`/api/sellers/${encodeURIComponent(code)}`, { method: "DELETE" });
        if (r.ok) {
          const d = await r.json();
          localStorage.setItem("dearscan_sellers_v1", JSON.stringify(d.sellers || []));
        }
        await refreshSellers();
        await refreshOverview();
      };
    });
  }

  const selObj = ov.sellers.find((s) => s.seller_code === state.selectedSellerCode) || ov.sellers[0];
  const linesBody = el("sellerLinesTbody");
  if (!selObj) {
    el("sellerDetailTitle").textContent = "Seller Lines";
    el("addSellerLineBtn").style.display = "none";
    el("clearSellerDespatchBtn").style.display = "none";
    linesBody.innerHTML = `<tr class="empty-row"><td colspan="8">No seller selected.</td></tr>`;
  } else {
    state.selectedSellerCode = selObj.seller_code;
    el("sellerDetailTitle").textContent = `${selObj.seller_code} — ${selObj.stockist_name} (${selObj.qty} qty)`;
    el("addSellerLineBtn").style.display = "inline-block";
    el("clearSellerDespatchBtn").style.display = selObj.lines ? "inline-block" : "none";

    if (!selObj.items.length) {
      linesBody.innerHTML = `<tr class="empty-row"><td colspan="8">No saved despatch lines for ${selObj.seller_code}. Click <strong>+ Add Line</strong> to add manually.</td></tr>`;
    } else {
      linesBody.innerHTML = "";
      selObj.items.forEach((it, idx) => {
        const tr = document.createElement("tr");
        tr.className = "row-enter";
        tr.style.animationDelay = `${Math.min(idx * 20, 200)}ms`;
        tr.innerHTML = `
          <td><input class="cell-input code ledger-inp" data-id="${it.id}" data-field="item_code" value="${it.item_code}" /></td>
          <td><input class="cell-input prefix ledger-inp" data-id="${it.id}" data-field="group_prefix" value="${it.group_prefix}" /></td>
          <td><input class="cell-input ledger-inp" data-id="${it.id}" data-field="from_str" value="${it.from_str}" /></td>
          <td><input class="cell-input manual-to ledger-inp" data-id="${it.id}" data-field="to_str" value="${it.to_str}" /></td>
          <td>${it.unique_nos}</td>
          <td><input class="cell-input qty-inp ledger-inp" type="number" min="1" data-id="${it.id}" data-field="qty" value="${it.qty}" /></td>
          <td class="muted">${it.notes || ""}</td>
          <td><button class="btn btn-xs btn-ghost del-line-btn" data-id="${it.id}" title="Delete line">✕</button></td>
        `;
        linesBody.appendChild(tr);
      });

      linesBody.querySelectorAll(".ledger-inp").forEach((inp) => {
        inp.addEventListener("change", async (e) => {
          const lineId = Number(e.target.dataset.id);
          const field = e.target.dataset.field;
          const row = e.target.closest("tr");
          const code = row.querySelector('[data-field="item_code"]').value.trim().toUpperCase();
          const grp = row.querySelector('[data-field="group_prefix"]').value.trim().toUpperCase();
          const fromVal = row.querySelector('[data-field="from_str"]').value.trim();
          const toVal = row.querySelector('[data-field="to_str"]').value.trim();
          const qtyVal = row.querySelector('[data-field="qty"]').value.trim();

          if (!/^\d+$/.test(fromVal) || !/^\d+$/.test(toVal)) {
            showToast("From and To must be numeric");
            return;
          }
          const payload = {
            draw_date: ov.draw_date,
            item_code: code,
            group_prefix: grp,
            from_num: parseInt(fromVal, 10),
            to_num: parseInt(toVal, 10),
            qty: field === "qty" ? parseInt(qtyVal, 10) : null,
          };
          const res = await fetch(`/api/despatches/line/${lineId}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: "Update failed" }));
            showToast(err.detail || "Update failed");
            await refreshOverview();
            return;
          }
          await refreshOverview();
          showToast("Line updated");
        });
      });

      linesBody.querySelectorAll(".del-line-btn").forEach((btn) => {
        btn.onclick = async () => {
          await fetch(`/api/despatches/line/${btn.dataset.id}?draw_date=${encodeURIComponent(ov.draw_date)}`, {
            method: "DELETE",
          });
          await refreshOverview();
        };
      });
    }
  }

  const remBody = el("remainingTbody");
  if (!ov.remaining_items.length) {
    remBody.innerHTML = `<tr class="empty-row"><td colspan="6">No remaining unassigned stock for ${ov.draw_date}.</td></tr>`;
    el("sweepBtn").disabled = true;
  } else {
    el("sweepBtn").disabled = false;
    remBody.innerHTML = ov.remaining_items
      .map(
        (r) => `
      <tr>
        <td><strong>${r.item_code}</strong></td>
        <td>${r.group_prefix}</td>
        <td>${r.from_str}</td>
        <td>${r.to_str}</td>
        <td>${r.unique_nos}</td>
        <td><strong>${r.qty}</strong></td>
      </tr>`
      )
      .join("");
  }
}

// ---------------- Image Viewer & Overlay ----------------

function setFiles(fileList) {
  const arr = Array.from(fileList).filter((f) => f.type.startsWith("image/"));
  if (!arr.length) return;
  state.files = arr;
  state.activeFileIdx = 0;
  el("parseBtn").disabled = false;
  renderQueue();
  previewActiveFile();
}

function renderQueue() {
  const q = el("queueBar");
  if (state.files.length <= 1) {
    q.style.display = "none";
    q.innerHTML = "";
    return;
  }
  q.style.display = "flex";
  q.innerHTML = "";
  state.files.forEach((f, idx) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "queue-chip" + (idx === state.activeFileIdx ? " active" : "");
    chip.textContent = `${idx + 1}. ${f.name.slice(0, 20)}`;
    chip.onclick = () => {
      state.activeFileIdx = idx;
      renderQueue();
      previewActiveFile();
    };
    q.appendChild(chip);
  });
}

function previewActiveFile() {
  const f = state.files[state.activeFileIdx];
  if (!f) return;
  const url = URL.createObjectURL(f);
  const img = el("previewImg");
  img.onload = () => {
    el("imageMeta").textContent = `${f.name} (${img.naturalWidth}×${img.naturalHeight})`;
    renderOverlayBoxes();
  };
  img.src = url;
  el("viewerWrap").style.display = "flex";
  el("cropZoomCard").style.display = "none";
}

function renderOverlayBoxes() {
  const svg = el("overlaySvg");
  svg.innerHTML = "";
  if (!state.showBoxes || !state.blocks.length) return;

  state.blocks.forEach((b, idx) => {
    if (!b.bbox || b.bbox.length !== 4) return;
    const [ymin, xmin, ymax, xmax] = b.bbox;
    const w = Math.max(10, xmax - xmin);
    const h = Math.max(10, ymax - ymin);

    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", xmin);
    rect.setAttribute("y", ymin);
    rect.setAttribute("width", w);
    rect.setAttribute("height", h);
    rect.setAttribute("rx", 8);

    const isFlagged =
      b.status === "needs_review" ||
      b.status === "error" ||
      b.stock_status === "out_of_stock" ||
      b.stock_status === "overlap";

    let cls = "bbox-rect";
    if (isFlagged) cls += " warn";
    if (idx === state.selectedBlockIdx) cls += " active";
    rect.setAttribute("class", cls);
    rect.onclick = () => selectBlock(idx);

    const titleEl = document.createElementNS("http://www.w3.org/2000/svg", "title");
    titleEl.textContent = `#${b.block_index} ${b.item_code || ""} ${b.prefix} ${b.from_number}→${b.to_number}`;
    rect.appendChild(titleEl);

    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("x", xmin + 12);
    label.setAttribute("y", ymin + 32);
    label.setAttribute("class", "bbox-label");
    label.textContent = `#${b.block_index}`;

    svg.appendChild(rect);
    svg.appendChild(label);
  });
}

function selectBlock(idx) {
  state.selectedBlockIdx = idx;
  renderOverlayBoxes();
  // Highlight selected row in-place without rebuilding DOM (preserves active input focus!)
  el("blocksTbody")
    .querySelectorAll("tr")
    .forEach((tr, rIdx) => tr.classList.toggle("selected", rIdx === idx));

  const b = state.blocks[idx];
  const img = el("previewImg");
  if (!b || !b.bbox || !img.naturalWidth) {
    el("cropZoomCard").style.display = "none";
    return;
  }

  const [ymin, xmin, ymax, xmax] = b.bbox;
  const sx = Math.max(0, (xmin / 1000) * img.naturalWidth - 10);
  const sy = Math.max(0, (ymin / 1000) * img.naturalHeight - 10);
  const sw = Math.min(img.naturalWidth - sx, ((xmax - xmin) / 1000) * img.naturalWidth + 20);
  const sh = Math.min(img.naturalHeight - sy, ((ymax - ymin) / 1000) * img.naturalHeight + 20);

  const canvas = el("cropZoomCanvas");
  canvas.width = 720;
  canvas.height = Math.max(120, Math.round((sh / Math.max(1, sw)) * 720));
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);

  el("cropZoomTitle").textContent = `Block #${b.block_index} ${b.item_code ? `[${b.item_code}] ` : ""}(${b.draw_time})`;
  el("cropZoomInfo").textContent = `${b.prefix} ${b.from_number} → vis:${b.visible_to_number} / true:${b.to_number} (${b.ticket_count} qty)`;
  el("cropZoomCard").style.display = "block";
}

// ---------------- Revalidation & Ledger Table ----------------

let pendingRevalidatePromise = null;

async function revalidateOnServer() {
  if (!state.blocks.length) {
    renderKPIsAndTable();
    return;
  }
  const run = async () => {
    const res = await fetch("/api/revalidate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        blocks: state.blocks,
        active_draw_date: activeDrawDate(),
      }),
    });
    if (res.ok) {
      const data = await res.json();
      const tbody = el("blocksTbody");
      const activeEl = document.activeElement;
      if (activeEl && tbody.contains(activeEl) && activeEl.dataset && activeEl.dataset.field) {
        const aIdx = Number(activeEl.dataset.idx);
        const aField = activeEl.dataset.field;
        if (data.blocks[aIdx]) {
          data.blocks[aIdx][aField] =
            aField === "ticket_count"
              ? Math.max(0, parseInt(activeEl.value, 10) || 0)
              : activeEl.value.trim().toUpperCase();
        }
      }
      state.blocks = data.blocks;
      renderKPIsAndTable(data.summary);
    }
  };
  pendingRevalidatePromise = run();
  try {
    await pendingRevalidatePromise;
  } finally {
    pendingRevalidatePromise = null;
  }
}

function renderKPIsAndTable() {
  let totalUniq = 0;
  let totalQty = 0;
  let matched = 0;
  const byDraw = {};

  state.blocks.forEach((b) => {
    totalUniq += b.unique_nos || 0;
    totalQty += b.ticket_count || 0;
    if (b.stock_status === "matched") matched++;
    const dt = b.draw_time || "Unknown";
    if (!byDraw[dt]) byDraw[dt] = { blocks: 0, uniq: 0, qty: 0 };
    byDraw[dt].blocks += 1;
    byDraw[dt].uniq += b.unique_nos || 0;
    byDraw[dt].qty += b.ticket_count || 0;
  });

  pulseKpi("kpiBlocks", state.blocks.length);
  pulseKpi("kpiUnique", totalUniq);
  pulseKpi("kpiTickets", totalQty);
  pulseKpi("kpiStockMatch", state.blocks.length ? `${matched}/${state.blocks.length}` : "—");

  const pills = el("drawPills");
  pills.innerHTML = Object.entries(byDraw)
    .map(
      ([dt, info]) =>
        `<div class="draw-pill"><strong>${dt}</strong>: ${info.blocks} blk · ${info.uniq} nos · ${info.qty} qty</div>`
    )
    .join("");

  const hasRows = state.blocks.length > 0;
  el("copyWhatsappBtn").disabled = !hasRows;
  el("exportXlsxBtn").disabled = !hasRows;
  el("exportCsvBtn").disabled = !hasRows;
  el("exportJsonBtn").disabled = !hasRows;
  el("saveToSellerBtn").disabled = !hasRows || !el("sellerSelect").value;

  renderTable();
  renderOverlayBoxes();
}

function stockBadgeHtml(b) {
  if (b.stock_status === "matched") return `<span class="status-pill status-ok">Matched</span>`;
  if (b.stock_status === "overlap") return `<span class="status-pill status-err">Overlap</span>`;
  if (b.stock_status === "out_of_stock") return `<span class="status-pill status-warn">Not in Stock</span>`;
  return `<span class="status-pill status-neutral">No Stock</span>`;
}

function renderTable() {
  const tbody = el("blocksTbody");
  if (!state.blocks.length) {
    tbody.innerHTML = `<tr class="empty-row"><td colspan="11">1) Import <code>purchase.csv</code> or <code>.pdf</code> for your draw date · 2) Drop or capture a photo and click <strong>Parse Now</strong> · 3) Save to a Seller.</td></tr>`;
    return;
  }

  // Remember currently focused input in case user tabbed/clicked into another cell while revalidating
  const activeEl = document.activeElement;
  let focusInfo = null;
  if (activeEl && tbody.contains(activeEl) && activeEl.dataset && activeEl.dataset.field) {
    focusInfo = {
      idx: Number(activeEl.dataset.idx),
      field: activeEl.dataset.field,
      start: activeEl.selectionStart,
      end: activeEl.selectionEnd,
    };
  }

  tbody.innerHTML = "";
  state.blocks.forEach((b, idx) => {
    const tr = document.createElement("tr");
    if (!focusInfo) {
      tr.classList.add("row-enter");
      tr.style.animationDelay = `${Math.min(idx * 25, 250)}ms`;
    }
    const isWarn =
      b.status === "needs_review" ||
      b.status === "error" ||
      b.stock_status === "out_of_stock" ||
      b.stock_status === "overlap";
    if (isWarn) tr.classList.add("row-warn");
    if (idx === state.selectedBlockIdx) tr.classList.add("selected");

    tr.onclick = (ev) => {
      if (ev.target.tagName !== "INPUT" && ev.target.tagName !== "BUTTON") {
        selectBlock(idx);
      }
    };

    const offsetTag = !b.manual_to && b.to_offset > 0 ? `<span class="offset-tag">+${b.to_offset}</span>` : "";
    const verifyBadge =
      b.status === "needs_review" || b.status === "error"
        ? `<span class="status-pill status-warn">Review</span>`
        : `<span class="status-pill status-ok">${b.manual_approved ? "Manual OK" : b.crop_verified ? "Crop OK" : "OK"}</span>`;

    const issuesHtml = b.issues && b.issues.length ? `<div class="issue-text">${b.issues.join(" · ")}</div>` : "";
    const approveBtn = isWarn
      ? `<button class="btn btn-xs btn-approve approve-btn" data-idx="${idx}" title="Approve & clear flag">✓</button>`
      : "";

    tr.innerHTML = `
      <td><strong>${b.block_index}</strong></td>
      <td><input class="cell-input code" data-field="item_code" data-idx="${idx}" value="${b.item_code || ""}" placeholder="M5" /></td>
      <td><input class="cell-input prefix" data-field="prefix" data-idx="${idx}" value="${b.prefix || ""}" /></td>
      <td><input class="cell-input" data-field="from_number" data-idx="${idx}" value="${b.from_number || ""}" /></td>
      <td><input class="cell-input" data-field="visible_to_number" data-idx="${idx}" value="${b.visible_to_number || ""}" /></td>
      <td><input class="cell-input manual-to" data-field="to_number" data-idx="${idx}" value="${b.to_number || ""}" />${offsetTag}</td>
      <td>${b.unique_nos}</td>
      <td><input class="cell-input qty-inp" type="number" min="0" data-field="ticket_count" data-idx="${idx}" value="${b.ticket_count || 0}" /></td>
      <td>${stockBadgeHtml(b)}</td>
      <td>${verifyBadge}${issuesHtml}</td>
      <td style="white-space:nowrap;">${approveBtn}<button class="btn btn-xs btn-ghost del-btn" data-idx="${idx}" title="Remove row">✕</button></td>
    `;
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll(".cell-input[data-field]").forEach((inp) => {
    inp.addEventListener("focus", () => selectBlock(Number(inp.dataset.idx)));
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        e.target.blur();
      }
    });
    inp.addEventListener("input", (e) => {
      const idx = Number(e.target.dataset.idx);
      const field = e.target.dataset.field;
      const val = e.target.value.trim().toUpperCase();
      const blk = state.blocks[idx];
      if (!blk) return;

      if (field === "ticket_count") {
        blk.ticket_count = Math.max(0, parseInt(val, 10) || 0);
        blk.manual_qty = true;
      } else if (field === "to_number") {
        blk.to_number = val;
        blk.manual_to = true;
        blk.manual_qty = false;
      } else {
        blk[field] = val;
        if (field === "visible_to_number" || field === "item_code") {
          blk.manual_to = false;
          blk.manual_qty = false;
        }
        if (field === "from_number" || field === "prefix") {
          blk.manual_approved = false;
          blk.manual_qty = false;
        }
      }
    });
    inp.addEventListener("change", async () => {
      await revalidateOnServer();
    });
  });

  tbody.querySelectorAll(".approve-btn").forEach((btn) => {
    btn.onclick = async () => {
      const idx = Number(btn.dataset.idx);
      const blk = state.blocks[idx];
      blk.manual_approved = true;
      if (blk.to_number) blk.manual_to = true;
      await revalidateOnServer();
      showToast(`Block #${blk.block_index} approved`);
    };
  });

  tbody.querySelectorAll(".del-btn").forEach((btn) => {
    btn.onclick = () => {
      const idx = Number(btn.dataset.idx);
      state.blocks.splice(idx, 1);
      state.blocks.forEach((item, i) => (item.block_index = i + 1));
      state.selectedBlockIdx = -1;
      renderKPIsAndTable();
    };
  });

  // Restore active cell focus & caret seamlessly if user already clicked into the next cell
  if (focusInfo) {
    const target = tbody.querySelector(
      `.cell-input[data-idx="${focusInfo.idx}"][data-field="${focusInfo.field}"]`
    );
    if (target) {
      target.focus({ preventScroll: true });
      try {
        if (typeof focusInfo.start === "number" && typeof focusInfo.end === "number") {
          target.setSelectionRange(focusInfo.start, focusInfo.end);
        }
      } catch {
        // number inputs don't support setSelectionRange
      }
    }
  }
}

// ---------------- Actions ----------------

async function parseCurrentOrQueue() {
  if (!state.files.length) return;
  const parseBtn = el("parseBtn");
  parseBtn.disabled = true;
  parseBtn.textContent = "Parsing...";
  const timeoutSec = Math.max(30, Number(el("optTimeoutSec").value) || 120);
  const startMs = Date.now();
  const statusPill = el("scanStatusPill");
  statusPill.textContent = "Scanning blocks... 0s";
  statusPill.style.display = "inline-block";
  const timerHandle = setInterval(() => {
    const sec = Math.floor((Date.now() - startMs) / 1000);
    statusPill.textContent = `Scanning blocks... ${sec}s`;
  }, 1000);
  el("scanLaser").style.display = "block";
  setBanner("");

  if (!el("optAccumulate").checked) {
    state.blocks = [];
    state.selectedBlockIdx = -1;
  }

  let totalElapsed = 0;
  const usedModels = [];
  let totalCropChecks = 0;
  const allWarnings = [];

  try {
    for (let i = 0; i < state.files.length; i++) {
      state.activeFileIdx = i;
      renderQueue();
      previewActiveFile();

      const fd = new FormData();
      fd.append("file", state.files[i]);
      fd.append("provider", el("providerSelect").value);
      fd.append("model", getSelectedModel());
      fd.append("base_url", el("baseUrlInput").value.trim());
      fd.append("enhance_contrast", el("optEnhance").checked ? "true" : "false");
      fd.append("auto_crop_verify", el("optAutoCrop").checked ? "true" : "false");
      fd.append("verify_all_crops", el("optVerifyAll").checked ? "true" : "false");
      fd.append("fast_mode", el("optTurbo").checked ? "true" : "false");
      fd.append("active_draw_date", activeDrawDate());
      fd.append("timeout_sec", String(timeoutSec));

      const headers = {};
      const key = el("apiKeyInput").value.trim();
      if (key) headers["X-API-Key"] = key;

      const ctrl = new AbortController();
      const timeoutId = setTimeout(() => ctrl.abort(), timeoutSec * 1000);
      let res;
      try {
        res = await fetch("/api/parse", { method: "POST", body: fd, headers, signal: ctrl.signal });
      } catch (fetchErr) {
        if (fetchErr.name === "AbortError") {
          throw new Error(`Request timed out after ${timeoutSec}s — try increasing Timeout in Options or switching model/engine.`);
        }
        throw fetchErr;
      } finally {
        clearTimeout(timeoutId);
      }
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Parse failed");
      }

      const data = await res.json();
      totalElapsed += data.elapsed_ms;
      if (data.model && !usedModels.includes(data.model)) usedModels.push(data.model);
      totalCropChecks += data.crop_verifications || 0;
      if (data.warnings?.length) allWarnings.push(...data.warnings);

      const offset = state.blocks.length;
      data.blocks.forEach((b, k) => {
        b.block_index = offset + k + 1;
        state.blocks.push(b);
      });
    }

    pulseKpi("kpiLatency", `${(totalElapsed / 1000).toFixed(2)}s`);
    const modelLabel = usedModels.join(", ");
    el("kpiModelUsed").textContent = totalCropChecks > 0 ? `${modelLabel} · ${totalCropChecks} crop` : modelLabel;
    el("kpiModelUsed").title = modelLabel;
    if (allWarnings.length) {
      setBanner(`Parsed with ${modelLabel} — ${allWarnings.join(" | ")}`);
    } else {
      showToast(`Parsed ${state.blocks.length} blocks in ${(totalElapsed / 1000).toFixed(2)}s via ${modelLabel}`);
    }
    renderKPIsAndTable();
  } catch (err) {
    setBanner(err.message, true);
  } finally {
    clearInterval(timerHandle);
    parseBtn.disabled = false;
    parseBtn.textContent = "Parse Now";
    el("scanStatusPill").style.display = "none";
    el("scanLaser").style.display = "none";
  }
}

async function doExport(fmt) {
  const res = await fetch(`/api/export/${fmt}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ blocks: state.blocks, title: "Lottery Block Report" }),
  });
  if (!res.ok) {
    showToast("Export failed");
    return;
  }
  if (fmt === "whatsapp") {
    const data = await res.json();
    await navigator.clipboard.writeText(data.text);
    showToast("WhatsApp summary copied!");
    return;
  }
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `lottery_blocks.${fmt}`;
  a.click();
}

function switchTab(tab) {
  const isScan = tab === "scan";
  const target = isScan ? el("scanView") : el("despatchView");
  el("scanView").style.display = isScan ? "grid" : "none";
  el("despatchView").style.display = isScan ? "none" : "block";
  target.classList.remove("view-enter");
  void target.offsetWidth;
  target.classList.add("view-enter");
  el("tabScanBtn").classList.toggle("active", isScan);
  el("tabDespatchBtn").classList.toggle("active", !isScan);
  if (!isScan) refreshOverview();
}

// ---------------- Event Wiring ----------------

el("providerSelect").addEventListener("change", () => {
  syncProviderUI();
  checkHealth();
  if (el("providerSelect").value === "gemini") refreshGeminiModels();
});
el("modelSelect").addEventListener("change", () => {
  const val = el("modelSelect").value;
  if (val === "__custom__") {
    el("modelCustomInput").style.display = "inline-block";
    el("modelCustomInput").focus();
  } else {
    el("modelCustomInput").style.display = "none";
    localStorage.setItem("dear_model", val);
  }
});
el("modelCustomInput").addEventListener("change", () => {
  localStorage.setItem("dear_model", getSelectedModel());
});
el("refreshModelsBtn").onclick = () => refreshGeminiModels(true);
el("optTimeoutSec").addEventListener("change", () => {
  localStorage.setItem("dear_timeout_sec", el("optTimeoutSec").value);
});
el("baseUrlInput").addEventListener("change", () => localStorage.setItem("dear_base_url", el("baseUrlInput").value.trim()));
el("apiKeyInput").addEventListener("change", () => {
  const p = el("providerSelect").value;
  const k = el("apiKeyInput").value.trim();
  localStorage.setItem(`dear_key_${p}`, k);
  if (p === "gemini") {
    localStorage.setItem("dear_api_key", k);
    refreshGeminiModels();
  }
});
el("activeDateInput").addEventListener("change", async () => {
  localStorage.setItem("dear_active_date", activeDrawDate());
  el("dayNameInput").value = weekdayFromDateStr(activeDrawDate());
  syncExportLabels();
  await refreshOverview();
  if (state.blocks.length) await revalidateOnServer();
});
el("dayNameInput").addEventListener("input", syncExportLabels);

el("toggleOptionsBtn").onclick = () => {
  const bar = el("optionsBar");
  bar.style.display = bar.style.display === "none" ? "flex" : "none";
};

el("tabScanBtn").onclick = () => switchTab("scan");
el("tabDespatchBtn").onclick = () => switchTab("despatch");

function buildWeekDates(startStr) {
  const m = /^(\d{1,2})[-./](\d{1,2})[-./](\d{4})$/.exec((startStr || "").trim());
  if (!m) return [];
  const base = new Date(Number(m[3]), Number(m[2]) - 1, Number(m[1]));
  if (Number.isNaN(base.getTime())) return [];
  const out = [];
  for (let i = 0; i < 7; i++) {
    const dt = new Date(base.getTime());
    dt.setDate(base.getDate() + i);
    const dd = String(dt.getDate()).padStart(2, "0");
    const mm = String(dt.getMonth() + 1).padStart(2, "0");
    const yyyy = dt.getFullYear();
    const dayShort = dt.toLocaleDateString("en-US", { weekday: "short" });
    out.push({ date: `${dd}-${mm}-${yyyy}`, label: `${dayShort} ${dd}-${mm}` });
  }
  return out;
}

function renderPurchaseWeekCheckboxes() {
  const mode = el("purchaseModeSelect").value;
  const showWeek = mode === "week" || mode === "custom";
  el("purchaseWeekSection").style.display = showWeek ? "flex" : "none";
  el("customDatesExtraWrap").style.display = mode === "custom" ? "flex" : "none";
  if (!showWeek) return;

  const days = buildWeekDates(el("purchaseStartDateInput").value);
  const grid = el("purchaseDayCheckboxes");
  grid.innerHTML = "";
  days.forEach((d) => {
    const lbl = document.createElement("label");
    lbl.className = "day-check-pill";
    lbl.innerHTML = `<input type="checkbox" class="week-day-cb" value="${d.date}" checked /><span>${d.label}</span>`;
    grid.appendChild(lbl);
  });
}

el("importPurchaseBtn").onclick = () => {
  el("purchaseStartDateInput").value = activeDrawDate();
  el("purchaseFileInput").value = "";
  el("purchaseFilesSummary").textContent = "Supports headerless ERP CSV, standard CSV, and Stock Details PDF.";
  renderPurchaseWeekCheckboxes();
  el("purchaseModal").style.display = "flex";
};
el("cancelPurchaseModalBtn").onclick = () => (el("purchaseModal").style.display = "none");
el("purchaseModeSelect").addEventListener("change", renderPurchaseWeekCheckboxes);
el("purchaseStartDateInput").addEventListener("change", renderPurchaseWeekCheckboxes);

el("purchaseFileInput").onchange = (e) => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;
  el("purchaseFilesSummary").textContent =
    files.length === 1
      ? `Selected: ${files[0].name}`
      : `Selected ${files.length} files: ${files.map((f) => f.name).join(", ")}`;
};

el("runPurchaseImportBtn").onclick = async () => {
  const files = Array.from(el("purchaseFileInput").files || []);
  if (!files.length) {
    showToast("Select at least one CSV or PDF file");
    return;
  }

  const mode = el("purchaseModeSelect").value;
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f));
  fd.append("draw_date", activeDrawDate());
  fd.append("append", el("purchaseAppendCheck").checked ? "true" : "false");

  if (mode === "single") {
    fd.append("target_dates", activeDrawDate());
    fd.append("override_dates", "true");
  } else if (mode === "week" || mode === "custom") {
    const checked = Array.from(document.querySelectorAll(".week-day-cb:checked")).map((c) => c.value);
    const extra = mode === "custom"
      ? el("customDatesInput").value.split(",").map((s) => s.trim()).filter(Boolean)
      : [];
    const merged = Array.from(new Set([...checked, ...extra]));
    if (!merged.length) {
      showToast("Select at least one day");
      return;
    }
    fd.append("target_dates", merged.join(","));
    fd.append("override_dates", "true");
  }

  const btn = el("runPurchaseImportBtn");
  btn.disabled = true;
  btn.textContent = "Importing...";
  try {
    const res = await fetch("/api/purchase/import", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      const errMsg = data.detail || "Purchase import failed";
      setBanner(errMsg, true);
      showToast(errMsg);
      return;
    }
    el("purchaseModal").style.display = "none";
    el("activeDateInput").value = data.draw_date;
    localStorage.setItem("dear_active_date", data.draw_date);
    el("dayNameInput").value = weekdayFromDateStr(data.draw_date);
    syncExportLabels();
    await refreshOverview();
    if (state.blocks.length) await revalidateOnServer();
    const dayCount = (data.dates || []).length;
    showToast(`Imported ${data.imported_rows} stock rows across ${dayCount} day(s)!`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Import Stock";
  }
};

function openSellerModal() {
  el("modalSellerCode").value = "";
  el("modalStockistName").value = "";
  el("sellerModal").style.display = "flex";
  el("modalSellerCode").focus();
}
el("newSellerBtn").onclick = openSellerModal;
el("newSellerBtn2").onclick = openSellerModal;
el("cancelSellerModalBtn").onclick = () => (el("sellerModal").style.display = "none");

el("saveSellerModalBtn").onclick = async () => {
  const code = el("modalSellerCode").value.trim().toUpperCase();
  const name = el("modalStockistName").value.trim().toUpperCase();
  if (!code) return;
  const res = await fetch("/api/sellers", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ seller_code: code, stockist_name: name || code }),
  });
  if (!res.ok) {
    const err = await res.json();
    showToast(err.detail || "Failed to save seller");
    return;
  }
  el("sellerModal").style.display = "none";
  await refreshSellers();
  el("sellerSelect").value = code;
  state.selectedSellerCode = code;
  await refreshOverview();
  showToast(`Seller ${code} saved`);
};

el("importSellersBtn").onclick = () => el("sellersCsvInput").click();
el("sellersCsvInput").onchange = async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  const res = await fetch("/api/sellers/import", { method: "POST", body: fd });
  const data = await res.json();
  e.target.value = "";
  if (!res.ok) {
    showToast(data.detail || "Seller import failed");
    return;
  }
  await refreshSellers();
  await refreshOverview();
  showToast(`Imported ${data.imported} sellers`);
};

el("saveToSellerBtn").onclick = async () => {
  if (pendingRevalidatePromise) {
    await pendingRevalidatePromise;
  }
  const sc = el("sellerSelect").value;
  if (!sc) {
    openSellerModal();
    return;
  }
  const res = await fetch("/api/despatches/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      draw_date: activeDrawDate(),
      seller_code: sc,
      blocks: state.blocks,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    setBanner(data.detail || "Could not save despatch", true);
    return;
  }
  state.selectedSellerCode = sc;
  await refreshOverview();
  await revalidateOnServer();
  if (data.warnings?.length) {
    setBanner(`Saved with warnings: ${data.warnings.join(" | ")}`);
  } else {
    showToast(`Saved ${data.saved_count} lines to Seller ${sc}!`);
  }
};

el("addSellerLineBtn").onclick = async () => {
  if (!state.selectedSellerCode) return;
  const code = window.prompt("Item Code (e.g. M5, E10, M501):", "M5");
  if (!code) return;
  const grp = window.prompt("Group Prefix (e.g. 69G, 86A):", "69G");
  if (!grp) return;
  const fromStr = window.prompt("From Number (5 digits):", "");
  if (!fromStr || !/^\d+$/.test(fromStr.trim())) return;
  const toStr = window.prompt("True To Number (5 digits):", fromStr.trim());
  if (!toStr || !/^\d+$/.test(toStr.trim())) return;

  const res = await fetch("/api/despatches/line", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      draw_date: activeDrawDate(),
      seller_code: state.selectedSellerCode,
      item_code: code.trim().toUpperCase(),
      group_prefix: grp.trim().toUpperCase(),
      from_num: parseInt(fromStr.trim(), 10),
      to_num: parseInt(toStr.trim(), 10),
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to add line" }));
    showToast(err.detail || "Failed to add line");
    return;
  }
  await refreshOverview();
  showToast(`Added manual line to ${state.selectedSellerCode}`);
};

el("clearSellerDespatchBtn").onclick = async () => {
  if (!state.selectedSellerCode) return;
  await fetch(
    `/api/despatches/seller?draw_date=${encodeURIComponent(activeDrawDate())}&seller_code=${encodeURIComponent(state.selectedSellerCode)}`,
    { method: "DELETE" }
  );
  await refreshOverview();
  if (state.blocks.length) await revalidateOnServer();
  showToast(`Cleared lines for ${state.selectedSellerCode}`);
};

async function performSweep(target) {
  if (!target) {
    showToast("Create or select a target seller first");
    return;
  }
  const res = await fetch("/api/despatches/sweep", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ draw_date: activeDrawDate(), target_seller_code: target }),
  });
  const data = await res.json();
  state.selectedSellerCode = target;
  await refreshOverview();
  if (state.blocks.length) await revalidateOnServer();
  showToast(`Swept ${data.swept_lines} lines (${data.swept_qty} qty) to ${target}!`);
}

el("sweepBtn").onclick = () => performSweep(el("sweepSellerSelect").value);
el("topSweepBtn").onclick = () => performSweep(el("topSweepSellerSelect").value);

el("topSweepSellerSelect").addEventListener("change", () => {
  el("sweepSellerSelect").value = el("topSweepSellerSelect").value;
});
el("sweepSellerSelect").addEventListener("change", () => {
  el("topSweepSellerSelect").value = el("sweepSellerSelect").value;
});

el("clearDayBtn").onclick = async () => {
  const dt = activeDrawDate();
  if (!window.confirm(`Clear imported purchase stock and saved despatches for ${dt}?\n\nYour permanent Seller List will NOT be deleted.`)) {
    return;
  }
  await fetch(`/api/day?draw_date=${encodeURIComponent(dt)}`, { method: "DELETE" });
  state.blocks = [];
  state.selectedBlockIdx = -1;
  pulseKpi("kpiLatency", "—");
  el("kpiModelUsed").textContent = "";
  setBanner("");
  renderKPIsAndTable();
  await refreshOverview();
  showToast(`Cleared stock & despatches for ${dt}. Sellers kept!`);
};

function downloadDespatchXlsx() {
  const dt = encodeURIComponent(activeDrawDate());
  const dn = encodeURIComponent(activeDayName());
  window.location.href = `/api/export/despatch-xlsx?draw_date=${dt}&day_name=${dn}`;
}

el("topExportXlsxBtn").onclick = downloadDespatchXlsx;
el("exportDespatchXlsxBtn").onclick = downloadDespatchXlsx;
el("exportDespatchCsvBtn").onclick = () => {
  const dt = encodeURIComponent(activeDrawDate());
  const dn = encodeURIComponent(activeDayName());
  window.location.href = `/api/export/despatch-csv?draw_date=${dt}&day_name=${dn}`;
};

el("browseBtn").onclick = () => el("fileInput").click();
el("cameraBtn").onclick = () => el("cameraInput").click();
el("fileInput").onchange = (e) => setFiles(e.target.files);
el("cameraInput").onchange = (e) => setFiles(e.target.files);

const dz = el("dropZone");
dz.addEventListener("dragover", (e) => {
  e.preventDefault();
  dz.classList.add("dragover");
});
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("dragover");
  setFiles(e.dataTransfer.files);
});

window.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items || [];
  const imgs = [];
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) imgs.push(f);
    }
  }
  if (imgs.length) {
    setFiles(imgs);
    showToast("Pasted image from clipboard");
  }
});

el("parseBtn").onclick = parseCurrentOrQueue;

el("toggleBoxesBtn").onclick = () => {
  state.showBoxes = !state.showBoxes;
  el("toggleBoxesBtn").textContent = state.showBoxes ? "Hide Boxes" : "Show Boxes";
  renderOverlayBoxes();
};

el("addRowBtn").onclick = () => {
  state.blocks.push({
    block_index: state.blocks.length + 1,
    lottery_name: "DEAR",
    draw_time: "1.00 P.M.",
    draw_date: activeDrawDate(),
    draw_number: "",
    mrp: 7,
    item_code: "",
    prefix: "",
    from_number: "",
    visible_to_number: "",
    to_number: "",
    to_offset: 0,
    multiplier: 1,
    from_full: "",
    to_full: "",
    unique_nos: 0,
    ticket_count: 0,
    total_amount: 0,
    status: "needs_review",
    confidence_score: 1.0,
    stock_status: "no_stock_loaded",
    stock_message: "",
    issues: ["Manual entry"],
    repairs: [],
    crop_verified: false,
    bbox: null,
  });
  renderKPIsAndTable();
};

el("clearTableBtn").onclick = () => {
  state.blocks = [];
  state.selectedBlockIdx = -1;
  pulseKpi("kpiLatency", "—");
  el("kpiModelUsed").textContent = "";
  setBanner("");
  renderKPIsAndTable();
};

el("copyWhatsappBtn").onclick = () => doExport("whatsapp");
el("exportXlsxBtn").onclick = () => doExport("xlsx");
el("exportCsvBtn").onclick = () => doExport("csv");
el("exportJsonBtn").onclick = () => doExport("json");

(async () => {
  loadSavedSettings();
  await checkHealth();
  refreshGeminiModels();
  await refreshSellers();
  await refreshOverview();
})();
