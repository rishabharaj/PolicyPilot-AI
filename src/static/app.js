(() => {
  const sessionKey = "policypilot_session_id";
  let sessionId = localStorage.getItem(sessionKey);
  if (!sessionId) {
    sessionId = `sess_${Math.random().toString(36).slice(2, 10)}`;
    localStorage.setItem(sessionKey, sessionId);
  }

  const statusPill = document.getElementById("status-pill");
  const fallbackToggle = document.getElementById("fallback-toggle");
  const cacheToggle = document.getElementById("cache-toggle");
  const clearSessionBtn = document.getElementById("clear-session-btn");
  const chatMessages = document.getElementById("chat-messages");
  const chatForm = document.getElementById("chat-form");
  const queryInput = document.getElementById("query-input");
  const sendBtn = document.getElementById("send-btn");
  const citationsList = document.getElementById("citations-list");
  const citationCount = document.getElementById("citation-count");
  const promptChips = document.getElementById("prompt-chips");

  async function refreshHealth() {
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      statusPill.textContent = `${data.llm_provider.toUpperCase()} / ${data.embedding_provider.toUpperCase()} · ${data.indexed_chunks} chunks`;
    } catch {
      statusPill.textContent = "Server offline";
    }
  }

  function renderCitationsDrawer(citations, highlightTag = null) {
    citationsList.replaceChildren();
    citationCount.textContent = `${citations.length} source${citations.length === 1 ? "" : "s"}`;

    if (!citations.length) {
      const empty = document.createElement("p");
      empty.className = "empty-drawer";
      empty.textContent = "No policy citations returned for this response.";
      citationsList.appendChild(empty);
      return;
    }

    citations.forEach((cit) => {
      const card = document.createElement("div");
      card.className = "citation-card";
      if (highlightTag && cit.citation_tag === highlightTag) {
        card.classList.add("highlighted");
      }

      const head = document.createElement("div");
      head.className = "citation-card-head";

      const title = document.createElement("span");
      title.className = "citation-tag-title";
      title.textContent = cit.citation_tag;

      const score = document.createElement("span");
      score.className = "badge";
      score.textContent = `dist ${Number(cit.distance).toFixed(3)}`;

      head.append(title, score);

      const meta = document.createElement("div");
      meta.className = "citation-meta";
      meta.textContent = `${cit.section_title} · ${cit.source_file} (p.${cit.page})`;

      const excerpt = document.createElement("div");
      excerpt.className = "citation-excerpt";
      excerpt.textContent = cit.content;

      card.append(head, meta, excerpt);
      citationsList.appendChild(card);
    });
  }

  function renderAnswerWithCitationButtons(container, answerText, citations) {
    const regex = /(\[[^\[\],]+,\s*Section\s+\d+\.\d+[^\]]*\])/gi;
    const parts = answerText.split(regex);
    parts.forEach((part) => {
      if (part.match(regex)) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "citation-btn";
        btn.textContent = part;
        btn.addEventListener("click", () => renderCitationsDrawer(citations, part));
        container.appendChild(btn);
      } else if (part) {
        container.appendChild(document.createTextNode(part));
      }
    });
  }

  function appendUserMessage(text) {
    const wrap = document.createElement("div");
    wrap.className = "msg msg-user";

    const header = document.createElement("div");
    header.className = "msg-header";
    const author = document.createElement("span");
    author.className = "msg-author";
    author.textContent = "You";
    header.appendChild(author);

    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = text;

    wrap.append(header, body);
    chatMessages.appendChild(wrap);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function appendAssistantMessage(data) {
    const wrap = document.createElement("div");
    wrap.className = "msg msg-assistant";

    const header = document.createElement("div");
    header.className = "msg-header";
    const author = document.createElement("span");
    author.className = "msg-author";
    author.textContent = "PolicyPilot AI";
    header.appendChild(author);

    if (data.guardrail_blocked) {
      const gb = document.createElement("span");
      gb.className = "badge badge-danger";
      gb.textContent = `Blocked: ${data.guardrail_type}`;
      header.appendChild(gb);
    }
    if (data.fallback_used) {
      const fb = document.createElement("span");
      fb.className = "badge badge-warn";
      fb.textContent = "Direct Policy Fallback";
      header.appendChild(fb);
    }
    if (data.pii_redacted_count > 0) {
      const pb = document.createElement("span");
      pb.className = "badge badge-warn";
      pb.textContent = `PII Redacted (${data.pii_redacted_count})`;
      header.appendChild(pb);
    }
    if (data.gstin_preserved_count > 0) {
      const gst = document.createElement("span");
      gst.className = "badge badge-success";
      gst.textContent = `GSTIN Preserved (${data.gstin_preserved_count})`;
      header.appendChild(gst);
    }

    const body = document.createElement("div");
    body.className = "msg-body";
    renderAnswerWithCitationButtons(body, data.answer, data.citations || []);

    const telem = document.createElement("div");
    telem.className = "telemetry-row";

    const t = data.telemetry || {};
    const badges = [
      { label: `${Number(t.latency_ms || 0).toFixed(1)} ms`, cls: "badge-info" },
      { label: `${t.total_tokens || 0} tokens`, cls: "" },
      { label: `$${Number(t.cost_usd || 0).toFixed(6)}`, cls: "" },
      { label: `mode: ${t.provider || "mock"}`, cls: "" },
    ];
    if (t.cached) {
      badges.push({ label: `CACHE HIT (${t.cache_match_type})`, cls: "badge-success" });
    }
    if (data.was_contextualized) {
      badges.push({ label: "Contextualized Follow-Up", cls: "badge-info" });
    }

    badges.forEach((b) => {
      const span = document.createElement("span");
      span.className = `badge ${b.cls}`.trim();
      span.textContent = b.label;
      telem.appendChild(span);
    });

    wrap.append(header, body, telem);
    chatMessages.appendChild(wrap);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  async function sendQuery(queryText) {
    const trimmed = queryText.trim();
    if (!trimmed) return;

    appendUserMessage(trimmed);
    queryInput.value = "";
    sendBtn.disabled = true;

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: trimmed,
          session_id: sessionId,
          force_fallback: fallbackToggle.checked,
          use_cache: cacheToggle.checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        const detailMsg = Array.isArray(data.detail)
          ? data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
          : data.detail;
        throw new Error(detailMsg || "Request failed");
      }
      appendAssistantMessage(data);
      renderCitationsDrawer(data.citations || []);
    } catch (err) {
      appendAssistantMessage({
        answer: `Error processing request: ${err.message}`,
        citations: [],
        telemetry: { latency_ms: 0, total_tokens: 0, cost_usd: 0, provider: "error" },
      });
    } finally {
      sendBtn.disabled = false;
      queryInput.focus();
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuery(queryInput.value);
  });

  promptChips.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip");
    if (!btn) return;
    const q = btn.getAttribute("data-query");
    if (q) sendQuery(q);
  });

  clearSessionBtn.addEventListener("click", async () => {
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
      if (!res.ok) throw new Error("Failed to clear session");
      chatMessages.replaceChildren();
      renderCitationsDrawer([]);
      appendAssistantMessage({
        answer: "Session memory cleared. Ask a fresh policy question.",
        citations: [],
        telemetry: { latency_ms: 0, total_tokens: 0, cost_usd: 0, provider: "system" },
      });
    } catch (err) {
      appendAssistantMessage({
        answer: `Error clearing session: ${err.message}`,
        citations: [],
        telemetry: { latency_ms: 0, total_tokens: 0, cost_usd: 0, provider: "error" },
      });
    }
  });

  refreshHealth();
})();
