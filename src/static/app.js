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
  const indexedPoliciesList = document.getElementById("indexed-policies-list");
  const indexedPoliciesSummary = document.getElementById("indexed-policies-summary");

  async function refreshHealth() {
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      const activeModel = data.llm_provider === "mock"
        ? `${data.llm_provider.toUpperCase()} / ${data.embedding_provider.toUpperCase()}`
        : `${data.llm_model} / ${data.embedding_provider.toUpperCase()}`;
      statusPill.textContent = `${activeModel} · ${data.indexed_chunks} chunks`;
    } catch {
      statusPill.textContent = "Server offline";
    }
  }

  async function refreshPolicies() {
    if (!indexedPoliciesList) return;
    try {
      const res = await fetch("/api/policies");
      if (!res.ok) throw new Error("Policies fetch failed");
      const data = await res.json();
      const policies = data.policies || [];
      indexedPoliciesList.replaceChildren();

      if (indexedPoliciesSummary) {
        indexedPoliciesSummary.textContent = `${data.total_documents} docs · ${data.total_pages}p · ${data.total_chunks} chunks`;
      }

      if (!policies.length) {
        const empty = document.createElement("li");
        empty.className = "policy-loading";
        empty.textContent = "No policy PDFs found in data/policies/.";
        indexedPoliciesList.appendChild(empty);
        return;
      }

      policies.forEach((pol) => {
        const li = document.createElement("li");
        li.title = `${pol.source_file} (${Math.round(pol.size_bytes / 1024)} KB)`;

        const docSpan = document.createElement("span");
        docSpan.className = "policy-doc";
        docSpan.innerHTML =
          '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>';
        docSpan.appendChild(document.createTextNode(` ${pol.doc}`));

        const metaSpan = document.createElement("span");
        metaSpan.className = "policy-meta";
        metaSpan.textContent = `${pol.pages}p · ${pol.chunks} chunks`;

        li.append(docSpan, metaSpan);
        indexedPoliciesList.appendChild(li);
      });
    } catch {
      if (indexedPoliciesSummary) indexedPoliciesSummary.textContent = "Offline";
      indexedPoliciesList.replaceChildren();
      const errLi = document.createElement("li");
      errLi.className = "policy-loading";
      errLi.textContent = "Unable to load policy metadata.";
      indexedPoliciesList.appendChild(errLi);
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

    citations.forEach((cit, idx) => {
      const card = document.createElement("div");
      card.className = "citation-card";
      if ((highlightTag && cit.citation_tag === highlightTag) || (!highlightTag && idx === 0)) {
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
    const regex = /(\[[^\[\],]+,\s*(?:Section\s+\d+(?:\.\d+)?|Rule\s+\d+|Page\s+\d+|Appendix\s+\d+)[^\]]*\])/gi;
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

  function createBotAvatar() {
    const span = document.createElement("span");
    span.className = "bot-avatar";
    span.setAttribute("aria-hidden", "true");
    span.innerHTML =
      '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L4 6v6c0 5.5 3.4 10.6 8 12 4.6-1.4 8-6.5 8-12V6l-8-4z"/></svg>';
    return span;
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

    const authorWrap = document.createElement("div");
    authorWrap.className = "msg-author-wrap";
    const author = document.createElement("span");
    author.className = "msg-author";
    author.textContent = "PolicyPilot AI";
    authorWrap.append(createBotAvatar(), author);
    header.appendChild(authorWrap);

    const headerBadges = document.createElement("div");
    headerBadges.className = "msg-header-badges";

    if (data.guardrail_blocked) {
      const gb = document.createElement("span");
      gb.className = "badge badge-danger";
      gb.textContent = `Blocked: ${data.guardrail_type}`;
      headerBadges.appendChild(gb);
    }
    if (data.fallback_used) {
      const fb = document.createElement("span");
      fb.className = "badge badge-warn";
      fb.textContent = "Direct Policy Fallback";
      headerBadges.appendChild(fb);
    }
    if (data.pii_redacted_count > 0) {
      const pb = document.createElement("span");
      pb.className = "badge badge-warn";
      pb.textContent = `PII Redacted (${data.pii_redacted_count})`;
      headerBadges.appendChild(pb);
    }
    if (data.gstin_preserved_count > 0) {
      const gst = document.createElement("span");
      gst.className = "badge badge-success";
      gst.textContent = `GSTIN Preserved (${data.gstin_preserved_count})`;
      headerBadges.appendChild(gst);
    }
    if (!data.guardrail_blocked && !data.fallback_used && (data.citations || []).length > 0) {
      const grounded = document.createElement("span");
      grounded.className = "badge badge-info";
      grounded.textContent = "RAG Grounded";
      headerBadges.appendChild(grounded);
    }
    if (headerBadges.children.length > 0) {
      header.appendChild(headerBadges);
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
  refreshPolicies();
})();
