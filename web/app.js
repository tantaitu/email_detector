/* SOC Shield — Frontend Controller (Vanilla ES6, zero external JS deps) */
(() => {
  "use strict";

  const VIEW_LABELS = {
    email: "Phân tích & Phát hiện",
    url: "Kiểm tra URL",
    batch: "Quét hàng loạt & QA",
    adversarial: "Kiểm thử né tránh",
    metrics: "Đánh giá mô hình",
    playbook: "Nhật ký & Playbook",
  };

  const LABEL_SHORT = { ham: "Hợp lệ", spam: "Thư rác", phishing: "Lừa đảo" };
  const LABEL_COLORS = { ham: "#059669", spam: "#d97706", phishing: "#dc2626" };
  const MODEL_COLORS = {
    phobert: "#1d63ed",
    lr: "#6366f1",
    nb: "#d97706",
  };

  const state = {
    bootstrap: null,
    activeView: "email",
    parsedFile: null,
    history: [],
    lastBatch: null,
    selectedMetricsModel: "phobert",
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pct(v, digits = 1) {
    return `${(Number(v || 0) * 100).toFixed(digits)}%`;
  }

  function toast(msg, isError = false) {
    const region = $("#toast-region");
    const el = document.createElement("p");
    el.className = `toast${isError ? " is-error" : ""}`;
    el.textContent = msg;
    region.appendChild(el);
    setTimeout(() => el.remove(), 3600);
  }

  function updateRangeFill(input) {
    const min = Number(input.min || 0);
    const max = Number(input.max || 1);
    const val = Number(input.value || 0);
    const p = ((val - min) / (max - min || 1)) * 100;
    input.style.setProperty("--pct", `${p}%`);
  }

  function getConfig() {
    const urlMethod = $("#cfg-url-method").value;
    return {
      model_key: $("#cfg-model").value,
      use_url: urlMethod !== "off",
      url_method: urlMethod,
      url_weight: Number($("#cfg-url-weight").value),
      threshold: Number($("#cfg-threshold").value),
      explain: $("#cfg-explain").checked,
      top_k: Number($("#cfg-topk").value),
      defense: $("#cfg-defense").checked,
    };
  }

  function refreshSystemCard() {
    const cfg = getConfig();
    const shortM = { phobert: "PhoBERT", lr: "LogReg", nb: "NaiveBayes" }[cfg.model_key] || cfg.model_key;
    const urlTxt = cfg.use_url ? `URL ${Math.round(cfg.url_weight * 100)}%` : "URL OFF";
    $("#sys-engine-summary").textContent = `${shortM} · ${urlTxt} · Ngưỡng ${cfg.threshold.toFixed(2)}`;

    const metrics = state.bootstrap?.metrics?.[cfg.model_key];
    if (metrics && metrics.test) {
      const t = metrics.test;
      $("#sys-n-label").textContent = `Hiệu năng (N=${t.n})`;
      $("#sys-macro-f1").textContent = `Macro-F1: ${pct(t.macro_f1, 2)}`;
      $("#sys-recall").textContent = pct(t.per_class.phishing.recall, 2);
      $("#sys-fpr").textContent = pct(t.fpr_ham_as_phishing, 2);
    } else {
      $("#sys-macro-f1").textContent = "Chưa có dữ liệu";
      $("#sys-recall").textContent = "—";
      $("#sys-fpr").textContent = "—";
    }
  }

  function updateSessionPill() {
    $("#session-scan-pill").textContent = `SESSION: ${state.history.length} SCANS`;
  }

  /* ------------------------------------------------------------------ Navigation & Theme */
  function switchView(view, subView = null) {
    state.activeView = view;
    $("#breadcrumb-current").textContent = VIEW_LABELS[view] || view;

    $$(".panel-card").forEach((panel) => {
      const active = panel.id === `panel-${view}`;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });

    $$(".module-tabs .tab-btn").forEach((btn) => {
      const active = btn.dataset.view === view;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    $$(".sidebar-nav .nav-link").forEach((btn) => {
      const match =
        btn.dataset.view === view &&
        (!btn.dataset.sub || (subView && btn.dataset.sub === subView));
      const fallback = view === "url" || view === "adversarial" ? btn.dataset.view === "email" : false;
      const isGuide = view === "playbook" && subView === "guide" && btn.dataset.sub === "guide";
      const isLog = view === "playbook" && subView !== "guide" && btn.dataset.view === "playbook" && !btn.dataset.sub;
      const active = isGuide || isLog || (view !== "playbook" && (match || fallback));
      btn.classList.toggle("is-active", active);
      if (active) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });

    if (view === "playbook") {
      switchPlaybookSub(subView || "log");
    }
    if (view === "metrics" && state.bootstrap) {
      renderMetricsView();
    }
    document.body.classList.remove("mobile-nav-open");
    $("#btn-mobile-menu").setAttribute("aria-expanded", "false");
  }

  function switchPlaybookSub(sub) {
    $$("#panel-playbook .sub-tab").forEach((b) => b.classList.toggle("is-active", b.dataset.subview === sub));
    $("#subview-log").hidden = sub !== "log";
    $("#subview-guide").hidden = sub !== "guide";
    if (sub === "log") renderAuditLog();
  }

  function initTheme() {
    const saved = localStorage.getItem("soc_shield_theme") || "light";
    applyTheme(saved);
    $("#btn-theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("soc_shield_theme", next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("#btn-theme-toggle").setAttribute("aria-checked", String(theme === "dark"));
  }

  /* ------------------------------------------------------------------ Render Helpers */
  function renderSvgGauge(confidence, color) {
    const r = 42;
    const circ = 2 * Math.PI * r;
    const filled = circ * Math.max(0, Math.min(1, confidence));
    return `
      <figure class="gauge-box" role="img" aria-label="Độ tin cậy ${pct(confidence, 0)}">
        <svg width="104" height="104" viewBox="0 0 104 104" aria-hidden="true">
          <circle cx="52" cy="52" r="${r}" fill="none" stroke="var(--border)" stroke-width="8"/>
          <circle cx="52" cy="52" r="${r}" fill="none" stroke="${color}" stroke-width="8"
            stroke-linecap="round" stroke-dasharray="${filled.toFixed(1)} ${circ.toFixed(1)}"
            transform="rotate(-90 52 52)"/>
        </svg>
        <figcaption class="gauge-center">
          <span class="gauge-pct" style="color:${color}">${pct(confidence, 0)}</span>
          <span class="gauge-lbl">tin cậy</span>
        </figcaption>
      </figure>
    `;
  }

  function renderAuthStrip(auth) {
    const map = {
      pass: ["#047857", "#ecfdf5", "#a7f3d0", "PASS"],
      fail: ["#b91c1c", "#fef2f2", "#fecaca", "FAIL"],
      softfail: ["#c2410c", "#fff7ed", "#fed7aa", "SOFTFAIL"],
      permerror: ["#b91c1c", "#fef2f2", "#fecaca", "PERMERROR"],
      none: ["#b45309", "#fffbeb", "#fde68a", "NONE"],
      not_found: ["#475569", "var(--surface-soft)", "var(--border)", "KHÔNG CÓ"],
    };
    return `<section class="auth-strip" aria-label="Trạng thái xác thực SPF DKIM DMARC">${["spf", "dkim", "dmarc"]
      .map((k) => {
        const val = (auth && auth[k]) || "not_found";
        const [fg, bg, bd, lbl] = map[val] || map.not_found;
        return `<article class="auth-box" style="color:${fg};background:${bg};border-color:${bd}"><span>${k.toUpperCase()}</span><span>${esc(lbl)}</span></article>`;
      })
      .join("")}</section>`;
  }

  function renderUrlItems(items) {
    if (!items || !items.length) {
      return `<p class="sub-card">Email không chứa liên kết URL. Lưu ý kịch bản BEC vẫn có thể lừa đảo mà không cần liên kết.</p>`;
    }
    return items
      .map((u, idx) => {
        const col = u.severity === "high" ? "#dc2626" : u.severity === "medium" ? "#d97706" : "#059669";
        const extra =
          u.model_prob === null || u.model_prob === undefined
            ? `Rule ${u.rule_score.toFixed(2)}`
            : `RF ${u.model_prob.toFixed(2)} · Rule ${u.rule_score.toFixed(2)}`;
        const flags = u.flags.length
          ? u.flags.map((f) => `<li>${esc(f)}</li>`).join("")
          : "<li>Không ghi nhận dấu hiệu bất thường theo bộ luật tĩnh.</li>";
        const featRows = (u.features || [])
          .map((f) => `<tr><td class="mono">${esc(f.key)}</td><td>${esc(f.label)}</td><td class="mono">${esc(f.value)}</td></tr>`)
          .join("");
        return `
          <article class="url-item">
            <header style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
              <span class="sev-pill" style="background:${col};margin:0">${esc(u.level)} · ${u.score.toFixed(2)}</span>
              <small class="mono" style="color:var(--ink-muted)">${esc(extra)}</small>
            </header>
            <code class="url-mono">${esc(u.defanged)}</code>
            <span class="pbar-track" style="display:block"><span class="pbar-fill" style="display:block;width:${Math.max(u.score * 100, 2)}%;background:${col}"></span></span>
            <ul class="url-flags">${flags}</ul>
            ${
              featRows
                ? `<details style="margin-top:10px"><summary style="font-size:.78rem;font-weight:600;cursor:pointer;color:var(--blue-600)">Xem 23 đặc trưng trích xuất · URL #${idx + 1}</summary><section class="table-scroll" style="margin-top:8px"><table class="data-table"><thead><tr><th>Đặc trưng</th><th>Ý nghĩa an ninh mạng</th><th>Giá trị</th></tr></thead><tbody>${featRows}</tbody></table></section></details>`
                : ""
            }
          </article>
        `;
      })
      .join("");
  }

  function renderXaiSvgChart(top, pred) {
    if (!top || !top.length) return "<p>Chưa có từ khóa nổi bật.</p>";
    const items = top.slice(0, 10);
    const maxAbs = Math.max(...items.map(([, v]) => Math.abs(v)), 0.001);
    const col = LABEL_COLORS[pred] || "#1d63ed";
    const rowH = 26;
    const h = items.length * rowH + 22;
    const labelW = 132;
    const chartW = 240;
    const midX = labelW + chartW / 2;
    const totalW = labelW + chartW + 58;

    const rows = items
      .map(([w, v], i) => {
        const y = 12 + i * rowH;
        const barW = Math.max(3, (Math.abs(v) / maxAbs) * (chartW / 2 - 8));
        const x = v >= 0 ? midX : midX - barW;
        const fill = v >= 0 ? col : "#94a3b8";
        const lbl = w.length > 18 ? w.slice(0, 17) + "…" : w;
        return `
          <text x="${labelW - 8}" y="${y + 13}" text-anchor="end" font-size="11" fill="var(--ink-secondary)" font-family="Poppins,sans-serif">${esc(lbl)}</text>
          <rect x="${x.toFixed(1)}" y="${y + 2}" width="${barW.toFixed(1)}" height="14" rx="4" fill="${fill}"/>
          <text x="${totalW - 4}" y="${y + 13}" text-anchor="end" font-size="10.5" fill="var(--ink-muted)" font-family="JetBrains Mono,monospace">${v >= 0 ? "+" : ""}${v.toFixed(3)}</text>
        `;
      })
      .join("");

    return `
      <svg class="chart-svg" viewBox="0 0 ${totalW} ${h}" role="img" aria-label="Biểu đồ trọng số đóng góp XAI">
        <line x1="${midX}" y1="6" x2="${midX}" y2="${h - 6}" stroke="var(--border-strong)" stroke-dasharray="3 3"/>
        ${rows}
      </svg>
    `;
  }

  function renderConfusionMatrix(cm, labels) {
    const flat = cm.flat();
    const mx = Math.max(...flat, 1);
    let html = `<section class="cm-grid" aria-label="Ma trận nhầm lẫn"><span class="cm-head">Thực \\ Dự</span>`;
    labels.forEach((l) => {
      html += `<span class="cm-head">${esc(l)}</span>`;
    });
    cm.forEach((row, i) => {
      html += `<span class="cm-row-lbl">${esc(labels[i])}</span>`;
      row.forEach((val) => {
        const ratio = val / mx;
        const bg =
          ratio > 0.65
            ? "#1d63ed"
            : ratio > 0.3
            ? "#60a5fa"
            : ratio > 0.08
            ? "#bfdbfe"
            : "var(--surface-soft)";
        const fg = ratio > 0.3 ? "#ffffff" : "var(--ink)";
        html += `<span class="cm-cell" style="background:${bg};color:${fg}" title="Thực tế: ${esc(labels[i])} · Dự đoán: ${val}">${val}</span>`;
      });
    });
    html += "</section>";
    return html;
  }

  /* ------------------------------------------------------------------ VIEW 1: Email Analysis */
  function renderEmailResult(r) {
    const box = $("#email-result");
    const col = LABEL_COLORS[r.pred] || "#1d63ed";
    const probsHtml = ["ham", "spam", "phishing"]
      .map((l) => {
        const fp = r.final_probs[l] ?? 0;
        const tp = r.text_probs[l] ?? 0;
        const diff = fp - tp;
        const dHtml =
          r.fused && Math.abs(diff) >= 0.005
            ? ` <small style="color:${l === "phishing" && diff > 0 ? "#dc2626" : "var(--ink-muted)"}">(${diff >= 0 ? "+" : ""}${pct(diff, 1)})</small>`
            : "";
        return `
          <article class="pbar">
            <header class="pbar-head"><span>${esc(state.bootstrap.label_vi[l])}</span><b style="color:${LABEL_COLORS[l]}">${pct(fp, 1)}${dHtml}</b></header>
            <span class="pbar-track" style="display:block"><span class="pbar-fill" style="display:block;width:${Math.max(fp * 100, 1.2)}%;background:${LABEL_COLORS[l]}"></span></span>
          </article>
        `;
      })
      .join("");

    const summaryHtml = r.summary.map((s) => `<li>${esc(s)}</li>`).join("");
    const actionsHtml = r.threat.actions
      .map(
        (a, i) =>
          `<li><span class="step-num" style="background:${r.threat.color}22;color:${r.threat.color}">${i + 1}</span><span>${esc(a)}</span></li>`
      )
      .join("");

    const consensusHtml =
      r.compare && r.compare.length
        ? `
        <section aria-labelledby="h-cons">
          <h3 id="h-cons" class="sec-subhead">
            <span>Đối chiếu đồng thuận đa mô hình</span>
            <small>${new Set(r.compare.map((x) => x.pred)).size === 1 ? `Đồng thuận ${r.compare.length}/${r.compare.length}` : "Có khác biệt giữa các mô hình"}</small>
          </h3>
          <section class="grid-3">
            ${r.compare
              .map((row) => {
                const rc = LABEL_COLORS[row.pred];
                return `
                <article class="sub-card">
                  <header style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px">
                    <strong style="font-size:.83rem">${esc(row.model)}</strong>
                    <small class="mono" style="color:var(--ink-muted)">${row.latency_ms} ms</small>
                  </header>
                  <span class="cons-pill" style="color:${rc};background:${rc}18;border-color:${rc}55">${esc(row.pred_vi)}</span>
                  ${["ham", "spam", "phishing"]
                    .map(
                      (l) => `
                    <p style="margin:4px 0 2px 0;display:flex;justify-content:space-between;font-size:.73rem;color:var(--ink-muted)">
                      <span>${LABEL_SHORT[l]}</span><b class="mono" style="color:${LABEL_COLORS[l]}">${pct(row.probs[l], 1)}</b>
                    </p>
                    <span class="pbar-track" style="display:block;height:5px"><span class="pbar-fill" style="display:block;height:5px;width:${Math.max(row.probs[l] * 100, 1)}%;background:${LABEL_COLORS[l]}"></span></span>
                  `
                    )
                    .join("")}
                </article>`;
              })
              .join("")}
          </section>
        </section>`
        : "";

    let xaiHtml = "";
    if (r.highlights) {
      const hlContent = r.highlights
        .map((tk) => {
          if (tk.type === "plain") return esc(tk.text);
          if (tk.type === "url") {
            const uc = tk.score >= 0.6 ? "#dc2626" : tk.score >= 0.3 ? "#d97706" : "#059669";
            return `<mark class="mono" style="background:${uc}22;border:1px solid ${uc}66;font-size:.8rem" title="URL defang · Điểm ${tk.score}">${esc(tk.text)}</mark>`;
          }
          const alpha = (0.14 + 0.24 * tk.intensity).toFixed(2);
          const bg = tk.type === "pos" ? `${col}${Math.round(Number(alpha) * 255).toString(16).padStart(2, "0")}` : "rgba(148,163,184,0.22)";
          return `<mark style="background:${bg};border-bottom:2px solid ${tk.type === "pos" ? col : "#94a3b8"}" title="Đóng góp XAI: ${tk.weight > 0 ? "+" : ""}${tk.weight}">${esc(tk.text)}</mark>`;
        })
        .join("");

      const chips = (r.top || [])
        .map(([w, s]) => {
          const pos = s > 0;
          const fg = pos ? col : "var(--ink-muted)";
          const bg = pos ? `${col}18` : "var(--surface)";
          const bd = pos ? `${col}55` : "var(--border-strong)";
          return `<span class="kw-chip" style="color:${fg};background:${bg};border-color:${bd}">${esc(w)} <b>${s > 0 ? "+" : ""}${s.toFixed(2)}</b></span>`;
        })
        .join("");

      xaiHtml = `
        <section aria-labelledby="h-xai">
          <h3 id="h-xai" class="sec-subhead"><span>Giải thích mô hình (Explainable AI)</span><small>Top ${(r.top || []).length} từ khóa</small></h3>
          <section class="split-2">
            <article class="sub-card">
              <h4>Văn bản tô sáng theo đóng góp từ khóa</h4>
              <p class="hl-box">${hlContent}</p>
            </article>
            <article class="sub-card">
              <h4>Biểu đồ trọng số đóng góp</h4>
              ${renderXaiSvgChart(r.top, r.pred)}
            </article>
          </section>
          ${chips ? `<article class="sub-card" style="margin-top:12px"><h4>Từ khóa ảnh hưởng mạnh nhất</h4><section class="chip-wrap">${chips}</section></article>` : ""}
        </section>
      `;
    }

    const obfHtml = (r.obfuscation || []).length
      ? (r.obfuscation || [])
          .map(
            (o) => `
          <article class="url-item">
            <span class="sev-pill" style="background:#4f46e5;margin:0 8px 0 0">T1027 · ${esc(o.code)}</span>
            <strong>${esc(o.label)}</strong>
            <p style="margin:6px 0 0 0;font-size:.79rem;color:var(--ink-secondary)">${esc(o.detail)}</p>
          </article>`
          )
          .join("")
      : "";

    const cuesHtml =
      obfHtml +
      (r.cues.length
        ? r.cues
            .map(
              (c) => `
            <article class="url-item">
              <span class="sev-pill" style="background:${LABEL_COLORS[c.category] || "#64748b"};margin:0 8px 0 0">${esc(c.category)}</span>
              <strong>${esc(c.name)}</strong>
              <p class="chip-wrap" style="margin:8px 0 0 0">${c.matches.map((m) => `<code class="kw-chip" style="border-color:var(--border-strong)">${esc(m)}</code>`).join("")}</p>
            </article>`
            )
            .join("")
        : obfHtml
        ? ""
        : `<p class="sub-card">Không phát hiện dấu hiệu kỹ nghệ xã hội nổi bật theo bộ 10 luật.</p>`);

    const alignmentHtml = (() => {
      const al = r.alignment;
      if (!al) return "";
      const pill = (v) =>
        v === true
          ? `<strong style="color:#059669">ALIGNED</strong>`
          : v === false
          ? `<strong style="color:#dc2626">MISALIGNED</strong>`
          : `<span style="color:var(--ink-muted)">Không có header</span>`;
      return `
        <article class="sub-card" style="margin-top:10px">
          <h4>DMARC Alignment &amp; Chữ ký DKIM Header</h4>
          <dl class="sys-dl" style="margin:0;padding:0;border:0">
            <div><dt>Miền From</dt><dd>${esc(al.from_domain || "—")}</dd></div>
            <div><dt>SPF Alignment (Return-Path)</dt><dd>${esc(al.return_path_domain || "—")} · ${pill(al.spf_aligned)}</dd></div>
            <div><dt>DKIM Alignment (DKIM-Signature d=)</dt><dd>${esc(al.dkim_domain || (al.dkim_present ? "có chữ ký" : "—"))} · ${pill(al.dkim_aligned)}</dd></div>
            <div><dt>Display-Name Spoofing</dt><dd>${
              al.display_name_spoof
                ? `<strong style="color:#dc2626">PHÁT HIỆN (${esc(al.display_name_spoof.brand)})</strong>`
                : `<strong style="color:#059669">Không phát hiện</strong>`
            }</dd></div>
          </dl>
        </article>`;
    })();

    const mitreHtml = (r.mitre || []).length
      ? `<ul class="mitre-list" aria-label="Kỹ thuật MITRE ATT&CK">${r.mitre
          .map(
            (m) =>
              `<li class="mitre-badge" title="${esc(m.tactic)}: ${esc(m.reason)}"><code>${esc(m.id)}</code><span>${esc(m.name)}</span></li>`
          )
          .join("")}</ul>`
      : "";

    const defenseHtml = (r.defense_steps || []).length
      ? `<p class="defense-notice"><strong>Lá chắn chống né tránh NLP đã kích hoạt:</strong> ${esc(r.defense_steps.join(" · "))}</p>`
      : "";

    const iocPayload = {
      verdict: r.pred,
      threat_level: r.threat.level,
      phishing_probability: r.final_probs.phishing,
      model: r.model_name,
      mitre_attack: r.mitre || [],
      obfuscation: r.obfuscation || [],
      defense_steps: r.defense_steps || [],
      auth_status: r.auth_status,
      alignment: r.alignment,
      header_flags: r.header_flags,
      iocs: r.iocs,
    };

    const iocOther = [
      ...(r.iocs.emails || []).map((e) => `EMAIL: ${e}`),
      ...(r.iocs.ips || []).map((ip) => `IP: ${ip}`),
      ...(r.iocs.phones || []).map((ph) => `PHONE: ${ph}`),
    ];

    box.innerHTML = `
      <article class="verdict-card" style="border-color:${col}66;background:linear-gradient(125deg,${col}12 0%,var(--surface) 58%)">
        ${renderSvgGauge(r.confidence, col)}
        <section class="verdict-copy">
          <span class="sev-pill" style="background:${r.threat.color}">SOC · ${esc(r.threat.level)} · ${esc(r.threat.label)}</span>
          <h3 style="color:${col}">${esc(r.pred_vi)}</h3>
          <p>${esc(r.verdict_desc)}</p>
          <dl class="tele-dl">
            <div><dt>MODEL</dt><dd>${esc(r.model_name)}</dd></div>
            <div><dt>LATENCY</dt><dd>${r.elapsed_ms} ms</dd></div>
            <div><dt>URL FUSION</dt><dd>${r.fused ? `ON (max ${r.max_url_score.toFixed(2)})` : "OFF"}</dd></div>
            <div><dt>IOCs</dt><dd>${r.urls.length} URL · ${r.header_flags.length} HEADER</dd></div>
          </dl>
          ${mitreHtml}
          ${defenseHtml}
        </section>
      </article>

      <section class="split-2">
        <article class="sub-card">
          <h4>Phân bố xác suất ${r.fused ? "(đã trộn URL)" : "(chỉ văn bản)"}</h4>
          ${probsHtml}
        </article>
        <article class="sub-card">
          <h4>Tóm tắt &amp; Khuyến nghị ứng phó SOC</h4>
          <ul class="summary-list">${summaryHtml}</ul>
          <ol class="action-ol">${actionsHtml}</ol>
        </article>
      </section>

      ${consensusHtml}
      ${xaiHtml}

      <section aria-labelledby="h-ev">
        <h3 id="h-ev" class="sec-subhead"><span>Hồ sơ bằng chứng An ninh mạng &amp; IOC</span><small>Defense-in-Depth</small></h3>
        <nav class="sub-tabs" id="ev-tabs" aria-label="Nhóm bằng chứng">
          <button type="button" class="sub-tab is-active" data-ev="cues">Dấu hiệu nội dung (${r.cues.length})</button>
          <button type="button" class="sub-tab" data-ev="urls">Liên kết URL (${r.urls.length})</button>
          <button type="button" class="sub-tab" data-ev="header">Header &amp; Xác thực (${r.header_flags.length})</button>
          <button type="button" class="sub-tab" data-ev="ioc">Trích xuất IOC (CTI)</button>
        </nav>
        <section id="ev-cues">${cuesHtml}</section>
        <section id="ev-urls" hidden>${renderUrlItems(r.urls)}</section>
        <section id="ev-header" hidden>
          ${renderAuthStrip(r.auth_status)}
          ${
            r.sender || r.reply_to
              ? `<pre class="code-block">From: ${esc(r.sender || "—")}\nReply-To: ${esc(r.reply_to || "—")}</pre>`
              : ""
          }
          ${alignmentHtml}
          ${
            r.header_flags.length
              ? `<ul class="url-flags" style="margin-top:10px">${r.header_flags.map((f) => `<li style="color:#d97706;font-weight:600">${esc(f)}</li>`).join("")}</ul>`
              : `<p class="sub-card" style="margin-top:8px">Không có cảnh báo kỹ thuật header (hoặc nội dung được dán trực tiếp không kèm header .eml).</p>`
          }
        </section>
        <section id="ev-ioc" hidden>
          <section class="split-2">
            <article class="sub-card">
              <h4>URL đã defang &amp; Tên miền</h4>
              <pre class="code-block">${esc((r.iocs.urls_defanged || []).join("\n") || "(Không có URL)")}</pre>
              <h4 style="margin-top:12px">Registered Domains</h4>
              <pre class="code-block">${esc((r.iocs.registered_domains || []).join("\n") || "(Không có)")}</pre>
            </article>
            <article class="sub-card">
              <h4>Email · IPv4 · Số điện thoại</h4>
              <pre class="code-block">${esc(iocOther.join("\n") || "(Không trích được thêm IOC)")}</pre>
              <button type="button" class="btn btn-primary" id="btn-download-ioc" style="margin-top:12px;width:100%">
                <svg class="ic" aria-hidden="true"><use href="#ic-download"/></svg>
                <span>Xuất báo cáo IOC (JSON)</span>
              </button>
            </article>
          </section>
        </section>
      </section>
    `;

    box.hidden = false;

    $$("#ev-tabs .sub-tab", box).forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#ev-tabs .sub-tab", box).forEach((b) => b.classList.toggle("is-active", b === btn));
        ["cues", "urls", "header", "ioc"].forEach((k) => {
          $(`#ev-${k}`, box).hidden = btn.dataset.ev !== k;
        });
      });
    });

    $("#btn-download-ioc", box)?.addEventListener("click", () => {
      downloadBlob(JSON.stringify(iocPayload, null, 2), "soc_ioc_report.json", "application/json");
    });

    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function downloadBlob(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  /* ------------------------------------------------------------------ VIEW 2: URLs */
  async function handleUrlScan(ev) {
    ev.preventDefault();
    const urls = $("#url-input").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    if (!urls.length) {
      toast("Hãy nhập ít nhất một URL hoặc bấm Nạp 7 URL mẫu.", true);
      return;
    }
    const btn = $("#btn-scan-url");
    setBusy(btn, true, "Đang quét URL...");
    try {
      const cfg = getConfig();
      const res = await postJson("/api/analyze-urls", { urls, url_method: cfg.url_method });
      const box = $("#url-result");
      box.innerHTML = `
        <section class="kpi-strip">
          <article class="kpi-tile"><p class="kl">Tổng URL</p><p class="kv">${res.total}</p><p class="ks">Cơ chế: ${esc(res.method)}</p></article>
          <article class="kpi-tile" style="border-top-color:#dc2626"><p class="kl">Nguy cơ cao (≥0.60)</p><p class="kv" style="color:#dc2626">${res.high}</p><p class="ks">nghi vấn lừa đảo</p></article>
          <article class="kpi-tile" style="border-top-color:#d97706"><p class="kl">Cần lưu ý</p><p class="kv" style="color:#d97706">${res.medium}</p><p class="ks">0.30 – 0.59</p></article>
          <article class="kpi-tile" style="border-top-color:#059669"><p class="kl">Nguy cơ thấp</p><p class="kv" style="color:#059669">${res.low}</p><p class="ks">&lt; 0.30</p></article>
        </section>
        ${renderUrlItems(res.items)}
      `;
      box.hidden = false;
    } catch (e) {
      toast(e.message, true);
    } finally {
      setBusy(btn, false);
    }
  }

  /* ------------------------------------------------------------------ VIEW 3: Batch QA */
  async function runBatch(payloadOrFormData, isForm = false) {
    const box = $("#batch-result");
    box.hidden = false;
    box.innerHTML = `<p class="sub-card">Đang chạy suy luận hàng loạt... Vui lòng chờ vài giây.</p>`;
    try {
      const resp = await fetch("/api/batch", {
        method: "POST",
        headers: isForm ? undefined : { "Content-Type": "application/json" },
        body: isForm ? payloadOrFormData : JSON.stringify(payloadOrFormData),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Lỗi khi quét hàng loạt.");
      state.lastBatch = data;

      data.items.slice(0, 100).forEach((x) => {
        state.history.push({
          time: new Date().toTimeString().slice(0, 8),
          model: data.model,
          preview: x.preview,
          label: state.bootstrap.label_vi[x.pred],
          level: x.pred === "phishing" ? "HIGH" : x.pred === "spam" ? "MEDIUM" : "SAFE",
          p_phishing: x.p_phishing,
          urls: x.url_count,
        });
      });
      updateSessionPill();
      renderBatchResult(data);
    } catch (e) {
      box.innerHTML = `<p class="sub-card" style="color:#dc2626">${esc(e.message)}</p>`;
      toast(e.message, true);
    }
  }

  function renderBatchResult(d) {
    const box = $("#batch-result");
    const qaHtml = d.qa
      ? `
      <h3 class="sec-subhead"><span>Báo cáo Kiểm thử Chất lượng (QA Ground-Truth)</span><small>n = ${d.qa.n} mẫu có nhãn</small></h3>
      <section class="kpi-strip">
        <article class="kpi-tile"><p class="kl">Accuracy</p><p class="kv">${pct(d.qa.accuracy, 2)}</p><p class="ks">${d.qa.n} email</p></article>
        <article class="kpi-tile" style="border-top-color:#4f46e5"><p class="kl">Macro-F1</p><p class="kv" style="color:#4f46e5">${pct(d.qa.macro_f1, 2)}</p><p class="ks">3 lớp</p></article>
        <article class="kpi-tile" style="border-top-color:#dc2626"><p class="kl">Recall Phishing</p><p class="kv" style="color:#dc2626">${pct(d.qa.per_class.phishing.recall, 2)}</p><p class="ks">Prec ${pct(d.qa.per_class.phishing.precision, 2)}</p></article>
        <article class="kpi-tile" style="border-top-color:#059669"><p class="kl">FPR ham→phishing</p><p class="kv" style="color:#059669">${pct(d.qa.fpr_ham_as_phishing, 2)}</p><p class="ks">thư thường báo nhầm</p></article>
      </section>
      <section class="split-2">
        <article class="sub-card">
          <h4>Ma trận nhầm lẫn (QA)</h4>
          ${renderConfusionMatrix(d.qa.confusion, d.qa.labels)}
        </article>
        <article class="sub-card">
          <h4>Trình soi lỗi FN / FP (${d.qa.all_errors.length} mẫu sai)</h4>
          <p style="font-size:.82rem;color:var(--ink-secondary);margin:0 0 10px 0">
            Bỏ sót Phishing (FN): <strong style="color:#dc2626">${d.qa.fn.length}</strong> ·
            Báo nhầm Ham→Phishing (FP): <strong style="color:#d97706">${d.qa.fp.length}</strong>
          </p>
          ${
            d.qa.all_errors.length
              ? `<section class="table-scroll" style="max-height:220px"><table class="data-table"><thead><tr><th>Mẫu</th><th>Thật</th><th>Dự đoán</th><th>P(phish)</th></tr></thead><tbody>${d.qa.all_errors
                  .slice(0, 40)
                  .map(
                    (e) =>
                      `<tr><td class="mono">${esc(e.name)}</td><td>${esc(e.true)}</td><td>${esc(e.pred)}</td><td class="mono">${e.p_phishing.toFixed(3)}</td></tr>`
                  )
                  .join("")}</tbody></table></section>`
              : `<p style="color:#059669;font-weight:600;margin:0">Mô hình dự đoán chính xác 100% trên lô này!</p>`
          }
        </article>
      </section>`
      : "";

    box.innerHTML = `
      <header class="sec-subhead">
        <span>Kết quả quét hàng loạt · ${esc(d.model)}</span>
        <small>${d.total} email · ${d.elapsed_sec}s</small>
      </header>
      <section class="kpi-strip">
        <article class="kpi-tile"><p class="kl">Tổng email</p><p class="kv">${d.total}</p><p class="ks">đã quét</p></article>
        ${["ham", "spam", "phishing"]
          .map(
            (l) => `
          <article class="kpi-tile" style="border-top-color:${LABEL_COLORS[l]}">
            <p class="kl">${LABEL_SHORT[l]} (${l})</p>
            <p class="kv" style="color:${LABEL_COLORS[l]}">${d.counts[l] || 0}</p>
            <p class="ks">${pct((d.counts[l] || 0) / Math.max(d.total, 1), 1)}</p>
          </article>`
          )
          .join("")}
      </section>
      <section class="table-scroll" style="max-height:300px">
        <table class="data-table">
          <thead><tr><th>Tệp/dòng</th><th>Tiêu đề / trích đoạn</th><th>Dự đoán</th><th>P(phish)</th><th>URL</th></tr></thead>
          <tbody>
            ${d.items
              .slice(0, 120)
              .map(
                (it) => `
              <tr>
                <td class="mono">${esc(it.name)}</td>
                <td>${esc(it.preview)}</td>
                <td><strong style="color:${LABEL_COLORS[it.pred]}">${esc(it.pred)}</strong></td>
                <td class="mono">${it.p_phishing.toFixed(3)}</td>
                <td class="mono">${it.url_count}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </section>
      <p style="margin:0"><button type="button" class="btn btn-outline" id="btn-export-batch"><svg class="ic" aria-hidden="true"><use href="#ic-download"/></svg><span>Tải kết quả quét (CSV)</span></button></p>
      ${qaHtml}
    `;

    $("#btn-export-batch", box)?.addEventListener("click", () => {
      const header = ["Tep/dong", "Tieu de", "Du doan", "P(ham)", "P(spam)", "P(phishing)", "So URL", "Diem URL"];
      const lines = [header.join(",")].concat(
        d.items.map((x) =>
          [x.name, `"${String(x.preview).replace(/"/g, '""')}"`, x.pred, x.p_ham, x.p_spam, x.p_phishing, x.url_count, x.url_score].join(",")
        )
      );
      downloadBlob("\uFEFF" + lines.join("\n"), "ket_qua_quet_hang_loat.csv", "text/csv;charset=utf-8");
    });
  }

  /* ------------------------------------------------------------------ VIEW 4: Adversarial */
  async function handleAdversarial(ev) {
    ev.preventDefault();
    const btn = $("#btn-run-adv");
    setBusy(btn, true, "Đang mô phỏng 5 kỹ thuật...");
    try {
      const res = await postJson("/api/adversarial", {
        text: $("#adv-text").value,
        model_key: $("#cfg-model").value,
        run_all: $("#chk-adv-all").checked,
        defense: $("#chk-adv-defense").checked,
      });
      const box = $("#adv-result");
      const statusBadge = (s) =>
        s === "baseline"
          ? `<span class="kw-chip" style="border-color:var(--border-strong)">Mốc gốc</span>`
          : s === "robust"
          ? `<span class="kw-chip" style="color:#059669;background:#ecfdf5;border-color:#a7f3d0">Giữ vững</span>`
          : `<span class="kw-chip" style="color:#dc2626;background:#fef2f2;border-color:#fecaca">Bị né tránh</span>`;

      const showDef = Boolean(res.compare_defense);
      box.innerHTML = `
        <section class="kpi-strip">
          <article class="kpi-tile"><p class="kl">Kịch bản biến đổi</p><p class="kv">${res.total_attacks}</p><p class="ks">${res.models_tested} mô hình × 5 kỹ thuật</p></article>
          <article class="kpi-tile" style="border-top-color:#059669"><p class="kl">Bền vững (Không lá chắn)</p><p class="kv" style="color:#059669">${pct(res.robust_count / Math.max(res.total_attacks, 1), 1)}</p><p class="ks">${res.robust_count}/${res.total_attacks} giữ vững</p></article>
          ${
            showDef
              ? `<article class="kpi-tile" style="border-top-color:#1d63ed"><p class="kl">Bền vững (Có lá chắn NLP)</p><p class="kv" style="color:#1d63ed">${pct(res.robust_def_count / Math.max(res.total_attacks, 1), 1)}</p><p class="ks">${res.robust_def_count}/${res.total_attacks} · cứu ${res.recovered_count} ca</p></article>`
              : ""
          }
          <article class="kpi-tile" style="border-top-color:${(showDef ? res.bypassed_def_count : res.bypassed_count) ? "#dc2626" : "#059669"}"><p class="kl">Bị vượt qua</p><p class="kv" style="color:${(showDef ? res.bypassed_def_count : res.bypassed_count) ? "#dc2626" : "#059669"}">${showDef ? res.bypassed_def_count : res.bypassed_count}</p><p class="ks">Bypass sau phòng thủ</p></article>
        </section>
        <section class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Mô hình</th>
                <th>Kỹ thuật tấn công</th>
                <th>P gốc</th>
                <th>Trạng thái gốc</th>
                ${showDef ? "<th>P sau lá chắn</th><th>Sau lá chắn</th>" : ""}
              </tr>
            </thead>
            <tbody>
              ${res.rows
                .map(
                  (r) => `
                <tr>
                  <td><strong>${esc(r.model)}</strong></td>
                  <td>${esc(r.technique)}</td>
                  <td class="mono">${pct(r.p_phishing, 2)}</td>
                  <td>${statusBadge(r.status)}</td>
                  ${showDef ? `<td class="mono">${pct(r.p_phishing_def, 2)}</td><td>${statusBadge(r.status_def)}</td>` : ""}
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </section>
        <details class="sub-card">
          <summary style="font-weight:600;font-size:.84rem;cursor:pointer">So sánh văn bản sau biến đổi vs. sau khi Lá chắn NLP khôi phục</summary>
          ${res.variants
            .slice(1)
            .map(
              (v) => `
            <p style="margin:12px 0 4px 0;font-weight:600;font-size:.8rem">${esc(v.name)} ${
                v.defense_steps?.length ? `<small style="color:var(--blue-600)">(${esc(v.defense_steps.join(" · "))})</small>` : ""
              }</p>
            <pre class="code-block">Tấn công:  ${esc(v.text)}\nKhôi phục: ${esc(v.normalized || v.text)}</pre>`
            )
            .join("")}
        </details>
      `;
      box.hidden = false;
    } catch (e) {
      toast(e.message, true);
    } finally {
      setBusy(btn, false);
    }
  }

  /* ------------------------------------------------------------------ VIEW 5: Model Metrics */
  function renderMetricsView() {
    const M = state.bootstrap?.metrics || {};
    const keys = Object.keys(M);
    const box = $("#metrics-body");
    if (!keys.length) {
      box.innerHTML = `<p class="sub-card">Chưa có tệp <code>models/metrics_*.json</code>. Hãy chạy huấn luyện trước.</p>`;
      return;
    }
    const bestKey = keys.reduce((a, b) => (M[a].test.macro_f1 >= M[b].test.macro_f1 ? a : b));
    if (!M[state.selectedMetricsModel]) state.selectedMetricsModel = bestKey;
    const selKey = state.selectedMetricsModel;
    const sel = M[selKey];

    const modelName = (k) => (state.bootstrap.models.find((x) => x.key === k) || {}).name || k;

    const lbCards = keys
      .map((k) => {
        const t = M[k].test;
        const v = M[k].val || {};
        const isBest = k === bestKey;
        return `
          <article class="sub-card" style="${isBest ? "border-color:var(--blue-600);box-shadow:var(--shadow-hover)" : ""}">
            <header style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px">
              <strong style="font-size:.88rem">${esc(modelName(k))}</strong>
              ${isBest ? `<span class="sev-pill" style="background:var(--blue-600);margin:0">Tốt nhất</span>` : ""}
            </header>
            <dl class="sys-dl" style="margin:0;padding-top:8px">
              <div><dt>Test Macro-F1</dt><dd class="val-blue">${pct(t.macro_f1, 2)}</dd></div>
              <div><dt>Test Accuracy</dt><dd>${pct(t.accuracy, 2)}</dd></div>
              <div><dt>Recall Phishing</dt><dd class="val-red">${pct(t.per_class.phishing.recall, 2)}</dd></div>
              <div><dt>FPR ham→phishing</dt><dd class="val-green">${pct(t.fpr_ham_as_phishing, 2)}</dd></div>
              <div><dt>Val Macro-F1</dt><dd>${pct(v.macro_f1 || 0, 2)}</dd></div>
              <div><dt>Train time</dt><dd>${Number(M[k].train_time_sec || 0).toFixed(1)}s</dd></div>
            </dl>
          </article>
        `;
      })
      .join("");

    // Robustness comparison table
    const pCodes = ["clean", ...state.bootstrap.perturbations];
    const pLabel = (c) => (c === "clean" ? "Gốc (Clean)" : state.bootstrap.perturbation_vi[c] || c);
    const rbRows = pCodes
      .map((c) => {
        const tds = keys
          .map((k) => {
            const val = M[k].robustness?.[c];
            return `<td class="mono">${val !== undefined ? pct(val, 2) : "—"}</td>`;
          })
          .join("");
        return `<tr><td>${esc(pLabel(c))}</td>${tds}</tr>`;
      })
      .join("");

    // Per-source accuracy bars for selected model
    const srcEntries = Object.entries(sel.test.per_source_accuracy || {}).sort((a, b) => b[1].accuracy - a[1].accuracy);
    const srcBars = srcEntries
      .map(
        ([s, v]) => `
        <article class="pbar">
          <header class="pbar-head"><span>${esc(s)} <small>(n=${v.n})</small></span><b style="color:var(--blue-600)">${pct(v.accuracy, 2)}</b></header>
          <span class="pbar-track" style="display:block"><span class="pbar-fill" style="display:block;width:${(v.accuracy * 100).toFixed(1)}%;background:var(--blue-600)"></span></span>
        </article>`
      )
      .join("");

    box.innerHTML = `
      <section class="grid-3">${lbCards}</section>

      <section>
        <h3 class="sec-subhead"><span>So sánh độ bền trước tấn công né tránh (Macro-F1 Test)</span></h3>
        <section class="table-scroll">
          <table class="data-table">
            <thead><tr><th>Biến đổi</th>${keys.map((k) => `<th>${esc(modelName(k))}</th>`).join("")}</tr></thead>
            <tbody>${rbRows}</tbody>
          </table>
        </section>
      </section>

      <section>
        <h3 class="sec-subhead"><span>Phân tích chuyên sâu theo mô hình</span></h3>
        <nav class="sub-tabs" id="metrics-model-tabs" aria-label="Chọn mô hình xem chi tiết">
          ${keys
            .map(
              (k) =>
                `<button type="button" class="sub-tab${k === selKey ? " is-active" : ""}" data-mkey="${esc(k)}">${esc(modelName(k))}</button>`
            )
            .join("")}
        </nav>
        <section class="split-2">
          <article class="sub-card">
            <h4>Ma trận nhầm lẫn Test · ${esc(modelName(selKey))}</h4>
            ${renderConfusionMatrix(sel.test.confusion, sel.test.labels)}
          </article>
          <article class="sub-card">
            <h4>Độ chính xác theo nguồn dữ liệu (Test)</h4>
            ${srcBars}
          </article>
        </section>
      </section>
    `;

    $$("#metrics-model-tabs .sub-tab", box).forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedMetricsModel = btn.dataset.mkey;
        renderMetricsView();
      });
    });
  }

  /* ------------------------------------------------------------------ VIEW 6: Audit Log */
  function renderAuditLog() {
    const box = $("#subview-log");
    if (!state.history.length) {
      box.innerHTML = `<p class="sub-card">Chưa có lượt phân tích nào trong phiên làm việc này. Hãy quét thử một email ở tab <strong>Phân tích Email</strong>.</p>`;
      return;
    }
    const rev = [...state.history].reverse();
    box.innerHTML = `
      <section class="table-scroll" style="max-height:360px">
        <table class="data-table">
          <thead><tr><th>Thời gian</th><th>Mô hình</th><th>Tiêu đề / trích đoạn</th><th>Nhãn</th><th>Mức SOC</th><th>P(phish)</th><th>URL</th></tr></thead>
          <tbody>
            ${rev
              .map(
                (h) => `
              <tr>
                <td class="mono">${esc(h.time)}</td>
                <td>${esc(h.model)}</td>
                <td>${esc(h.preview)}</td>
                <td><strong>${esc(h.label)}</strong></td>
                <td class="mono">${esc(h.level)}</td>
                <td class="mono">${Number(h.p_phishing).toFixed(3)}</td>
                <td class="mono">${h.urls}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </section>
      <p class="form-actions" style="margin-top:12px">
        <button type="button" class="btn btn-outline" id="btn-export-log"><svg class="ic" aria-hidden="true"><use href="#ic-download"/></svg><span>Tải nhật ký SOC (CSV)</span></button>
        <button type="button" class="btn btn-outline" id="btn-clear-log"><svg class="ic" aria-hidden="true"><use href="#ic-trash"/></svg><span>Xóa nhật ký phiên</span></button>
      </p>
    `;

    $("#btn-export-log", box)?.addEventListener("click", () => {
      const header = ["Thoi gian", "Mo hinh", "Tieu de", "Nhan", "Muc SOC", "P(phishing)", "So URL"];
      const lines = [header.join(",")].concat(
        rev.map((h) => [h.time, `"${h.model}"`, `"${String(h.preview).replace(/"/g, '""')}"`, `"${h.label}"`, h.level, h.p_phishing, h.urls].join(","))
      );
      downloadBlob("\uFEFF" + lines.join("\n"), "soc_audit_log.csv", "text/csv;charset=utf-8");
    });
    $("#btn-clear-log", box)?.addEventListener("click", () => {
      state.history = [];
      updateSessionPill();
      renderAuditLog();
    });
  }

  /* ------------------------------------------------------------------ Network Helpers */
  async function postJson(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Yêu cầu thất bại.");
    return data;
  }

  function setBusy(btn, busy, label = "") {
    if (!btn) return;
    if (busy) {
      btn.dataset.origHtml = btn.innerHTML;
      btn.disabled = true;
      btn.innerHTML = `<span class="spinner" aria-hidden="true"></span><span>${esc(label)}</span>`;
    } else {
      btn.disabled = false;
      if (btn.dataset.origHtml) btn.innerHTML = btn.dataset.origHtml;
    }
  }

  function showParsedBanner(parsed) {
    state.parsedFile = parsed;
    $("#email-subject").value = parsed.subject || "";
    $("#email-body").value = parsed.body || "";
    const banner = $("#parsed-file-banner");
    banner.innerHTML = `
      <header style="display:flex;justify-content:space-between;align-items:center;gap:8px">
        <strong>Đã nạp tệp: <code>${esc(parsed.filename || "email")}</code></strong>
        <button type="button" class="btn btn-outline" id="btn-dismiss-parsed" style="padding:3px 10px;font-size:.73rem">Đóng header</button>
      </header>
      ${renderAuthStrip(parsed.auth_status)}
      <p style="margin:0;font-size:.76rem;color:var(--ink-secondary)">
        <strong>From:</strong> <code>${esc(parsed.sender || "—")}</code> ·
        <strong>Reply-To:</strong> <code>${esc(parsed.reply_to || "—")}</code>
      </p>
    `;
    banner.hidden = false;
    $("#btn-dismiss-parsed", banner)?.addEventListener("click", () => {
      state.parsedFile = null;
      banner.hidden = true;
    });
    toast(`Đã trích xuất nội dung & header từ ${parsed.filename || "tệp"}`);
  }

  async function uploadSingleFile(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const resp = await fetch("/api/parse-file", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Không đọc được tệp.");
      showParsedBanner(data);
    } catch (e) {
      toast(e.message, true);
    }
  }

  /* ------------------------------------------------------------------ Bootstrap & Wiring */
  async function init() {
    initTheme();

    // Sliders fill + live output sync
    [
      ["#cfg-url-weight", "#out-url-weight", (v) => Number(v).toFixed(2)],
      ["#cfg-threshold", "#out-threshold", (v) => Number(v).toFixed(2)],
      ["#cfg-topk", "#out-topk", (v) => String(Math.round(Number(v)))],
    ].forEach(([inSel, outSel, fmt]) => {
      const inp = $(inSel);
      const out = $(outSel);
      const sync = () => {
        out.textContent = fmt(inp.value);
        updateRangeFill(inp);
        refreshSystemCard();
      };
      inp.addEventListener("input", sync);
      sync();
    });

    $("#cfg-model").addEventListener("change", refreshSystemCard);
    $("#cfg-url-method").addEventListener("change", () => {
      $("#cfg-url-weight").disabled = $("#cfg-url-method").value === "off";
      refreshSystemCard();
    });
    $("#cfg-explain").addEventListener("change", () => {
      $("#cfg-topk").disabled = !$("#cfg-explain").checked;
    });

    // Navigation bindings (sidebar + module tabs + help button)
    $$("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view, btn.dataset.sub || null));
    });
    $$("#panel-playbook .sub-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchPlaybookSub(btn.dataset.subview));
    });
    $("#btn-help").addEventListener("click", () => switchView("playbook", "guide"));

    // Sidebar collapse & mobile drawer
    $("#btn-sidebar-collapse").addEventListener("click", () => {
      document.body.classList.toggle("sidebar-collapsed");
    });
    $("#btn-mobile-menu").addEventListener("click", () => {
      const open = document.body.classList.toggle("mobile-nav-open");
      $("#btn-mobile-menu").setAttribute("aria-expanded", String(open));
    });

    // Sample file dropdown menu
    const btnSampleMenu = $("#btn-sample-menu");
    const sampleMenu = $("#sample-file-menu");
    btnSampleMenu.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = sampleMenu.hidden;
      sampleMenu.hidden = !willOpen;
      btnSampleMenu.setAttribute("aria-expanded", String(willOpen));
    });
    document.addEventListener("click", () => {
      sampleMenu.hidden = true;
      btnSampleMenu.setAttribute("aria-expanded", "false");
    });

    // File upload + drag & drop
    $("#file-upload").addEventListener("change", (e) => {
      uploadSingleFile(e.target.files?.[0]);
      e.target.value = "";
    });
    const dz = $("#email-dropzone");
    ["dragenter", "dragover"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.add("is-dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.remove("is-dragover");
      })
    );
    dz.addEventListener("drop", (e) => uploadSingleFile(e.dataTransfer?.files?.[0]));

    // Clear button
    $("#btn-clear").addEventListener("click", () => {
      $("#email-subject").value = "";
      $("#email-body").value = "";
      state.parsedFile = null;
      $("#parsed-file-banner").hidden = true;
      $("#email-result").hidden = true;
      $$(".scenario-btn").forEach((b) => b.classList.remove("is-selected"));
    });

    // Email analyze submit
    $("#email-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const subject = $("#email-subject").value;
      const body = $("#email-body").value;
      if (!subject.trim() && !body.trim()) {
        toast("Hãy chọn một kịch bản kiểm thử, tải tệp hoặc dán nội dung email.", true);
        return;
      }
      const btn = $("#btn-analyze");
      setBusy(btn, true, "Đang quét mối đe dọa...");
      try {
        const cfg = getConfig();
        const r = await postJson("/api/analyze", {
          subject,
          body,
          ...cfg,
          compare: $("#chk-compare").checked,
          sender: state.parsedFile?.sender || "",
          reply_to: state.parsedFile?.reply_to || "",
          auth_status: state.parsedFile?.auth_status || null,
          alignment: state.parsedFile?.alignment || null,
          header_flags: state.parsedFile?.header_flags || [],
        });
        state.history.push({
          time: r.timestamp,
          model: r.model_name,
          preview: (subject || r.text).slice(0, 65),
          label: r.pred_vi,
          level: r.threat.level,
          p_phishing: r.final_probs.phishing,
          urls: r.urls.length,
        });
        updateSessionPill();
        renderEmailResult(r);
      } catch (err) {
        toast(err.message, true);
      } finally {
        setBusy(btn, false);
      }
    });

    // URL view bindings
    $("#url-form").addEventListener("submit", handleUrlScan);
    $("#btn-load-preset-urls").addEventListener("click", () => {
      if (state.bootstrap?.preset_urls) {
        $("#url-input").value = state.bootstrap.preset_urls.join("\n");
      }
    });

    // Batch view bindings
    $$(".preset-tile").forEach((btn) => {
      btn.addEventListener("click", () => {
        runBatch({ preset: btn.dataset.preset, ...getConfig() }, false);
      });
    });
    $("#batch-file-upload").addEventListener("change", (e) => {
      const files = Array.from(e.target.files || []);
      if (!files.length) return;
      const cfg = getConfig();
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f));
      fd.append("model_key", cfg.model_key);
      fd.append("use_url", String(cfg.use_url));
      fd.append("url_method", cfg.url_method);
      fd.append("url_weight", String(cfg.url_weight));
      fd.append("threshold", String(cfg.threshold));
      runBatch(fd, true);
      e.target.value = "";
    });

    // Adversarial form
    $("#adv-form").addEventListener("submit", handleAdversarial);

    // Fetch bootstrap metadata from backend
    try {
      const resp = await fetch("/api/bootstrap");
      const data = await resp.json();
      state.bootstrap = data;

      $("#sb-device").textContent = data.device;
      $("#sb-models").textContent = `${data.ready_count}/${data.total_count} NLP`;

      // Populate model selector with availability
      const sel = $("#cfg-model");
      sel.innerHTML = data.models
        .map(
          (m) =>
            `<option value="${esc(m.key)}"${!m.ready ? " disabled" : ""}>${esc(m.name)}${m.ready ? "" : " (chưa train)"}</option>`
        )
        .join("");
      const firstReady = data.models.find((m) => m.key === "phobert" && m.ready) || data.models.find((m) => m.ready);
      if (firstReady) sel.value = firstReady.key;

      // Render 6 pastel scenario cards
      const sList = $("#scenario-list");
      sList.innerHTML = data.samples
        .map(
          (s) => `
          <li>
            <button type="button" class="scenario-btn tone-${esc(s.tone)}" data-sample-id="${esc(s.id)}">
              <svg class="ic" aria-hidden="true"><use href="#ic-${esc(s.icon)}"/></svg>
              <span><strong>${esc(s.tag)}</strong><small>${esc(s.title)}</small></span>
            </button>
          </li>`
        )
        .join("");

      $$(".scenario-btn", sList).forEach((btn) => {
        btn.addEventListener("click", () => {
          const s = data.samples.find((x) => x.id === btn.dataset.sampleId);
          if (!s) return;
          state.parsedFile = null;
          $("#parsed-file-banner").hidden = true;
          $("#email-subject").value = s.subject;
          $("#email-body").value = s.body;
          $$(".scenario-btn", sList).forEach((b) => b.classList.toggle("is-selected", b === btn));
        });
      });

      // Populate sample file dropdown
      sampleMenu.innerHTML = data.sample_files
        .map(
          (sf) =>
            `<li role="none"><button type="button" role="menuitem" data-sf="${esc(sf.name)}">${esc(sf.label)}</button></li>`
        )
        .join("");
      $$("button[data-sf]", sampleMenu).forEach((btn) => {
        btn.addEventListener("click", async () => {
          sampleMenu.hidden = true;
          try {
            const parsed = await postJson("/api/parse-file", { sample_name: btn.dataset.sf });
            showParsedBanner(parsed);
          } catch (e) {
            toast(e.message, true);
          }
        });
      });

      refreshSystemCard();
    } catch (e) {
      toast("Không kết nối được API máy chủ SOC Shield.", true);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
