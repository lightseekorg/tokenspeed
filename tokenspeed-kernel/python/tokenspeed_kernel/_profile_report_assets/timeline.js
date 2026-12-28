/* Focused Layer Timeline Renderer (Canvas, Zoom/Pan, Synchronized 3-Track View)
 * Tracks:
 *   1. Layer Span (wall time)
 *   2. TokenSpeed Op Track (colored by module, shows MFU/MBU on hover)
 *   3. GPU Stream CUDA Kernels / Memcpy / Memset (one lane per CUDA stream)
 */

window.TSTimeline = (function () {
  function fmtUs(us) {
    if (us === null || us === undefined || isNaN(us)) return "—";
    if (us >= 1000) return (us / 1000).toFixed(2) + " ms";
    if (us >= 10) return us.toFixed(1) + " µs";
    return us.toFixed(2) + " µs";
  }

  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function kernelKindLabel(cat) {
    if (cat === "gpu_memcpy") return "GPU Memcpy";
    if (cat === "gpu_memset") return "GPU Memset";
    return "CUDA Kernel";
  }

  function create(container, options) {
    const {
      timeline,
      moduleColors,
      layerLabel,
      onSelectOp = null,
      onHover = null,
    } = options;

    container.innerHTML = "";
    if (!timeline || !timeline.dur_us || timeline.dur_us <= 0) {
      container.innerHTML = `<div class="empty-state">No timeline details are available for this view (no matching <code>cupti.trace.json.gz</code> events were found).</div>`;
      return null;
    }

    const totalDur = timeline.dur_us;
    const ops = timeline.ops || [];
    const kernels = timeline.kernels || [];
    const streams = Array.from(new Set(kernels.map((k) => k.stream ?? 0))).sort((a, b) => a - b);
    if (!streams.length) streams.push(0);

    // Chronological event index for keyboard navigation across ops and GPU launches.
    const navItems = [
      ...ops.map((o, idx) => ({
        kind: "op",
        data: o,
        t0: o.rel_ts_us ?? 0,
        dur: o.dur_us ?? 0,
        label: `[Op] ${o.friendly_name} (+${fmtUs(o.rel_ts_us)}, ${fmtUs(o.dur_us)})`,
        order: 0,
        idx,
      })),
      ...kernels.map((k, idx) => ({
        kind: "kernel",
        data: k,
        t0: k.rel_ts_us ?? 0,
        dur: k.dur_us ?? 0,
        label: `[${kernelKindLabel(k.cat)} S${k.stream ?? 0}] ${k.short_name} (+${fmtUs(k.rel_ts_us)}, ${fmtUs(k.dur_us)})`,
        order: 1,
        idx,
      })),
    ].sort((a, b) => a.t0 - b.t0 || a.order - b.order || a.idx - b.idx);

    let viewStart = 0;
    let viewEnd = totalDur;
    let highlightOpName = null;
    let selectedItem = null;
    let selectedNavIdx = -1;
    let isDragging = false;
    let dragStartX = 0;
    let dragStartView0 = 0;
    let dragStartView1 = 0;

    const eventSelectOpts = [
      `<option value="-1">Select timeline event (${navItems.length})...</option>`,
      ...navItems.map((it, i) => `<option value="${i}">${escHtml(it.label)}</option>`),
    ].join("");

    const toolbar = document.createElement("div");
    toolbar.className = "timeline-toolbar";
    toolbar.innerHTML = `
      <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
        <span style="font-weight:700; font-size:12.5px; color:#0f172a;">Focused Timeline · ${escHtml(layerLabel)}</span>
        <span class="num" style="font-size:11.5px; color:#64748b;" data-role="span-info"></span>
      </div>
      <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
        <span style="font-size:11px; color:#64748b;">Scroll to zoom · Drag to pan · Arrow keys or list to inspect</span>
        <button type="button" class="btn btn-sm" data-act="prev-event" title="Previous event (Left Arrow)">‹ Prev</button>
        <label class="sr-only" for="tl-event-select">Inspect timeline event</label>
        <select id="tl-event-select" class="ctrl-select" style="max-width:250px; height:26px; font-size:11.5px;" data-role="event-select">${eventSelectOpts}</select>
        <button type="button" class="btn btn-sm" data-act="next-event" title="Next event (Right Arrow)">Next ›</button>
        <button type="button" class="btn btn-sm" data-act="zoom-in">Zoom In +</button>
        <button type="button" class="btn btn-sm" data-act="zoom-out">Zoom Out −</button>
        <button type="button" class="btn btn-sm" data-act="reset">Reset View</button>
      </div>
    `;

    const canvasWrap = document.createElement("div");
    canvasWrap.className = "timeline-canvas-wrap";
    const canvas = document.createElement("canvas");
    canvas.className = "timeline-canvas";
    canvas.tabIndex = 0;
    canvas.setAttribute("role", "application");
    canvas.setAttribute(
      "aria-label",
      `Focused timeline for ${layerLabel}. Use Left and Right arrows to step through events, plus and minus to zoom, 0 to reset.`
    );
    canvasWrap.appendChild(canvas);

    const inspector = document.createElement("div");
    inspector.className = "timeline-inspector";
    inspector.setAttribute("aria-live", "polite");
    const defaultInspectorHtml = `<span>Click any <strong>Op</strong> or <strong>GPU Event</strong> on the timeline (or use the event selector / Left and Right arrow keys) to inspect details and highlight the table.</span>`;
    inspector.innerHTML = defaultInspectorHtml;

    container.appendChild(toolbar);
    container.appendChild(canvasWrap);
    container.appendChild(inspector);

    const spanInfoEl = toolbar.querySelector('[data-role="span-info"]');
    const eventSelectEl = toolbar.querySelector('[data-role="event-select"]');

    const LABEL_W = 112;
    const RULER_H = 26;
    const TRACK_H = 30;
    const TRACK_GAP = 6;
    const tracks = [
      { kind: "layer", label: "Layer Span", y: RULER_H + 6, h: 24 },
      { kind: "op", label: "TokenSpeed Ops", y: RULER_H + 36, h: TRACK_H },
    ];
    streams.forEach((sid, idx) => {
      tracks.push({
        kind: "stream",
        stream: sid,
        label: `GPU Stream ${sid}`,
        y: RULER_H + 36 + TRACK_H + 10 + idx * (TRACK_H + TRACK_GAP),
        h: TRACK_H - 2,
      });
    });
    const totalH = tracks[tracks.length - 1].y + tracks[tracks.length - 1].h + 14;

    let hitRects = [];
    let logicalW = 960;
    let currentLabelW = LABEL_W;

    function getCanvasCoords(evt) {
      const rect = canvas.getBoundingClientRect();
      const scaleX = rect.width > 0 ? logicalW / rect.width : 1;
      const scaleY = rect.height > 0 ? totalH / rect.height : 1;
      return {
        x: (evt.clientX - rect.left) * scaleX,
        y: (evt.clientY - rect.top) * scaleY,
        scaleX,
      };
    }

    function ensureVisible(t0, dur) {
      const t1 = t0 + dur;
      if (t0 >= viewStart && t1 <= viewEnd) return;
      const span = Math.max(1e-3, viewEnd - viewStart);
      if (dur > span) {
        viewStart = Math.max(0, t0);
        viewEnd = Math.min(totalDur, t1);
        return;
      }
      const mid = t0 + 0.5 * dur;
      viewStart = Math.max(0, mid - 0.5 * span);
      viewEnd = Math.min(totalDur, viewStart + span);
      if (viewEnd - viewStart < span) {
        viewStart = Math.max(0, viewEnd - span);
      }
    }

    function applySelection(hit, { panIntoView = false } = {}) {
      selectedItem = hit;
      if (hit) {
        selectedNavIdx = navItems.findIndex(
          (it) => it.kind === hit.kind && it.data === hit.data
        );
      } else {
        selectedNavIdx = -1;
      }
      if (eventSelectEl) {
        eventSelectEl.value = String(selectedNavIdx);
      }
      if (hit && hit.kind === "op") {
        const o = hit.data;
        highlightOpName = o.op_name;
        if (panIntoView) ensureVisible(o.rel_ts_us ?? 0, o.dur_us ?? 0);
        const mfuStr = o.mfu !== null && o.mfu !== undefined ? (o.mfu * 100).toFixed(2) + "%" : "—";
        const mbuStr = o.mbu !== null && o.mbu !== undefined ? (o.mbu * 100).toFixed(2) + "%" : "—";
        inspector.innerHTML = `
          <div><strong>Op:</strong> ${escHtml(o.friendly_name)} <span class="op-raw">(${escHtml(o.op_name)})</span> · <strong>Module:</strong> ${escHtml(o.module)}</div>
          <div class="num">Start +${fmtUs(o.rel_ts_us)} · Duration <strong>${fmtUs(o.dur_us)}</strong> · MFU <strong>${mfuStr}</strong> · Est.MBU <strong>${mbuStr}</strong></div>
        `;
        if (onSelectOp) onSelectOp(o.op_name);
      } else if (hit && hit.kind === "kernel") {
        const k = hit.data;
        if (panIntoView) ensureVisible(k.rel_ts_us ?? 0, k.dur_us ?? 0);
        const gridStr = k.grid ? `[${k.grid.join(",")}]` : "—";
        const blkStr = k.block ? `[${k.block.join(",")}]` : "—";
        const fullName = k.full_name || k.name || k.short_name || "";
        const kindLabel = kernelKindLabel(k.cat);
        inspector.innerHTML = `
          <div><strong>${escHtml(kindLabel)}:</strong> <span class="kernel-name-mono" title="${escHtml(fullName)}">${escHtml(k.short_name)}</span></div>
          <div class="num">Stream ${escHtml(k.stream)} · Start +${fmtUs(k.rel_ts_us)} · Duration <strong>${fmtUs(k.dur_us)}</strong> · Grid ${escHtml(gridStr)} · Block ${escHtml(blkStr)} · Regs ${escHtml(k.regs ?? "—")} · SMem ${escHtml(k.smem ?? "—")}B</div>
        `;
      } else {
        highlightOpName = null;
        inspector.innerHTML = defaultInspectorHtml;
        if (onSelectOp) onSelectOp(null);
      }
      draw();
    }

    function stepSelection(delta) {
      if (!navItems.length) return;
      let nextIdx = selectedNavIdx + delta;
      if (selectedNavIdx < 0) {
        nextIdx = delta > 0 ? 0 : navItems.length - 1;
      } else if (nextIdx < 0) {
        nextIdx = navItems.length - 1;
      } else if (nextIdx >= navItems.length) {
        nextIdx = 0;
      }
      const item = navItems[nextIdx];
      applySelection({ kind: item.kind, data: item.data }, { panIntoView: true });
    }

    function draw() {
      const dpr = window.devicePixelRatio || 1;
      const wrapRect = canvasWrap.getBoundingClientRect();
      const cssWidth = wrapRect.width || canvasWrap.clientWidth || 960;
      const width = Math.max(120, Math.floor(cssWidth));
      logicalW = width;
      currentLabelW = Math.min(LABEL_W, Math.max(48, Math.floor(width * 0.3)));
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(totalH * dpr);
      canvas.style.height = totalH + "px";

      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, totalH);

      const plotX = currentLabelW;
      const plotW = Math.max(20, width - currentLabelW - 12);
      const span = Math.max(1e-3, viewEnd - viewStart);
      const tToX = (t) => plotX + ((t - viewStart) / span) * plotW;

      spanInfoEl.textContent = `Window [${fmtUs(viewStart)} .. ${fmtUs(viewEnd)}] · Span ${fmtUs(span)} · ${ops.length} Ops / ${kernels.length} GPU Events`;

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, width, totalH);

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, currentLabelW, totalH);
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(currentLabelW, 0);
      ctx.lineTo(currentLabelW, totalH);
      ctx.stroke();

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(currentLabelW, 0, width - currentLabelW, RULER_H);
      ctx.strokeStyle = "#e2e8f0";
      ctx.beginPath();
      ctx.moveTo(0, RULER_H);
      ctx.lineTo(width, RULER_H);
      ctx.stroke();

      const targetTicks = Math.max(4, Math.floor(plotW / 120));
      const rawStep = span / targetTicks;
      const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
      const norm = rawStep / mag;
      const niceStep = (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;
      const firstTick = Math.ceil(viewStart / niceStep) * niceStep;

      ctx.font = "10.5px 'JetBrains Mono', monospace";
      ctx.textBaseline = "middle";
      for (let t = firstTick; t <= viewEnd; t += niceStep) {
        const x = tToX(t);
        if (x < plotX || x > width - 8) continue;
        ctx.strokeStyle = "#f1f5f9";
        ctx.beginPath();
        ctx.moveTo(x, RULER_H);
        ctx.lineTo(x, totalH);
        ctx.stroke();

        ctx.strokeStyle = "#94a3b8";
        ctx.beginPath();
        ctx.moveTo(x, RULER_H - 5);
        ctx.lineTo(x, RULER_H);
        ctx.stroke();

        ctx.fillStyle = "#64748b";
        ctx.fillText("+" + fmtUs(t), x + 3, RULER_H / 2);
      }

      tracks.forEach((tr) => {
        ctx.fillStyle = tr.kind === "stream" ? "#fcfdff" : "#ffffff";
        ctx.fillRect(plotX + 1, tr.y, plotW, tr.h);
        ctx.strokeStyle = "#f1f5f9";
        ctx.strokeRect(plotX + 0.5, tr.y + 0.5, plotW, tr.h);

        ctx.save();
        ctx.beginPath();
        ctx.rect(4, tr.y, currentLabelW - 8, tr.h);
        ctx.clip();
        ctx.fillStyle = "#475569";
        ctx.font = "600 11px Inter, -apple-system, sans-serif";
        ctx.fillText(tr.label, 10, tr.y + tr.h / 2);
        ctx.restore();
      });

      hitRects = [];

      const lTrack = tracks[0];
      const lx0 = Math.max(plotX, tToX(0));
      const lx1 = Math.min(plotX + plotW, tToX(totalDur));
      if (lx1 > lx0) {
        ctx.fillStyle = "#e2e8f0";
        ctx.fillRect(lx0, lTrack.y + 2, lx1 - lx0, lTrack.h - 4);
        ctx.strokeStyle = "#94a3b8";
        ctx.strokeRect(lx0 + 0.5, lTrack.y + 2.5, Math.max(1, lx1 - lx0 - 1), lTrack.h - 5);
        if (lx1 - lx0 > 60) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(lx0 + 4, lTrack.y + 2, lx1 - lx0 - 8, lTrack.h - 4);
          ctx.clip();
          ctx.fillStyle = "#0f172a";
          ctx.font = "600 11px 'JetBrains Mono', monospace";
          ctx.fillText(`${layerLabel} (${fmtUs(totalDur)})`, lx0 + 8, lTrack.y + lTrack.h / 2);
          ctx.restore();
        }
      }

      const opTrack = tracks[1];
      ops.forEach((o) => {
        const t0 = o.rel_ts_us;
        const t1 = t0 + o.dur_us;
        if (t1 < viewStart || t0 > viewEnd) return;
        const x0 = Math.max(plotX, tToX(t0));
        const x1 = Math.min(plotX + plotW, tToX(t1));
        const w = Math.max(1.5, x1 - x0);
        const col = (moduleColors && moduleColors[o.module]) || "#2563eb";
        const isHi = highlightOpName && o.op_name === highlightOpName;
        const isSel = selectedItem && selectedItem.kind === "op" && selectedItem.data === o;

        ctx.fillStyle = col;
        ctx.globalAlpha = highlightOpName && !isHi ? 0.28 : 0.88;
        ctx.fillRect(x0, opTrack.y + 2, w, opTrack.h - 4);
        ctx.globalAlpha = 1;

        ctx.strokeStyle = isSel || isHi ? "#0f172a" : "#ffffff";
        ctx.lineWidth = isSel || isHi ? 1.8 : 0.8;
        ctx.strokeRect(x0 + 0.5, opTrack.y + 2.5, Math.max(1, w - 1), opTrack.h - 5);
        ctx.lineWidth = 1;

        if (w > 46) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(x0 + 3, opTrack.y + 2, w - 6, opTrack.h - 4);
          ctx.clip();
          ctx.fillStyle = "#ffffff";
          ctx.font = "600 10.5px Inter, -apple-system, sans-serif";
          ctx.fillText(o.friendly_name, x0 + 5, opTrack.y + opTrack.h / 2);
          ctx.restore();
        }

        hitRects.push({ x: x0, y: opTrack.y + 2, w, h: opTrack.h - 4, kind: "op", data: o });
      });

      const streamTrackMap = new Map(tracks.filter((t) => t.kind === "stream").map((t) => [t.stream, t]));
      kernels.forEach((k) => {
        const t0 = k.rel_ts_us;
        const t1 = t0 + k.dur_us;
        if (t1 < viewStart || t0 > viewEnd) return;
        const tr = streamTrackMap.get(k.stream ?? 0);
        if (!tr) return;
        const x0 = Math.max(plotX, tToX(t0));
        const x1 = Math.min(plotX + plotW, tToX(t1));
        const w = Math.max(1.4, x1 - x0);
        const isMemcpy = k.cat === "gpu_memcpy";
        const isMemset = k.cat === "gpu_memset";
        const isSel = selectedItem && selectedItem.kind === "kernel" && selectedItem.data === k;

        ctx.fillStyle = isMemcpy ? "#f59e0b" : isMemset ? "#0891b2" : "#334155";
        ctx.globalAlpha = isSel ? 1.0 : 0.82;
        ctx.fillRect(x0, tr.y + 3, w, tr.h - 6);
        ctx.globalAlpha = 1;

        ctx.strokeStyle = isSel ? "#2563eb" : "#ffffff";
        ctx.lineWidth = isSel ? 1.8 : 0.6;
        ctx.strokeRect(x0 + 0.5, tr.y + 3.5, Math.max(1, w - 1), tr.h - 7);
        ctx.lineWidth = 1;

        if (w > 54) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(x0 + 3, tr.y + 3, w - 6, tr.h - 6);
          ctx.clip();
          ctx.fillStyle = "#ffffff";
          ctx.font = "500 10px 'JetBrains Mono', monospace";
          ctx.fillText(k.short_name, x0 + 4, tr.y + tr.h / 2);
          ctx.restore();
        }

        hitRects.push({ x: x0, y: tr.y + 3, w, h: tr.h - 6, kind: "kernel", data: k });
      });
    }

    function hitTest(evt) {
      const { x: mx, y: my } = getCanvasCoords(evt);
      for (let i = hitRects.length - 1; i >= 0; i--) {
        const r = hitRects[i];
        if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) {
          return r;
        }
      }
      return null;
    }

    function zoomAt(factor, centerRatio) {
      const span = viewEnd - viewStart;
      const newSpan = Math.max(Math.min(totalDur, span * factor), Math.min(totalDur, 0.5));
      const centerT = viewStart + span * centerRatio;
      viewStart = Math.max(0, centerT - newSpan * centerRatio);
      viewEnd = Math.min(totalDur, viewStart + newSpan);
      if (viewEnd - viewStart < newSpan) {
        viewStart = Math.max(0, viewEnd - newSpan);
      }
      draw();
    }

    canvas.addEventListener("wheel", (evt) => {
      evt.preventDefault();
      const { x } = getCanvasCoords(evt);
      const plotW = Math.max(1, logicalW - currentLabelW - 12);
      const ratio = Math.max(0, Math.min(1, (x - currentLabelW) / plotW));
      zoomAt(evt.deltaY > 0 ? 1.3 : 1 / 1.3, ratio);
    }, { passive: false });

    canvas.addEventListener("mousedown", (evt) => {
      isDragging = true;
      dragStartX = evt.clientX;
      dragStartView0 = viewStart;
      dragStartView1 = viewEnd;
    });

    function onMouseMove(evt) {
      if (!isDragging) return;
      const rect = canvas.getBoundingClientRect();
      const scaleX = rect.width > 0 ? logicalW / rect.width : 1;
      const plotW = Math.max(1, logicalW - currentLabelW - 12);
      const dx = (evt.clientX - dragStartX) * scaleX;
      const span = dragStartView1 - dragStartView0;
      const dt = (-dx / plotW) * span;
      let ns = dragStartView0 + dt;
      let ne = dragStartView1 + dt;
      if (ns < 0) { ne -= ns; ns = 0; }
      if (ne > totalDur) { ns = Math.max(0, ns - (ne - totalDur)); ne = totalDur; }
      viewStart = ns;
      viewEnd = ne;
      draw();
    }

    function onMouseUp() {
      isDragging = false;
    }

    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);

    canvas.addEventListener("mousemove", (evt) => {
      if (isDragging) return;
      const hit = hitTest(evt);
      canvas.style.cursor = hit ? "pointer" : "grab";
      if (onHover) onHover(evt, hit);
    });

    canvas.addEventListener("mouseleave", () => {
      if (onHover) onHover(null, null);
    });

    canvas.addEventListener("click", (evt) => {
      if (Math.abs(evt.clientX - dragStartX) > 4) return;
      canvas.focus();
      const hit = hitTest(evt);
      applySelection(hit);
    });

    canvas.addEventListener("keydown", (evt) => {
      if (evt.key === "ArrowRight") {
        evt.preventDefault();
        stepSelection(1);
      } else if (evt.key === "ArrowLeft") {
        evt.preventDefault();
        stepSelection(-1);
      } else if (evt.key === "+" || evt.key === "=") {
        evt.preventDefault();
        zoomAt(0.65, 0.5);
      } else if (evt.key === "-" || evt.key === "_") {
        evt.preventDefault();
        zoomAt(1.5, 0.5);
      } else if (evt.key === "0") {
        evt.preventDefault();
        viewStart = 0;
        viewEnd = totalDur;
        applySelection(null);
      } else if (evt.key === "Escape") {
        evt.preventDefault();
        applySelection(null);
      }
    });

    toolbar.querySelector('[data-act="prev-event"]').addEventListener("click", () => stepSelection(-1));
    toolbar.querySelector('[data-act="next-event"]').addEventListener("click", () => stepSelection(1));
    if (eventSelectEl) {
      eventSelectEl.addEventListener("change", (evt) => {
        const idx = parseInt(evt.target.value, 10);
        if (!isNaN(idx) && idx >= 0 && idx < navItems.length) {
          const item = navItems[idx];
          applySelection({ kind: item.kind, data: item.data }, { panIntoView: true });
        } else {
          applySelection(null);
        }
      });
    }

    toolbar.querySelector('[data-act="zoom-in"]').addEventListener("click", () => zoomAt(0.65, 0.5));
    toolbar.querySelector('[data-act="zoom-out"]').addEventListener("click", () => zoomAt(1.5, 0.5));
    toolbar.querySelector('[data-act="reset"]').addEventListener("click", () => {
      viewStart = 0;
      viewEnd = totalDur;
      applySelection(null);
    });

    const ro = new ResizeObserver(() => draw());
    ro.observe(canvasWrap);
    requestAnimationFrame(draw);

    return {
      highlightOp(opName) {
        highlightOpName = opName;
        draw();
      },
      destroy() {
        window.removeEventListener("mousemove", onMouseMove);
        window.removeEventListener("mouseup", onMouseUp);
        ro.disconnect();
      },
    };
  }

  return { create };
})();
