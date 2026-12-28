/* Authoritative SVG Roofline Chart (Log-Log, Publication-Grade Light Style)
 *  - Shaded Memory-Bound (soft blue) vs Compute-Bound (soft warm yellow) regimes
 *  - Solid black physical ceiling + dashed gray engineering ceiling (85% HBM / 80% Tensor)
 *  - Annotated ridge point + vertical drop-lines for key underutilized ops
 *  - Bubble area proportional to single-step cumulative duration
 *  - Smart label placement with collision avoidance & interactive drill-down
 */

window.TSRoofline = (function () {
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function formatDur(us) {
    if (us >= 1000) return (us / 1000).toFixed(2) + " ms";
    if (us >= 10) return us.toFixed(1) + " µs";
    return us.toFixed(2) + " µs";
  }

  function computeCeiling(ai, peakTflops, hbmTbs) {
    return Math.min(peakTflops, ai * hbmTbs);
  }

  function render(container, options) {
    const {
      points,
      hardware,
      ceilingMode = "bf16",
      title = "",
      compact = false,
      legendItems = null,
      onPointClick = null,
      onHover = null,
    } = options;

    container.innerHTML = "";
    const valid = (points || []).filter(
      (p) => p.ai !== null && p.ai !== undefined && p.ai > 0 && p.achieved_tflops > 0 && p.dur_us > 0
    );

    if (!valid.length) {
      container.innerHTML = `<div class="empty-state">No operators with both valid FLOPs and HBM bytes in this view (operators may be purely memory- or communication-bound).</div>`;
      return null;
    }

    const hw = hardware || {};
    const hbmTbs = typeof hw.hbm_tbs === "number" && hw.hbm_tbs > 0 ? hw.hbm_tbs : null;
    const rawPeak = ceilingMode === "fp8" ? hw.fp8_tflops : hw.bf16_tflops;
    const peakTflops = typeof rawPeak === "number" && rawPeak > 0 ? rawPeak : null;
    const rawAlt = ceilingMode === "fp8" ? hw.bf16_tflops : hw.fp8_tflops;
    const altPeak = typeof rawAlt === "number" && rawAlt > 0 ? rawAlt : null;
    const modeTag = ceilingMode === "fp8" ? "FP8" : "BF16";
    const peakLabel = peakTflops !== null ? `${modeTag} ${peakTflops} TFLOP/s` : `${modeTag} Peak unavailable`;
    const hasFullCeiling = hbmTbs !== null && peakTflops !== null;
    const ridgeAI = hasFullCeiling ? peakTflops / hbmTbs : null;

    const W = compact ? 760 : 1240;
    const H = compact ? 420 : 600;
    const margin = compact
      ? { top: 44, right: 24, bottom: 54, left: 66 }
      : { top: 48, right: 32, bottom: 62, left: 78 };
    const plotW = W - margin.left - margin.right;
    const plotH = H - margin.top - margin.bottom;

    const ais = valid.map((p) => p.ai).concat(ridgeAI !== null ? [ridgeAI] : []);
    const tfs = valid.map((p) => p.achieved_tflops).concat(peakTflops !== null ? [peakTflops] : []);
    const minAI = Math.pow(10, Math.floor(Math.log10(Math.max(1e-6, Math.min(...ais) * 0.55))));
    let maxAI = Math.pow(10, Math.ceil(Math.log10(Math.max(1e-5, Math.max(...ais) * 2.2))));
    if (maxAI <= minAI) maxAI = minAI * 10;
    const minTF = Math.pow(10, Math.floor(Math.log10(Math.max(1e-6, Math.min(...tfs) * 0.5))));
    let maxTF = Math.pow(
      10,
      Math.ceil(Math.log10(Math.max(1e-5, peakTflops !== null ? peakTflops * 1.9 : 0, Math.max(...tfs) * 1.5)))
    );
    if (maxTF <= minTF) maxTF = minTF * 10;

    const logMinX = Math.log10(minAI);
    const logMaxX = Math.log10(maxAI);
    const logMinY = Math.log10(minTF);
    const logMaxY = Math.log10(maxTF);

    const xScale = (ai) => margin.left + ((Math.log10(ai) - logMinX) / (logMaxX - logMinX)) * plotW;
    const yScale = (tf) => margin.top + plotH - ((Math.log10(tf) - logMinY) / (logMaxY - logMinY)) * plotH;

    const svg = el("svg", {
      viewBox: `0 0 ${W} ${H}`,
      xmlns: SVG_NS,
      style: "background:#ffffff; font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;",
    });

    const clipId = "rf-clip-" + Math.random().toString(36).slice(2, 8);
    const defs = el("defs");
    const clip = el("clipPath", { id: clipId });
    clip.appendChild(el("rect", { x: margin.left, y: margin.top, width: plotW, height: plotH }));
    defs.appendChild(clip);
    svg.appendChild(defs);

    if (title) {
      svg.appendChild(
        el(
          "text",
          {
            x: W / 2,
            y: 26,
            "text-anchor": "middle",
            "font-size": compact ? 13.5 : 16,
            "font-weight": 700,
            fill: "#0f172a",
          },
          title
        )
      );
    }

    const ridgeX = ridgeAI !== null ? Math.max(margin.left, Math.min(margin.left + plotW, xScale(ridgeAI))) : null;
    if (hasFullCeiling && ridgeX !== null) {
      svg.appendChild(
        el("rect", {
          x: margin.left,
          y: margin.top,
          width: Math.max(0, ridgeX - margin.left),
          height: plotH,
          fill: "#f0f7ff",
          opacity: 0.72,
        })
      );
      svg.appendChild(
        el("rect", {
          x: ridgeX,
          y: margin.top,
          width: Math.max(0, margin.left + plotW - ridgeX),
          height: plotH,
          fill: "#fefce8",
          opacity: 0.68,
        })
      );
    } else {
      svg.appendChild(
        el("rect", {
          x: margin.left,
          y: margin.top,
          width: plotW,
          height: plotH,
          fill: "#f8fafc",
          opacity: 0.65,
        })
      );
    }

    const gGrid = el("g", { class: "rf-grid" });
    const minPowX = Math.ceil(logMinX);
    const maxPowX = Math.floor(logMaxX);
    for (let p = Math.floor(logMinX); p <= Math.ceil(logMaxX); p++) {
      for (let m = 1; m <= 9; m++) {
        const val = m * Math.pow(10, p);
        if (val < minAI || val > maxAI) continue;
        const x = xScale(val);
        gGrid.appendChild(
          el("line", {
            x1: x,
            y1: margin.top,
            x2: x,
            y2: margin.top + plotH,
            stroke: m === 1 ? "#cbd5e1" : "#e2e8f0",
            "stroke-width": m === 1 ? 1 : 0.6,
            "stroke-dasharray": m === 1 ? null : "2,2",
          })
        );
      }
    }
    for (let p = Math.floor(logMinY); p <= Math.ceil(logMaxY); p++) {
      for (let m = 1; m <= 9; m++) {
        const val = m * Math.pow(10, p);
        if (val < minTF || val > maxTF) continue;
        const y = yScale(val);
        gGrid.appendChild(
          el("line", {
            x1: margin.left,
            y1: y,
            x2: margin.left + plotW,
            y2: y,
            stroke: m === 1 ? "#cbd5e1" : "#e2e8f0",
            "stroke-width": m === 1 ? 1 : 0.6,
            "stroke-dasharray": m === 1 ? null : "2,2",
          })
        );
      }
    }
    svg.appendChild(gGrid);

    if (hasFullCeiling && ridgeX !== null) {
      svg.appendChild(
        el("line", {
          x1: ridgeX,
          y1: margin.top,
          x2: ridgeX,
          y2: margin.top + plotH,
          stroke: "#64748b",
          "stroke-width": 1.3,
          "stroke-dasharray": "3,4",
        })
      );

      if (!compact) {
        svg.appendChild(
          el("text", { x: margin.left + 14, y: margin.top + 22, "font-size": 12.5, "font-weight": 700, fill: "#1e40af" }, "Memory-Bound Regime")
        );
        svg.appendChild(
          el("text", { x: margin.left + 14, y: margin.top + 39, "font-size": 11.5, fill: "#2563eb" }, "Optimization focus: improve HBM bandwidth utilization (MBU)")
        );
        svg.appendChild(
          el("text", { x: ridgeX + 16, y: margin.top + 22, "font-size": 12.5, "font-weight": 700, fill: "#92400e" }, "Compute-Bound Regime")
        );
        svg.appendChild(
          el("text", { x: ridgeX + 16, y: margin.top + 39, "font-size": 11.5, fill: "#b45309" }, "Optimization focus: improve Tensor Core utilization (MFU)")
        );
      } else {
        svg.appendChild(
          el("text", { x: margin.left + 10, y: margin.top + 18, "font-size": 11, "font-weight": 700, fill: "#1e40af" }, "Memory-Bound (MBU)")
        );
        svg.appendChild(
          el("text", { x: Math.min(ridgeX + 10, margin.left + plotW - 150), y: margin.top + 18, "font-size": 11, "font-weight": 700, fill: "#92400e" }, "Compute-Bound (MFU)")
        );
      }
    } else {
      const missingParts = [];
      if (hbmTbs === null) missingParts.push("HBM");
      if (peakTflops === null) missingParts.push(modeTag);
      const badgeTxt = `Peak unavailable (${missingParts.join(" / ")})`;
      const badgeW = Math.max(165, badgeTxt.length * 6.8 + 18);
      svg.appendChild(
        el("rect", {
          x: margin.left + 10,
          y: margin.top + 10,
          width: badgeW,
          height: 24,
          rx: 5,
          fill: "#fffbeb",
          stroke: "#fde68a",
          "stroke-width": 1,
        })
      );
      svg.appendChild(
        el(
          "text",
          {
            x: margin.left + 19,
            y: margin.top + 26,
            "font-size": 11,
            "font-weight": 700,
            fill: "#b45309",
          },
          badgeTxt
        )
      );
    }

    const gRoof = el("g", { "clip-path": `url(#${clipId})` });
    if (hasFullCeiling) {
      if (altPeak !== null && altPeak !== peakTflops && altPeak <= maxTF * 1.05) {
        const altRidge = altPeak / hbmTbs;
        const altPts = [
          [minAI, computeCeiling(minAI, altPeak, hbmTbs)],
          [altRidge, altPeak],
          [maxAI, altPeak],
        ]
          .map(([a, t]) => `${xScale(a).toFixed(1)},${yScale(t).toFixed(1)}`)
          .join(" ");
        gRoof.appendChild(
          el("polyline", {
            points: altPts,
            fill: "none",
            stroke: "#94a3b8",
            "stroke-width": 1.1,
            "stroke-dasharray": "2,4",
            opacity: 0.7,
          })
        );
        const altLabel = ceilingMode === "fp8" ? `BF16 Reference (${altPeak}T)` : `FP8 Reference (${altPeak}T)`;
        gRoof.appendChild(
          el(
            "text",
            {
              x: margin.left + plotW - 8,
              y: yScale(altPeak) - 5,
              "text-anchor": "end",
              "font-size": 10.5,
              fill: "#64748b",
            },
            altLabel
          )
        );
      }

      const engRidge = (peakTflops * 0.8) / (hbmTbs * 0.85);
      const engPts = [
        [minAI, Math.min(peakTflops * 0.8, minAI * hbmTbs * 0.85)],
        [engRidge, peakTflops * 0.8],
        [maxAI, peakTflops * 0.8],
      ]
        .map(([a, t]) => `${xScale(a).toFixed(1)},${yScale(t).toFixed(1)}`)
        .join(" ");
      gRoof.appendChild(
        el("polyline", {
          points: engPts,
          fill: "none",
          stroke: "#64748b",
          "stroke-width": 1.8,
          "stroke-dasharray": "7,5",
        })
      );

      const physPts = [
        [minAI, computeCeiling(minAI, peakTflops, hbmTbs)],
        [ridgeAI, peakTflops],
        [maxAI, peakTflops],
      ]
        .map(([a, t]) => `${xScale(a).toFixed(1)},${yScale(t).toFixed(1)}`)
        .join(" ");
      gRoof.appendChild(
        el("polyline", {
          points: physPts,
          fill: "none",
          stroke: "#0f172a",
          "stroke-width": 2.8,
        })
      );
    } else if (hbmTbs !== null) {
      const bwPts = [
        [minAI, minAI * hbmTbs],
        [maxAI, maxAI * hbmTbs],
      ]
        .map(([a, t]) => `${xScale(a).toFixed(1)},${yScale(t).toFixed(1)}`)
        .join(" ");
      gRoof.appendChild(
        el("polyline", {
          points: bwPts,
          fill: "none",
          stroke: "#0f172a",
          "stroke-width": 2.4,
        })
      );
    } else if (peakTflops !== null) {
      const py = yScale(peakTflops);
      gRoof.appendChild(
        el("line", {
          x1: margin.left,
          y1: py,
          x2: margin.left + plotW,
          y2: py,
          stroke: "#0f172a",
          "stroke-width": 2.4,
        })
      );
    }
    svg.appendChild(gRoof);

    const placedBoxes = [
      { x: margin.left + plotW - (compact ? 180 : 380), y: margin.top + plotH - (compact ? 60 : 115), w: compact ? 180 : 380, h: compact ? 60 : 115 },
    ];

    if (hasFullCeiling && ridgeX !== null) {
      const ridgeY = yScale(peakTflops);
      svg.appendChild(el("circle", { cx: ridgeX, cy: ridgeY, r: 5.5, fill: "#0f172a", stroke: "#ffffff", "stroke-width": 1.5 }));
      const annBoxX = Math.max(margin.left + 190, ridgeX - 185);
      const annBoxY = Math.max(margin.top + 8, ridgeY - 38);
      placedBoxes.push({ x: annBoxX - 4, y: annBoxY - 4, w: 144, h: 44 });
      svg.appendChild(
        el("line", {
          x1: annBoxX + 126,
          y1: annBoxY + 18,
          x2: ridgeX - 7,
          y2: ridgeY - 2,
          stroke: "#334155",
          "stroke-width": 1.2,
        })
      );
      svg.appendChild(
        el("rect", {
          x: annBoxX,
          y: annBoxY,
          width: 132,
          height: 36,
          rx: 5,
          fill: "rgba(255,255,255,0.92)",
          stroke: "#cbd5e1",
          "stroke-width": 1,
        })
      );
      svg.appendChild(
        el("text", { x: annBoxX + 7, y: annBoxY + 14, "font-size": 11, "font-weight": 700, fill: "#0f172a" }, `Ridge ${ridgeAI.toFixed(1)} FLOP/B`)
      );
      svg.appendChild(
        el("text", { x: annBoxX + 7, y: annBoxY + 29, "font-size": 11, fill: "#334155", "font-family": "JetBrains Mono, monospace" }, `${peakTflops} TFLOP/s`)
      );
    }

    const maxDur = Math.max(...valid.map((p) => p.dur_us));
    const minR = compact ? 4.5 : 5.5;
    const maxR = compact ? 14 : 20;
    const rScale = (dur) => minR + Math.sqrt(Math.max(0, dur) / Math.max(maxDur, 1e-9)) * (maxR - minR);

    const byImportance = [...valid].sort((a, b) => b.dur_us - a.dur_us);

    const gDrops = el("g", { "clip-path": `url(#${clipId})` });
    if (hbmTbs !== null || peakTflops !== null) {
      byImportance.slice(0, compact ? 5 : 8).forEach((p) => {
        const ceilTF = hasFullCeiling
          ? computeCeiling(p.ai, peakTflops, hbmTbs)
          : hbmTbs !== null
          ? p.ai * hbmTbs
          : peakTflops;
        if (ceilTF === null || ceilTF <= 0) return;
        const ratio = p.achieved_tflops / Math.max(ceilTF, 1e-9);
        if (ratio < 0.65) {
          const px = xScale(p.ai);
          const py = yScale(p.achieved_tflops);
          const cy = yScale(ceilTF);
          gDrops.appendChild(
            el("line", {
              x1: px,
              y1: py,
              x2: px,
              y2: cy,
              stroke: p.color || "#64748b",
              "stroke-width": 1.1,
              "stroke-dasharray": "2.5,3",
              opacity: 0.45,
            })
          );
        }
      });
    }
    svg.appendChild(gDrops);

    const gDots = el("g", { "clip-path": `url(#${clipId})` });
    const drawOrder = [...valid].sort((a, b) => b.dur_us - a.dur_us);
    drawOrder.forEach((p) => {
      const px = xScale(p.ai);
      const py = yScale(p.achieved_tflops);
      const r = rScale(p.dur_us);
      const circle = el("circle", {
        cx: px,
        cy: py,
        r: r.toFixed(1),
        fill: p.color || "#2563eb",
        "fill-opacity": 0.88,
        stroke: "#ffffff",
        "stroke-width": 1.6,
        style: "cursor:pointer; transition: r 0.12s ease, fill-opacity 0.12s ease;",
      });
      circle.addEventListener("mouseenter", (evt) => {
        circle.setAttribute("fill-opacity", "1");
        circle.setAttribute("stroke", "#0f172a");
        circle.setAttribute("stroke-width", "2.2");
        if (onHover) onHover(evt, p);
      });
      circle.addEventListener("mousemove", (evt) => {
        if (onHover) onHover(evt, p);
      });
      circle.addEventListener("mouseleave", () => {
        circle.setAttribute("fill-opacity", "0.88");
        circle.setAttribute("stroke", "#ffffff");
        circle.setAttribute("stroke-width", "1.6");
        if (onHover) onHover(null, null);
      });
      circle.addEventListener("click", () => {
        if (onPointClick) onPointClick(p);
      });
      gDots.appendChild(circle);
    });
    svg.appendChild(gDots);

    const maxLabels = compact ? 10 : 18;
    const gLabels = el("g", { "pointer-events": "none" });

    function intersects(a, b) {
      return !(a.x + a.w < b.x || b.x + b.w < a.x || a.y + a.h < b.y || b.y + b.h < a.y);
    }

    byImportance.slice(0, maxLabels).forEach((p) => {
      const px = xScale(p.ai);
      const py = yScale(p.achieved_tflops);
      const r = rScale(p.dur_us);
      const opPeak = typeof p.peak_tflops === "number" && p.peak_tflops > 0 ? p.peak_tflops : peakTflops;
      const opRidge = opPeak !== null && hbmTbs !== null ? opPeak / hbmTbs : null;
      const preferMfu = p.prefer_mfu === true || (opRidge !== null && p.ai >= opRidge);
      let statStr = "";
      if (preferMfu && p.mfu !== null && p.mfu !== undefined) {
        statStr = `${p.mfu.toFixed(1)}% MFU`;
      } else if (!preferMfu && p.mbu !== null && p.mbu !== undefined) {
        statStr = `${p.mbu.toFixed(1)}% MBU`;
      } else if (p.mfu !== null && p.mfu !== undefined) {
        statStr = `${p.mfu.toFixed(1)}% MFU`;
      } else if (p.mbu !== null && p.mbu !== undefined) {
        statStr = `${p.mbu.toFixed(1)}% MBU`;
      }
      const txt = statStr ? `${p.label} (${statStr})` : p.label;
      const fontSize = compact ? 10.5 : 11.5;
      const estW = txt.length * (fontSize * 0.57) + 12;
      const estH = fontSize + 7;

      const offsets = [
        [r + 8, -estH / 2],
        [-r - 8 - estW, -estH / 2],
        [-estW / 2, -r - estH - 6],
        [-estW / 2, r + 6],
        [r + 12, -r - estH - 4],
        [-r - 12 - estW, -r - estH - 4],
        [r + 12, r + 6],
        [-r - 12 - estW, r + 6],
        [r + 18, -estH - 18],
        [-estW - 18, 18],
      ];

      let chosen = null;
      for (const [dx, dy] of offsets) {
        const bx = Math.max(margin.left + 4, Math.min(margin.left + plotW - estW - 4, px + dx));
        const by = Math.max(margin.top + 46, Math.min(margin.top + plotH - estH - 4, py + dy));
        const cand = { x: bx, y: by, w: estW, h: estH };
        if (!placedBoxes.some((b) => intersects(cand, b))) {
          chosen = cand;
          break;
        }
      }
      if (!chosen) return;
      placedBoxes.push(chosen);

      const cx = chosen.x + chosen.w / 2;
      const cy = chosen.y + chosen.h / 2;
      const dist = Math.hypot(cx - px, cy - py);
      if (dist > r + 14) {
        const lx = cx > px ? chosen.x : chosen.x + chosen.w;
        gLabels.appendChild(
          el("line", {
            x1: px,
            y1: py,
            x2: lx,
            y2: cy,
            stroke: "#94a3b8",
            "stroke-width": 0.9,
          })
        );
      }

      gLabels.appendChild(
        el("rect", {
          x: chosen.x,
          y: chosen.y,
          width: chosen.w,
          height: chosen.h,
          rx: 4,
          fill: "rgba(255,255,255,0.90)",
          stroke: "#e2e8f0",
          "stroke-width": 0.9,
        })
      );
      gLabels.appendChild(
        el(
          "text",
          {
            x: chosen.x + 6,
            y: chosen.y + fontSize + 2,
            "font-size": fontSize,
            "font-weight": 600,
            fill: "#1e293b",
          },
          txt
        )
      );
    });
    svg.appendChild(gLabels);

    svg.appendChild(
      el("rect", {
        x: margin.left,
        y: margin.top,
        width: plotW,
        height: plotH,
        fill: "none",
        stroke: "#334155",
        "stroke-width": 1.3,
      })
    );

    const gAxes = el("g");
    for (let p = minPowX; p <= maxPowX; p++) {
      const val = Math.pow(10, p);
      const x = xScale(val);
      gAxes.appendChild(el("line", { x1: x, y1: margin.top + plotH, x2: x, y2: margin.top + plotH + 5, stroke: "#334155", "stroke-width": 1.2 }));
      const t = el("text", { x, y: margin.top + plotH + 20, "text-anchor": "middle", "font-size": 12, fill: "#334155", "font-family": "JetBrains Mono, monospace" });
      t.appendChild(el("tspan", {}, "10"));
      t.appendChild(el("tspan", { dy: -5, "font-size": 9 }, String(p)));
      gAxes.appendChild(t);
    }
    const minPowY = Math.ceil(logMinY);
    const maxPowY = Math.floor(logMaxY);
    for (let p = minPowY; p <= maxPowY; p++) {
      const val = Math.pow(10, p);
      const y = yScale(val);
      gAxes.appendChild(el("line", { x1: margin.left - 5, y1: y, x2: margin.left, y2: y, stroke: "#334155", "stroke-width": 1.2 }));
      const t = el("text", { x: margin.left - 10, y: y + 4, "text-anchor": "end", "font-size": 12, fill: "#334155", "font-family": "JetBrains Mono, monospace" });
      t.appendChild(el("tspan", {}, "10"));
      t.appendChild(el("tspan", { dy: -5, "font-size": 9 }, String(p)));
      gAxes.appendChild(t);
    }

    gAxes.appendChild(
      el(
        "text",
        {
          x: margin.left + plotW / 2,
          y: H - 14,
          "text-anchor": "middle",
          "font-size": compact ? 11.5 : 13,
          "font-weight": 600,
          fill: "#1e293b",
        },
        "Arithmetic Intensity (OI = FLOPs / Theoretical Min Bytes, FLOP/Byte)"
      )
    );
    gAxes.appendChild(
      el(
        "text",
        {
          x: 20,
          y: margin.top + plotH / 2,
          transform: `rotate(-90 20 ${margin.top + plotH / 2})`,
          "text-anchor": "middle",
          "font-size": compact ? 11.5 : 13,
          "font-weight": 600,
          fill: "#1e293b",
        },
        "Achieved Performance (TFLOP/s)"
      )
    );
    svg.appendChild(gAxes);

    if (!compact) {
      const modsPresent = legendItems || Array.from(
        new Map(valid.map((p) => [p.module, { label: p.module, color: p.color }])).values()
      );
      const itemsToDraw = modsPresent.slice(0, 8);
      const cols = 2;
      const rowH = 19;
      const actualRows = Math.max(2, Math.ceil((itemsToDraw.length + 2) / cols));
      const boxW = 395;
      const actualBoxH = actualRows * rowH + 18;
      const bx = margin.left + plotW - boxW - 10;
      const actualBy = margin.top + plotH - actualBoxH - 10;

      const gLeg = el("g");
      gLeg.appendChild(
        el("rect", {
          x: bx,
          y: actualBy,
          width: boxW,
          height: actualBoxH,
          rx: 6,
          fill: "rgba(255,255,255,0.94)",
          stroke: "#cbd5e1",
          "stroke-width": 1,
        })
      );

      const hbmLegendStr = hbmTbs !== null ? `${hbmTbs} TB/s` : "HBM Peak unavailable";
      gLeg.appendChild(el("line", { x1: bx + 12, y1: actualBy + 18, x2: bx + 32, y2: actualBy + 18, stroke: hasFullCeiling ? "#0f172a" : "#94a3b8", "stroke-width": 2.6 }));
      gLeg.appendChild(
        el(
          "text",
          { x: bx + 38, y: actualBy + 22, "font-size": 11, "font-weight": 600, fill: hasFullCeiling ? "#0f172a" : "#b45309" },
          hasFullCeiling ? `Physical Ceiling (${hbmLegendStr} · ${peakLabel})` : `Peak unavailable (${hbmLegendStr} · ${peakLabel})`
        )
      );

      gLeg.appendChild(el("line", { x1: bx + 12, y1: actualBy + 37, x2: bx + 32, y2: actualBy + 37, stroke: "#64748b", "stroke-width": 1.8, "stroke-dasharray": "5,3" }));
      gLeg.appendChild(
        el(
          "text",
          { x: bx + 38, y: actualBy + 41, "font-size": 11, fill: "#475569" },
          hasFullCeiling ? "Engineering Target (85% HBM · 80% Tensor)" : "Hardware peak missing; undefined ceiling hidden"
        )
      );

      itemsToDraw.forEach((m, idx) => {
        const slot = idx + 2;
        const col = Math.floor(slot / actualRows);
        const row = slot % actualRows;
        const sx = bx + (col === 0 ? 12 : 235);
        const sy = actualBy + 12 + row * rowH;
        gLeg.appendChild(el("rect", { x: sx, y: sy, width: 14, height: 10, rx: 2, fill: m.color }));
        gLeg.appendChild(el("text", { x: sx + 20, y: sy + 9, "font-size": 11, fill: "#1e293b", "font-weight": 500 }, m.label));
      });
      svg.appendChild(gLeg);
    }

    container.appendChild(svg);
    return svg;
  }

  return { render, formatDur };
})();
