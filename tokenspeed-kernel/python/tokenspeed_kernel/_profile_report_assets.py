# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Embedded CSS and viewer scripts for tokenspeed_kernel.collection_stats."""

from __future__ import annotations

STYLE_CSS = """
/* TokenSpeed CUPTI Profiler — Authoritative Publication-Grade Light UI */
:root {
  --bg-page: #f8fafc;
  --bg-card: #ffffff;
  --bg-subtle: #f1f5f9;
  --bg-hover: #f8fafc;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --ink: #0f172a;
  --ink-secondary: #334155;
  --ink-muted: #64748b;
  --ink-faint: #94a3b8;

  --accent: #2563eb;
  --accent-soft: #eff6ff;
  --purple: #7c3aed;
  --purple-soft: #f5f3ff;
  --amber: #d97706;
  --amber-soft: #fffbeb;
  --red: #dc2626;
  --red-soft: #fef2f2;
  --emerald: #059669;
  --emerald-soft: #ecfdf5;
  --cyan: #0891b2;
  --cyan-soft: #ecfeff;

  --radius-sm: 6px;
  --radius: 10px;
  --radius-lg: 14px;
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
  --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
  --shadow-md: 0 8px 24px rgba(15, 23, 42, 0.08);
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Microsoft YaHei", "Segoe UI", sans-serif;
  --font-mono: "JetBrains Mono", "SFMono-Regular", ui-monospace, Menlo, Consolas, monospace;
}

* {
  box-sizing: border-box;
}

html, body {
  margin: 0;
  padding: 0;
  background: var(--bg-page);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 13.5px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}

.num {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}

.topbar {
  position: sticky;
  top: 0;
  z-index: 50;
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border);
  padding: 10px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.topbar-left {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.brand-mark {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  background: #0f172a;
  color: #ffffff;
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 13px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  letter-spacing: -0.5px;
}

.brand-title {
  font-size: 15px;
  font-weight: 700;
  color: var(--ink);
  letter-spacing: -0.01em;
}

.brand-sub {
  font-size: 11.5px;
  color: var(--ink-muted);
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid transparent;
  white-space: nowrap;
}

.pill-phase-prefill { background: var(--purple-soft); color: var(--purple); border-color: #ddd6fe; }
.pill-phase-decode { background: var(--accent-soft); color: var(--accent); border-color: #bfdbfe; }
.pill-hw { background: var(--bg-subtle); color: var(--ink-secondary); border-color: var(--border); font-family: var(--font-mono); font-weight: 500; }
.pill-ok { background: var(--emerald-soft); color: var(--emerald); border-color: #a7f3d0; }
.pill-warn { background: var(--amber-soft); color: var(--amber); border-color: #fde68a; }

.topbar-controls {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.ctrl-select {
  appearance: none;
  background: var(--bg-card);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 5px 28px 5px 10px;
  font-size: 12.5px;
  color: var(--ink);
  font-family: var(--font-sans);
  cursor: pointer;
  max-width: 340px;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2364748b' stroke-width='2'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");
  background-repeat: no-repeat;
  background-position: right 8px center;
}

.ctrl-select:focus {
  outline: none;
  border-color: var(--accent);
  box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.14);
}

.btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--bg-card);
  color: var(--ink-secondary);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s ease;
  text-decoration: none;
}

.btn:hover {
  background: var(--bg-subtle);
  color: var(--ink);
  border-color: #94a3b8;
}

.btn-primary {
  background: #0f172a;
  color: #ffffff;
  border-color: #0f172a;
}

.btn-primary:hover {
  background: #1e293b;
  color: #ffffff;
}

.btn-sm {
  padding: 3px 8px;
  font-size: 11.5px;
}

.container {
  max-width: 1460px;
  margin: 0 auto;
  padding: 20px 24px 64px;
}

.breadcrumb-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 16px;
  padding: 10px 16px;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow-sm);
  flex-wrap: wrap;
}

.breadcrumb-left {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.breadcrumb-sep { color: var(--ink-faint); }

.breadcrumb-current {
  font-weight: 700;
  font-size: 14.5px;
  color: var(--ink);
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.breadcrumb-nav {
  display: flex;
  align-items: center;
  gap: 6px;
}

.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow);
  margin-bottom: 18px;
  overflow: hidden;
}

.card-header {
  padding: 14px 20px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.card-title-group {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.card-title {
  font-size: 15px;
  font-weight: 700;
  color: var(--ink);
  letter-spacing: -0.01em;
  display: flex;
  align-items: center;
  gap: 8px;
}

.card-subtitle { font-size: 12px; color: var(--ink-muted); }

.card-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.card-body { padding: 18px 20px; }
.card-body-flush { padding: 0; }

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}

.kpi-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  box-shadow: var(--shadow-sm);
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.kpi-label {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--ink-muted);
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

.kpi-value {
  font-size: 22px;
  font-weight: 700;
  color: var(--ink);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}

.kpi-sub { font-size: 11.5px; color: var(--ink-muted); }

.kpi-bar {
  height: 4px;
  background: var(--bg-subtle);
  border-radius: 99px;
  overflow: hidden;
  margin-top: 4px;
}

.kpi-bar-fill { height: 100%; border-radius: 99px; }

.comp-bar-wrap { margin-top: 4px; }

.comp-bar {
  display: flex;
  height: 28px;
  border-radius: 7px;
  overflow: hidden;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
}

.comp-seg {
  display: flex;
  align-items: center;
  justify-content: center;
  color: #ffffff;
  font-size: 11.5px;
  font-weight: 600;
  font-family: var(--font-mono);
  white-space: nowrap;
  overflow: hidden;
  transition: filter 0.14s ease;
  padding: 0 4px;
}

.comp-seg.clickable { cursor: pointer; }
.comp-seg.clickable:hover { filter: brightness(1.08); }

.comp-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  margin-top: 10px;
}

.comp-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12px;
  color: var(--ink-secondary);
  padding: 3px 8px;
  border-radius: 6px;
  border: 1px solid transparent;
}

.comp-legend-item.clickable { cursor: pointer; }
.comp-legend-item.clickable:hover { background: var(--bg-subtle); border-color: var(--border); }

.dot { width: 9px; height: 9px; border-radius: 2px; flex-shrink: 0; }

.layer-type-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}

.lt-card {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  background: var(--bg-card);
  cursor: pointer;
  transition: all 0.15s ease;
  position: relative;
  border-left: 4px solid var(--accent);
}

.lt-card:hover {
  border-color: var(--border-strong);
  box-shadow: var(--shadow-md);
  transform: translateY(-1px);
}

.lt-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}

.lt-name { font-weight: 700; font-size: 14px; color: var(--ink); }

.lt-count {
  font-family: var(--font-mono);
  font-size: 11.5px;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 99px;
  background: var(--bg-subtle);
  color: var(--ink-secondary);
}

.lt-metrics {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin-bottom: 8px;
}

.lt-metric-label { font-size: 10.5px; color: var(--ink-muted); }
.lt-metric-val { font-family: var(--font-mono); font-size: 13.5px; font-weight: 700; color: var(--ink); }

.lt-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-top: 8px;
  border-top: 1px dashed var(--border);
  font-size: 11.5px;
  color: var(--ink-muted);
}

.lt-drill-cta { color: var(--accent); font-weight: 600; }

.seg-group {
  display: inline-flex;
  background: var(--bg-subtle);
  padding: 2px;
  border-radius: 7px;
  border: 1px solid var(--border);
}

.seg-btn {
  border: none;
  background: transparent;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 600;
  color: var(--ink-muted);
  border-radius: 5px;
  cursor: pointer;
  transition: all 0.12s ease;
}

.seg-btn.active {
  background: var(--bg-card);
  color: var(--ink);
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}

.table-toolbar {
  padding: 10px 18px;
  border-bottom: 1px solid var(--border);
  background: #fcfdff;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.search-input {
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 5px 10px;
  font-size: 12.5px;
  width: 240px;
  color: var(--ink);
  background: var(--bg-card);
}

.search-input:focus { outline: none; border-color: var(--accent); }

.chip-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

.chip {
  padding: 3px 9px;
  border-radius: 99px;
  font-size: 11.5px;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--bg-card);
  color: var(--ink-secondary);
  cursor: pointer;
  transition: all 0.12s ease;
}

.chip:hover { border-color: var(--border-strong); }
.chip.active { background: var(--ink); color: #ffffff; border-color: var(--ink); }

.table-scroll { overflow-x: auto; }

table.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}

table.data-table th {
  text-align: left;
  padding: 9px 12px;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--ink-muted);
  background: #f8fafc;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
  user-select: none;
}

table.data-table th.sortable { cursor: pointer; }
table.data-table th.sortable:hover { color: var(--ink); }
table.data-table th.num-col, table.data-table td.num-col { text-align: right; }

table.data-table td {
  padding: 9px 12px;
  border-bottom: 1px solid #f1f5f9;
  vertical-align: middle;
}

table.data-table tbody tr.op-row { cursor: pointer; transition: background 0.1s ease; }
table.data-table tbody tr.op-row:hover { background: #f8fafc; }
table.data-table tbody tr.op-row.expanded,
table.data-table tbody tr.op-row.highlighted { background: #eff6ff; }

.op-title-cell { display: flex; align-items: center; gap: 8px; }

.expand-chevron {
  width: 16px;
  height: 16px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--ink-faint);
  transition: transform 0.15s ease;
  flex-shrink: 0;
}

.op-row.expanded .expand-chevron { transform: rotate(90deg); color: var(--accent); }
.op-friendly { font-weight: 600; color: var(--ink); }
.op-raw { font-size: 11px; color: var(--ink-faint); font-family: var(--font-mono); }

.mod-tag {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
}

.metric-cell {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 3px;
  min-width: 76px;
}

.metric-val {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-weight: 600;
  font-size: 12.5px;
}

.mini-bar {
  width: 72px;
  height: 5px;
  background: #e2e8f0;
  border-radius: 99px;
  overflow: hidden;
}

.mini-bar-fill { height: 100%; border-radius: 99px; }
.ratio-cell { min-width: 90px; }

.prec-tag {
  display: inline-block;
  font-family: var(--font-mono);
  font-size: 9.5px;
  font-weight: 600;
  padding: 0 4px;
  border-radius: 3px;
  background: #f1f5f9;
  color: #475569;
  margin-left: 4px;
  vertical-align: middle;
}

.diag-badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 99px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
}

.diag-blue { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
.diag-emerald { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
.diag-amber { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }
.diag-red { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
.diag-slate { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }

tr.kernel-drawer-row td { padding: 0; background: #f8fafc; border-bottom: 2px solid #cbd5e1; }
.kernel-drawer { padding: 12px 18px 14px 40px; }

.kernel-drawer-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
  font-size: 12px;
  color: var(--ink-secondary);
}

.kernel-subtable {
  width: 100%;
  border-collapse: collapse;
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  font-size: 11.8px;
}

.kernel-subtable th {
  background: #f1f5f9;
  color: var(--ink-muted);
  padding: 6px 10px;
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  border-bottom: 1px solid var(--border);
}

.kernel-subtable td { padding: 6px 10px; border-bottom: 1px solid #f1f5f9; }
.kernel-name-mono { font-family: var(--font-mono); font-size: 11.5px; color: var(--ink); word-break: break-all; }

.svg-wrap { width: 100%; overflow-x: auto; position: relative; }
.svg-wrap svg { display: block; width: 100%; height: auto; }

.two-col {
  display: grid;
  grid-template-columns: 1.35fr 1fr;
  gap: 18px;
  margin-bottom: 18px;
}

@media (max-width: 1080px) {
  .two-col { grid-template-columns: 1fr; }
}

.timeline-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 16px;
  border-bottom: 1px solid var(--border);
  background: #fcfdff;
  flex-wrap: wrap;
}

.timeline-canvas-wrap {
  position: relative;
  width: 100%;
  background: #ffffff;
  overflow: hidden;
  cursor: grab;
}

.timeline-canvas-wrap:active { cursor: grabbing; }
.timeline-canvas { display: block; width: 100%; }

.timeline-inspector {
  padding: 10px 16px;
  border-top: 1px solid var(--border);
  background: #f8fafc;
  font-size: 12px;
  color: var(--ink-secondary);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  min-height: 40px;
}

.tooltip {
  position: fixed;
  z-index: 9999;
  pointer-events: none;
  background: rgba(15, 23, 42, 0.96);
  color: #f8fafc;
  border-radius: 8px;
  padding: 10px 12px;
  font-size: 12px;
  line-height: 1.45;
  box-shadow: 0 12px 32px rgba(15, 23, 42, 0.28);
  max-width: 380px;
  display: none;
}

.tooltip-title { font-weight: 700; font-size: 12.5px; margin-bottom: 4px; color: #ffffff; }
.tooltip-sub { font-family: var(--font-mono); font-size: 10.5px; color: #94a3b8; margin-bottom: 6px; word-break: break-all; }
.tooltip-grid { display: grid; grid-template-columns: auto auto; gap: 2px 14px; }
.tooltip-k { color: #cbd5e1; }
.tooltip-v { font-family: var(--font-mono); font-weight: 600; text-align: right; color: #ffffff; }

.step-strip { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }

.step-pill {
  padding: 5px 10px;
  border: 1px solid var(--border);
  border-radius: 7px;
  background: #ffffff;
  font-size: 11.5px;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 8px;
  transition: all 0.12s ease;
}

.step-pill:hover { border-color: var(--accent); }
.step-pill.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 600; }

.empty-state { padding: 32px; text-align: center; color: var(--ink-muted); font-size: 13px; }

.callout {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 9px 14px;
  border-radius: 8px;
  background: #fffbeb;
  border: 1px solid #fde68a;
  color: #92400e;
  font-size: 12.5px;
  margin-bottom: 14px;
}

.callout strong { color: #78350f; }

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}

button:focus-visible,
a:focus-visible,
select:focus-visible,
input:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.brand-btn {
  border: none;
  padding: 0;
  background: transparent;
  font-family: inherit;
  text-align: left;
  cursor: pointer;
}

.brand-mark.brand-btn {
  background: #0f172a;
  color: #ffffff;
}

button.comp-seg {
  border: 0;
  height: 100%;
  appearance: none;
}

button.comp-legend-item {
  background: transparent;
  font-family: inherit;
  text-align: left;
}

button.lt-card {
  width: 100%;
  text-align: left;
  font-family: inherit;
  color: inherit;
  display: block;
}

button.step-pill {
  font-family: inherit;
  color: inherit;
}

.th-sort-btn {
  background: transparent;
  border: none;
  padding: 0;
  font: inherit;
  color: inherit;
  text-transform: inherit;
  letter-spacing: inherit;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 2px;
}

.th-sort-btn:hover {
  color: var(--ink);
}

.op-toggle-btn {
  background: transparent;
  border: none;
  padding: 0;
  font: inherit;
  color: inherit;
  text-align: left;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
}

.link-btn {
  background: none;
  border: none;
  padding: 0;
  color: var(--accent);
  font-weight: 600;
  cursor: pointer;
  text-decoration: underline;
  font-size: inherit;
}

@media print {
  .topbar-controls, .btn, .table-toolbar { display: none !important; }
  .card { break-inside: avoid; box-shadow: none; }
}
"""

ROOFLINE_JS = """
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
"""

TIMELINE_JS = """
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
"""

APP_JS = """
/* TokenSpeed CUPTI Profiler — Progressive Drill-Down Web Application
 * Level 1 (Overview): Model E2E + Layerwise Breakdown + Authoritative Roofline + Core Ops
 * Level 2 (Layer / Layer-Type Detail): Sorted Layer Ops (Dur, Layerwise%, Model-E2E%, MBU, MFU, AI) + Layer Roofline + Focused Timeline
 * Level 3 (Op Expansion): Underlying CUDA Kernels (Name, Stream, Dur, % of Op, Grid/Block/Regs/SMem)
 */

(function () {
  const SVG_NS = "http://www.w3.org/2000/svg";

  const state = {
    runs: window.__AVAILABLE_RUNS__ || [],
    currentRunId: null,
    report: window.__INITIAL_REPORT__ || null,
    initialError: window.__INITIAL_ERROR__ || null,
    stepKey: "all",
    ceilingMode: "bf16",
    compMode: "module",
    rooflineCoreOnly: true,
    overviewShowAllOps: false,
    view: "overview",
    targetLayerKey: null,
    layerOpMode: "sorted",
    layerBarOverlay: "both",
    searchQuery: "",
    moduleFilter: "ALL",
    sortCol: "dur",
    sortDir: "desc",
    expandedOps: new Set(),
    highlightedOpName: null,
    activeTimeline: null,
    loadRunGen: 0,
    loadRunAbort: null,
  };

  const tooltipEl = document.createElement("div");
  tooltipEl.className = "tooltip";
  document.body.appendChild(tooltipEl);

  function showTooltip(evt, html) {
    if (!evt || !html) {
      tooltipEl.style.display = "none";
      return;
    }
    tooltipEl.innerHTML = html;
    tooltipEl.style.display = "block";
    const pad = 14;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const tw = tooltipEl.offsetWidth || 260;
    const th = tooltipEl.offsetHeight || 140;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + tw > vw - 12) x = evt.clientX - tw - pad;
    if (y + th > vh - 12) y = evt.clientY - th - pad;
    tooltipEl.style.left = Math.max(8, x) + "px";
    tooltipEl.style.top = Math.max(8, y) + "px";
  }

  function fmtUs(us) {
    if (us === null || us === undefined || isNaN(us)) return "—";
    if (us >= 10000) return (us / 1000).toFixed(2) + " ms";
    if (us >= 1000) return (us / 1000).toFixed(3) + " ms";
    if (us >= 10) return us.toFixed(1) + " µs";
    return us.toFixed(2) + " µs";
  }

  function fmtMs(ms) {
    if (ms === null || ms === undefined || isNaN(ms)) return "—";
    if (ms >= 100) return ms.toFixed(1) + " ms";
    if (ms >= 1) return ms.toFixed(2) + " ms";
    return (ms * 1000).toFixed(1) + " µs";
  }

  function fmtPct(v, digits = 1) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return Number(v).toFixed(digits) + "%";
  }

  function fmtBytes(b) {
    if (b === null || b === undefined || isNaN(b)) return "—";
    if (b <= 0) return "0 B";
    if (b >= 1e9) return (b / 1e9).toFixed(2) + " GB";
    if (b >= 1e6) return (b / 1e6).toFixed(2) + " MB";
    if (b >= 1e3) return (b / 1e3).toFixed(1) + " KB";
    return Math.round(b) + " B";
  }

  function fmtFlops(f) {
    if (f === null || f === undefined || isNaN(f)) return "—";
    if (f <= 0) return "0";
    if (f >= 1e12) return (f / 1e12).toFixed(2) + " TF";
    if (f >= 1e9) return (f / 1e9).toFixed(2) + " GF";
    if (f >= 1e6) return (f / 1e6).toFixed(2) + " MF";
    return Math.round(f) + " F";
  }

  function shortPrec(ct) {
    if (!ct) return "";
    if (ct.includes("fp8")) return "FP8";
    if (ct.includes("bf16_tensor")) return "BF16";
    if (ct.includes("fp16")) return "FP16";
    if (ct.includes("tf32")) return "TF32";
    if (ct.includes("fp32")) return "FP32";
    if (ct.includes("bf16_simt")) return "BF16s";
    return ct;
  }

  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function moduleMeta(mod) {
    const map = (state.report && state.report.module_meta) || {};
    return map[mod] || { label: mod || "Other", color: "#64748B", bg: "#F1F5F9" };
  }

  function barColorForPct(pct, kind) {
    if (pct === null || pct === undefined) return "#cbd5e1";
    if (kind === "mbu") {
      if (pct >= 60) return "#2563eb";
      if (pct >= 30) return "#3b82f6";
      return "#93c5fd";
    }
    if (kind === "mfu") {
      if (pct >= 45) return "#059669";
      if (pct >= 20) return "#10b981";
      return "#6ee7b7";
    }
    return "#64748b";
  }

  function currentViewData() {
    if (!state.report) return null;
    return state.report.views[state.stepKey] || state.report.views["all"];
  }

  function downloadSvg(svgEl, filename) {
    if (!svgEl) return;
    const serializer = new XMLSerializer();
    const src = '<?xml version="1.0" encoding="UTF-8"?>\\n' + serializer.serializeToString(svgEl);
    const blob = new Blob([src], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function disposeActiveTimeline() {
    if (state.activeTimeline) {
      state.activeTimeline.destroy();
      state.activeTimeline = null;
    }
  }

  function openOverview() {
    disposeActiveTimeline();
    state.view = "overview";
    state.targetLayerKey = null;
    state.expandedOps.clear();
    state.highlightedOpName = null;
    state.searchQuery = "";
    state.moduleFilter = "ALL";
    render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function openLayer(layerKey) {
    disposeActiveTimeline();
    state.view = "layer";
    state.targetLayerKey = layerKey;
    state.expandedOps.clear();
    state.highlightedOpName = null;
    state.searchQuery = "";
    state.moduleFilter = "ALL";
    render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function loadRun(runId) {
    if (!runId) return;
    disposeActiveTimeline();
    const gen = ++state.loadRunGen;
    if (state.loadRunAbort) {
      state.loadRunAbort.abort();
      state.loadRunAbort = null;
    }
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    state.loadRunAbort = controller;
    const main = document.getElementById("app-main");
    if (main) main.innerHTML = `<div class="card"><div class="empty-state">Loading and parsing CUPTI utilization &amp; timeline data for <strong>${escHtml(runId)}</strong>...</div></div>`;
    try {
      const fetchOpts = controller ? { signal: controller.signal } : {};
      const resp = await fetch(`/api/report?run=${encodeURIComponent(runId)}`, fetchOpts);
      if (gen !== state.loadRunGen) return;
      if (!resp.ok) {
        let detail = `HTTP ${resp.status}`;
        try {
          const errBody = await resp.json();
          if (errBody && errBody.error) detail = `${detail}: ${errBody.error}`;
        } catch (_e) {
          // ignore non-JSON error body
        }
        throw new Error(detail);
      }
      const data = await resp.json();
      if (gen !== state.loadRunGen) return;
      state.report = data;
      state.initialError = null;
      state.currentRunId = runId;
      state.stepKey = "all";
      state.view = "overview";
      state.targetLayerKey = null;
      state.expandedOps.clear();
      state.ceilingMode = data.phase === "Prefill" ? "fp8" : "bf16";
      render();
    } catch (err) {
      if (gen !== state.loadRunGen) return;
      if (err && err.name === "AbortError") return;
      state.report = null;
      state.currentRunId = runId;
      state.initialError = `Failed to load run "${runId}": ${err.message}`;
      render();
    }
  }

  function renderTopbar() {
    const bar = document.getElementById("app-topbar");
    const rep = state.report;
    const isServerMode = state.runs.length > 0;
    if (!rep) {
      let runSelectHtml = "";
      if (isServerMode) {
        const selectedId = state.currentRunId || window.__INITIAL_RUN_ID__ || state.runs[0].id;
        const opts = state.runs
          .map((r) => `<option value="${escHtml(r.id)}" ${r.id === selectedId ? "selected" : ""}>${escHtml(r.name)}</option>`)
          .join("");
        runSelectHtml = `<label class="sr-only" for="ctrl-run">Switch profiling run</label><select id="ctrl-run" class="ctrl-select" title="Switch profiling run">${opts}</select>`;
      }
      bar.innerHTML = `
        <div class="topbar-left"><div class="brand-mark">TS</div><div class="brand-title">TokenSpeed CUPTI Profiler</div></div>
        <div class="topbar-controls">${runSelectHtml}</div>
      `;
      const runSel = document.getElementById("ctrl-run");
      if (runSel) runSel.addEventListener("change", (e) => loadRun(e.target.value));
      return;
    }

    const phaseCls = rep.phase === "Prefill" ? "pill-phase-prefill" : "pill-phase-decode";
    const hw = rep.hardware || {};

    let runSelectHtml = "";
    if (isServerMode) {
      const selectedId = state.currentRunId || rep.server_run_id || rep.run_dir_name;
      const opts = state.runs
        .map((r) => `<option value="${escHtml(r.id)}" ${r.id === selectedId ? "selected" : ""}>${escHtml(r.name)}</option>`)
        .join("");
      runSelectHtml = `<label class="sr-only" for="ctrl-run">Switch profiling run</label><select id="ctrl-run" class="ctrl-select" title="Switch profiling run">${opts}</select>`;
    }

    const stepOpts = [
      `<option value="all" ${state.stepKey === "all" ? "selected" : ""}>All Steps Average (${rep.steps.length} steps)</option>`,
      ...rep.steps.map(
        (s) => `<option value="${escHtml(s.key)}" ${state.stepKey === s.key ? "selected" : ""}>${escHtml(s.label)} · ${s.main_e2e_ms !== null && s.main_e2e_ms !== undefined ? fmtMs(s.main_e2e_ms) : "Unavailable"}</option>`
      ),
    ].join("");

    const exportRunId = state.currentRunId || rep.server_run_id || rep.run_dir_name;
    const exportBtnHtml = isServerMode
      ? `<a class="btn btn-primary" href="/api/export?run=${encodeURIComponent(exportRunId)}" download="${escHtml(rep.run_dir_name)}.report.html">Export Offline HTML</a>`
      : `<button type="button" class="btn" id="btn-print">Print / PDF</button>`;

    const hwParts = [escHtml(hw.name || "GPU")];
    if (hw.hbm_tbs !== null && hw.hbm_tbs !== undefined) hwParts.push(`HBM ${hw.hbm_tbs} TB/s`);
    const peakParts = [];
    if (hw.bf16_tflops !== null && hw.bf16_tflops !== undefined) peakParts.push(`BF16 ${hw.bf16_tflops}T`);
    if (hw.fp8_tflops !== null && hw.fp8_tflops !== undefined) peakParts.push(`FP8 ${hw.fp8_tflops}T`);
    if (peakParts.length) hwParts.push(peakParts.join(" / "));

    bar.innerHTML = `
      <div class="topbar-left">
        <button type="button" class="brand-mark brand-btn" id="brand-home" title="Back to Overview" aria-label="Back to Overview">TS</button>
        <div style="min-width:0;">
          <button type="button" class="brand-title brand-btn" id="brand-title-home" title="Back to Overview">${escHtml(rep.run_id)}</button>
          <div class="brand-sub">
            <span class="pill ${phaseCls}">${escHtml(rep.phase)}</span>
            <span class="pill pill-hw">${hwParts.join(" · ")}</span>
            <span class="pill ${rep.dropped_records === 0 && rep.parse_errors === 0 ? "pill-ok" : "pill-warn"}">Rank ${rep.rank} · ${rep.dropped_records} Dropped · Observer ${rep.observer_overhead_us_per_step} µs/step</span>
          </div>
        </div>
      </div>
      <div class="topbar-controls">
        ${runSelectHtml}
        <label class="sr-only" for="ctrl-step">Select step average or single step</label>
        <select id="ctrl-step" class="ctrl-select" style="max-width:210px;" title="Select step average or single step">${stepOpts}</select>
        ${exportBtnHtml}
      </div>
    `;

    document.getElementById("brand-home").addEventListener("click", openOverview);
    document.getElementById("brand-title-home").addEventListener("click", openOverview);
    const runSel = document.getElementById("ctrl-run");
    if (runSel) runSel.addEventListener("change", (e) => loadRun(e.target.value));
    const stepSel = document.getElementById("ctrl-step");
    if (stepSel) {
      stepSel.addEventListener("change", (e) => {
        state.stepKey = e.target.value;
        render();
      });
    }
    const printBtn = document.getElementById("btn-print");
    if (printBtn) printBtn.addEventListener("click", () => window.print());
  }

  function renderLayerBarChart(container, layers) {
    container.innerHTML = "";
    if (!layers || !layers.length) {
      container.innerHTML = `<div class="empty-state">No per-layer data available.</div>`;
      return;
    }

    const W = 1240;
    const H = 310;
    const margin = { top: 28, right: 56, bottom: 52, left: 66 };
    const plotW = W - margin.left - margin.right;
    const plotH = H - margin.top - margin.bottom;

    const maxDur = Math.max(...layers.map((l) => l.dur_us || 0), 1) * 1.12;
    const n = layers.length;
    const slotW = plotW / n;
    const barW = Math.max(4, Math.min(26, slotW * 0.72));

    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("style", "background:#ffffff;");

    function el(tag, attrs, text) {
      const node = document.createElementNS(SVG_NS, tag);
      for (const [k, v] of Object.entries(attrs || {})) {
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }
      if (text !== undefined) node.textContent = String(text);
      return node;
    }

    const yDur = (us) => margin.top + plotH - (us / maxDur) * plotH;
    const yPct = (pct) => margin.top + plotH - (Math.min(100, Math.max(0, pct)) / 100) * plotH;

    for (let i = 0; i <= 4; i++) {
      const val = (maxDur * i) / 4;
      const y = yDur(val);
      svg.appendChild(el("line", { x1: margin.left, y1: y, x2: margin.left + plotW, y2: y, stroke: i === 0 ? "#94a3b8" : "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(el("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", "font-size": 10.5, fill: "#64748b", "font-family": "JetBrains Mono, monospace" }, fmtUs(val)));
    }

    if (state.layerBarOverlay === "both") {
      [0, 25, 50, 75, 100].forEach((p) => {
        const y = yPct(p);
        svg.appendChild(el("text", { x: margin.left + plotW + 8, y: y + 4, "text-anchor": "start", "font-size": 10, fill: "#64748b", "font-family": "JetBrains Mono, monospace" }, p + "%"));
      });
    }

    // Dynamic stack order sorted by total duration across layers
    const modTotals = {};
    layers.forEach((l) => {
      Object.entries(l.module_breakdown_us || {}).forEach(([m, v]) => {
        modTotals[m] = (modTotals[m] || 0) + v;
      });
    });
    const usedMods = Object.entries(modTotals)
      .filter(([, v]) => v > 0)
      .sort((a, b) => b[1] - a[1])
      .map(([m]) => m);

    const firstDraftIdx = layers.findIndex((l) => l.is_draft);
    if (firstDraftIdx > 0) {
      const dx = margin.left + firstDraftIdx * slotW;
      svg.appendChild(el("line", { x1: dx, y1: margin.top, x2: dx, y2: margin.top + plotH, stroke: "#94a3b8", "stroke-dasharray": "4,3", "stroke-width": 1.2 }));
      svg.appendChild(el("text", { x: dx + 6, y: margin.top + 12, "font-size": 10.5, "font-weight": 700, fill: "#0891b2" }, "Draft"));
    }

    const mbuPts = [];
    const mfuPts = [];
    const distinctLTypes = new Set(layers.map((l) => l.layer_type));

    layers.forEach((l, i) => {
      const cx = margin.left + (i + 0.5) * slotW;
      const x = cx - barW / 2;
      const gBar = el("g", { style: "cursor:pointer;" });
      gBar.appendChild(el("rect", { x: margin.left + i * slotW, y: margin.top, width: slotW, height: plotH, fill: "transparent" }));

      let accUs = 0;
      const layerDurUs = l.dur_us || 0;
      const bd = l.module_breakdown_us || {};
      const sumBd = Object.values(bd).reduce((a, b) => a + b, 0);
      const scaleFix = sumBd > layerDurUs && sumBd > 0 ? layerDurUs / sumBd : 1;

      usedMods.forEach((mod) => {
        const v = (bd[mod] || 0) * scaleFix;
        if (v <= 0) return;
        const yTop = yDur(accUs + v);
        const yBot = yDur(accUs);
        const h = Math.max(0.5, yBot - yTop);
        gBar.appendChild(el("rect", { x, y: yTop, width: barW, height: h, fill: moduleMeta(mod).color, opacity: 0.88 }));
        accUs += v;
      });

      if (layerDurUs > accUs + 0.2) {
        const yTop = yDur(layerDurUs);
        const yBot = yDur(accUs);
        gBar.appendChild(el("rect", { x, y: yTop, width: barW, height: Math.max(0.5, yBot - yTop), fill: "#cbd5e1", opacity: 0.75 }));
      }

      const ltColor = (state.report.layer_type_meta[l.layer_type] || { color: "#64748b" }).color;
      svg.appendChild(el("rect", { x, y: margin.top + plotH + 2, width: barW, height: 3, rx: 1, fill: ltColor }));

      const stepLabel = n > 36 ? 2 : 1;
      const isMinorityType = distinctLTypes.size > 1 && l.layer_type !== layers[0].layer_type;
      if (i % stepLabel === 0 || isMinorityType || i === firstDraftIdx) {
        const txt = l.is_draft ? `D${l.layer_id}` : `L${l.layer_id}`;
        svg.appendChild(
          el("text", {
            x: cx,
            y: margin.top + plotH + 18,
            "text-anchor": "middle",
            "font-size": 9.8,
            "font-weight": isMinorityType ? 700 : 500,
            fill: isMinorityType ? ltColor : "#475569",
            "font-family": "JetBrains Mono, monospace",
          }, txt)
        );
      }

      if (l.mbu !== null && l.mbu !== undefined) mbuPts.push([cx, yPct(l.mbu)]);
      if (l.mfu !== null && l.mfu !== undefined) mfuPts.push([cx, yPct(l.mfu)]);

      const highlightRect = el("rect", {
        x: x - 1.5,
        y: yDur(layerDurUs) - 1.5,
        width: barW + 3,
        height: plotH - (yDur(layerDurUs) - margin.top) + 1.5,
        fill: "none",
        stroke: "#0f172a",
        "stroke-width": 1.6,
        opacity: 0,
      });
      gBar.appendChild(highlightRect);

      gBar.addEventListener("mouseenter", (evt) => {
        highlightRect.setAttribute("opacity", "1");
        const top3 = (l.ops_grouped || []).slice(0, 3)
          .map((o) => `<span class="tooltip-k">${escHtml(o.friendly_name)}</span><span class="tooltip-v">${fmtUs(o.dur_us)} (${fmtPct(o.layer_ratio_pct, 1)})</span>`)
          .join("");
        showTooltip(evt, `
          <div class="tooltip-title">${escHtml(l.module_name)} · ${escHtml(l.layer_type)}</div>
          <div class="tooltip-grid">
            <span class="tooltip-k">Avg Duration</span><span class="tooltip-v">${fmtUs(l.dur_us)}</span>
            <span class="tooltip-k">Model E2E %</span><span class="tooltip-v">${fmtPct(l.e2e_ratio_pct, 2)}</span>
            <span class="tooltip-k">Est.MBU (HBM)</span><span class="tooltip-v">${fmtPct(l.mbu)}</span>
            <span class="tooltip-k">MFU Total</span><span class="tooltip-v">${fmtPct(l.mfu)}</span>
            <span class="tooltip-k">Bubble / Gap</span><span class="tooltip-v">${fmtUs(l.bubble_us)} (${fmtPct(l.bubble_pct)})</span>
          </div>
          <div style="margin-top:6px; padding-top:5px; border-top:1px solid #334155; font-size:11px; color:#94a3b8;">Top 3 Ops in Layer (click to drill down)</div>
          <div class="tooltip-grid" style="margin-top:3px;">${top3}</div>
        `);
      });
      gBar.addEventListener("mousemove", (evt) => showTooltip(evt, tooltipEl.innerHTML));
      gBar.addEventListener("mouseleave", () => {
        highlightRect.setAttribute("opacity", "0");
        showTooltip(null, null);
      });
      gBar.addEventListener("click", () => {
        showTooltip(null, null);
        openLayer(l.key);
      });

      svg.appendChild(gBar);
    });

    if (state.layerBarOverlay === "both") {
      if (mbuPts.length > 1) {
        svg.appendChild(el("polyline", {
          points: mbuPts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "),
          fill: "none",
          stroke: "#1d4ed8",
          "stroke-width": 1.8,
          "pointer-events": "none",
        }));
      }
      if (mfuPts.length > 1) {
        svg.appendChild(el("polyline", {
          points: mfuPts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "),
          fill: "none",
          stroke: "#059669",
          "stroke-width": 1.8,
          "stroke-dasharray": "4,3",
          "pointer-events": "none",
        }));
      }
    }

    let lx = margin.left;
    usedMods.slice(0, 7).forEach((m) => {
      svg.appendChild(el("rect", { x: lx, y: 7, width: 10, height: 10, rx: 2, fill: moduleMeta(m).color }));
      svg.appendChild(el("text", { x: lx + 14, y: 16, "font-size": 11, fill: "#334155", "font-weight": 500 }, m));
      lx += 14 + m.length * 6.8 + 16;
    });
    if (state.layerBarOverlay === "both") {
      const rx = margin.left + plotW - 190;
      svg.appendChild(el("line", { x1: rx, y1: 12, x2: rx + 18, y2: 12, stroke: "#1d4ed8", "stroke-width": 2 }));
      svg.appendChild(el("text", { x: rx + 22, y: 16, "font-size": 11, fill: "#1d4ed8", "font-weight": 600 }, "Est.MBU %"));
      svg.appendChild(el("line", { x1: rx + 96, y1: 12, x2: rx + 114, y2: 12, stroke: "#059669", "stroke-width": 2, "stroke-dasharray": "4,2" }));
      svg.appendChild(el("text", { x: rx + 118, y: 16, "font-size": 11, fill: "#059669", "font-weight": 600 }, "MFU %"));
    }

    svg.appendChild(el("text", { x: margin.left + plotW / 2, y: H - 10, "text-anchor": "middle", "font-size": 11, fill: "#64748b" }, "Click any layer bar to drill down into sorted operator latency, MBU/MFU, ratios, and focused timeline"));
    container.appendChild(svg);
  }

  function renderOpTable(container, rows, modeConfig) {
    const {
      isLayerView = false,
      isLayerTypeView = false,
      allowLayerJump = false,
      totalE2eLabel = "Model-E2E %",
      compactOverview = false,
      onRowSelect = null,
    } = modeConfig;

    const q = state.searchQuery.trim().toLowerCase();
    const filtered = rows.filter((r) => {
      if (state.moduleFilter !== "ALL" && r.module !== state.moduleFilter) return false;
      if (q && !r.friendly_name.toLowerCase().includes(q) && !r.op_name.toLowerCase().includes(q)) return false;
      return true;
    });

    let displayRows = [...filtered];
    if (!(isLayerView && !isLayerTypeView && state.layerOpMode === "ordered")) {
      const col = state.sortCol;
      const dir = state.sortDir === "asc" ? 1 : -1;
      displayRows.sort((a, b) => {
        const val = (r) => {
          if (col === "dur") return r.total_dur_us ?? r.dur_us ?? 0;
          if (col === "layer_pct") return r.layer_ratio_pct ?? 0;
          if (col === "e2e_pct") return r.group_e2e_ratio_pct ?? r.e2e_ratio_pct ?? 0;
          if (col === "mbu") return r.mbu ?? -1;
          if (col === "mfu") return r.mfu ?? -1;
          if (col === "ai") return r.ai ?? -1;
          if (col === "calls") return r.calls_per_step ?? r.calls ?? 0;
          return r.total_dur_us ?? r.dur_us ?? 0;
        };
        return (val(a) - val(b)) * dir;
      });
    }

    const totalFiltered = displayRows.length;
    if (compactOverview && !state.overviewShowAllOps && totalFiltered > 15) {
      displayRows = displayRows.slice(0, 15);
    }

    const maxDur = Math.max(...rows.map((r) => r.total_dur_us ?? r.dur_us ?? 0), 1e-6);
    const modulesInRows = Array.from(new Set(rows.map((r) => r.module)));
    const sortArrow = (c) => (state.sortCol === c ? (state.sortDir === "desc" ? " ↓" : " ↑") : "");
    const ariaSort = (c) => (state.sortCol === c ? (state.sortDir === "asc" ? "ascending" : "descending") : "none");
    const sortableTh = (col, label) =>
      `<th class="num-col sortable" aria-sort="${ariaSort(col)}"><button type="button" class="th-sort-btn" data-sort="${col}">${label}${sortArrow(col)}</button></th>`;

    const showToolbar = !compactOverview || state.overviewShowAllOps;
    const toolbarHtml = showToolbar
      ? `
      <div class="table-toolbar">
        <div class="chip-row">
          <button type="button" class="chip ${state.moduleFilter === "ALL" ? "active" : ""}" data-mod="ALL">All (${rows.length})</button>
          ${modulesInRows
            .map((m) => {
              const cnt = rows.filter((r) => r.module === m).length;
              return `<button type="button" class="chip ${state.moduleFilter === m ? "active" : ""}" data-mod="${escHtml(m)}">${escHtml(m)} (${cnt})</button>`;
            })
            .join("")}
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
          <label class="sr-only" for="ctrl-op-search">Search operator or op_name</label>
          <input id="ctrl-op-search" class="search-input" type="text" placeholder="Search operator / op_name..." value="${escHtml(state.searchQuery)}" data-role="op-search" />
        </div>
      </div>
    `
      : "";

    const theadCols = isLayerView
      ? `
        <th style="width:36px;">${state.layerOpMode === "ordered" && !isLayerTypeView ? "Seq" : "#"}</th>
        <th>Operator (Click to expand GPU Kernels)</th>
        <th>Module</th>
        ${sortableTh("calls", "Calls")}
        ${sortableTh("dur", isLayerTypeView ? "Avg / Layer" : "Duration")}
        ${sortableTh("layer_pct", "Layer %")}
        ${sortableTh("e2e_pct", isLayerTypeView ? "Model-E2E (Single / Group)" : "Model-E2E %")}
        ${sortableTh("mbu", "Est.MBU (HBM)")}
        ${sortableTh("mfu", "MFU")}
        ${sortableTh("ai", "AI (F/B)")}
        <th>Bottleneck</th>
      `
      : `
        <th style="width:36px;">#</th>
        <th>Core Operator (Click to expand GPU Kernels)</th>
        <th>Module</th>
        ${sortableTh("calls", "Calls/Step")}
        ${sortableTh("dur", "Total / Step")}
        ${sortableTh("e2e_pct", escHtml(totalE2eLabel))}
        <th class="num-col">Avg / Call</th>
        ${sortableTh("mbu", "Est.MBU (HBM)")}
        ${sortableTh("mfu", "MFU")}
        ${sortableTh("ai", "AI (F/B)")}
        <th>Bottleneck</th>
      `;

    // Recompute running cumulative percentages in the displayed (filtered & sorted) order.
    let runningLayerPct = 0;
    let runningE2ePct = 0;
    const displayCumLayer = [];
    const displayCumE2e = [];
    displayRows.forEach((r) => {
      if (r.layer_ratio_pct !== null && r.layer_ratio_pct !== undefined) {
        runningLayerPct += Number(r.layer_ratio_pct) || 0;
        displayCumLayer.push(Math.min(100, runningLayerPct));
      } else {
        displayCumLayer.push(null);
      }
      if (r.e2e_ratio_pct !== null && r.e2e_ratio_pct !== undefined) {
        runningE2ePct += Number(r.e2e_ratio_pct) || 0;
        displayCumE2e.push(Math.min(100, runningE2ePct));
      } else {
        displayCumE2e.push(null);
      }
    });

    const tbodyHtml = displayRows
      .map((r, idx) => {
        const rowId = `${r.semantic_key || r.friendly_name || ""}::${r.op_name}::${r.module}::${r.slot ?? 0}`;
        const isExpanded = state.expandedOps.has(rowId);
        const isHi = state.highlightedOpName === r.op_name;
        const mm = moduleMeta(r.module);
        const rawDurUs = r.total_dur_us !== undefined ? r.total_dur_us : r.dur_us;
        const durUs = rawDurUs ?? 0;
        const durPctOfMax = rawDurUs !== null && rawDurUs !== undefined ? Math.min(100, (durUs / maxDur) * 100) : 0;
        const partialDurBadge = r.timing_coverage_partial
          ? `<span style="margin-left:4px; font-size:10px; color:#b45309; background:#fef3c7; padding:0 4px; border-radius:4px; font-weight:600;" title="Partial lower bound: some calls lacked valid GPU timing">≥ partial</span>`
          : "";
        const mbuVal = r.mbu;
        const mfuVal = r.mfu;
        const commVal = r.comm_util;
        const prec = shortPrec(r.compute_type);
        const diag = r.bottleneck || { label: "—", tone: "slate" };
        const kernels = r.kernels || [];
        const cumLayerVal = displayCumLayer[idx];
        const cumE2eVal = displayCumE2e[idx];

        const mbuCell =
          mbuVal !== null && mbuVal !== undefined
            ? `<div class="metric-cell">
                 <span class="metric-val">${mbuVal.toFixed(1)}%</span>
                 <div class="mini-bar"><div class="mini-bar-fill" style="width:${Math.min(100, mbuVal)}%; background:${barColorForPct(mbuVal, "mbu")};"></div></div>
               </div>`
            : commVal !== null && commVal !== undefined
            ? `<div class="metric-cell"><span class="metric-val" style="color:#dc2626;">Comm ${commVal.toFixed(2)}%</span></div>`
            : `<span class="num" style="color:#94a3b8;">—</span>`;

        const mfuCell =
          mfuVal !== null && mfuVal !== undefined
            ? `<div class="metric-cell">
                 <span class="metric-val">${mfuVal.toFixed(1)}%${prec ? `<span class="prec-tag">${prec}</span>` : ""}</span>
                 <div class="mini-bar"><div class="mini-bar-fill" style="width:${Math.min(100, mfuVal)}%; background:${barColorForPct(mfuVal, "mfu")};"></div></div>
               </div>`
            : `<span class="num" style="color:#94a3b8;">—</span>`;

        const mainRow = isLayerView
          ? `
            <tr class="op-row ${isExpanded ? "expanded" : ""} ${isHi ? "highlighted" : ""}" data-row-id="${escHtml(rowId)}" data-op-name="${escHtml(r.op_name)}">
              <td class="num" style="color:#94a3b8;">${state.layerOpMode === "ordered" && !isLayerTypeView ? r.call_idx : idx + 1}</td>
              <td>
                <div class="op-title-cell">
                  <button type="button" class="op-toggle-btn" aria-expanded="${isExpanded ? "true" : "false"}" data-toggle-row="${escHtml(rowId)}" data-op-name="${escHtml(r.op_name)}">
                    <span class="expand-chevron" aria-hidden="true">▸</span>
                    <span>
                      <span class="op-friendly" style="display:block;">${escHtml(r.friendly_name)}${kernels.length ? ` <span style="font-size:10.5px; color:#94a3b8; font-weight:500;">(${kernels.length} kernels)</span>` : ""}</span>
                      <span class="op-raw" style="display:block;">${escHtml(r.op_name)}</span>
                    </span>
                  </button>
                </div>
              </td>
              <td><span class="mod-tag" style="background:${mm.bg}; color:${mm.color};">${escHtml(r.module)}</span></td>
              <td class="num-col num">${r.calls ?? 1}</td>
              <td class="num-col">
                <div class="metric-cell">
                  <span class="metric-val">${fmtUs(rawDurUs)}${partialDurBadge}</span>
                  <div class="mini-bar"><div class="mini-bar-fill" style="width:${durPctOfMax}%; background:${mm.color};"></div></div>
                </div>
              </td>
              <td class="num-col ratio-cell">
                <div class="metric-cell">
                  <span class="metric-val" style="color:#0f172a;">${fmtPct(r.layer_ratio_pct, 1)}</span>
                  ${cumLayerVal !== null && !(state.layerOpMode === "ordered" && !isLayerTypeView) ? `<span style="font-size:10.5px; color:#94a3b8;" class="num">Cum ${cumLayerVal.toFixed(1)}%</span>` : ""}
                </div>
              </td>
              <td class="num-col">
                <div class="metric-cell">
                  <span class="metric-val">${fmtPct(r.e2e_ratio_pct, 2)}</span>
                  ${isLayerTypeView && r.group_e2e_ratio_pct !== null && r.group_e2e_ratio_pct !== undefined ? `<span style="font-size:10.5px; color:#2563eb; font-weight:600;" class="num">Group ${r.group_e2e_ratio_pct.toFixed(2)}%</span>` : ""}
                </div>
              </td>
              <td class="num-col">${mbuCell}</td>
              <td class="num-col">${mfuCell}</td>
              <td class="num-col num">${r.ai !== null && r.ai !== undefined ? r.ai.toFixed(1) : "—"}</td>
              <td><span class="diag-badge diag-${diag.tone}">${escHtml(diag.label)}</span></td>
            </tr>
          `
          : `
            <tr class="op-row ${isExpanded ? "expanded" : ""}" data-row-id="${escHtml(rowId)}" data-op-name="${escHtml(r.op_name)}">
              <td class="num" style="color:#94a3b8;">${idx + 1}</td>
              <td>
                <div class="op-title-cell">
                  <button type="button" class="op-toggle-btn" aria-expanded="${isExpanded ? "true" : "false"}" data-toggle-row="${escHtml(rowId)}" data-op-name="${escHtml(r.op_name)}">
                    <span class="expand-chevron" aria-hidden="true">▸</span>
                    <span>
                      <span class="op-friendly" style="display:block;">${escHtml(r.friendly_name)}</span>
                      <span class="op-raw" style="display:block;">${escHtml(r.op_name)}${r.layer_count > 0 ? ` · ${r.layer_count} layers` : r.primary_layer_type === "Ambiguous" ? " · Unresolved" : " · Non-Layer"}</span>
                    </span>
                  </button>
                </div>
              </td>
              <td><span class="mod-tag" style="background:${mm.bg}; color:${mm.color};">${escHtml(r.module)}</span></td>
              <td class="num-col num">${r.calls_per_step}</td>
              <td class="num-col">
                <div class="metric-cell">
                  <span class="metric-val">${fmtUs(rawDurUs)}${partialDurBadge}</span>
                  <div class="mini-bar"><div class="mini-bar-fill" style="width:${durPctOfMax}%; background:${mm.color};"></div></div>
                </div>
              </td>
              <td class="num-col ratio-cell">
                <div class="metric-cell">
                  <span class="metric-val" style="color:#0f172a;">${fmtPct(r.e2e_ratio_pct, 2)}</span>
                  ${cumE2eVal !== null ? `<span style="font-size:10.5px; color:#94a3b8;" class="num">Cum ${cumE2eVal.toFixed(1)}%</span>` : ""}
                </div>
              </td>
              <td class="num-col num" style="color:#64748b;">${fmtUs(r.avg_call_dur_us)}</td>
              <td class="num-col">${mbuCell}</td>
              <td class="num-col">${mfuCell}</td>
              <td class="num-col num">${r.ai !== null && r.ai !== undefined ? r.ai.toFixed(1) : "—"}</td>
              <td><span class="diag-badge diag-${diag.tone}">${escHtml(diag.label)}</span></td>
            </tr>
          `;

        let drawerRow = "";
        if (isExpanded) {
          const jumpBtn =
            allowLayerJump && r.sample_layer_key
              ? `<button type="button" class="btn btn-sm" data-jump-layer="${escHtml(r.sample_layer_key)}">Open sample layer ${escHtml(r.sample_layer_key)} →</button>`
              : "";
          const kRows = kernels.length
            ? kernels
                .map(
                  (k) => `
                  <tr>
                    <td><div class="kernel-name-mono" title="${escHtml(k.full_name || k.name)}">${escHtml(k.short_name)}</div></td>
                    <td class="num">${k.cat === "gpu_memcpy" ? `Memcpy (S${k.stream ?? "—"})` : k.cat === "gpu_memset" ? `Memset (S${k.stream ?? "—"})` : "Stream " + (k.stream ?? "—")}</td>
                    <td class="num-col num">${k.calls}</td>
                    <td class="num-col num" style="font-weight:600;">${fmtUs(k.dur_us)}</td>
                    <td class="num-col num">${fmtPct(k.pct_of_op, 1)}</td>
                    <td class="num">${k.grid ? `[${k.grid.join(",")}]` : "—"}</td>
                    <td class="num">${k.block ? `[${k.block.join(",")}]` : "—"}</td>
                    <td class="num-col num">${k.regs ?? "—"}</td>
                    <td class="num-col num">${k.smem !== null && k.smem !== undefined ? fmtBytes(k.smem) : "—"}</td>
                  </tr>`
                )
                .join("")
            : `<tr><td colspan="9" style="text-align:center; color:#64748b; padding:12px;">No underlying GPU kernel/memory event matched this operator (duration may be negligible or trace file absent).</td></tr>`;

          const tflopsStr = r.achieved_tflops !== null && r.achieved_tflops !== undefined ? `${r.achieved_tflops} TFLOP/s` : "—";
          const bwStr = r.achieved_bw_tbs !== null && r.achieved_bw_tbs !== undefined ? `${r.achieved_bw_tbs} TB/s` : "—";
          drawerRow = `
            <tr class="kernel-drawer-row">
              <td colspan="11">
                <div class="kernel-drawer">
                  <div class="kernel-drawer-header">
                    <div>
                      <strong>Level 3 · Underlying GPU Events</strong>
                      <span style="margin-left:10px; color:#64748b;" class="num">
                        FLOPs: ${fmtFlops(r.flops)} · HBM: ${fmtBytes(r.hbm_bytes)} · Achieved Compute: ${tflopsStr} · Achieved BW: ${bwStr}
                      </span>
                    </div>
                    ${jumpBtn}
                  </div>
                  <table class="kernel-subtable">
                    <thead>
                      <tr>
                        <th>GPU Kernel / Op (hover for full symbol)</th>
                        <th>Stream / Type</th>
                        <th class="num-col">Calls</th>
                        <th class="num-col">Total Dur</th>
                        <th class="num-col">% of Op</th>
                        <th>Grid</th>
                        <th>Block</th>
                        <th class="num-col">Regs</th>
                        <th class="num-col">SMem</th>
                      </tr>
                    </thead>
                    <tbody>${kRows}</tbody>
                  </table>
                </div>
              </td>
            </tr>
          `;
        }

        return mainRow + drawerRow;
      })
      .join("");

    const footerToggleHtml = compactOverview && totalFiltered > 15
      ? `<div style="padding:10px 16px; text-align:center; border-top:1px solid #f1f5f9; background:#fcfdff;">
           <button type="button" class="btn btn-sm" data-role="toggle-all-ops">${
             state.overviewShowAllOps
               ? "Collapse to Top 15 Core Operators"
               : `Show all ${totalFiltered} operators with filter & search`
           }</button>
         </div>`
      : "";

    container.innerHTML = `
      ${toolbarHtml}
      <div class="table-scroll">
        <table class="data-table">
          <thead><tr>${theadCols}</tr></thead>
          <tbody>${tbodyHtml || `<tr><td colspan="11" class="empty-state">No matching operators</td></tr>`}</tbody>
        </table>
      </div>
      ${footerToggleHtml}
    `;

    const toggleAllBtn = container.querySelector('[data-role="toggle-all-ops"]');
    if (toggleAllBtn) {
      toggleAllBtn.addEventListener("click", () => {
        state.overviewShowAllOps = !state.overviewShowAllOps;
        if (!state.overviewShowAllOps) {
          state.moduleFilter = "ALL";
          state.searchQuery = "";
        }
        renderOpTable(container, rows, modeConfig);
      });
    }

    container.querySelectorAll(".chip[data-mod]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.moduleFilter = btn.getAttribute("data-mod");
        renderOpTable(container, rows, modeConfig);
      });
    });

    const searchInput = container.querySelector('[data-role="op-search"]');
    if (searchInput) {
      searchInput.addEventListener("input", (e) => {
        state.searchQuery = e.target.value;
        const pos = e.target.selectionStart;
        renderOpTable(container, rows, modeConfig);
        const nextInput = container.querySelector('[data-role="op-search"]');
        if (nextInput) {
          nextInput.focus();
          nextInput.setSelectionRange(pos, pos);
        }
      });
    }

    container.querySelectorAll(".th-sort-btn[data-sort]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const c = btn.getAttribute("data-sort");
        if (state.sortCol === c) {
          state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
        } else {
          state.sortCol = c;
          state.sortDir = "desc";
        }
        renderOpTable(container, rows, modeConfig);
        const nextBtn = container.querySelector(`.th-sort-btn[data-sort="${c}"]`);
        if (nextBtn) nextBtn.focus();
      });
    });

    function toggleOpRow(rid, oname, restoreFocus) {
      if (state.expandedOps.has(rid)) {
        state.expandedOps.delete(rid);
      } else {
        state.expandedOps.add(rid);
      }
      state.highlightedOpName = oname;
      if (onRowSelect) onRowSelect(oname);
      renderOpTable(container, rows, modeConfig);
      if (restoreFocus) {
        const btns = container.querySelectorAll(".op-toggle-btn");
        for (const b of btns) {
          if (b.getAttribute("data-toggle-row") === rid) {
            b.focus();
            break;
          }
        }
      }
    }

    container.querySelectorAll(".op-toggle-btn").forEach((btn) => {
      btn.addEventListener("click", (evt) => {
        evt.stopPropagation();
        toggleOpRow(
          btn.getAttribute("data-toggle-row"),
          btn.getAttribute("data-op-name"),
          true
        );
      });
    });

    container.querySelectorAll("tr.op-row").forEach((tr) => {
      tr.addEventListener("click", (evt) => {
        if (evt.target && evt.target.closest("button")) return;
        toggleOpRow(
          tr.getAttribute("data-row-id"),
          tr.getAttribute("data-op-name"),
          false
        );
      });
    });

    container.querySelectorAll("[data-jump-layer]").forEach((btn) => {
      btn.addEventListener("click", (evt) => {
        evt.stopPropagation();
        openLayer(btn.getAttribute("data-jump-layer"));
      });
    });
  }

  function renderOverview(mainEl) {
    disposeActiveTimeline();
    const rep = state.report;
    const vd = currentViewData();
    const sum = vd.summary;

    let anomalyHtml = "";
    const primaryLt = vd.layer_types.find((t) => t.layer_type !== "Draft" && t.count >= 4 && t.avg_dur_us > 0 && t.max_layer && t.max_layer.dur_us !== null);
    if (primaryLt && primaryLt.max_layer.dur_us > primaryLt.avg_dur_us * 1.35) {
      const ratio = (primaryLt.max_layer.dur_us / primaryLt.avg_dur_us).toFixed(2);
      anomalyHtml = `
        <div class="callout">
          <span>⚡ <strong>Cross-Layer Outlier:</strong></span>
          <span>
            <strong>${escHtml(primaryLt.max_layer.label)}</strong> took <strong>${fmtUs(primaryLt.max_layer.dur_us)}</strong>,
            which is <strong>${ratio}×</strong> the ${escHtml(primaryLt.label)} mean (${fmtUs(primaryLt.avg_dur_us)}).
            <button type="button" class="link-btn" id="btn-jump-anomaly">Inspect ${escHtml(primaryLt.max_layer.label)} →</button>
          </span>
        </div>
      `;
    }

    const usefulTfStr = sum.useful_tflops !== null && sum.useful_tflops !== undefined ? `${sum.useful_tflops} TFLOP/s` : "—";
    const hbmBwStr = sum.hbm_bw_tbs !== null && sum.hbm_bw_tbs !== undefined ? `${sum.hbm_bw_tbs} TB/s` : "—";
    const hbmCapStr = rep.hardware.hbm_tbs !== null && rep.hardware.hbm_tbs !== undefined ? ` / ${rep.hardware.hbm_tbs} TB/s` : "";

    const kpiHtml = `
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Model E2E / Step</div>
          <div class="kpi-value">${sum.main_e2e_ms !== null && sum.main_e2e_ms !== undefined ? fmtMs(sum.main_e2e_ms) : "Unavailable"}</div>
          <div class="kpi-sub">Active ${fmtMs(sum.main_active_ms)} · Bubble ${fmtMs(sum.main_bubble_ms)} (${fmtPct(sum.main_bubble_pct)})</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Model MFU Total</div>
          <div class="kpi-value" style="color:#059669;">${fmtPct(sum.mfu_total, 2)}</div>
          <div class="kpi-sub">Achieved Compute ${usefulTfStr} · AI ${sum.ai ?? "—"} F/B</div>
          <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, sum.mfu_total || 0)}%; background:#059669;"></div></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Model Est.MBU (HBM)</div>
          <div class="kpi-value" style="color:#2563eb;">${fmtPct(sum.estimated_mbu, 2)}</div>
          <div class="kpi-sub">Achieved HBM BW ${hbmBwStr}${hbmCapStr}</div>
          <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, sum.estimated_mbu || 0)}%; background:#2563eb;"></div></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Comm Utilization</div>
          <div class="kpi-value" style="color:#dc2626;">${sum.estimated_comm_util !== null ? fmtPct(sum.estimated_comm_util, 2) : "—"}</div>
          <div class="kpi-sub">${sum.draft_e2e_ms === null || sum.draft_e2e_ms === undefined ? "Draft model timing unavailable" : sum.draft_e2e_ms > 0 ? `Draft model overhead ${fmtMs(sum.draft_e2e_ms)}` : "No draft model in step"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Op Cost Coverage</div>
          <div class="kpi-value">${fmtPct(sum.coverage_pct, 1)}</div>
          <div class="kpi-sub">${sum.covered_op_count} / ${sum.op_count} Ops · ${vd.step_count} step(s)</div>
          <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, sum.coverage_pct)}%; background:#0f172a;"></div></div>
        </div>
      </div>
    `;

    const activeComp =
      state.compMode === "module" && vd.module_composition && vd.module_composition.length
        ? vd.module_composition
        : vd.composition;
    const compTotalPct = Math.max(100, activeComp.reduce((acc, c) => acc + c.pct, 0));
    const compSegs = activeComp
      .map((c) => {
        const isClickable = Boolean(c.drill_key || c.filter_module);
        const tag = isClickable ? "button" : "div";
        const typeAttr = isClickable ? 'type="button"' : "";
        const labelTxt = `${c.label}: ${fmtMs(c.dur_ms)} (${c.pct}%)`;
        return `
        <${tag} ${typeAttr} class="comp-seg ${isClickable ? "clickable" : ""}" style="width:${Math.max(1.5, (c.pct / compTotalPct) * 100)}%; background:${c.color};"
             title="${escHtml(labelTxt)}" ${isClickable ? `aria-label="${escHtml(labelTxt)}"` : ""}
             ${c.drill_key ? `data-drill="${escHtml(c.drill_key)}"` : ""}
             ${c.filter_module ? `data-filter-mod="${escHtml(c.filter_module)}"` : ""}>
          ${c.pct >= 7.5 ? `${escHtml(c.module || c.label.split(" ")[0])} ${c.pct.toFixed(1)}%` : ""}
        </${tag}>`;
      })
      .join("");

    const compLegend = activeComp
      .map((c) => {
        const isClickable = Boolean(c.drill_key || c.filter_module);
        const tag = isClickable ? "button" : "div";
        const typeAttr = isClickable ? 'type="button"' : "";
        return `
        <${tag} ${typeAttr} class="comp-legend-item ${isClickable ? "clickable" : ""}"
             ${c.drill_key ? `data-drill="${escHtml(c.drill_key)}"` : ""}
             ${c.filter_module ? `data-filter-mod="${escHtml(c.filter_module)}"` : ""}>
          <span class="dot" style="background:${c.color};"></span>
          <span><strong>${escHtml(c.label)}</strong> · <span class="num">${fmtMs(c.dur_ms)} (${c.pct.toFixed(1)}%)</span></span>
        </${tag}>`;
      })
      .join("");

    const stepPills = rep.steps.length > 1
      ? `<div class="step-strip">
          <button type="button" class="step-pill ${state.stepKey === "all" ? "active" : ""}" aria-pressed="${state.stepKey === "all" ? "true" : "false"}" data-step="all">All Steps Avg (${rep.steps.length} steps)</button>
          ${rep.steps.map((s) => `
            <button type="button" class="step-pill ${state.stepKey === s.key ? "active" : ""}" aria-pressed="${state.stepKey === s.key ? "true" : "false"}" data-step="${escHtml(s.key)}">
              <span>${escHtml(s.label)}</span>
              <span class="num" style="color:#64748b;">${s.main_e2e_ms !== null && s.main_e2e_ms !== undefined ? fmtMs(s.main_e2e_ms) : "N/A"}</span>
            </button>`).join("")}
         </div>`
      : "";

    const ltCardsHtml = vd.layer_types
      .map((lt) => {
        const mb = lt.module_breakdown || [];
        const mbTotal = Math.max(100, mb.reduce((acc, x) => acc + x.pct, 0));
        const miniBarSegs = mb
          .map((x) => `<span style="display:block; width:${(x.pct / mbTotal) * 100}%; background:${x.color}; height:100%;" title="${escHtml(x.module)}: ${fmtUs(x.dur_us)} (${x.pct}%)"></span>`)
          .join("");
        const miniSummary = mb
          .slice(0, 3)
          .map((x) => `<span style="display:inline-flex; align-items:center; gap:4px;"><span class="dot" style="background:${x.color}; width:7px; height:7px;"></span>${escHtml(x.module)} <strong class="num">${x.pct}%</strong></span>`)
          .join(" · ");
        return `
        <button type="button" class="lt-card" style="border-left-color:${lt.color};" data-drill="${escHtml(lt.key)}">
          <div class="lt-header">
            <span class="lt-name">${escHtml(lt.label)}</span>
            <span class="lt-count">×${lt.count} layers</span>
          </div>
          <div class="lt-metrics">
            <div>
              <div class="lt-metric-label">Avg / Layer</div>
              <div class="lt-metric-val">${fmtUs(lt.avg_dur_us)}</div>
            </div>
            <div>
              <div class="lt-metric-label">${lt.layer_type === "Draft" ? "Rel. to Main E2E" : "Group E2E %"}</div>
              <div class="lt-metric-val" style="color:${lt.color};">${fmtPct(lt.total_e2e_ratio_pct, 1)}</div>
            </div>
            <div>
              <div class="lt-metric-label">MBU / MFU</div>
              <div class="lt-metric-val">${lt.mbu !== null ? lt.mbu.toFixed(0) + "%" : "—"} / ${lt.mfu !== null ? lt.mfu.toFixed(0) + "%" : "—"}</div>
            </div>
          </div>
          ${mb.length ? `
            <div style="margin:6px 0 8px;">
              <div style="display:flex; height:6px; border-radius:99px; overflow:hidden; background:#f1f5f9; margin-bottom:5px;">${miniBarSegs}</div>
              <div style="font-size:11px; color:#475569; line-height:1.4;">${miniSummary}</div>
            </div>` : ""}
          <div class="lt-footer">
            <span class="num">Range ${fmtUs(lt.min_layer.dur_us)} (${escHtml(lt.min_layer.label)}) ~ ${fmtUs(lt.max_layer.dur_us)} (${escHtml(lt.max_layer.label)})</span>
            <span class="lt-drill-cta">Inspect →</span>
          </div>
        </button>`;
      })
      .join("");

    const bf16BtnLabel = rep.hardware.bf16_tflops !== null && rep.hardware.bf16_tflops !== undefined ? `BF16 (${rep.hardware.bf16_tflops}T)` : "BF16 (N/A)";
    const fp8BtnLabel = rep.hardware.fp8_tflops !== null && rep.hardware.fp8_tflops !== undefined ? `FP8 (${rep.hardware.fp8_tflops}T)` : "FP8 (N/A)";
    const rfCutoffUnavailable =
      state.rooflineCoreOnly &&
      vd.global_ops.some(
        (o) =>
          o.ai !== null &&
          o.ai >= 2.0 &&
          o.achieved_tflops !== null &&
          o.achieved_tflops > 0 &&
          o.module !== "Norm / Quant" &&
          (o.e2e_ratio_pct === null || o.e2e_ratio_pct === undefined)
      );
    const rfSubtitle =
      "Vertical dashed lines show headroom to physical ceiling · Labels show MFU/MBU at each op's native precision · Click a bubble to inspect its layer" +
      (rfCutoffUnavailable
        ? " · E2E share cutoff (≥0.25%) skipped because model/layer E2E timing is unavailable"
        : "");

    mainEl.innerHTML = `
      ${kpiHtml}
      ${anomalyHtml}

      <div class="card">
        <div class="card-header">
          <div class="card-title-group">
            <div class="card-title">1. Model E2E Latency Composition</div>
            <div class="card-subtitle">Main model ${escHtml(sum.main_model_name)} avg/step ${sum.main_e2e_ms !== null && sum.main_e2e_ms !== undefined ? fmtMs(sum.main_e2e_ms) : "Unavailable"} · ${
              state.compMode === "module"
                ? "Grouped by functional module (click a segment to filter core operators below)"
                : "Grouped by layer type (click a segment to drill down into that layer type)"
            }</div>
          </div>
          <div class="card-actions">
            ${sum.draft_e2e_ms === null || sum.draft_e2e_ms === undefined ? `<span class="pill pill-warn">Draft: Unavailable</span>` : sum.draft_e2e_ms > 0 ? `<span class="pill pill-hw">Draft: ${fmtMs(sum.draft_e2e_ms)}</span>` : ""}
            <div class="seg-group">
              <button type="button" class="seg-btn ${state.compMode === "module" ? "active" : ""}" data-compmode="module">By Module</button>
              <button type="button" class="seg-btn ${state.compMode === "layer_type" ? "active" : ""}" data-compmode="layer_type">By Layer Type</button>
            </div>
          </div>
        </div>
        <div class="card-body">
          ${activeComp.length
            ? `<div class="comp-bar-wrap">
                 <div class="comp-bar">${compSegs}</div>
                 <div class="comp-legend">${compLegend}</div>
               </div>`
            : `<div class="empty-state" style="padding:14px;">E2E latency composition unavailable (no measured model or layer timing).</div>`}
          ${stepPills}
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div class="card-title-group">
            <div class="card-title">2. Layerwise Average Latency Breakdown (click any layer type or bar to drill down)</div>
            <div class="card-subtitle">Inspect average layer-type shares and cross-layer distribution, then drill into sorted ops and focused timelines</div>
          </div>
          <div class="card-actions">
            <div class="seg-group">
              <button type="button" class="seg-btn ${state.layerBarOverlay === "both" ? "active" : ""}" data-overlay="both">Overlay MBU/MFU</button>
              <button type="button" class="seg-btn ${state.layerBarOverlay === "none" ? "active" : ""}" data-overlay="none">Duration Only</button>
            </div>
          </div>
        </div>
        <div class="card-body">
          <div class="layer-type-grid">${ltCardsHtml}</div>
          <div class="svg-wrap" id="overview-layer-bars"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div class="card-title-group">
            <div class="card-title">3. Core Operator Roofline (bubble area ∝ per-step cumulative duration)</div>
            <div class="card-subtitle">${rfSubtitle}</div>
          </div>
          <div class="card-actions">
            <div class="seg-group">
              <button type="button" class="seg-btn ${state.rooflineCoreOnly ? "active" : ""}" data-rfscope="core">Core Ops Only</button>
              <button type="button" class="seg-btn ${!state.rooflineCoreOnly ? "active" : ""}" data-rfscope="all">All Ops</button>
            </div>
            <div class="seg-group">
              <button type="button" class="seg-btn ${state.ceilingMode === "bf16" ? "active" : ""}" data-ceil="bf16">${bf16BtnLabel}</button>
              <button type="button" class="seg-btn ${state.ceilingMode === "fp8" ? "active" : ""}" data-ceil="fp8">${fp8BtnLabel}</button>
            </div>
            <button type="button" class="btn btn-sm" id="btn-export-roofline">Export SVG</button>
          </div>
        </div>
        <div class="card-body" style="padding:12px 16px;">
          <div class="svg-wrap" id="overview-roofline"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div class="card-title-group">
            <div class="card-title">4. Top Core Operators (ranked by Model-E2E %)</div>
            <div class="card-subtitle">Showing Top 15 core operators by default · Click any row to expand Level 3 GPU events or jump to a sample layer</div>
          </div>
        </div>
        <div class="card-body-flush" id="overview-op-table"></div>
      </div>
    `;

    mainEl.querySelectorAll("[data-drill]").forEach((el) => {
      el.addEventListener("click", () => openLayer(el.getAttribute("data-drill")));
    });
    mainEl.querySelectorAll("[data-filter-mod]").forEach((el) => {
      el.addEventListener("click", () => {
        const mod = el.getAttribute("data-filter-mod");
        state.overviewShowAllOps = true;
        state.moduleFilter = mod;
        const tbl = document.getElementById("overview-op-table");
        renderOpTable(tbl, vd.global_ops, {
          isLayerView: false,
          allowLayerJump: true,
          compactOverview: true,
          totalE2eLabel: "Model-E2E %",
        });
        if (tbl) tbl.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
    mainEl.querySelectorAll(".seg-btn[data-compmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.compMode = btn.getAttribute("data-compmode");
        render();
      });
    });
    const anomBtn = document.getElementById("btn-jump-anomaly");
    if (anomBtn && primaryLt) {
      anomBtn.addEventListener("click", () => openLayer(primaryLt.max_layer.key));
    }
    mainEl.querySelectorAll(".step-pill[data-step]").forEach((el) => {
      el.addEventListener("click", () => {
        state.stepKey = el.getAttribute("data-step");
        render();
      });
    });
    mainEl.querySelectorAll(".seg-btn[data-ceil]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.ceilingMode = btn.getAttribute("data-ceil");
        render();
      });
    });
    mainEl.querySelectorAll(".seg-btn[data-rfscope]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.rooflineCoreOnly = btn.getAttribute("data-rfscope") === "core";
        render();
      });
    });
    mainEl.querySelectorAll(".seg-btn[data-overlay]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layerBarOverlay = btn.getAttribute("data-overlay");
        renderLayerBarChart(document.getElementById("overview-layer-bars"), vd.layers);
        mainEl.querySelectorAll(".seg-btn[data-overlay]").forEach((b) => b.classList.toggle("active", b.getAttribute("data-overlay") === state.layerBarOverlay));
      });
    });

    const rfPoints = vd.global_ops
      .filter((o) => {
        if (o.ai === null || o.ai <= 0 || o.achieved_tflops === null || o.achieved_tflops <= 0) return false;
        if (state.rooflineCoreOnly) {
          const passesE2e =
            o.e2e_ratio_pct === null || o.e2e_ratio_pct === undefined
              ? true
              : o.e2e_ratio_pct >= 0.25;
          return o.ai >= 2.0 && passesE2e && o.module !== "Norm / Quant";
        }
        return true;
      })
      .map((o) => ({
        id: `${o.op_name}::${o.module}`,
        label: o.friendly_name,
        op_name: o.op_name,
        module: o.module,
        color: moduleMeta(o.module).color,
        ai: o.ai,
        achieved_tflops: o.achieved_tflops,
        dur_us: o.total_dur_us,
        timing_partial: !!o.timing_coverage_partial,
        e2e_pct: o.e2e_ratio_pct,
        mfu: o.mfu,
        mbu: o.mbu,
        compute_type: o.compute_type,
        peak_tflops: o.peak_tflops,
        calls: o.calls_per_step,
        layer_count: o.layer_count,
        sample_layer_key: o.sample_layer_key,
        primary_layer_type: o.primary_layer_type,
        bottleneck: o.bottleneck,
      }));

    const legendItems = Array.from(new Set(rfPoints.map((p) => p.module))).map((m) => ({
      label: m,
      color: moduleMeta(m).color,
    }));

    const rfTitle = `${rep.run_dir_name} · ${rep.phase} · ${rep.hardware.name} Operator Roofline (bubble area ∝ per-step duration)`;
    const rfSvg = window.TSRoofline.render(document.getElementById("overview-roofline"), {
      points: rfPoints,
      hardware: rep.hardware,
      ceilingMode: state.ceilingMode,
      title: rfTitle,
      compact: false,
      legendItems,
      onHover: (evt, p) => {
        if (!evt || !p) { showTooltip(null, null); return; }
        const hasLayerType = !!(
          p.primary_layer_type &&
          p.primary_layer_type !== "Non-Layer" &&
          p.primary_layer_type !== "Ambiguous" &&
          vd.layer_types.some((lt) => lt.layer_type === p.primary_layer_type)
        );
        const clickPrompt = hasLayerType
          ? `<div style="margin-top:6px; font-size:11px; color:#93c5fd;">Click to inspect ${escHtml(p.primary_layer_type)} layers →</div>`
          : p.sample_layer_key
            ? `<div style="margin-top:6px; font-size:11px; color:#93c5fd;">Click to inspect details →</div>`
            : "";
        showTooltip(evt, `
          <div class="tooltip-title">${escHtml(p.label)}</div>
          <div class="tooltip-sub">${escHtml(p.op_name)} · ${escHtml(p.module)} · ${p.calls} calls/step</div>
          <div class="tooltip-grid">
            <span class="tooltip-k">Total / Step</span><span class="tooltip-v">${p.timing_partial ? "≥ " : ""}${fmtUs(p.dur_us)}${p.timing_partial ? " (partial)" : ""} (${fmtPct(p.e2e_pct, 2)} E2E)</span>
            <span class="tooltip-k">Arithmetic Intensity</span><span class="tooltip-v">${p.ai.toFixed(2)} FLOP/B</span>
            <span class="tooltip-k">Achieved Compute</span><span class="tooltip-v">${p.achieved_tflops.toFixed(1)} TFLOP/s</span>
            <span class="tooltip-k">Est.MBU (HBM)</span><span class="tooltip-v">${fmtPct(p.mbu)}</span>
            <span class="tooltip-k">MFU (${shortPrec(p.compute_type) || "Total"})</span><span class="tooltip-v">${fmtPct(p.mfu)}</span>
            <span class="tooltip-k">Diagnosis</span><span class="tooltip-v">${escHtml(p.bottleneck ? p.bottleneck.label : "—")}</span>
          </div>
          ${clickPrompt}
        `);
      },
      onPointClick: (p) => {
        showTooltip(null, null);
        if (
          p.primary_layer_type &&
          p.primary_layer_type !== "Non-Layer" &&
          p.primary_layer_type !== "Ambiguous" &&
          vd.layer_types.some((lt) => lt.layer_type === p.primary_layer_type)
        ) {
          openLayer(`type::${p.primary_layer_type}`);
        } else if (p.sample_layer_key) {
          openLayer(p.sample_layer_key);
        }
      },
    });

    document.getElementById("btn-export-roofline").addEventListener("click", () => {
      downloadSvg(rfSvg, `${rep.run_dir_name}-roofline-${state.ceilingMode}.svg`);
    });

    renderLayerBarChart(document.getElementById("overview-layer-bars"), vd.layers);

    renderOpTable(document.getElementById("overview-op-table"), vd.global_ops, {
      isLayerView: false,
      allowLayerJump: true,
      compactOverview: true,
      totalE2eLabel: "Model-E2E %",
    });
  }

  function renderLayerDetail(mainEl) {
    disposeActiveTimeline();
    const rep = state.report;
    const vd = currentViewData();
    const key = state.targetLayerKey;
    const isTypeView = key && key.startsWith("type::");

    let layerObj = null;
    let typeObj = null;
    let timelineData = null;
    let timelineLabel = "";

    if (isTypeView) {
      typeObj = vd.layer_types.find((t) => t.key === key) || vd.layer_types[0];
      if (!typeObj) { openOverview(); return; }
      const repLayer = vd.layers.find((l) => l.key === typeObj.median_layer_key);
      timelineData = repLayer ? repLayer.timeline : null;
      timelineLabel = repLayer ? `Median Layer ${repLayer.module_name}` : typeObj.label;
      if (!timelineData && repLayer && rep.views["all"]) {
        const fallbackL = rep.views["all"].layers.find((l) => l.key === repLayer.key);
        if (fallbackL && fallbackL.timeline) {
          timelineData = fallbackL.timeline;
          timelineLabel = `Median Layer ${repLayer.module_name} (Representative Step)`;
        }
      }
    } else {
      layerObj = vd.layers.find((l) => l.key === key) || vd.layers[0];
      if (!layerObj) { openOverview(); return; }
      timelineData = layerObj.timeline;
      if (!timelineData && rep.views["all"]) {
        const fallbackL = rep.views["all"].layers.find((l) => l.key === layerObj.key);
        if (fallbackL && fallbackL.timeline) {
          timelineData = fallbackL.timeline;
          timelineLabel = `${layerObj.module_name} (Representative Step)`;
        }
      } else {
        timelineLabel = layerObj.module_name;
      }
    }

    const jumpOpts = [
      `<optgroup label="Layer Types (averaged across matching layers)">`,
      ...vd.layer_types.map((t) => `<option value="${escHtml(t.key)}" ${t.key === key ? "selected" : ""}>${escHtml(t.label)} (×${t.count} · avg ${fmtUs(t.avg_dur_us)})</option>`),
      `</optgroup>`,
      `<optgroup label="Individual Layers">`,
      ...vd.layers.map((l) => `<option value="${escHtml(l.key)}" ${l.key === key ? "selected" : ""}>${escHtml(l.label)} · ${escHtml(l.layer_type)} · ${fmtUs(l.dur_us)} (${fmtPct(l.e2e_ratio_pct, 2)})</option>`),
      `</optgroup>`,
    ].join("");

    let prevKey = null;
    let nextKey = null;
    if (!isTypeView && layerObj) {
      const idx = vd.layers.findIndex((l) => l.key === layerObj.key);
      if (idx > 0) prevKey = vd.layers[idx - 1].key;
      if (idx >= 0 && idx < vd.layers.length - 1) nextKey = vd.layers[idx + 1].key;
    }

    const titleText = isTypeView
      ? `${typeObj.label} · Typical Layer Average (×${typeObj.count} layers)`
      : `${layerObj.module_name} (${layerObj.layer_type})`;
    const badgeColor = isTypeView ? typeObj.color : (rep.layer_type_meta[layerObj.layer_type] || { color: "#475569" }).color;

    const durUs = isTypeView ? typeObj.avg_dur_us : layerObj.dur_us;
    const activeUs = isTypeView ? typeObj.avg_active_us : layerObj.active_us;
    const bubbleUs = isTypeView ? typeObj.avg_bubble_us : layerObj.bubble_us;
    const bubblePct = isTypeView ? typeObj.bubble_pct : layerObj.bubble_pct;
    const e2ePct = isTypeView ? typeObj.single_e2e_ratio_pct : layerObj.e2e_ratio_pct;
    const mfu = isTypeView ? typeObj.mfu : layerObj.mfu;
    const mbu = isTypeView ? typeObj.mbu : layerObj.mbu;

    const extraKpi = isTypeView
      ? `<div class="kpi-card">
           <div class="kpi-label">Group Total E2E %</div>
           <div class="kpi-value" style="color:${badgeColor};">${fmtPct(typeObj.total_e2e_ratio_pct, 2)}</div>
           <div class="kpi-sub">×${typeObj.count} layers total ${fmtMs(typeObj.total_dur_ms)} · Slowest ${escHtml(typeObj.max_layer.label)} (${fmtUs(typeObj.max_layer.dur_us)})</div>
         </div>`
      : `<div class="kpi-card">
           <div class="kpi-label">Layer Efficiency Diagnosis</div>
           <div class="kpi-value" style="font-size:17px;">${escHtml(layerObj.bottleneck_resource || "—")}</div>
           <div class="kpi-sub">
             Roofline Eff: ${layerObj.roofline_efficiency !== null ? layerObj.roofline_efficiency + "%" : "—"}
             · IO Amp: ${layerObj.io_amplification !== null ? layerObj.io_amplification + "×" : "—"}
           </div>
         </div>`;

    const memberLinksHtml = isTypeView
      ? `<div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-bottom:14px;">
           <span style="font-size:12px; color:#64748b; font-weight:600;">Inspect individual layer:</span>
           ${typeObj.layer_keys.slice(0, 24).map((lk) => {
             const l = vd.layers.find((x) => x.key === lk);
             if (!l) return "";
             const isMax = lk === typeObj.max_layer.key;
             return `<button type="button" class="chip" style="${isMax ? "border-color:#f59e0b; background:#fffbeb; color:#b45309;" : ""}" data-open-layer="${escHtml(lk)}">${escHtml(l.label)} (${fmtUs(l.dur_us)})</button>`;
           }).join("")}
           ${typeObj.layer_keys.length > 24 ? `<span style="font-size:11.5px; color:#94a3b8;">... ${typeObj.layer_keys.length} layers total (use top selector to jump)</span>` : ""}
         </div>`
      : "";

    const opRows = isTypeView
      ? typeObj.ops_grouped
      : state.layerOpMode === "ordered"
      ? layerObj.ops_ordered
      : layerObj.ops_grouped;

    mainEl.innerHTML = `
      <div class="breadcrumb-bar">
        <div class="breadcrumb-left">
          <button type="button" class="btn" id="btn-back-overview">← Model Overview</button>
          <span class="breadcrumb-sep">/</span>
          <span class="breadcrumb-current">
            <span class="dot" style="background:${badgeColor}; width:10px; height:10px;"></span>
            ${escHtml(titleText)}
          </span>
        </div>
        <div class="breadcrumb-nav">
          ${prevKey ? `<button type="button" class="btn btn-sm" id="btn-prev-layer">‹ Prev Layer</button>` : ""}
          <label class="sr-only" for="ctrl-layer-jump">Jump to layer or layer type</label>
          <select id="ctrl-layer-jump" class="ctrl-select" style="max-width:290px;">${jumpOpts}</select>
          ${nextKey ? `<button type="button" class="btn btn-sm" id="btn-next-layer">Next Layer ›</button>` : ""}
        </div>
      </div>

      ${memberLinksHtml}

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">${isTypeView ? "Avg Layer Duration" : "Layer Duration"}</div>
          <div class="kpi-value">${fmtUs(durUs)}</div>
          <div class="kpi-sub">Active ${fmtUs(activeUs)} · Bubble ${fmtUs(bubbleUs)} (${fmtPct(bubblePct)})</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Share of Model-E2E</div>
          <div class="kpi-value" style="color:#0f172a;">${fmtPct(e2ePct, 2)}</div>
          <div class="kpi-sub">Main Model E2E ${vd.summary.main_e2e_ms !== null && vd.summary.main_e2e_ms !== undefined ? fmtMs(vd.summary.main_e2e_ms) : "Unavailable"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Layer Est.MBU (HBM)</div>
          <div class="kpi-value" style="color:#2563eb;">${fmtPct(mbu, 2)}</div>
          <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, mbu || 0)}%; background:#2563eb;"></div></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Layer MFU Total</div>
          <div class="kpi-value" style="color:#059669;">${fmtPct(mfu, 2)}</div>
          <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, mfu || 0)}%; background:#059669;"></div></div>
        </div>
        ${extraKpi}
      </div>

      <div class="card">
        <div class="card-header">
          <div class="card-title-group">
            <div class="card-title">Sorted Layer Operators · MBU / MFU · Layerwise &amp; Model-E2E Share</div>
            <div class="card-subtitle">Click any operator row to expand Level 3 GPU events (Grid / Block / Regs / SMem) and highlight the timeline below</div>
          </div>
          ${!isTypeView ? `
            <div class="card-actions">
              <div class="seg-group">
                <button type="button" class="seg-btn ${state.layerOpMode === "sorted" ? "active" : ""}" data-opmode="sorted">Grouped &amp; Sorted</button>
                <button type="button" class="seg-btn ${state.layerOpMode === "ordered" ? "active" : ""}" data-opmode="ordered">Execution Order</button>
              </div>
            </div>` : ""}
        </div>
        <div class="card-body-flush" id="layer-op-table"></div>
      </div>

      <div class="two-col">
        <div class="card" style="margin-bottom:0;">
          <div class="card-header">
            <div class="card-title-group">
              <div class="card-title">Layer Operator Roofline</div>
              <div class="card-subtitle">Operators with valid FLOPs &amp; HBM bytes · Bubble area ∝ layer duration</div>
            </div>
            <div class="seg-group">
              <button type="button" class="seg-btn ${state.ceilingMode === "bf16" ? "active" : ""}" data-ceil="bf16">BF16</button>
              <button type="button" class="seg-btn ${state.ceilingMode === "fp8" ? "active" : ""}" data-ceil="fp8">FP8</button>
            </div>
          </div>
          <div class="card-body" style="padding:10px 12px;">
            <div class="svg-wrap" id="layer-roofline"></div>
          </div>
        </div>

        <div class="card" style="margin-bottom:0;">
          <div class="card-header">
            <div class="card-title-group">
              <div class="card-title">Layer Module Breakdown</div>
              <div class="card-subtitle">Aggregated latency and share by submodule</div>
            </div>
          </div>
          <div class="card-body" id="layer-mod-breakdown"></div>
        </div>
      </div>

      <div class="card" style="margin-top:18px;">
        <div class="card-header">
          <div class="card-title-group">
            <div class="card-title">Focused Layer Timeline (Layer → Op → GPU Stream Events)</div>
            <div class="card-subtitle">Inspect kernel serialization, multi-stream overlap, and inter-kernel bubbles</div>
          </div>
        </div>
        <div class="card-body-flush" id="layer-timeline"></div>
      </div>
    `;

    document.getElementById("btn-back-overview").addEventListener("click", openOverview);
    document.getElementById("ctrl-layer-jump").addEventListener("change", (e) => openLayer(e.target.value));
    if (prevKey) document.getElementById("btn-prev-layer").addEventListener("click", () => openLayer(prevKey));
    if (nextKey) document.getElementById("btn-next-layer").addEventListener("click", () => openLayer(nextKey));
    mainEl.querySelectorAll("[data-open-layer]").forEach((btn) => {
      btn.addEventListener("click", () => openLayer(btn.getAttribute("data-open-layer")));
    });
    mainEl.querySelectorAll(".seg-btn[data-opmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layerOpMode = btn.getAttribute("data-opmode");
        state.expandedOps.clear();
        render();
      });
    });
    mainEl.querySelectorAll(".seg-btn[data-ceil]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.ceilingMode = btn.getAttribute("data-ceil");
        render();
      });
    });

    renderOpTable(document.getElementById("layer-op-table"), opRows, {
      isLayerView: true,
      isLayerTypeView: isTypeView,
      allowLayerJump: false,
      onRowSelect: (opName) => {
        if (state.activeTimeline) state.activeTimeline.highlightOp(opName);
      },
    });

    const groupedForRf = isTypeView ? typeObj.ops_grouped : layerObj.ops_grouped;
    const rfPts = groupedForRf
      .filter((o) => o.ai !== null && o.ai > 0 && o.achieved_tflops !== null && o.achieved_tflops > 0)
      .map((o) => ({
        id: o.op_name,
        label: o.friendly_name,
        op_name: o.op_name,
        module: o.module,
        color: moduleMeta(o.module).color,
        ai: o.ai,
        achieved_tflops: o.achieved_tflops,
        dur_us: o.dur_us,
        timing_partial: !!o.timing_coverage_partial,
        e2e_pct: o.e2e_ratio_pct,
        layer_pct: o.layer_ratio_pct,
        mfu: o.mfu,
        mbu: o.mbu,
        compute_type: o.compute_type,
        peak_tflops: o.peak_tflops || (rep.hardware.compute_peaks_tflops || {})[o.compute_type] || null,
        bottleneck: o.bottleneck,
      }));

    window.TSRoofline.render(document.getElementById("layer-roofline"), {
      points: rfPts,
      hardware: rep.hardware,
      ceilingMode: state.ceilingMode,
      title: "",
      compact: true,
      onHover: (evt, p) => {
        if (!evt || !p) { showTooltip(null, null); return; }
        showTooltip(evt, `
          <div class="tooltip-title">${escHtml(p.label)}</div>
          <div class="tooltip-sub">${escHtml(p.op_name)}</div>
          <div class="tooltip-grid">
            <span class="tooltip-k">Layer Duration</span><span class="tooltip-v">${p.timing_partial ? "≥ " : ""}${fmtUs(p.dur_us)}${p.timing_partial ? " (partial)" : ""} (${fmtPct(p.layer_pct, 1)})</span>
            <span class="tooltip-k">Model E2E %</span><span class="tooltip-v">${fmtPct(p.e2e_pct, 2)}</span>
            <span class="tooltip-k">AI / Compute</span><span class="tooltip-v">${p.ai.toFixed(1)} F/B · ${p.achieved_tflops.toFixed(1)} TF/s</span>
            <span class="tooltip-k">MBU / MFU</span><span class="tooltip-v">${fmtPct(p.mbu)} / ${fmtPct(p.mfu)}</span>
          </div>
        `);
      },
      onPointClick: (p) => {
        state.highlightedOpName = p.op_name;
        if (state.activeTimeline) state.activeTimeline.highlightOp(p.op_name);
        renderOpTable(document.getElementById("layer-op-table"), opRows, {
          isLayerView: true,
          isLayerTypeView: isTypeView,
          onRowSelect: (opName) => { if (state.activeTimeline) state.activeTimeline.highlightOp(opName); },
        });
      },
    });

    const modSums = {};
    groupedForRf.forEach((o) => {
      if (o.dur_us !== null && o.dur_us !== undefined) {
        modSums[o.module] = (modSums[o.module] || 0) + o.dur_us;
      }
    });
    const modEntries = Object.entries(modSums).sort((a, b) => b[1] - a[1]);
    const durDenom = durUs || 0;
    const totalModUs = Math.max(durDenom, modEntries.reduce((a, b) => a + b[1], 0), 1e-6);
    const modHtml = modEntries
      .map(([m, us]) => {
        const pct = durDenom > 0 ? (us / durDenom) * 100 : 0;
        const mm = moduleMeta(m);
        return `
          <div style="margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; font-size:12.5px; margin-bottom:4px;">
              <span style="display:inline-flex; align-items:center; gap:7px; font-weight:600;">
                <span class="dot" style="background:${mm.color};"></span>${escHtml(m)}
              </span>
              <span class="num"><strong>${fmtUs(us)}</strong> <span style="color:#64748b;">(${pct.toFixed(1)}%)</span></span>
            </div>
            <div style="height:8px; background:#f1f5f9; border-radius:99px; overflow:hidden;">
              <div style="height:100%; width:${Math.min(100, (us / totalModUs) * 100)}%; background:${mm.color}; border-radius:99px;"></div>
            </div>
          </div>`;
      })
      .join("");
    const bubbleRow = `
      <div style="margin-top:16px; padding-top:12px; border-top:1px dashed #e2e8f0; display:flex; justify-content:space-between; font-size:12px; color:#64748b;">
        <span>Inter-Kernel Bubble (Span − Active)</span>
        <span class="num"><strong>${fmtUs(bubbleUs)}</strong> (${fmtPct(bubblePct)})</span>
      </div>
    `;
    document.getElementById("layer-mod-breakdown").innerHTML = modHtml + bubbleRow;

    const tlContainer = document.getElementById("layer-timeline");
    const modColorMap = Object.fromEntries(Object.entries(rep.module_meta || {}).map(([k, v]) => [k, v.color]));
    state.activeTimeline = window.TSTimeline.create(tlContainer, {
      timeline: timelineData,
      moduleColors: modColorMap,
      layerLabel: timelineLabel,
      onSelectOp: (opName) => {
        state.highlightedOpName = opName;
        renderOpTable(document.getElementById("layer-op-table"), opRows, {
          isLayerView: true,
          isLayerTypeView: isTypeView,
          onRowSelect: (n) => { if (state.activeTimeline) state.activeTimeline.highlightOp(n); },
        });
      },
      onHover: (evt, hit) => {
        if (!evt || !hit) { showTooltip(null, null); return; }
        if (hit.kind === "op") {
          const o = hit.data;
          showTooltip(evt, `
            <div class="tooltip-title">${escHtml(o.friendly_name)}</div>
            <div class="tooltip-sub">${escHtml(o.op_name)} · ${escHtml(o.module)}</div>
            <div class="tooltip-grid">
              <span class="tooltip-k">Rel. Start</span><span class="tooltip-v">+${fmtUs(o.rel_ts_us)}</span>
              <span class="tooltip-k">Duration</span><span class="tooltip-v">${fmtUs(o.dur_us)}</span>
              <span class="tooltip-k">Est.MBU</span><span class="tooltip-v">${o.mbu !== null && o.mbu !== undefined ? (o.mbu * 100).toFixed(1) + "%" : "—"}</span>
              <span class="tooltip-k">MFU</span><span class="tooltip-v">${o.mfu !== null && o.mfu !== undefined ? (o.mfu * 100).toFixed(1) + "%" : "—"}</span>
            </div>
          `);
        } else {
          const k = hit.data;
          const kindLabel = k.cat === "gpu_memcpy" ? "GPU Memcpy" : k.cat === "gpu_memset" ? "GPU Memset" : "CUDA Kernel";
          showTooltip(evt, `
            <div class="tooltip-title">${escHtml(k.short_name)}</div>
            <div class="tooltip-sub">${escHtml(kindLabel)} · ${escHtml(k.full_name || k.name || "")}</div>
            <div class="tooltip-grid">
              <span class="tooltip-k">Stream</span><span class="tooltip-v">${k.stream}</span>
              <span class="tooltip-k">Rel. Start</span><span class="tooltip-v">+${fmtUs(k.rel_ts_us)}</span>
              <span class="tooltip-k">Duration</span><span class="tooltip-v">${fmtUs(k.dur_us)}</span>
              <span class="tooltip-k">Grid / Block</span><span class="tooltip-v">${k.grid ? `[${k.grid.join(",")}]` : "—"} / ${k.block ? `[${k.block.join(",")}]` : "—"}</span>
            </div>
          `);
        }
      },
    });
  }

  function render() {
    renderTopbar();
    const mainEl = document.getElementById("app-main");
    if (!state.report) {
      if (state.initialError) {
        const hint = state.runs.length > 1
          ? " Use the run selector in the top bar to switch to another available run."
          : "";
        mainEl.innerHTML = `<div class="card"><div class="empty-state" style="color:#dc2626;"><strong>Error loading report:</strong> ${escHtml(state.initialError)}${hint}</div></div>`;
      } else {
        mainEl.innerHTML = `<div class="card"><div class="empty-state">No profiling data loaded.</div></div>`;
      }
      return;
    }
    if (state.view === "layer" && state.targetLayerKey) {
      renderLayerDetail(mainEl);
    } else {
      renderOverview(mainEl);
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    if (state.report) {
      state.currentRunId =
        window.__INITIAL_RUN_ID__ ||
        state.report.server_run_id ||
        state.report.run_dir_name;
      state.ceilingMode = state.report.phase === "Prefill" ? "fp8" : "bf16";
      render();
    } else if (state.initialError) {
      state.currentRunId = window.__INITIAL_RUN_ID__ || (state.runs[0] ? state.runs[0].id : null);
      render();
    } else if (state.runs.length > 0) {
      loadRun(state.runs[0].id);
    } else {
      render();
    }
  });
})();
"""

REPORT_ASSETS: dict[str, tuple[str, str]] = {
    "style.css": ("text/css; charset=utf-8", STYLE_CSS),
    "roofline.js": ("application/javascript; charset=utf-8", ROOFLINE_JS),
    "timeline.js": ("application/javascript; charset=utf-8", TIMELINE_JS),
    "app.js": ("application/javascript; charset=utf-8", APP_JS),
}
