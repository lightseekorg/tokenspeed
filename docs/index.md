---
layout: doc
aside: false
prev: false
next: false
---

<a id="start-here"></a><a id="common-workflow"></a><a id="minimal-server"></a><a id="high-performance-shape"></a>

<HomeHero />

## Design notes and RFCs

Use the task guides and parameter references to deploy and operate TokenSpeed.
For architectural context, use the following document types:

- **Design notes** explain current subsystem architecture, invariants, and
  rationale. Start with the [event loop design](./design/event-loop.md),
  [cache concepts](./design/cache-concepts.md),
  [scheduler design](./design/scheduler.md), or
  [unified decode path](./design/unified_path.md).
- **RFCs** record proposals and historical decisions. Check the status at the
  start of each RFC before using it as architectural context. For example, see
  the [Rust control plane RFC](./rfcs/0002-rust-control-plane.md) or the
  [forward reload RFC](./rfcs/0003-forward-reload.md).
