// Tape viewer for docs/guide/visualize.md. It draws the JSON that
// `Tape.write_json` writes as a layered graph. It does nothing on pages
// without a `.tape-viewer` element.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const COL = 190;      // horizontal distance between columns
  const ROW = 64;       // vertical distance between boxes in a column
  const VW = 150, VH = 40, OW = 112, OH = 32, PAD = 16;
  const TOP = 40;       // room above the rows for edges that skip columns

  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function bytes(v, size) {
    let n = 1;
    for (const d of v.shape) n *= d;
    return n * size;
  }

  function mb(b) {
    return b >= 1e5 ? (b / 1e6).toFixed(1) + " MB" : b >= 1e3 ? (b / 1e3).toFixed(1) + " kB" : b + " B";
  }

  // Columns: values that no node produces start at level 0. A node sits one
  // column right of its rightmost input, and its output one column further.
  function layout(g) {
    const level = new Map();
    const produced = new Set(g.nodes.map((n) => n.output));
    g.values.forEach((v) => { if (!produced.has(v.id)) level.set(v.id, 0); });
    const placed = new Set();
    const nodeLevel = g.nodes.map((n) => {
      let l = 0;
      for (const i of n.inputs) l = Math.max(l, level.get(i) || 0);
      level.set(n.output, l + 1);
      return l;
    });
    // A value that no node produces, such as a parameter, goes in the column
    // before its first use, not in the first column. This changes no node's
    // level: each node is at least as far right as its inputs.
    g.nodes.forEach((n, i) => {
      for (const v of n.inputs) {
        if (!produced.has(v) && level.get(v) === 0 && !placed.has(v)) {
          level.set(v, nodeLevel[i]);
          placed.add(v);
        }
      }
    });
    // A value that a node only keeps (no node reads it as an input) goes in
    // the column before that node.
    const read = new Set(g.nodes.flatMap((n) => n.inputs));
    g.nodes.forEach((n, i) => {
      for (const k of n.keeps) {
        if (!read.has(k) && !produced.has(k)) level.set(k, nodeLevel[i]);
      }
    });
    const cols = new Map();
    const place = (key, col) => {
      if (!cols.has(col)) cols.set(col, []);
      cols.get(col).push(key);
    };
    g.values.forEach((v) => place("v" + v.id, 2 * level.get(v.id)));
    g.nodes.forEach((n, i) => place("n" + i, 2 * nodeLevel[i] + 1));
    const pos = new Map();
    let width = 0, height = 0;
    for (const [col, keys] of cols) {
      keys.forEach((key, row) => {
        const x = PAD + col * COL;
        const y = PAD + TOP + row * ROW;
        pos.set(key, { x: x, y: y });
        width = Math.max(width, x + VW + PAD);
        height = Math.max(height, y + VH + PAD);
      });
    }
    return { pos: pos, width: width, height: height };
  }

  function draw(host, g) {
    host.querySelector("svg")?.remove();
    host.querySelector(".tape-viewer-totals")?.remove();
    const size = g.dtype === "float64" ? 8 : g.dtype === "float16" || g.dtype === "bfloat16" ? 2 : 4;
    const L = layout(g);
    const svg = el("svg", {
      viewBox: "0 0 " + L.width + " " + L.height,
      width: L.width,
      role: "img",
      "aria-label": "Recorded tape with " + g.nodes.length + " operations and " + g.values.length + " values",
    });
    const defs = el("defs", {}, svg);
    const marker = el("marker", { id: "tv-arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0 0L10 5L0 10z", class: "tv-arrowhead" }, marker);
    const edges = el("g", {}, svg);
    const boxes = el("g", {}, svg);

    const centerOut = (key) => {
      const p = L.pos.get(key);
      return key[0] === "v" ? [p.x + VW, p.y + VH / 2] : [p.x + (VW + OW) / 2, p.y + VH / 2];
    };
    const centerIn = (key) => {
      const p = L.pos.get(key);
      return key[0] === "v" ? [p.x, p.y + VH / 2] : [p.x + (VW - OW) / 2, p.y + VH / 2];
    };
    const edge = (from, to, dashed) => {
      const [x1, y1] = centerOut(from);
      const [x2, y2] = centerIn(to);
      // An edge that skips columns arcs above the rows, so it does not run
      // behind the boxes in between, e.g. a skip connection.
      const skips = x2 - x1 > COL;
      const dx = skips ? 60 : Math.max(20, (x2 - x1) / 2);
      const cy1 = skips ? PAD / 2 : y1;
      const cy2 = skips ? PAD / 2 : y2;
      el("path", {
        d: "M" + x1 + " " + y1 + "C" + (x1 + dx) + " " + cy1 + " " + (x2 - dx) + " " + cy2 + " " + x2 + " " + y2,
        class: dashed ? "tv-edge tv-keep" : "tv-edge",
        "marker-end": "url(#tv-arrow)",
      }, edges);
    };

    g.nodes.forEach((n, i) => {
      for (const v of n.inputs) edge("v" + v, "n" + i, false);
      edge("n" + i, "v" + n.output, false);
      for (const k of n.keeps) {
        if (!n.inputs.includes(k) && k !== n.output) edge("v" + k, "n" + i, true);
      }
      const p = L.pos.get("n" + i);
      const grp = el("g", {}, boxes);
      el("title", {}, grp).textContent = "#" + i + " " + n.op;
      el("ellipse", { cx: p.x + VW / 2, cy: p.y + VH / 2, rx: OW / 2, ry: OH / 2, class: "tv-op" }, grp);
      el("text", { x: p.x + VW / 2, y: p.y + VH / 2 + 4, "text-anchor": "middle", class: "tv-t1" }, grp).textContent = n.op;
    });

    let params = 0, kept = 0, grads = 0;
    g.values.forEach((v) => {
      const b = bytes(v, size);
      if (v.kind === "param") params += b / size;
      if (v.kept && v.kind !== "param") kept += b;
      if (v.has_grad) grads += b;
      const p = L.pos.get("v" + v.id);
      const grp = el("g", {}, boxes);
      el("title", {}, grp).textContent =
        v.name + " [" + v.shape.join(", ") + "]\n" + v.kind + ", " + mb(b) +
        (v.kept ? ", kept for the backward pass" : "") + (v.has_grad ? ", has a gradient" : "");
      el("rect", {
        x: p.x, y: p.y, width: VW, height: VH, rx: 4,
        class: "tv-value tv-" + v.kind + (v.kept ? " tv-kept" : ""),
      }, grp);
      el("text", { x: p.x + VW / 2, y: p.y + 17, "text-anchor": "middle", class: "tv-t1" }, grp).textContent =
        v.name.length > 22 ? v.name.slice(0, 21) + "…" : v.name;
      el("text", { x: p.x + VW / 2, y: p.y + 32, "text-anchor": "middle", class: "tv-t2" }, grp).textContent =
        "[" + v.shape.join(", ") + "]";
    });

    const scroll = host.querySelector(".tape-viewer-scroll");
    scroll.appendChild(svg);
    const totals = document.createElement("p");
    totals.className = "tape-viewer-totals";
    totals.textContent = g.nodes.length + " operations · parameters " + params.toLocaleString("en-US") +
      " · kept " + mb(kept) + " · gradients " + mb(grads);
    host.appendChild(totals);
  }

  function init() {
    for (const host of document.querySelectorAll(".tape-viewer")) {
      if (host.dataset.ready) continue;
      host.dataset.ready = "1";
      const scroll = document.createElement("div");
      scroll.className = "tape-viewer-scroll";
      host.appendChild(scroll);
      const say = (text) => {
        host.querySelector(".tape-viewer-error")?.remove();
        const p = document.createElement("p");
        p.className = "tape-viewer-error";
        p.textContent = text;
        host.appendChild(p);
      };
      const show = (text) => {
        try {
          draw(host, JSON.parse(text));
          host.querySelector(".tape-viewer-error")?.remove();
        } catch (e) {
          say("This file is not a tape from Tape.write_json: " + e.message);
        }
      };
      const input = host.querySelector("input[type=file]");
      if (input) {
        input.addEventListener("change", () => {
          const file = input.files[0];
          if (file) file.text().then(show);
        });
      }
      if (host.dataset.src) {
        fetch(host.dataset.src).then((r) => r.text()).then(show).catch(() => say("Could not load " + host.dataset.src));
      }
    }
  }

  // With instant navigation, document$ fires on each page change.
  if (window.document$) window.document$.subscribe(init);
  else document.addEventListener("DOMContentLoaded", init);
})();
