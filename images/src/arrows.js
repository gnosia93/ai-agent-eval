// 요소 id끼리 화살표를 그립니다. connect(from, to, {from:'right', to:'left', ...})
//   from/to: 'left'|'right'|'top'|'bottom', fo/to_: 앵커 오프셋(px), color, dash, label, lx/ly: 라벨 위치 보정
//   via: [[x,y],...] 절대 좌표 경유점 (지정 시 경유점을 그대로 연결), u: 같은 방향으로 d만큼 나갔다 돌아오는 U자 경로
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("width", 1408); svg.setAttribute("height", 768);
  svg.style.cssText = "position:absolute;left:0;top:0;pointer-events:none;overflow:visible;z-index:5";
  const defs = document.createElementNS(NS, "defs");
  svg.appendChild(defs);
  const markers = {};
  function marker(color) {
    if (markers[color]) return markers[color];
    const id = "m" + Object.keys(markers).length;
    const m = document.createElementNS(NS, "marker");
    m.setAttribute("id", id); m.setAttribute("viewBox", "0 0 10 10"); m.setAttribute("refX", 9); m.setAttribute("refY", 5);
    m.setAttribute("markerWidth", 6); m.setAttribute("markerHeight", 6); m.setAttribute("orient", "auto-start-reverse");
    const p = document.createElementNS(NS, "path"); p.setAttribute("d", "M0,0 L10,5 L0,10 z"); p.setAttribute("fill", color);
    m.appendChild(p); defs.appendChild(m); markers[color] = id; return id;
  }
  function anchor(id, side, off) {
    const r = document.getElementById(id).getBoundingClientRect();
    off = off || 0;
    if (side === "left") return [r.left, r.top + r.height / 2 + off];
    if (side === "right") return [r.right, r.top + r.height / 2 + off];
    if (side === "top") return [r.left + r.width / 2 + off, r.top];
    return [r.left + r.width / 2 + off, r.bottom];
  }
  // 라인 아이콘 (viewBox 24x24, 검정 선 + 일부 색 채움)
  const SH = (c) => `<path d="M12 2.5 19.5 5.3v6c0 4.9-3.2 8.7-7.5 10.2C7.7 20 4.5 16.2 4.5 11.3v-6z" fill="${c}" stroke="#1f2937"/><path d="M12 5v14.3c3-1.4 5-4.3 5-8V7z" fill="#fff" opacity=".35" stroke="none"/>`;
  const ICONS = {
    user: '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7"/>',
    "shield-blue": SH("#5b8def"), "shield-orange": SH("#f2a33a"), "shield-green": SH("#4caf6d"), "shield-purple": SH("#9b7fe0"),
    chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M12 2v4M15 2v4M9 18v4M12 18v4M15 18v4M2 9h4M2 12h4M2 15h4M18 9h4M18 12h4M18 15h4"/><text x="12" y="14.6" text-anchor="middle" font-size="6.5" font-weight="800" fill="#1f2937" stroke="none" font-family="Arial">AI</text>',
    db: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    gear: '<circle cx="12" cy="12" r="3.2"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M5.3 18.7l2.1-2.1M16.6 7.4l2.1-2.1"/><circle cx="12" cy="12" r="6.5"/>',
    wrench: '<path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18l3 3 6.3-6.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.4-.6-.6-2.4z"/>',
    check: '<circle cx="12" cy="12" r="9.5"/><path d="M7.5 12.3l3 3 6-6.6"/>',
    flask: '<path d="M9 2.5h6M10 2.5v6.5L4.6 18.8A2 2 0 0 0 6.4 21.8h11.2a2 2 0 0 0 1.8-3L14 9V2.5"/><path d="M7 15h10"/>',
    spans: '<path d="M3 4.5h9M6 9h13M8 13.5h8M5 18h11"/><path d="M3 2v20" stroke-width="1.4"/>',
    doc: '<path d="M6 2.5h8l5 5v14H6z"/><path d="M14 2.5v5h5M9 13h7M9 17h7"/>',
    cloud: '<path d="M7 19a5 5 0 1 1 1.1-9.9A6 6 0 0 1 19.6 11 4 4 0 0 1 18 19z"/>',
    funnel: '<path d="M3 4h18l-7 8.5V19l-4 2.5v-9z"/>',
    people: '<circle cx="8.5" cy="8" r="3.3"/><circle cx="16.5" cy="9" r="2.7"/><path d="M2 20c0-3.7 2.9-6 6.5-6s6.5 2.3 6.5 6M15 14.2c3.6-.4 7 1.6 7 5.3"/>',
    git: '<circle cx="6" cy="5" r="2.2"/><circle cx="6" cy="19" r="2.2"/><circle cx="18" cy="19" r="2.2"/><path d="M6 7.2v9.6M18 16.8V11a4 4 0 0 0-4-4h-3.5M12.5 4.5 10 7l2.5 2.5"/>',
    scale: '<path d="M12 3v17M7 21h10M4 7h16M6 7l-3 7a3 3 0 0 0 6 0zM18 7l-3 7a3 3 0 0 0 6 0z"/>',
    loop: '<path d="M20 12a8 8 0 1 1-2.4-5.7M20 3.5V8h-4.5"/>',
    chat: '<path d="M3.5 4.5h13v9.5H9l-4 3.5v-3.5H3.5z"/><path d="M14 16.5l2.3 2.3 4.2-4.6"/>',
    target: '<circle cx="12" cy="12" r="9.5"/><circle cx="12" cy="12" r="5.5"/><circle cx="12" cy="12" r="1.6" fill="#1f2937"/>',
    terminal: '<rect x="2.5" y="4" width="19" height="16" rx="2"/><path d="M6.5 9.5l3 2.5-3 2.5M11.5 15h6"/>',
    graph: '<circle cx="5" cy="12" r="2.3"/><circle cx="19" cy="5.5" r="2.3"/><circle cx="19" cy="18.5" r="2.3"/><path d="M7.1 11l9.7-4.6M7.1 13l9.7 4.6M19 7.8v8.4"/>',
    gauge: '<path d="M3.5 17a8.5 8.5 0 1 1 17 0"/><path d="M12 17l4.5-5.5"/><circle cx="12" cy="17" r="1.4" fill="#1f2937"/>',
    stack: '<path d="M12 3 2.5 8 12 13l9.5-5z"/><path d="M2.5 12.5 12 17.5l9.5-5M2.5 16.5 12 21.5l9.5-5"/>',
    plug: '<path d="M9 2.5v5M15 2.5v5M6.5 7.5h11v4a5.5 5.5 0 0 1-11 0zM12 17v4.5"/>',
    lock: '<rect x="4.5" y="10.5" width="15" height="11" rx="2"/><path d="M8 10.5V7a4 4 0 0 1 8 0v3.5"/><circle cx="12" cy="16" r="1.4" fill="#1f2937"/>',
  };
  function icon(name) {
    return `<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${ICONS[name] || ""}</svg>`;
  }
  window.icon = icon;
  const horiz = s => s === "left" || s === "right";
  function rounded(pts, r) {
    // 중복점 제거
    pts = pts.filter((p, i) => i === 0 || Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]) > 0.5);
    let d = "M" + pts[0][0] + "," + pts[0][1];
    for (let i = 1; i < pts.length - 1; i++) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], [x2, y2] = pts[i + 1];
      const l1 = Math.hypot(x1 - x0, y1 - y0), l2 = Math.hypot(x2 - x1, y2 - y1);
      const rr = Math.min(r, l1 / 2, l2 / 2);
      const ax = x1 - (x1 - x0) / l1 * rr, ay = y1 - (y1 - y0) / l1 * rr;
      const bx = x1 + (x2 - x1) / l2 * rr, by = y1 + (y2 - y1) / l2 * rr;
      d += " L" + ax + "," + ay + " Q" + x1 + "," + y1 + " " + bx + "," + by;
    }
    const e = pts[pts.length - 1];
    return d + " L" + e[0] + "," + e[1];
  }
  window.connect = function (a, b, o) {
    o = o || {};
    const fs = o.from || "right", ts = o.to || "left";
    const p1 = anchor(a, fs, o.fo), p2 = anchor(b, ts, o.too);
    let pts;
    if (o.via) { pts = [p1, ...o.via.map(p => p.slice()), p2]; if (horiz(ts)) pts[pts.length - 2][1] = p2[1]; else pts[pts.length - 2][0] = p2[0]; }
    else if (o.u) {
      const d = o.u;
      if (horiz(fs)) { const x = (fs === "right" ? Math.max(p1[0], p2[0]) + d : Math.min(p1[0], p2[0]) - d); pts = [p1, [x, p1[1]], [x, p2[1]], p2]; }
      else { const y = (fs === "bottom" ? Math.max(p1[1], p2[1]) + d : Math.min(p1[1], p2[1]) - d); pts = [p1, [p1[0], y], [p2[0], y], p2]; }
    } else if (horiz(fs) && horiz(ts)) {
      if (Math.abs(p1[1] - p2[1]) < 2) pts = [p1, [p2[0], p1[1]]];
      else { const mx = o.mx !== undefined ? o.mx : (p1[0] + p2[0]) / 2; pts = [p1, [mx, p1[1]], [mx, p2[1]], p2]; }
    } else if (!horiz(fs) && !horiz(ts)) {
      if (Math.abs(p1[0] - p2[0]) < 2) pts = [p1, [p1[0], p2[1]]];
      else { const my = o.my !== undefined ? o.my : (p1[1] + p2[1]) / 2; pts = [p1, [p1[0], my], [p2[0], my], p2]; }
    } else if (horiz(fs)) pts = [p1, [p2[0], p1[1]], p2];
    else pts = [p1, [p1[0], p2[1]], p2];

    const color = o.color || "#111827";
    const path = document.createElementNS(NS, "path");
    path.setAttribute("d", rounded(pts, o.r === undefined ? 0 : o.r));
    path.setAttribute("fill", "none"); path.setAttribute("stroke", color);
    path.setAttribute("stroke-width", o.w || 2.2); path.setAttribute("stroke-linecap", "round"); path.setAttribute("stroke-linejoin", "round");
    if (o.dash) path.setAttribute("stroke-dasharray", "7 6");
    path.setAttribute("marker-end", "url(#" + marker(color) + ")");
    if (o.both) path.setAttribute("marker-start", "url(#" + marker(color) + ")");
    svg.appendChild(path);

    if (o.label) {
      // 가장 긴 구간의 중점에 라벨 배치
      let best = 0, bi = 0;
      for (let i = 0; i < pts.length - 1; i++) {
        const l = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
        if (l > best) { best = l; bi = i; }
      }
      const mx = (pts[bi][0] + pts[bi + 1][0]) / 2 + (o.lx || 0), my = (pts[bi][1] + pts[bi + 1][1]) / 2 + (o.ly || 0);
      const div = document.createElement("div");
      div.className = "lbl"; div.innerHTML = o.label;
      div.style.left = mx + "px"; div.style.top = my + "px"; div.style.zIndex = 6;
      if (o.lc) div.style.color = o.lc;
      if (o.nobg) div.style.background = "transparent";
      document.body.appendChild(div);
    }
  };
  window.addEventListener("load", () => {
    document.querySelectorAll("[data-i]").forEach(el => {
      el.insertAdjacentHTML("afterbegin", icon(el.dataset.i));
    });
    document.body.appendChild(svg); if (window.draw) window.draw();
  });
})();
