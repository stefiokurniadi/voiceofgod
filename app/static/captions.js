window.CaptionView = function (container, options) {
  const fieldOf = options.fieldOf;
  let followLive = true;
  // Flow: one running text, no timestamps, the words still being heard at the end.
  const flow = Boolean(options.flow);
  const PARAGRAPH_GAP = 2.5;
  const PARAGRAPH_WORDS = 70;
  if (flow) {
    container.classList.add("flow");
    container.addEventListener("click", (event) => {
      if (event.target.closest("button")) return;
      const node = event.target.closest("[data-id]");
      if (!node || !node.classList.contains("final")) return;
      const picked = node.classList.contains("picked");
      container.querySelectorAll(".picked").forEach((other) => other.classList.remove("picked"));
      if (!picked) node.classList.add("picked");
    });
  }

  // True only while a live event is applied, so a page load or reconnect does
  // not pop up every passage cited earlier.
  let liveEvent = false;

  function ensureBible(node, line) {
    let chip = node.querySelector(":scope > .bible-chip");
    const ref = line.bible;
    if (!options.onBible || !ref || !ref.usfm || line.state !== "final" || line.hidden) {
      if (chip) chip.remove();
      return;
    }
    const fresh = !chip;
    if (!chip) {
      chip = document.createElement("button");
      chip.type = "button";
      chip.className = "bible-chip";
      chip.addEventListener("click", (event) => {
        event.stopPropagation();
        options.onBible(JSON.parse(chip.dataset.ref), { tapped: true });
      });
      const tools = node.querySelector(":scope > .line-tools");
      if (tools) node.insertBefore(chip, tools);
      else node.append(chip);
    }
    chip.dataset.ref = JSON.stringify(ref);
    chip.textContent = `📖 ${options.bibleLabel ? options.bibleLabel(ref) : ref.en}`;
    if (fresh && liveEvent) options.onBible(ref, { tapped: false });
  }

  function startsParagraph(node, start) {
    const previous = node.previousElementSibling;
    if (!previous || !previous.dataset.id) return false;
    if (start - (Number(previous.dataset.t1) || 0) >= PARAGRAPH_GAP) return true;
    if (!/[.?!…]["'”’)]*\s*$/.test(previous.textContent || "")) return false;
    let words = 0;
    for (let other = previous; other && other.dataset.id; other = other.previousElementSibling) {
      words += (other.querySelector(".line-text")?.textContent || "").split(/\s+/).filter(Boolean).length;
      if (other.classList.contains("paragraph")) break;
    }
    return words >= PARAGRAPH_WORDS;
  }
  const jump = options.jumpButton || null;

  function showGrowing(line) {
    if (!line || line.hidden) return false;
    return !finalsOnly() || Boolean(line.suppressed);
  }

  function finalsOnly() {
    if (typeof options.finalsOnly === "function") return Boolean(options.finalsOnly());
    return Boolean(options.finalsOnly);
  }

  function dictating(line) {
    if (!line || line.state !== "provisional" || line.suppressed) return false;
    if (typeof options.dictate === "function") return Boolean(options.dictate());
    return Boolean(options.dictate);
  }

  function textFor(line) {
    if (finalsOnly() && line.state !== "final" && !line.suppressed) return "";
    if (line.hidden && !options.keepHidden) return "";
    const value = line[fieldOf()] || "";
    return value;
  }

  function clock(seconds) {
    const whole = Math.max(0, Math.floor(Number(seconds) || 0));
    const hours = Math.floor(whole / 3600);
    const minutes = Math.floor((whole % 3600) / 60);
    const secs = whole % 60;
    const pad = (value) => String(value).padStart(2, "0");
    return hours ? `${hours}:${pad(minutes)}:${pad(secs)}` : `${minutes}:${pad(secs)}`;
  }

  function ensureBody(node) {
    let body = node.querySelector(":scope > .line-text");
    if (!body) {
      body = document.createElement("span");
      body.className = "line-text";
      node.append(body);
    }
    return body;
  }

  function ensureTime(node, line) {
    if (!options.showTime || flow) return;
    let time = node.querySelector(":scope > .line-time");
    if (!time) {
      time = document.createElement("time");
      time.className = "line-time";
      node.prepend(time);
    }
    const label = clock(line.t0);
    time.textContent = label;
    time.dateTime = label;
  }

  function markLive() {
    let nodes = [...container.querySelectorAll(":scope > [data-id]")];
    if (options.latestOnly && nodes.length > 1) {
      const spoken = nodes.filter((node) => (node.querySelector(".line-text")?.textContent || "").trim());
      const keep = spoken.at(-1) || nodes.at(-1);
      nodes.forEach((node) => { if (node !== keep) node.remove(); });
      nodes = keep ? [keep] : [];
    }
    nodes.forEach((node, index) => node.classList.toggle("live", index === nodes.length - 1));
  }

  function renderDictation(node, text, settledCount) {
    const words = text.trim().split(/\s+/).filter(Boolean);
    const settled = Math.min(Math.max(0, settledCount || 0), words.length);
    const previous = node.dataset.dictated ? node.dataset.dictated.split("\n") : [];
    node.replaceChildren();
    words.forEach((word, index) => {
      if (index) node.append(document.createTextNode(" "));
      const span = document.createElement("span");
      span.textContent = word;
      const firm = index < settled;
      span.className = firm ? "settled" : "pending";
      if (!firm && (previous[index] || "").toLowerCase() !== word.toLowerCase()) span.classList.add("arriving");
      node.append(span);
    });
    node.dataset.dictated = words.join("\n");
  }

  function upsert(line) {
    let node = container.querySelector(`[data-id="${CSS.escape(line.id)}"]`);
    if (line.hidden && !options.keepHidden) {
      if (node) node.remove();
      return;
    }
    const text = textFor(line);
    if (!text) {
      if (node && line.state !== "final") node.remove();
      if (!text && line.state === "provisional") {
        if (node) node.remove();
        return;
      }
    }
    let created = false;
    if (!node) {
      node = document.createElement("p");
      node.dataset.id = line.id;
      created = true;
      // A finished line can arrive after the next grey line is on screen
      // (translation takes a moment). Place it before that grey line.
      const start = Number(line.t0) || 0;
      const later = [...container.querySelectorAll(":scope > .provisional[data-id]")]
        .find((other) => Number(other.dataset.t0) > start);
      const pad = container.querySelector(":scope > .scroll-pad");
      if (later) container.insertBefore(node, later);
      else if (pad) container.insertBefore(node, pad);
      else container.appendChild(node);
    }
    node.dataset.t0 = String(Number(line.t0) || 0);
    node.dataset.t1 = String(Number(line.t1) || 0);
    delete node.dataset.settling;
    if (line.state === "final") retireSettling(line, node);
    const body = ensureBody(node);
    if (dictating(line)) renderDictation(body, text, Number(line.settled) || 0);
    else {
      body.textContent = text;
      delete body.dataset.dictated;
    }
    ensureTime(node, line);
    node.dataset.state = line.state;
    const paragraph = node.classList.contains("paragraph") || (flow && created && startsParagraph(node, Number(line.t0) || 0));
    const picked = node.classList.contains("picked");
    node.className = line.state === "final" ? "final" : "provisional";
    node.classList.toggle("paragraph", paragraph);
    node.classList.toggle("picked", picked && line.state === "final");
    node.classList.toggle("hidden-line", Boolean(line.hidden));
    // A late line slotted in before the grey line changes where that one starts.
    const next = node.nextElementSibling;
    if (flow && line.state === "final" && next && next.dataset.id) {
      next.classList.toggle("paragraph", startsParagraph(next, Number(next.dataset.t0) || 0));
    }
    if (options.decorate) options.decorate(node, line);
    ensureBible(node, line);
    markLive();
  }

  // A grey line that stops being grey is usually being translated; its final
  // version arrives a second or two later. Keep its words on screen until then
  // instead of blanking them. A line that never comes back is removed later.
  const SETTLE_MS = 8000;

  function clearProvisional(exceptId) {
    for (const node of [...container.querySelectorAll(".provisional")]) {
      if (exceptId && node.dataset.id === exceptId) continue;
      if (!node.dataset.settling) node.dataset.settling = String(Date.now());
      node.classList.add("settling");
    }
    sweepSettling();
  }

  function sweepSettling() {
    const now = Date.now();
    for (const node of [...container.querySelectorAll("[data-settling]")]) {
      if (now - Number(node.dataset.settling) > SETTLE_MS) node.remove();
    }
  }

  // A final line replaces settling words from the same stretch of speech.
  function retireSettling(line, keep) {
    const start = Number(line.t0) || 0;
    const end = Number(line.t1) || start;
    for (const node of [...container.querySelectorAll("[data-settling]")]) {
      if (node === keep) continue;
      const t0 = Number(node.dataset.t0) || 0;
      if (t0 >= start - 0.05 && t0 < end + 0.05) node.remove();
    }
  }
  setInterval(sweepSettling, 2000);

  function applyResume(lines, provisional) {
    for (const line of lines || []) upsert(line);
    if (showGrowing(provisional)) upsert(provisional);
    else clearProvisional();
    markLive();
    follow();
  }

  function applySnapshot(snapshot) {
    const seen = new Set();
    for (const line of snapshot.lines || []) {
      upsert(line);
      seen.add(line.id);
    }
    if (showGrowing(snapshot.provisional)) {
      upsert(snapshot.provisional);
      seen.add(snapshot.provisional.id);
    }
    for (const node of [...container.querySelectorAll("[data-id]")]) {
      if (!seen.has(node.dataset.id)) node.remove();
    }
    markLive();
    follow();
  }

  function applyEvent(event) {
    liveEvent = true;
    try {
      if (event.line) upsert(event.line);
    } finally {
      liveEvent = false;
    }
    if (showGrowing(event.provisional)) upsert(event.provisional);
    else if (event.type === "state" || event.type === "line" || event.type === "snapshot" || event.type === "resume") {
      clearProvisional(event.line && event.line.id);
    }
    markLive();
    follow();
  }

  function refresh(snapshot) {
    applySnapshot(snapshot);
  }

  let programmatic = 0;

  function liveNode() {
    return container.querySelector(":scope > .live") || container.querySelector(":scope > [data-id]:last-of-type");
  }

  function trail() {
    if (!options.centerLive) return;
    let pad = container.querySelector(":scope > .scroll-pad");
    if (!pad) {
      pad = document.createElement("div");
      pad.className = "scroll-pad";
      pad.setAttribute("aria-hidden", "true");
      container.append(pad);
    }
    pad.style.height = `${Math.round(container.clientHeight / 2)}px`;
  }

  function centerDelta(node) {
    const box = container.getBoundingClientRect();
    const line = node.getBoundingClientRect();
    return (line.top + line.height / 2) - (box.top + box.height / 2);
  }

  function centerTarget() {
    const node = liveNode();
    if (!node) return 0;
    return Math.max(0, container.scrollTop + centerDelta(node));
  }

  container.addEventListener("scroll", () => {
    if (programmatic) return;
    if (options.centerLive) {
      const node = liveNode();
      followLive = !node || Math.abs(centerDelta(node)) < 80;
    } else {
      const distance = container.scrollHeight - container.scrollTop - container.clientHeight;
      followLive = distance < 90;
    }
    if (jump) jump.hidden = followLive;
  });

  function follow() {
    if (!followLive) return;
    if (!options.centerLive) {
      container.scrollTop = container.scrollHeight;
      return;
    }
    trail();
    programmatic += 1;
    container.scrollTop = centerTarget();
    requestAnimationFrame(() => { programmatic = Math.max(0, programmatic - 1); });
  }

  if (options.centerLive && typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => follow()).observe(container);
  }

  if (jump) {
    jump.addEventListener("click", () => {
      followLive = true;
      jump.hidden = true;
      follow();
    });
  }

  return { applySnapshot, applyEvent, applyResume, refresh, follow };
};
