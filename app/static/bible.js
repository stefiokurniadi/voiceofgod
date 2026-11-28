// A pop-up that shows a cited passage from bible.com (YouVersion) in an iframe.
// No Bible text is stored or sent by this service: the page is YouVersion's own,
// shown under its licence. bible.com allows framing from any HTTPS site, and
// renders blank inside a sandboxed frame, so the frame is not sandboxed.
//
// English is NKJV. Indonesian is TB2, which YouVersion carries for the New
// Testament only (PBTB2); an Old Testament passage opens in TB.
window.BibleSheet = function (options) {
  const VERSIONS = {
    en: () => ({ id: 114, code: "NKJV", label: "NKJV" }),
    id: (ref) => (ref.nt ? { id: 2863, code: "PBTB2", label: "TB2" } : { id: 306, code: "TB", label: "TB" }),
  };

  const sheet = document.createElement("aside");
  sheet.className = "bible-sheet";
  sheet.hidden = true;
  sheet.setAttribute("role", "dialog");
  sheet.setAttribute("aria-label", "Bible passage");
  sheet.innerHTML = `
    <header class="bible-head">
      <strong class="bible-title"></strong>
      <div class="segmented bible-lang" role="group" aria-label="Bible translation">
        <button type="button" data-lang="id">TB2</button>
        <button type="button" data-lang="en">NKJV</button>
      </div>
      <a class="bible-open" target="_blank" rel="noopener noreferrer" aria-label="Open in the Bible App">↗</a>
      <button type="button" class="bible-close" aria-label="Close">✕</button>
    </header>
    <iframe class="bible-frame" title="Bible passage" referrerpolicy="no-referrer"></iframe>`;
  document.body.append(sheet);

  const title = sheet.querySelector(".bible-title");
  const frame = sheet.querySelector(".bible-frame");
  const openLink = sheet.querySelector(".bible-open");
  const langButtons = [...sheet.querySelectorAll("[data-lang]")];
  let current = null;
  let language = "id";
  let lastShown = "";

  function key(ref) {
    return `${ref.usfm}.${ref.chapter}.${ref.verse}-${ref.verse_end || ref.verse}`;
  }

  function url(ref, lang) {
    const version = VERSIONS[lang](ref);
    const verses = ref.verse_end ? `${ref.verse}-${ref.verse_end}` : `${ref.verse}`;
    return `https://www.bible.com/bible/${version.id}/${ref.usfm}.${ref.chapter}.${verses}.${version.code}`;
  }

  function render() {
    if (!current) return;
    const version = VERSIONS[language](current);
    title.textContent = language === "en" ? current.en : current.id;
    title.title = `${title.textContent} · ${version.label}`;
    const next = url(current, language);
    if (frame.getAttribute("src") !== next) frame.setAttribute("src", next);
    openLink.href = next;
    for (const button of langButtons) {
      button.classList.toggle("active", button.dataset.lang === language);
      if (button.dataset.lang === "id") button.textContent = VERSIONS.id(current).label;
    }
  }

  function open(ref, lang) {
    if (!ref || !ref.usfm) return;
    current = ref;
    language = lang === "en" || lang === "id" ? lang : (options.language ? options.language() : "id");
    lastShown = key(ref);
    sheet.hidden = false;
    document.body.classList.add("bible-open-sheet");
    render();
  }

  function close() {
    sheet.hidden = true;
    document.body.classList.remove("bible-open-sheet");
  }

  // A newly cited passage opens once. The same passage cited again does not reopen it.
  function offer(ref) {
    if (!ref || !ref.usfm || key(ref) === lastShown) return;
    open(ref);
  }

  sheet.querySelector(".bible-close").addEventListener("click", close);
  for (const button of langButtons) {
    button.addEventListener("click", () => {
      language = button.dataset.lang;
      render();
    });
  }
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !sheet.hidden) close();
  });

  return { open, offer, close, label: (ref, lang) => (lang === "en" ? ref.en : ref.id) };
};
