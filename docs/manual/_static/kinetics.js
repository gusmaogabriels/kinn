document.addEventListener("DOMContentLoaded", () => {
  const mode = document.getElementById("reaction-mode");
  if (!mode) return;
  const a = t => (1 + 2 * Math.exp(-3 * t)) / 3;
  const b = t => 1 - a(t);
  const x = t => 46 + 439 * t;
  const y = c => 155 - 122 * c;
  for (const [species, concentration] of [["a", a], ["b", b]]) {
    const curve = Array.from({length: 101}, (_, i) =>
      (i ? "L" : "M") + x(i / 100) + " " + y(concentration(i / 100))).join(" ");
    document.getElementById("species-" + species).setAttribute("d", curve);
  }
  function update() {
    const inverse = mode.value === "inverse";
    const samples = document.getElementById("observations");
    samples.replaceChildren();
    if (inverse) {
      for (const t of [0, .1, .2, .4, .7, 1]) {
        for (const [concentration, color] of [[a, "var(--teal)"], [b, "var(--brown)"]]) {
          const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
          for (const [key, value] of Object.entries({cx: x(t), cy: y(concentration(t)), r: 3.4, fill: "white", stroke: color, "stroke-width": 1.7})) {
            dot.setAttribute(key, value);
          }
          samples.appendChild(dot);
        }
      }
    }
    document.getElementById("mode-explanation").textContent = inverse
      ? "Circles mark illustrative noiseless measurements. The inverse problem uses the observed concentrations to fit both the trajectory and the positive rate constants."
      : "The forward problem holds the two rates fixed and fits the neural trajectory.";
    document.getElementById("mode-commands").textContent =
      "kinn example --kind homogeneous --mode " + mode.value + " --method fixed --output problem.json\nkinn validate problem.json\nkinn run problem.json --output result.json";
  }
  mode.addEventListener("change", update);
  update();
});

function mountPlayground(container) {
  const forward = container.dataset.preset === "forward";
  const mode = forward ? "forward" : "inverse";
  const hash = forward ? "#rxn=serial&mode=fwd&algo=manual&colloc=latin&te=2.5" :
                         "#rxn=serial&mode=inv&algo=mle&colloc=latin";
  const base = "https://www.gabrielgusmao.com";
  const frame = document.createElement("iframe");
  frame.title = "Interactive " + mode + " kinetics playground";
  frame.loading = "lazy";
  frame.src = base + "/embed/kinn/" + hash;
  function setHeight(height) {
    if (Number.isFinite(height) && height > 0 && height < 40000) frame.style.height = Math.ceil(height) + "px";
  }
  window.addEventListener("message", event => {
    if (event.source !== frame.contentWindow || event.origin !== base) return;
    const data = event.data;
    if (data?.type === "kinn:layout" && data.version === 1) setHeight(data.height);
  });
  frame.addEventListener("load", () => {
    frame.contentWindow.postMessage({type:"kinn:layout-request",version:1}, base);
  });
  container.appendChild(frame);
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".kinn-playground").forEach(mountPlayground);
});

document.addEventListener("DOMContentLoaded", () => {
  const nav = document.querySelector(".kinn-mode-links");
  if (!nav) return;
  const links = [...nav.querySelectorAll("a")];
  const sections = links.map(link => document.querySelector(link.hash).closest("section"));
  function showExperiment() {
    const target = document.getElementById(location.hash.slice(1));
    const active = Math.max(0, sections.findIndex(section => section.contains(target)));
    sections.forEach((section, index) => {
      section.hidden = index !== active;
      if (index === active) links[index].setAttribute("aria-current", "true");
      else links[index].removeAttribute("aria-current");
    });
    if (target && sections[active].contains(target)) target.scrollIntoView();
  }
  window.addEventListener("hashchange", showExperiment);
  showExperiment();
});
