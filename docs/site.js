const theme = document.querySelector("#theme");
theme.hidden = false;
theme.setAttribute("aria-pressed", document.documentElement.dataset.theme === "dark");
theme.addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  const value = dark ? "dark" : "light";
  document.documentElement.dataset.theme = value;
  theme.setAttribute("aria-pressed", dark);
  try {
    localStorage.setItem("qwen4-theme", value);
  } catch {}
});

const menu = document.querySelector("#menu");
menu.hidden = false;
menu.addEventListener("click", () => {
  const open = menu.getAttribute("aria-expanded") !== "true";
  menu.setAttribute("aria-expanded", open);
  if (open) document.querySelector("nav a").focus();
});
document.querySelector("nav").addEventListener("click", () => menu.setAttribute("aria-expanded", "false"));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
    menu.setAttribute("aria-expanded", "false");
    menu.focus();
  }
});

// Recorded with `verify -n 1` on M3 Max. Peak coordinates are percentages of each image.
const predictions = [
  {prompt: "import numpy as", image: "python.webp", peak: [53.1, 7.3],
    scores: [[" np", 23.0573], [" _", 15.1871], [" N", 13.8272]]},
  {prompt: "git checkout -", image: "git.webp", peak: [34.1, 23],
    scores: [["b", 17.6678], ["f", 14.3], [" ", 13.7725]]},
  {prompt: "const square = x => x *", image: "javascript.webp", peak: [67.1, 16.2],
    scores: [[" x", 23.1123], [" ", 17.4352], ["x", 16.8876]]},
];
const plot = document.querySelector(".plot");
const pager = document.querySelector(".pager");
const scores = document.querySelector("#scores");
const toggle = document.querySelector(".scores");
let current = 0;
function showPrediction(index) {
  current = (index + predictions.length) % predictions.length;
  const {prompt, image, peak, scores: candidates} = predictions[current];
  const [winner, score] = candidates[0];
  const marker = plot.querySelector(".peak");
  marker.textContent = `${winner.trim()} · ${score.toFixed(4)}`;
  marker.style.left = `${peak[0]}%`;
  marker.style.top = `${peak[1]}%`;
  marker.style.setProperty("--pin", peak[0] < 50 ? ".75rem" : "50%");
  plot.querySelector("img").src = image;
  const token = document.createElement("mark");
  token.textContent = winner;
  document.querySelector("figcaption code").replaceChildren(prompt, token);
  pager.querySelector("span").textContent = `${current + 1} / ${predictions.length}`;
  scores.querySelector("ol").replaceChildren(...candidates.map(([piece, value]) => {
    const row = document.createElement("li");
    const number = document.createElement("b");
    row.style.setProperty("--value", value);
    number.textContent = value.toFixed(4);
    row.append(JSON.stringify(piece), number);
    return row;
  }));
}
if (plot) {
  showPrediction(0);
  pager.hidden = toggle.hidden = false;
  pager.firstElementChild.addEventListener("click", () => showPrediction(current - 1));
  pager.lastElementChild.addEventListener("click", () => showPrediction(current + 1));
  toggle.addEventListener("click", () => {
    scores.hidden = !scores.hidden;
    toggle.setAttribute("aria-expanded", !scores.hidden);
    toggle.querySelector("span").textContent = scores.hidden ? "View scores" : "Show peaks";
  });
}

const owner = location.hostname.match(/^([\w-]+)\.github\.io$/)?.[1];
const project = location.pathname.match(/^\/([\w-][\w.-]*)\//)?.[1];
if (owner && project) {
  const repository = `https://github.com/${owner}/${project}`;
  const github = document.querySelector(".github");
  github.href = repository;
  github.title = `${project} on GitHub`;
  github.setAttribute("aria-label", github.title);
  for (const link of document.querySelectorAll("[data-source]")) {
    link.href = `${repository}/${link.dataset.source}`;
    link.hidden = false;
  }
  const setup = document.querySelector("#setup-location");
  if (setup) setup.textContent = "Run these commands in Terminal.";
  for (const code of document.querySelectorAll("#quick-start pre code")) {
    code.prepend(`git clone ${repository}.git\ncd ${project}\n`);
  }
}

for (const group of document.querySelectorAll(".examples")) {
  const copy = document.querySelector("#copy").content.firstElementChild.cloneNode(true);
  const label = copy.querySelector("span");
  let reset;
  function clearStatus() {
    clearTimeout(reset);
    label.textContent = "Copy";
  }
  group.addEventListener("change", clearStatus);
  copy.addEventListener("click", async () => {
    clearStatus();
    const code = group.querySelector("label:has(:checked) + .sample code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      label.textContent = "Copied";
    } catch {
      window.getSelection().selectAllChildren(code);
      label.textContent = "Selected";
    }
    reset = setTimeout(clearStatus, 2500);
  });
  group.append(copy);
}
