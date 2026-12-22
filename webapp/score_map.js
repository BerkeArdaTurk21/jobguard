// Score map: every held-out test posting as one dot, stacked by risk score.
// The visitor drags the cut-off line and reads what it catches and what it costs.
// data = {real: [scores], fake: [scores], low, high, mine: score or null}

const DOMAIN = [0.005, 0.99];
const TICKS = [0.01, 0.05, 0.12, 0.44, 0.8, 0.95];
const COLOR = { fake: "#C8281B", passed: "#98A0AC", flagged: "#15181E" };
const TOP = 40; // room above the highest stack for the grip of the cut-off line

const logit = (p) => Math.log(p / (1 - p));
const [LOW_END, HIGH_END] = DOMAIN.map(logit);
// Logit scale: scores near 0 and near 1 get room, so every zone can be read.
const toX = (p) => {
  const clipped = Math.min(Math.max(p, DOMAIN[0]), DOMAIN[1]);
  return (logit(clipped) - LOW_END) / (HIGH_END - LOW_END);
};
const toScore = (x) => 1 / (1 + Math.exp(-(LOW_END + x * (HIGH_END - LOW_END))));
const percent = (x) => `${(x * 100).toFixed(2)}%`;

function build(root, data) {
  const find = (name) => root.querySelector(name);
  const canvas = find("canvas");
  const input = find("input");
  const context = canvas.getContext("2d");
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const state = { cut: data.high, dots: [], width: 0, height: 0, start: null, frame: 0 };

  const zoneEdges = [0, toX(data.low), toX(data.high), 1];
  const widths = [0, 1, 2].map((i) => percent(zoneEdges[i + 1] - zoneEdges[i]));
  for (const row of [find(".axis"), find(".zones")]) {
    [...row.children].forEach((cell, i) => (cell.style.width = widths[i]));
  }
  find(".ticks").replaceChildren(
    ...TICKS.map((value) => {
      const tick = document.createElement("span");
      tick.textContent = String(value);
      tick.style.left = percent(toX(value));
      return tick;
    }),
  );

  function layout() {
    const width = canvas.parentElement.clientWidth;
    if (!width || width === state.width) return;
    const pitch = width < 480 ? 2.5 : 4;
    const columns = Math.floor(width / pitch);
    const heights = new Array(columns).fill(0);
    const place = (score, fake) => {
      const column = Math.min(columns - 1, Math.floor(toX(score) * columns));
      return { score, fake, x: (column + 0.5) * (width / columns), level: heights[column]++ };
    };
    // Fakes first, so they form the base of each stack and can be compared along the axis.
    state.dots = [
      ...data.fake.map((s) => place(s, true)),
      ...data.real.map((s) => place(s, false)),
    ];
    state.width = width;
    state.height = TOP + Math.max(...heights) * pitch + 4;
    state.pitch = pitch;
    for (const dot of state.dots) {
      dot.y = state.height - 4 - (dot.level + 0.5) * pitch;
      dot.delay = (dot.x / width) * 700 + dot.level * 9;
    }
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(state.height * ratio);
    canvas.style.height = `${state.height}px`;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    draw(performance.now());
  }

  function draw(now) {
    const elapsed = still ? Infinity : now - (state.start ??= now);
    const radius = state.pitch * 0.41;
    let moving = false;
    context.clearRect(0, 0, state.width, state.height);
    for (const dot of state.dots) {
      const t = Math.min(Math.max((elapsed - dot.delay) / 520, 0), 1);
      if (t < 1) moving = true;
      if (t === 0) continue;
      const y = dot.y * (1 - (1 - t) ** 3);
      context.fillStyle = dot.fake
        ? COLOR.fake
        : dot.score >= state.cut
          ? COLOR.flagged
          : COLOR.passed;
      context.beginPath();
      context.arc(dot.x, y, radius, 0, Math.PI * 2);
      context.fill();
    }
    cancelAnimationFrame(state.frame);
    if (moving) state.frame = requestAnimationFrame(draw);
  }

  function setCut(score) {
    state.cut = score;
    const caught = data.fake.filter((s) => s >= score).length;
    const wrong = data.real.filter((s) => s >= score).length;
    const shown = score.toFixed(2);
    find(".cut").style.left = percent(toX(score));
    find(".grip").textContent = shown;
    find("[data-cut]").textContent = shown;
    find("[data-caught]").textContent = `${caught} of ${data.fake.length}`;
    find("[data-wrong]").textContent = wrong.toLocaleString("en-US");
    input.setAttribute(
      "aria-valuetext",
      `${shown}: catches ${caught} of ${data.fake.length} fakes, flags ${wrong} real postings`,
    );
    if (state.width) draw(performance.now());
  }

  function setPin(score) {
    const pin = find(".pin");
    const known = typeof score === "number";
    pin.classList.toggle("on", known);
    pin.setAttribute("aria-hidden", String(!known));
    if (!known) return;
    const x = toX(score);
    pin.style.left = percent(x);
    pin.style.setProperty("--shift", x < 0.15 ? "-10%" : x > 0.85 ? "-90%" : "-50%");
    pin.firstElementChild.textContent = `Your posting ${score.toFixed(2)}`;
  }

  input.value = String(Math.round(toX(data.high) * 1000));
  input.addEventListener("input", () => setCut(toScore(Number(input.value) / 1000)));
  setCut(data.high);
  const observer = new ResizeObserver(layout);
  observer.observe(canvas.parentElement);
  layout();
  return {
    setPin,
    destroy() {
      observer.disconnect();
      cancelAnimationFrame(state.frame);
    },
  };
}

// Streamlit calls this again on every rerun; the map is built once and then only the pin moves.
const maps = new WeakMap();
export default function ({ data, parentElement }) {
  if (!maps.has(parentElement)) maps.set(parentElement, build(parentElement, data));
  maps.get(parentElement).setPin(data.mine);
  return () => {
    maps.get(parentElement)?.destroy();
    maps.delete(parentElement);
  };
}
