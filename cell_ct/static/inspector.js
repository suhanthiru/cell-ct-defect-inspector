const byId = (id) => document.getElementById(id);
const fixture = byId("fixture");
const method = byId("method");
const axis = byId("axis");
const slider = byId("slice");
const overlay = byId("overlay");
const errorMessage = byId("error");
const axes = { axial: 0, coronal: 1, sagittal: 2 };
let current;
let requestVersion = 0;

async function jsonRequest(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail || "Unable to load the fixture");
  return body;
}

function addFixture(item) {
  const option = new Option(item.name, item.id);
  fixture.add(option);
}

function showError(error) {
  errorMessage.hidden = !error;
  errorMessage.textContent = error ? error.message : "";
}

function number(value, digits = 2) {
  return Number(value).toFixed(digits);
}

function metrics(node, entries) {
  node.replaceChildren(...entries.map(([label, value]) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    row.append(term, detail);
    return row;
  }));
}

function updateImages() {
  if (!current) return;
  const { fixtureId, detector } = current;
  const path = `/api/cases/${fixtureId}/slice/${axis.value}/${slider.value}`;
  byId("source-image").src = `${path}?layer=scan&method=${detector}`;
  byId("overlay-image").src = `${path}?layer=${overlay.value}&method=${detector}`;
  byId("slice-number").textContent = `${Number(slider.value) + 1} / ${Number(slider.max) + 1}`;
}

function setAxis(preferred) {
  if (!current) return;
  const count = current.shape[axes[axis.value]];
  slider.max = count - 1;
  slider.value = preferred ?? Math.floor(count / 2);
  updateImages();
}

function showReport(result) {
  const decision = byId("decision");
  decision.textContent = result.decision;
  decision.classList.toggle("warning", result.quality.status === "review");
  byId("scan-spacing").textContent = result.spacing_zyx_mm.map(value => number(value, 3)).join(" × ")
    + " mm spacing · Z / Y / X";
  metrics(byId("quality"), [
    ["Acquisition model", result.acquisition?.model === "beer-lambert-poisson-parallel-beam-fbp"
      ? `${result.acquisition.projection_views} views · FBP`
      : result.acquisition?.model === "image-space-approximation" ? "Image-space fixture" : "Imported"],
    ["Background noise σ", number(result.quality.background_noise_sigma, 3)],
    ["Shell-to-air contrast", number(result.quality.shell_air_contrast, 3)]
  ]);
  byId("quality-message").hidden = !result.quality.reasons.length;
  byId("quality-message").textContent = result.quality.reasons.join(" · ");
  const measured = result.dimensions;
  const intervals = result.metrology_calibration_intervals;
  metrics(byId("measurement"), measured ? [
    ["Equivalent outer diameter", `${number(measured.outer_equivalent_diameter_mm)} mm`],
    ["Median radial shell thickness", `${number(measured.radial_shell_thickness_mm)} mm`],
    ...(intervals ? [
      ["Calibrated Ø half-width", `±${number(intervals.diameter.half_width_mm, 3)} mm`],
      ["Calibrated wall half-width", `±${number(intervals.shell.half_width_mm, 3)} mm`]
    ] : []),
    ["Usable measurement rays", `${measured.valid_rays} / ${measured.total_rays}`]
  ] : []);
  byId("measurement-note").hidden = Boolean(measured);
  byId("indications").replaceChildren(...result.indications.map((item) => {
    const button = document.createElement("button");
    button.className = "indication";
    const name = document.createElement("span");
    const size = document.createElement("span");
    name.textContent = `Indication ${item.id} · slice ${item.slice + 1}`;
    size.textContent = `${number(item.equivalent_diameter_mm)} mm`;
    button.append(name, size);
    button.addEventListener("click", () => {
      axis.value = "axial";
      setAxis(item.slice);
    });
    return button;
  }));
  byId("reference").textContent = result.truth_available
    ? `Synthetic reference has ${result.truth_count} defined ${result.truth_count === 1 ? "defect" : "defects"}.`
    : "This fixture has no reference labels.";
  overlay.querySelector('[value="truth"]').disabled = !result.truth_available;
  if (!result.truth_available) overlay.value = "prediction";
  setAxis(axis.value === "axial" ? result.default_slice : undefined);
}

async function loadFixture() {
  const version = ++requestVersion;
  const fixtureId = fixture.value;
  const detector = method.value;
  showError(null);
  try {
    const result = await jsonRequest(`/api/cases/${fixtureId}/overview?method=${detector}`);
    if (version !== requestVersion) return;
    current = { ...result, fixtureId, detector };
    showReport(current);
  } catch (error) {
    if (version === requestVersion) showError(error);
  }
}

fixture.addEventListener("change", loadFixture);
method.addEventListener("change", loadFixture);
axis.addEventListener("change", () => setAxis());
overlay.addEventListener("change", updateImages);
slider.addEventListener("input", updateImages);
byId("upload").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const uploaded = await jsonRequest("/api/inspect", { method: "POST", body: form });
    addFixture(uploaded);
    fixture.value = uploaded.id;
    await loadFixture();
  } catch (error) {
    showError(error);
  }
  event.target.value = "";
});

Promise.all([jsonRequest("/api/fixtures"), jsonRequest("/api/methods")]).then(([items, detectors]) => {
  items.forEach(addFixture);
  detectors.forEach((item) => method.add(new Option(item.name, item.id)));
  return loadFixture();
}, showError);
