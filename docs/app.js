const $ = (selector) => document.querySelector(selector);
const assetUrl = (path) => window.MOSA_EMBEDDED_URLS?.[path] || path;
const dom = {
  query: $('#query'), meta: $('#case-meta'), select: $('#case-select'), observation: $('#observation'),
  status: $('#viewer-status'), scene: $('#compare-scene'), local: $('#compare-local'),
};
const modelNames = { A: 'Single-object baseline', B: 'Single-object adaptation', C: 'Multi-object adaptation', D: 'Single-object + local', E: 'Multi-object + local' };
const displayModel = (model) => model === 'GT' ? 'Ground truth' : model === 'E' ? `${modelNames[model]} (Ours)` : modelNames[model];
const comparisonName = (before) => before === 'B' ? 'Scene learning' : 'Local refinement';
const datasetState = { count: 3, gap: 'close', data: null };
const objectLabel = (value) => value.charAt(0).toUpperCase()+value.slice(1);
const state = { cases: [], selected: null, caseFilter: 'improvements', comparison: 'scene', setting: 'seen', viewers: [], yaw: .3045, pitch: .358, distance: 3.2, panX: 0, panY: 0, size: 1, auto: false, dirty: true, loadId: 0 };
const decoded = new Map();
let mainResults = [];

function resetCamera() {
  state.yaw = .3045; state.pitch = .358; state.distance = 3.2; state.panX = 0; state.panY = 0;
  state.dirty = true;
}

// 원본 확률값은 정규화하지 않는다. 정성 그림과 같은 0–1 회색/빨강 범위를 사용한다.
const vertexSource = `#version 300 es
precision highp float;
in vec3 a_position;
in float a_score;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_front;
uniform vec2 u_pan;
uniform vec2 u_resolution;
uniform float u_distance;
uniform float u_radius;
uniform float u_tan;
out float v_score;
out float v_depth;
void main() {
  float z = u_distance - dot(a_position, u_front);
  float x = dot(a_position, u_right) + u_pan.x;
  float y = dot(a_position, u_up) + u_pan.y;
  float aspect = u_resolution.x/u_resolution.y;
  float near = .05;
  float far = 30.;
  float depth = (far + near)/(far - near)*z - 2.*far*near/(far - near);
  gl_Position = vec4(x/(u_tan*aspect), y/u_tan, depth, z);
  gl_PointSize = clamp(u_radius*u_resolution.y/(u_tan*z), 1., 120.);
  v_score = a_score;
  v_depth = z;
}`;
const fragmentSource = `#version 300 es
precision highp float;
in float v_score;
in float v_depth;
uniform float u_radius;
out vec4 outColor;
vec3 colorMap(float s) {
  vec3 c0 = vec3(191.,196.,202.)/255.;
  vec3 c1 = vec3(209.,143.,145.)/255.;
  vec3 c2 = vec3(216.,57.,61.)/255.;
  vec3 c3 = vec3(178.,14.,38.)/255.;
  s = clamp(s,0.,1.);
  if(s < .333333) return mix(c0,c1,s*3.);
  if(s < .666667) return mix(c1,c2,(s-.333333)*3.);
  return mix(c2,c3,(s-.666667)*3.);
}
void main() {
  vec2 xy = vec2(gl_PointCoord.x*2.-1., 1.-gl_PointCoord.y*2.);
  float rr = dot(xy,xy);
  if(rr > 1.) discard;
  vec3 normal = vec3(xy,sqrt(1.-rr));
  vec3 light = normalize(vec3(-.5,.7,1.));
  float diffuse = max(dot(normal,light),0.);
  float specular = pow(max(dot(reflect(-light,normal),vec3(0.,0.,1.)),0.),24.);
  vec3 color = colorMap(v_score)*(.52+.48*diffuse)+vec3(.19)*specular;
  // 구면 깊이를 적용해 점이 겹쳐도 구 형태가 유지된다.
  float sphereDepth = max(.051, v_depth-u_radius*normal.z);
  float near = .05, far = 30.;
  gl_FragDepth = (far/(far-near))-(far*near/(far-near))/sphereDepth;
  float alpha = 1.-smoothstep(.90,1.,rr);
  outColor = vec4(color,alpha);
}`;

class PointViewer {
  constructor(canvas, index) {
    this.canvas = canvas; this.index = index; this.count = 0; this.radius = .008;
    this.gl = canvas.getContext('webgl2', { alpha: true, antialias: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!this.gl) throw new Error('WebGL 2 unavailable');
    const gl = this.gl;
    const shader = (kind, source) => {
      const s = gl.createShader(kind); gl.shaderSource(s, source); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const vertex = shader(gl.VERTEX_SHADER, vertexSource), fragment = shader(gl.FRAGMENT_SHADER, fragmentSource);
    this.program = gl.createProgram(); gl.attachShader(this.program, vertex); gl.attachShader(this.program, fragment); gl.linkProgram(this.program);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
    gl.deleteShader(vertex); gl.deleteShader(fragment);
    this.position = gl.createBuffer(); this.scores = gl.createBuffer();
    this.attributes = { position: gl.getAttribLocation(this.program, 'a_position'), score: gl.getAttribLocation(this.program, 'a_score') };
    this.uniforms = {};
    for (const name of ['right', 'up', 'front', 'pan', 'resolution', 'distance', 'radius', 'tan']) this.uniforms[name] = gl.getUniformLocation(this.program, `u_${name}`);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0, 0, 0, 0);
    this.observe = new ResizeObserver(() => { state.dirty = true; }); this.observe.observe(canvas);
    this.bindControls();
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); canvas.parentElement.classList.remove('webgl-ready'); dom.status.textContent = '3D paused · Saved rendering shown'; });
  }
  setData(data, model) {
    const gl = this.gl;
    this.count = data.count; this.radius = data.radius;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.position); gl.bufferData(gl.ARRAY_BUFFER, data.xyz, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.scores); gl.bufferData(gl.ARRAY_BUFFER, data.maps[model], gl.STATIC_DRAW);
    this.canvas.parentElement.classList.add('webgl-ready'); state.dirty = true;
  }
  render() {
    if (!this.count || this.gl.isContextLost()) return;
    const gl = this.gl, canvas = this.canvas, dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(canvas.clientWidth*dpr)), height = Math.max(1, Math.round(canvas.clientHeight*dpr));
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    gl.viewport(0, 0, width, height); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.useProgram(this.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.position); gl.enableVertexAttribArray(this.attributes.position); gl.vertexAttribPointer(this.attributes.position, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.scores); gl.enableVertexAttribArray(this.attributes.score); gl.vertexAttribPointer(this.attributes.score, 1, gl.FLOAT, false, 0, 0);
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw), cp = Math.cos(state.pitch), sp = Math.sin(state.pitch), u = this.uniforms;
    gl.uniform3f(u.right, cy, 0, -sy); gl.uniform3f(u.up, -sp*sy, cp, -sp*cy); gl.uniform3f(u.front, cp*sy, sp, cp*cy);
    gl.uniform2f(u.pan, state.panX, state.panY); gl.uniform2f(u.resolution, width, height);
    gl.uniform1f(u.distance, state.distance); gl.uniform1f(u.radius, this.radius*state.size); gl.uniform1f(u.tan, Math.tan(Math.PI/9));
    gl.drawArrays(gl.POINTS, 0, this.count);
  }
  bindControls() {
    const canvas = this.canvas, pointers = new Map(); let previous = null;
    const stopAuto = () => { state.auto = false; $('#auto-rotate').setAttribute('aria-pressed', 'false'); };
    canvas.addEventListener('pointerdown', (e) => {
      if (e.button > 2) return;
      canvas.focus({ preventScroll: true }); canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY }); previous = null; stopAuto();
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      const old = pointers.get(e.pointerId); pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()], distance = Math.hypot(a.x-b.x, a.y-b.y), center = { x: (a.x+b.x)/2, y: (a.y+b.y)/2 };
        if (previous?.distance) {
          state.distance = Math.max(1.25, Math.min(9, state.distance*previous.distance/distance));
          const scale = state.distance*.0008;
          state.panX += (center.x-previous.x)*scale; state.panY -= (center.y-previous.y)*scale;
        }
        previous = { ...center, distance };
      } else if (pointers.size === 1) {
        const dx = e.clientX-old.x, dy = e.clientY-old.y;
        if (e.shiftKey || e.buttons === 2) { const scale = state.distance*.0008; state.panX += dx*scale; state.panY -= dy*scale; }
        else { state.yaw -= dx*.008; state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch+dy*.008)); }
      }
      state.dirty = true;
    });
    const end = (e) => { pointers.delete(e.pointerId); previous = null; };
    canvas.addEventListener('pointerup', end); canvas.addEventListener('pointercancel', end); canvas.addEventListener('lostpointercapture', end);
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault(); stopAuto();
      const delta = e.deltaMode === 1 ? e.deltaY*16 : e.deltaY;
      state.distance = Math.max(1.25, Math.min(9, state.distance*Math.exp(Math.max(-300, Math.min(300, delta))*.0015))); state.dirty = true;
    }, { passive: false });
    canvas.addEventListener('keydown', (e) => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-', 'r', 'R'].includes(e.key)) return;
      e.preventDefault(); stopAuto();
      if (e.key === 'ArrowLeft') state.yaw += .1;
      if (e.key === 'ArrowRight') state.yaw -= .1;
      if (e.key === 'ArrowUp') state.pitch = Math.min(1.45, state.pitch+.1);
      if (e.key === 'ArrowDown') state.pitch = Math.max(-1.45, state.pitch-.1);
      if (['+', '='].includes(e.key)) state.distance = Math.max(1.25, state.distance*.9);
      if (e.key === '-') state.distance = Math.min(9, state.distance/ .9);
      if (e.key.toLowerCase() === 'r') resetCamera();
      state.dirty = true;
    });
  }
}

async function loadCloud(record) {
  if (decoded.has(record.index)) return decoded.get(record.index);
  const response = await fetch(`assets/${record.file}`); if (!response.ok) throw new Error('Could not load point-cloud example');
  const array = new Float32Array(await response.arrayBuffer()), n = record.n_points;
  if (array.length !== n*9) throw new Error('Unexpected point-cloud format');
  const maps = {};
  ['GT', 'A', 'B', 'C', 'D', 'E'].forEach((name, i) => { maps[name] = array.subarray(n*3+i*n, n*3+(i+1)*n); });
  const cloud = { xyz: array.subarray(0, n*3), maps, count: n, radius: record.point_radius };
  decoded.set(record.index, cloud); return cloud;
}

function comparisons() { return state.comparison === 'scene' ? ['B', 'C', 'GT'] : ['C', 'E', 'GT']; }
function filteredCases() {
  return state.cases.filter((record) => state.caseFilter === 'improvements'
    ? record.groups.some((group) => group === 'scene' || group === 'local')
    : record.groups.includes(state.caseFilter));
}
function recommendedPair(record) {
  return state.caseFilter === 'scene' ? ['B', 'C'] : state.caseFilter === 'local' ? ['C', 'E'] : [record.before, record.after];
}
function syncCaseBrowser() {
  const records = filteredCases(), position = records.findIndex((record) => record.index === state.selected?.index);
  dom.select.value = String(state.selected?.index);
  $('#case-counter').textContent = `${position + 1} / ${records.length}`;
  for (const button of $('#case-gallery').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(Number(button.dataset.caseId) === state.selected?.index));
  }
  const active = $('#case-gallery').querySelector('[aria-pressed="true"]');
  if (active) {
    const rail = $('#case-gallery'), left = active.offsetLeft - rail.offsetLeft;
    if (left < rail.scrollLeft) rail.scrollTo({ left });
    else if (left + active.offsetWidth > rail.scrollLeft + rail.clientWidth) rail.scrollTo({ left: left + active.offsetWidth - rail.clientWidth });
  }
}
function renderCaseBrowser() {
  const records = filteredCases(); dom.select.replaceChildren(); $('#case-gallery').replaceChildren();
  for (const button of document.querySelectorAll('[data-case-filter]')) {
    button.setAttribute('aria-pressed', String(button.dataset.caseFilter === state.caseFilter));
  }
  for (const record of records) {
    const option = document.createElement('option'); option.value = record.index;
    option.textContent = `${record.target_class} · ${record.affordance} · ${record.n_objects} objects · ${{touch: 'touching', close: 'close', moderate: 'separated'}[record.gap_key]}`; dom.select.append(option);
    const [before, after] = recommendedPair(record), delta = record.metrics[after].aIoU_percent-record.metrics[before].aIoU_percent;
    const button = document.createElement('button'); button.type = 'button'; button.dataset.caseId = String(record.index);
    button.className = 'case-thumb'; button.setAttribute('aria-pressed', 'false');
    button.setAttribute('aria-label', `Select Test ${record.index}, ${record.target_class}, ${record.affordance}; ${displayModel(before)} to ${displayModel(after)}: ${delta.toFixed(2)} percentage points`);
    const image = document.createElement('img'); image.src = assetUrl(`assets/case_${record.index}_${after}.webp`);
    image.loading = 'lazy'; image.alt = `${displayModel(after)} saved prediction for Test ${record.index}`;
    const title = document.createElement('strong'); title.textContent = `${record.target_class} · ${record.affordance}`;
    const score = document.createElement('span'); score.textContent = `${comparisonName(before)} · ${delta >= 0 ? '+' : ''}${delta.toFixed(2)} pp`;
    const id = document.createElement('small'); id.textContent = `Test ${record.index}`;
    button.append(image, title, score); button.addEventListener('click', () => chooseCase(record.index, true));
    $('#case-gallery').append(button);
  }
  syncCaseBrowser();
}
async function setCaseFilter(filter) {
  state.caseFilter = filter; const records = filteredCases();
  const next = records.find((record) => record.index === state.selected?.index) || records[0];
  renderCaseBrowser(); if (next) await chooseCase(next.index, true);
}
function moveCase(step) {
  const records = filteredCases(), current = records.findIndex((record) => record.index === state.selected?.index);
  if (records.length) return chooseCase(records[(current+step+records.length)%records.length].index, true);
}
function updateMetadata(record) {
  dom.query.textContent = record.query_en;
  dom.meta.replaceChildren();
  const meta = [record.objects.map((o) => objectLabel(o.category)).join(' · '), `${record.n_objects} objects · ${record.n_points.toLocaleString()} points`, ({ touch: 'Touching', close: 'Close', moderate: 'Separated' })[record.gap_key]];
  meta.forEach((value) => { const span = document.createElement('span'); span.textContent = value; dom.meta.append(span); });
  const target = document.createElement('span'); target.className = 'target-meta'; target.textContent = `Target: ${record.target_class}`; dom.meta.append(target);
  const models = comparisons();
  models.forEach((model, i) => {
    const poster = $(`#poster-${i}`); poster.src = assetUrl(`assets/case_${record.index}_${model}.webp`); poster.alt = `${displayModel(model)} saved original rendering for Test ${record.index}`;
    if (i < 2) {
      $(`#model-title-${i}`).textContent = displayModel(model);
      $(`#score-${i}`).replaceChildren();
      $(`#score-${i}`).append(document.createTextNode(`${record.metrics[model].aIoU_percent.toFixed(2)}%`));
      const small = document.createElement('small'); small.textContent = 'aIoU'; $(`#score-${i}`).append(small);
    }
  });
  const [before, after] = models, delta = record.metrics[after].aIoU_percent-record.metrics[before].aIoU_percent;
  const observation = `${comparisonName(before)} · ${delta >= 0 ? '+' : ''}${delta.toFixed(2)} pp aIoU`;
  dom.observation.textContent = observation;
  dom.scene.setAttribute('aria-pressed', String(state.comparison === 'scene')); dom.local.setAttribute('aria-pressed', String(state.comparison === 'local'));
}

async function chooseCase(index, recommendedComparison = false) {
  const record = state.cases.find((item) => item.index === index); if (!record) return;
  const loadId = ++state.loadId; state.selected = record;
  if (!filteredCases().some((item) => item.index === index)) {
    state.caseFilter = record.groups.includes('failures') ? 'failures' : 'improvements'; renderCaseBrowser();
  }
  if (recommendedComparison) state.comparison = recommendedPair(record)[0] === 'B' ? 'scene' : 'local';
  dom.select.value = String(index); updateMetadata(record); resetCamera();
  syncCaseBrowser();
  dom.status.textContent = 'Loading…';
  try {
    const cloud = await loadCloud(record); if (state.loadId !== loadId) return;
    const models = comparisons(); state.viewers.forEach((viewer, i) => viewer.setData(cloud, models[i]));
    dom.status.textContent = state.viewers.length === 3
      ? 'Drag to rotate · Scroll to zoom · Shift-drag to pan'
      : 'Saved renderings · WebGL unavailable';
    state.dirty = true;
    if (location.hash.startsWith('#case-')) history.replaceState(null, '', `#case-${index}`);
  } catch (error) { dom.status.textContent = `${error.message}. Saved renderings remain available.`; }
}

async function changeComparison(mode) {
  state.comparison = mode; if (!state.selected) return; updateMetadata(state.selected);
  const selected = state.selected;
  const cloud = await loadCloud(selected);
  if (state.selected.index !== selected.index) return;
  const models = comparisons();
  state.viewers.forEach((viewer, i) => viewer.setData(cloud, models[i]));
}

function renderResults(setting) {
  state.setting = setting;
  $('#setting-seen').setAttribute('aria-pressed', String(setting === 'seen')); $('#setting-unseen').setAttribute('aria-pressed', String(setting === 'unseen'));
  const body = $('#results-body'); body.replaceChildren();
  const adaptation = { A: 'None', B: 'Single object', C: 'Multi object', D: 'Single object', E: 'Multi object' };
  for (const result of mainResults.filter((item) => item.setting === setting)) {
    const row = document.createElement('tr'); if (result.condition === 'E') row.className = 'ours-row';
    const values = [displayModel(result.condition), adaptation[result.condition], ['D', 'E'].includes(result.condition) ? 'Yes' : '—', result.aIoU.toFixed(2), result.AUC.toFixed(2), result.SIM.toFixed(2), result.MAE.toFixed(4)];
    for (const value of values) { const cell = document.createElement('td'); cell.textContent = value; row.append(cell); }
    body.append(row);
  }
}


function renderDataset() {
  const data = datasetState.data;
  if (!data) return;
  const scene = data.scenes.find((item) => item.count === datasetState.count && item.gap === datasetState.gap);
  if (!scene) return;
  const sources = $('#dataset-sources'); sources.replaceChildren();
  for (const name of scene.objects) {
    const figure = document.createElement('figure');
    const image = document.createElement('img'); image.src = assetUrl(data.sources[name].image);
    image.alt = `Original LASO ${name}, 2,048 points`; image.loading = 'lazy';
    const caption = document.createElement('figcaption'); caption.textContent = objectLabel(name);
    figure.append(image, caption); sources.append(figure);
  }
  const image = $('#dataset-scene'); image.src = assetUrl(scene.image);
  image.alt = `${scene.count}-object ${scene.gap} scene: ${scene.objects.join(', ')}. Original chair sitting-region soft ground truth.`;
  $('#dataset-point-count').textContent = `${scene.points.toLocaleString()} points`;
  $('#dataset-object-order').textContent = scene.objects.map(objectLabel).join(' · ');
  $('#dataset-gap').textContent = `Gap / object extent = ${scene.ratio.toFixed(2)}`;
  for (const button of document.querySelectorAll('[data-object-count]')) button.setAttribute('aria-pressed', String(Number(button.dataset.objectCount) === datasetState.count));
  for (const button of document.querySelectorAll('[data-scene-gap]')) button.setAttribute('aria-pressed', String(button.dataset.sceneGap === datasetState.gap));
}
function initDataset() {
  for (const button of document.querySelectorAll('[data-object-count]')) button.addEventListener('click', () => { datasetState.count = Number(button.dataset.objectCount); renderDataset(); });
  for (const button of document.querySelectorAll('[data-scene-gap]')) button.addEventListener('click', () => { datasetState.gap = button.dataset.sceneGap; renderDataset(); });
  renderDataset();
}

let previousTime = 0;
function animate(time) {
  if (state.auto && !document.hidden) { state.yaw += Math.min(time-previousTime, 60)*.00018; state.dirty = true; }
  previousTime = time;
  if (state.dirty && !document.hidden) { state.viewers.forEach((viewer) => viewer.render()); state.dirty = false; }
  requestAnimationFrame(animate);
}

async function init() {
  try {
    const responses = await Promise.all([fetch('assets/cases.json'), fetch('assets/results.json'), fetch('assets/dataset.json')]);
    if (responses.some((r) => !r.ok)) throw new Error('Page assets could not be loaded');
    [state.cases, mainResults, datasetState.data] = await Promise.all(responses.map((r) => r.json()));
    initDataset();
    renderCaseBrowser();
    try { state.viewers = [0, 1, 2].map((i) => new PointViewer($(`#viewer-${i}`), i)); }
    catch (error) { console.warn('Using saved-rendering fallback:', error.message); state.viewers = []; $('#point-size').disabled = true; $('#auto-rotate').disabled = true; }
    dom.select.addEventListener('change', () => chooseCase(Number(dom.select.value), true));
    for (const button of document.querySelectorAll('[data-case-filter]')) button.addEventListener('click', () => setCaseFilter(button.dataset.caseFilter));
    $('#previous-case').addEventListener('click', () => moveCase(-1)); $('#next-case').addEventListener('click', () => moveCase(1));
    dom.scene.addEventListener('click', () => changeComparison('scene')); dom.local.addEventListener('click', () => changeComparison('local'));
    $('#reset-view').addEventListener('click', resetCamera);
    $('#point-size').addEventListener('input', (e) => { state.size = Number(e.target.value); state.dirty = true; });
    $('#auto-rotate').addEventListener('click', () => { state.auto = !state.auto; $('#auto-rotate').setAttribute('aria-pressed', String(state.auto)); });
    $('#setting-seen').addEventListener('click', () => renderResults('seen')); $('#setting-unseen').addEventListener('click', () => renderResults('unseen'));
    $('#show-failure').addEventListener('click', () => chooseCase(8724, true));
    document.addEventListener('visibilitychange', () => { state.dirty = true; });
    renderResults('seen');
    const requested = Number(location.hash.replace('#case-', ''));
    await chooseCase(state.cases.some((c) => c.index === requested) ? requested : 3609, true);
    requestAnimationFrame(animate);
    // 문서 QA용 읽기 전용 진단값. 좌표나 모델 점수는 여기서 변경하지 않는다.
    Object.defineProperty(window, 'mosaDiagnostics', { get: () => ({ case: state.selected?.index, query: state.selected?.query_en, comparison: state.comparison, filter: state.caseFilter, collectionSize: filteredCases().length, cases: state.cases.length, viewers: state.viewers.length, points: state.viewers.map((v) => v.count), camera: { yaw: state.yaw, pitch: state.pitch, distance: state.distance }, glErrors: state.viewers.map((v) => v.gl.getError()) }) });
  } catch (error) { dom.status.textContent = `Could not initialize the explorer: ${error.message}. Please reload.`; console.error(error); }
}
init();
