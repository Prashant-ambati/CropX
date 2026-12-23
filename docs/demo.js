const $ = (s) => document.querySelector(s),
  panel = $('#controls'),
  out = $('#out')
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => '&#' + c.charCodeAt(0) + ';')
function field(key, label, value, options) {
  let elem = Array.isArray(options)
    ? '<select>' +
      options
        .map(
          (x) =>
            '<option ' +
            (value === x ? 'selected' : '') +
            '>' +
            esc(x) +
            '</option>',
        )
        .join('') +
      '</select>'
    : options === 'area'
      ? '<textarea maxlength="12000">' + esc(value) + '</textarea>'
      : '<input ' +
        (options
          ? 'type="range" min="' +
            options.min +
            '" max="' +
            options.max +
            '" step="' +
            (options.step || 1) +
            '"'
          : 'maxlength="90"') +
        ' value="' +
        esc(value) +
        '">'
  const el = document.createElement('label')
  el.innerHTML =
    label + (options?.min != null ? '<output></output>' : '') + elem
  panel.append(el)
  const input = el.lastElementChild
  input.id = key
  input.oninput = () => {
    if (el.querySelector('output'))
      el.querySelector('output').value = input.value
    render()
  }
  if (el.querySelector('output')) el.querySelector('output').value = input.value
}
const slider = (key, label, v, min, max, step = 1) =>
  field(key, label, v, { min, max, step })
const val = (k) => $('#' + k).value,
  num = (k) => +val(k)
const hero = (t, v) =>
  '<small>' + esc(t) + '</small><strong>' + esc(v) + '</strong>'
const bar = (label, x, max = 100, display = x) =>
  '<div class="line"><span>' +
  esc(label) +
  '</span><span>' +
  esc(display) +
  '</span></div><i><b style="width:' +
  Math.min(100, Math.max(0, (100 * x) / (max || 1))) +
  '%"></b></i>'
const button = (label, fn, host = panel) => {
  let b = document.createElement('button')
  b.textContent = label
  b.onclick = fn
  host.append(b)
  return b
}
const sum = (a) => a.reduce((x, y) => x + y, 0)
function rng(seed) {
  return () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
}
function graph(arrays) {
  const lo = Math.min(...arrays.flat()),
    hi = Math.max(...arrays.flat())
  return (
    '<svg viewBox="0 0 500 170" role="img" aria-label="Series from first to last observation">' +
    [20, 85, 150]
      .map((y) => '<path stroke="#39505e" d="M0 ' + y + 'h500"/>')
      .join('') +
    arrays
      .map(
        (a, i) =>
          '<polyline fill="none" stroke="' +
          ['#96efd1', '#ffb684', '#9db5ff'][i] +
          '" stroke-width="3" points="' +
          a
            .map((x, j) =>
              [
                5 + (490 * j) / Math.max(1, a.length - 1),
                150 - (130 * (x - lo)) / (hi - lo || 1),
              ].join(','),
            )
            .join(' ') +
          '"/>',
      )
      .join('') +
    '</svg>'
  )
}
$('#reset').onclick = () => location.reload()

const cfg = await (await fetch('features.json')).json(),
  weights = new Float32Array(await (await fetch('network.bin')).arrayBuffer())
const inputs = [
  'Soil pH',
  'Nitrogen',
  'Phosphorus',
  'Potassium',
  'Rainfall · mm',
  'Temperature · °C',
  'Organic matter · %',
  'Elevation · m',
  'Humidity · %',
  'Sunlight · hours',
]
field('soil', 'Soil', 'Loam', cfg.soils)
field('region', 'Region', 'Tropical', cfg.regions)
inputs.forEach((name, i) =>
  slider(
    'x' + i,
    name,
    Math.round(cfg.mean[i] * 10) / 10,
    Math.max(0, Math.floor(cfg.mean[i] - 2 * cfg.scale[i])),
    Math.ceil(cfg.mean[i] + 2 * cfg.scale[i]),
    0.1,
  ),
)
slider('limit', 'Ranked labels', 6, 1, 27)
function render() {
  let offset = 0
  function layer(a, n, last = false) {
    const y = Array(n).fill(0)
    for (const x of a) for (let j = 0; j < n; j++) y[j] += x * weights[offset++]
    for (let j = 0; j < n; j++) y[j] += weights[offset++]
    if (last) return y
    const o = offset
    offset += 4 * n
    return y.map(
      (v, j) =>
        ((Math.max(0, v) - weights[o + 2 * n + j]) * weights[o + j]) /
          Math.sqrt(weights[o + 3 * n + j] + cfg.eps) +
        weights[o + n + j],
    )
  }
  const x = inputs
    .map((_, i) => (num('x' + i) - cfg.mean[i]) / cfg.scale[i])
    .concat(
      cfg.soils.map((s) => +(s === val('soil'))),
      cfg.regions.map((r) => +(r === val('region'))),
    )
  const a = layer(layer(x, 384), 192),
    b = layer(x, 256),
    c = layer(x, 128)
  const z = layer(layer(layer([...a, ...b, ...c], 256), 128), 27, true)
  if (offset !== weights.length) throw Error('Weight count')
  const p = z.map((v) => Math.exp(v - Math.max(...z)))
  out.innerHTML =
    hero('Top model label', cfg.labels[z.indexOf(Math.max(...z))]) +
    p
      .map((v, i) => [cfg.labels[i], (100 * v) / sum(p)])
      .sort((a, b) => b[1] - a[1])
      .slice(0, num('limit'))
      .map(([k, v]) => bar(k, v, 100, v.toFixed(2) + '%'))
      .join('') +
    '<p>Three feature branches · ' +
    weights.length.toLocaleString() +
    ' stored values</p>'
  const ordered = [...p].sort((a, b) => b - a)
  out.innerHTML +=
    '<p>Top two spread · ' +
    ((100 * (ordered[0] - ordered[1])) / sum(p)).toFixed(2) +
    ' percentage points</p>'
}

render()
