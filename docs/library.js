const q = (s) => document.querySelector(s),
  key = 'runs:' + location.pathname,
  book = q('#book'),
  status = q('#status')
let runs = []
const say = (s) => (status.textContent = s)
function saveFile(name, text) {
  const a = document.createElement('a')
  a.download = name
  a.href = URL.createObjectURL(
    new Blob([text], { type: 'text/plain;charset=utf-8' }),
  )
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 5000)
}
function capture() {
  const output = q('#out') || q('#metrics')
  if (!output?.textContent.trim() || (q('#out') && !output.querySelector('strong')))
    throw Error('Wait for a completed result before saving or exporting.')
  const inputs = [
    ...document.querySelectorAll(
      'main aside input,main aside textarea,main aside select,#scenario',
    ),
  ].map((e) => [
    e.closest('label')?.firstChild.textContent.trim() || e.getAttribute('aria-label') || e.id || 'Input',
    e.type === 'file' ? e.files[0]?.name || 'Sample' : e.value,
  ])
  const result = ['main section', '#sweep', '#result', '#explanation', '#note']
    .map((s) => q(s)?.innerText.trim())
    .filter(Boolean)
    .join('\n')
  if (!result) throw Error('Wait for results before saving.')
  return {
    project: book.dataset.app,
    label: q('#labelRun').value.trim() || new Date().toLocaleString(),
    inputs,
    result,
  }
}
function valid(x) {
  return (
    x?.project === book.dataset.app &&
    typeof x.label === 'string' &&
    typeof x.result === 'string' &&
    Array.isArray(x.inputs) &&
    x.inputs.every(
      (a) =>
        Array.isArray(a) &&
        a.length === 2 &&
        a.every((v) => typeof v === 'string'),
    )
  )
}
function draw() {
  q('#saved').replaceChildren()
  for (const [i, r] of runs.entries()) {
    const card = document.createElement('div'),
      name = document.createElement('b'),
      pre = document.createElement('pre')
    name.textContent = r.label
    pre.textContent =
      r.inputs.map((a) => a.join(' · ')).join('\n') + '\n\n' + r.result
    card.append(name, pre)
    function action(t, f) {
      const b = document.createElement('button')
      b.textContent = t
      b.onclick = f
      card.append(b)
    }
    action('Compare', () => {
      if (!i)
        return say(
          'This run is already first. Select another to move it alongside this one.',
        )
      runs.splice(i, 1)
      runs.unshift(r)
      sync()
    })
    if (
      !['signal-shift', 'alexnet-image-lab', 'swiftstock'].includes(
        book.dataset.app,
      )
    )
      action('Restore inputs', () => {
        const controls = [
          ...document.querySelectorAll(
            'main aside input,main aside textarea,main aside select,#scenario',
          ),
        ]
        if (controls.length !== r.inputs.length)
          return say('Snapshot uses another input layout.')
        const values = r.inputs.map((a) => a[1])
        if (
          controls.some((e, j) => {
            if (e.type === 'file') return false
            const c = e.cloneNode(true)
            c.value = values[j]
            return (
              c.value !== values[j] ||
              (c.maxLength > 0 && values[j].length > c.maxLength)
            )
          })
        )
          return say('Incompatible inputs.')
        controls.forEach((e, j) => {
          e.value = e.type === 'file' ? '' : values[j]
        })
        for (const e of controls)
          if (e.type !== 'file') {
            e.dispatchEvent(new Event('input', { bubbles: true }))
            e.dispatchEvent(new Event('change', { bubbles: true }))
          }
        document.querySelector('main').scrollIntoView()
        say('Restored inputs and recalculated results.')
      })
    action('Export JSON', () =>
      saveFile(book.dataset.app + '-saved.json', JSON.stringify(r, null, 2)),
    )
    action('Export CSV', () => exportCSV(r))
    action('Delete', () => {
      runs.splice(i, 1)
      sync()
    })
    q('#saved').append(card)
  }
}
function sync() {
  draw()
  try {
    localStorage.setItem(key, JSON.stringify(runs))
    say(
      runs.length +
        ' / 12 saved in this browser. Compare moves a run to the front.',
    )
  } catch {
    say('Storage unavailable. Export before leaving.')
  }
}
function add(r) {
  if (runs.length >= 12) return say('Delete a run to free space.')
  runs.unshift(r)
  sync()
  q('#labelRun').value = ''
}
try {
  runs = JSON.parse(localStorage.getItem(key) || '[]')
    .filter(valid)
    .slice(0, 12)
} catch {}
draw()
q('#pin').onclick = () => {
  try {
    add(capture())
  } catch (e) {
    say(e.message)
  }
}
q('#portable').onclick = () => {
  try {
    saveFile(book.dataset.app + '.json', JSON.stringify(capture(), null, 2))
  } catch (e) {
    say(e.message)
  }
}
q('#spread').onclick = () => {
  try {
    exportCSV(capture())
  } catch (e) {
    say(e.message)
  }
}
function exportCSV(r) {
  try {
    const cell = (v) =>
        '"' +
        (/^[\s]*[=+@-]/.test(v) ? "'" : '') +
        v.replaceAll('"', '""') +
        '"'
    saveFile(
      book.dataset.app + '.csv',
      [
        ['Field', 'Value'],
        ['Run', r.label],
        ...r.inputs,
        ...r.result.split('\n').map((v, i) => ['Result ' + (i + 1), v]),
      ]
        .map((row) => row.map(cell).join(','))
        .join('\r\n'),
    )
  } catch (e) {
    say(e.message)
  }
}
q('#loadRun').onclick = () => q('#importRun').click()
q('#importRun').onchange = async (e) => {
  try {
    const file = e.target.files[0]
    if (file.size > 2000000) throw Error()
    const r = JSON.parse(await file.text())
    if (!valid(r)) throw Error()
    add(r)
  } catch {
    say('Choose a valid JSON snapshot from this app under 2 MB.')
  } finally {
    e.target.value = ''
  }
}
q('#printRun').onclick = () => window.print()
