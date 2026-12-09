import { useCallback, useEffect, useMemo, useState } from 'react'
import { createFileRoute, useNavigate } from '@tanstack/react-router'
import { EXPORT_HEAD, GENDER, displayName, handleLabel, igUrl, ttUrl, PRESET_TAGS, exportCells, exportCsv, formRow, reasonName, sourceName, toCsv, unreadableCsv, type Casting, type ExportRow, type Face, type Unreadable } from '#/lib/data'

// 2026-11-24 (Muajir): "allow the filtering or threshold ... so the admin can
// kinda choose to filter out at what threshold", "contrast effect, at a glance
// we can see top and bad", "default to cowok". The view lives in the URL, so a
// link opens the same source, gender and cutoff.
// 2026-11-24 (Muajir: "so we can change and choose the right taste"): taste =
// score everyone by one rater's own picks instead of the whole team's.
// 2026-12-08 (Muajir: "the UX should be optimized more on filtering out"): one tap on a
// photo's ✕ tags it Tidak cocok and it leaves every list for the Dibuang tab; lowest
// score first by default; tick several and drop them at once.
// 2026-12-09 (management): "harusnya bisa diklik salah satu aja ... sekarang ga ngaruh masih
// tetap ada di list", "harus bisa di report": one decision per person; deciding takes them
// off the list into that decision's tab; a report download groups everyone by decision.
type DTab = 'shortlist' | 'panggil' | 'ragu' | 'dibuang'
type Search = { source?: string; taste?: string; tag?: string; q?: string; day?: string; umin?: number; umax?: number; g: 'm' | 'f' | 'all'; cut: number; tab: 'lolos' | 'tersaring' | 'semua' | DTab | 'tidak-terbaca'; urut: 'bawah' | 'atas' }

const REJECT = 'Tidak cocok'
const DECISIONS: string[] = ['Shortlist', 'Panggil casting', 'Ragu', REJECT]
const DTABS: [DTab, string][] = [['shortlist', 'Shortlist'], ['panggil', 'Panggil casting'], ['ragu', 'Ragu'], ['dibuang', REJECT]]
const tabDecision = (t: string) => DTABS.find(([k]) => k === t)?.[1] ?? null
const decisionLabel = (d: string) => (d === REJECT ? 'Dibuang' : d)
const decisionOf = (tags: string[] | undefined) => DECISIONS.find((d) => tags?.includes(d)) ?? null

export const Route = createFileRoute('/')({
  validateSearch: (s: Record<string, unknown>): Search => ({
    source: s.source == null || s.source === '' ? undefined : String(s.source), // '2026' arrives as a number
    taste: s.taste == null || s.taste === '' ? undefined : String(s.taste),
    tag: s.tag == null || s.tag === '' ? undefined : String(s.tag),
    q: s.q == null || s.q === '' ? undefined : String(s.q),
    // 2026-12-09 (Muajir: "tambahin age range"): age from the form's Umur answer.
    // 2026-12-09 (Muajir: "cutoff harian ... liat per hari"): sign-up day, YYYY-MM-DD.
    day: typeof s.day === 'string' && /^\d{4}-\d\d-\d\d$/.test(s.day) ? s.day : undefined,
    umin: Number(s.umin) > 0 ? Number(s.umin) : undefined,
    umax: Number(s.umax) > 0 ? Number(s.umax) : undefined,
    g: s.g === 'f' || s.g === 'all' ? s.g : 'm',
    cut: Math.max(0, Math.min(100, Number(s.cut) || 0)),
    tab: s.tab === 'tersaring' || s.tab === 'semua' || s.tab === 'tidak-terbaca' || tabDecision(String(s.tab)) ? (s.tab as Search['tab']) : 'lolos',
    urut: s.urut === 'atas' ? 'atas' : 'bawah',
  }),
  component: Page,
})

const TOKEN_KEY = 'casting-token'

function Page() {
  const [token, setToken] = useState<string | null>(null)
  const [ready, setReady] = useState(false)
  useEffect(() => {
    try { setToken(localStorage.getItem(TOKEN_KEY)) } catch {}
    setReady(true)
  }, [])
  if (!ready) return <div className="center muted">Memuat…</div>
  if (!token) return <Login onToken={(t) => { try { localStorage.setItem(TOKEN_KEY, t) } catch {} setToken(t) }} />
  return <Admin token={token} onLogout={() => { try { localStorage.removeItem(TOKEN_KEY) } catch {} setToken(null) }} />
}

function Login({ onToken }: { onToken: (t: string) => void }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault()
    setBusy(true); setError('')
    const form = new FormData(e.currentTarget)
    const name = String(form.get('name') ?? ''), password = String(form.get('password') ?? '')
    try {
      const r = await fetch('/api/login', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ name, password }) })
      const d = (await r.json()) as { token?: string; error?: string }
      if (d.token) onToken(d.token)
      else setError(r.status === 401 ? 'Password salah.' : 'Ketik nama kamu dulu.')
    } catch { setError('Koneksi putus. Coba lagi.') }
    setBusy(false)
  }
  return (
    <div className="center">
      <form className="login" onSubmit={submit}>
        <div className="brand"><span>Casting</span></div>
        <p className="muted">Masuk dengan nama kamu untuk menyaring pelamar.</p>
        <input name="name" placeholder="Nama" autoComplete="name" autoFocus />
        <input name="password" type="password" placeholder="Password" autoComplete="current-password" />
        <button className="primary" disabled={busy}>{busy ? 'Masuk…' : 'Masuk'}</button>
        {error && <p className="err">{error}</p>}
      </form>
    </div>
  )
}

function Admin({ token, onLogout }: { token: string; onLogout: () => void }) {
  const search = Route.useSearch()
  const navigate = useNavigate({ from: '/' })
  const set = useCallback((s: Partial<Search>) => navigate({ search: (p) => ({ ...p, ...s }), replace: true }), [navigate])
  const [data, setData] = useState<Casting | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [open, setOpen] = useState<Face | null>(null)
  // 2026-11-24 (Muajir: "photos taste builder"): tap faces as Suka / Tidak, name it, save as a taste.
  const [build, setBuild] = useState(false)
  const [marks, setMarks] = useState<Map<number, 'suka' | 'tidak'>>(new Map())
  const [reload, setReload] = useState(0)
  const [tags, setTags] = useState<Map<number, string[]>>(new Map())
  const [picked, setPicked] = useState<Set<number>>(new Set())
  const [undo, setUndo] = useState<{ prev: [number, string | null][]; d: string | null } | null>(null)
  useEffect(() => { if (!undo) return; const t = setTimeout(() => setUndo(null), 7000); return () => clearTimeout(t) }, [undo])
  useEffect(() => setPicked(new Set()), [search.tab, search.source, search.g, search.tag, search.q])
  const [views, setViews] = useState<{ name: string; q: string; by: string }[]>([])
  async function saveView(name: string, remove: boolean) {
    const d = (await post('/api/casting/view', { name, q: JSON.stringify({ ...search, cut }), remove })) as { views?: typeof views; error?: string }
    if (d.views) setViews(d.views)
    return d.error ?? ''
  }
  const [cut, setCut] = useState(search.cut) // follows the slider at once; the URL catches up
  useEffect(() => setCut(search.cut), [search.cut])
  useEffect(() => { const t = setTimeout(() => cut !== search.cut && set({ cut }), 250); return () => clearTimeout(t) }, [cut, search.cut, set])

  useEffect(() => {
    let live = true
    setLoading(true); setError('')
    const q = new URLSearchParams()
    if (search.source) q.set('source', search.source)
    if (search.taste) q.set('taste', search.taste)
    fetch('/api/casting' + (q.size ? `?${q}` : ''), { headers: { 'x-rater-token': token } })
      .then(async (r) => {
        if (r.status === 401) return onLogout()
        const d = (await r.json()) as Casting
        if (!live) return
        // No source picked yet: open on the newest batch.
        if (!search.source && d.sources.length) return set({ source: d.sources[0].source })
        setData(d)
        setViews(d.views ?? [])
        setTags(new Map(Object.entries(d.tags ?? {}).map(([k, v]) => [Number(k), v])))
      })
      .catch(() => live && setError('Gagal memuat. Coba muat ulang halaman.'))
      .finally(() => live && setLoading(false))
    return () => { live = false }
  }, [search.source, search.taste, token, reload]) // eslint-disable-line react-hooks/exhaustive-deps

  const img = (id: number, n?: number) => `/img/${id}${n == null ? '' : `/${n}`}?t=${encodeURIComponent(token)}`
  const faces = useMemo(() => (data?.faces ?? []).filter((f) => (search.g === 'all' || f.gender === search.g)
    && (!search.tag || (search.tag === '-' ? !tags.get(f.id)?.length : tags.get(f.id)?.includes(search.tag)))
    && (!search.day || f.day === search.day)
    && (!(search.umin || search.umax) || (f.age != null && f.age >= (search.umin ?? 0) && f.age <= (search.umax ?? 999)))
    && (!search.q || `${f.id} ${f.name ?? ''} ${f.nick ?? ''} ${f.ig ?? ''} ${f.tt ?? ''}`.toLowerCase().includes(search.q.toLowerCase()))), [data, search.g, search.tag, search.q, search.umin, search.umax, search.day, tags])
  const noAge = useMemo(() => (data?.faces ?? []).filter((f) => (search.g === 'all' || f.gender === search.g) && f.age == null).length, [data, search.g])
  // Sign-ups per day (this gender), newest first.
  const days = useMemo(() => {
    const c = new Map<string, number>()
    for (const f of data?.faces ?? []) if (f.day && (search.g === 'all' || f.gender === search.g)) c.set(f.day, (c.get(f.day) ?? 0) + 1)
    return [...c].sort((a, b) => b[0].localeCompare(a[0]))
  }, [data, search.g])
  // Every tag in use (with counts in this gender), presets first.
  const tagCounts = useMemo(() => {
    const c = new Map<string, number>(PRESET_TAGS.map((t) => [t, 0]))
    for (const f of data?.faces ?? []) if (search.g === 'all' || f.gender === search.g) for (const t of tags.get(f.id) ?? []) c.set(t, (c.get(t) ?? 0) + 1)
    return [...c]
  }, [data, search.g, tags])
  async function toggleTag(f: Face, tag: string) {
    const on = !(tags.get(f.id) ?? []).includes(tag)
    setTags((m) => { const n = new Map(m), cur = n.get(f.id) ?? []; n.set(f.id, on ? [...cur, tag] : cur.filter((t) => t !== tag)); return n })
    const r = await post('/api/casting/tag', { id: f.id, tag, on })
    if (!r.ok) setReload((x) => x + 1) // didn't save: show what the server has
  }
  // Give many people one decision (null = undecided again), dropping any other decision
  // they had; the undo toast puts back what each had before.
  async function decide(ids: number[], d: string | null, toast = true) {
    const todo = ids.filter((id) => decisionOf(tags.get(id)) !== d || (tags.get(id) ?? []).filter((t) => DECISIONS.includes(t)).length > 1)
    if (!todo.length) return
    const calls: { id: number; tag: string; on: boolean }[] = []
    for (const id of todo) {
      for (const t of tags.get(id) ?? []) if (DECISIONS.includes(t) && t !== d) calls.push({ id, tag: t, on: false })
      if (d && !(tags.get(id) ?? []).includes(d)) calls.push({ id, tag: d, on: true })
    }
    if (toast) setUndo({ prev: todo.map((id) => [id, decisionOf(tags.get(id))]), d })
    setTags((m) => { const n = new Map(m); for (const id of todo) { const cur = (n.get(id) ?? []).filter((t) => !DECISIONS.includes(t)); n.set(id, d ? [...cur, d] : cur) } return n })
    setPicked(new Set())
    const rs = await Promise.all(calls.map((c) => post('/api/casting/tag', c).catch(() => ({ ok: false }))))
    if (rs.some((x) => !x.ok)) setReload((x) => x + 1)
  }
  function undoLast() {
    if (!undo) return
    const by = new Map<string | null, number[]>()
    for (const [id, d] of undo.prev) by.set(d, [...(by.get(d) ?? []), id])
    for (const [d, ids] of by) decide(ids, d, false)
    setUndo(null)
  }
  const decided = useCallback((f: Face) => decisionOf(tags.get(f.id)) != null, [tags])
  // Decided people leave every list (unless a decision is picked as the Tag filter).
  const byDecision = useMemo(() => new Map(DECISIONS.map((d) => [d, faces.filter((f) => decisionOf(tags.get(f.id)) === d)])), [faces, tags])
  const nDecided = useMemo(() => [...byDecision.values()].reduce((a, l) => a + l.length, 0), [byDecision])
  const active = useMemo(() => (search.tag && DECISIONS.includes(search.tag) ? faces : faces.filter((f) => !decided(f))), [faces, decided, search.tag])
  const scored = useMemo(() => active.filter((f) => f.skor != null), [active])
  const kept = useMemo(() => scored.filter((f) => f.skor! >= cut), [scored, cut])
  const dropped = useMemo(() => scored.filter((f) => f.skor! < cut), [scored, cut])
  const unread = useMemo(() => (data?.unreadable ?? []).filter((u) => search.g === 'all' || u.gender === search.g), [data, search.g])
  const tabD = tabDecision(search.tab)
  const tabList = search.tab === 'lolos' ? kept : search.tab === 'tersaring' ? dropped : tabD ? byDecision.get(tabD) ?? [] : active
  const shown = useMemo(() => (build ? faces : search.urut === 'atas' ? tabList
    : [...tabList].sort((a, b) => (a.skor ?? 999) - (b.skor ?? 999))), [build, faces, tabList, search.urut])
  const current = data?.tastes?.find((t) => t.key === data.taste)
  const mark = (f: Face) => setMarks((m) => {
    const n = new Map(m), v = m.get(f.id)
    if (!v) n.set(f.id, 'suka'); else if (v === 'suka') n.set(f.id, 'tidak'); else n.delete(f.id)
    return n
  })
  async function post(path: string, body: unknown) {
    const r = await fetch(path, { method: 'POST', headers: { 'content-type': 'application/json', 'x-rater-token': token }, body: JSON.stringify(body) })
    return (await r.json()) as { key?: string; error?: string; ok?: boolean }
  }
  async function saveTaste(name: string) {
    const ids = (k: 'suka' | 'tidak') => [...marks].filter(([, v]) => v === k).map(([id]) => id)
    const d = await post('/api/casting/taste', { name, suka: ids('suka'), tidak: ids('tidak') })
    if (d.error) return d.error
    setBuild(false); setMarks(new Map()); set({ taste: d.key, cut: 0 }); setReload((x) => x + 1)
    return ''
  }
  async function deleteTaste() {
    if (!current || current.kind !== 'foto') return
    await post('/api/casting/taste/delete', { key: current.key })
    set({ taste: undefined }); setReload((x) => x + 1)
  }

  // Cutoff that filters the bottom p% of this view.
  const cutForBottom = (p: number) => {
    if (!scored.length) return 0
    const asc = [...scored].sort((a, b) => a.skor! - b.skor!)
    const i = Math.min(asc.length - 1, Math.floor((asc.length * p) / 100))
    return Math.ceil(asc[i].skor!)
  }

  const g = search.g === 'all' ? '' : `-${GENDER[search.g].toLowerCase()}`
  function save(csv: string, name: string) {
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }))
    a.download = name
    a.click()
  }
  const base = `${search.source ?? 'semua'}${g}${search.tag ? `-${search.tag.toLowerCase().replace(/[^a-z0-9]+/g, '-')}` : ''}`
  const rows = (): ExportRow[] => faces.map((f) => ({ f, status: decisionOf(tags.get(f.id)) ? decisionLabel(decisionOf(tags.get(f.id))!) : f.skor == null ? 'Belum ada skor' : f.skor >= cut ? 'Lolos' : 'Tersaring', tags: tags.get(f.id) ?? [] }))
  async function downloadExcel() {
    const { default: writeXlsxFile } = await import('write-excel-file/browser')
    const bold = (v: string) => ({ value: v, fontWeight: 'bold' as const })
    const people = [EXPORT_HEAD.map(bold), ...rows().map(exportCells)]
    const sheets = [{ data: people, sheet: 'Pelamar', stickyRowsCount: 1, columns: [12, 28, 14, 30, 30, 10, 8, 6, 24, 7, 14, 28].map((width) => ({ width })) }]
    if (unread.length) sheets.push({ data: [['No. pelamar', 'Nama', 'Baris form', 'Gender', 'Alasan'].map(bold), ...unread.map((u) => [u.id, u.name ?? null, u.row, u.gender ? GENDER[u.gender] : null, reasonName(u.reason)])], sheet: 'Foto tidak terbaca', stickyRowsCount: 1, columns: [12, 28, 10, 8, 26].map((width) => ({ width })) })
    await writeXlsxFile(sheets as never).toFile(`pelamar-${base}-batas${cut}.xlsx`)
  }
  // Report: a summary of decisions by gender, then one sheet per decision (whole source, every gender).
  async function downloadReport() {
    const { default: writeXlsxFile } = await import('write-excel-file/browser')
    const bold = (v: string) => ({ value: v, fontWeight: 'bold' as const })
    const all = data?.faces ?? []
    const count = (d: string | null, gd?: 'm' | 'f') => all.filter((f) => decisionOf(tags.get(f.id)) === d && (!gd || f.gender === gd)).length
    const summary = [['Keputusan', 'Cowok', 'Cewek', 'Total'].map(bold),
      ...[...DECISIONS, null].map((d) => [d ? decisionLabel(d) : 'Belum diputuskan', count(d, 'm'), count(d, 'f'), count(d)]),
      [bold('Total'), all.filter((f) => f.gender === 'm').length, all.filter((f) => f.gender === 'f').length, all.length]]
    const sheets: unknown[] = [{ data: [[bold(`Laporan casting · ${sourceName(search.source ?? '')}`)], [new Date().toLocaleString('id-ID')], [], ...summary], sheet: 'Ringkasan', columns: [26, 10, 10, 10].map((width) => ({ width })) }]
    for (const d of DECISIONS) {
      const list = all.filter((f) => decisionOf(tags.get(f.id)) === d).sort((a, b) => (b.skor ?? -1) - (a.skor ?? -1))
      sheets.push({ data: [EXPORT_HEAD.map(bold), ...list.map((f) => exportCells({ f, status: decisionLabel(d), tags: tags.get(f.id) ?? [] }))], sheet: decisionLabel(d), stickyRowsCount: 1, columns: [12, 28, 14, 30, 30, 10, 8, 6, 24, 7, 14, 28].map((width) => ({ width })) })
    }
    await writeXlsxFile(sheets as never).toFile(`laporan-casting-${search.source ?? 'semua'}.xlsx`)
  }
  const downloadCsv = () => save(exportCsv(rows()), `pelamar-${base}-batas${cut}.csv`)
  const download = () => save(toCsv(kept), `lolos-${search.source ?? 'semua'}${g}${data?.taste ? `-taste-${data.taste.toLowerCase().replace(/[^a-z0-9]+/g, '-')}` : ''}-batas${cut}.csv`)

  const n = Math.min(10, Math.floor(scored.length / 2))
  return (
    <div className="app">
      <header className="top">
        <div className="brand"><span>Casting</span></div>
        <button className="ghost" onClick={onLogout}>Keluar</button>
      </header>

      <div className="layout">
        <aside className="side">
          <Views views={views} onLoad={(q) => { try { navigate({ search: JSON.parse(q), replace: true }) } catch {} }}
            onSave={(name) => saveView(name, false)} onRemove={(name) => saveView(name, true)} />
          <section className="panel">
            <label className="lab">Sumber pelamar</label>
            <select value={search.source ?? ''} onChange={(e) => set({ source: e.target.value || undefined, cut: 0 })}>
              {data?.sources.map((s) => <option key={s.source} value={s.source}>{sourceName(s.source)} · {s.n}</option>)}
            </select>
            <label className="lab">Taste</label>
            <select value={search.taste ?? ''} onChange={(e) => set({ taste: e.target.value || undefined })}>
              <option value="">Tim (semua penilai)</option>
              {!!data?.tastes?.some((t) => t.kind === 'foto') && (
                <optgroup label="Dari contoh foto">
                  {data.tastes.filter((t) => t.kind === 'foto').map((t) => <option key={t.key} value={t.key}>{t.name} · {t.n} foto</option>)}
                </optgroup>
              )}
              <optgroup label="Taste penilai">
                {data?.tastes?.filter((t) => t.kind === 'rater').map((t) => <option key={t.key} value={t.key}>{t.name} · {t.n} pilihan</option>)}
              </optgroup>
            </select>
            <div className="presets taste-actions">
              {!build && <button className="chip" onClick={() => { setBuild(true); setMarks(new Map()) }}>+ Buat taste dari foto</button>}
              {current?.kind === 'foto' && !build && <button className="chip" onClick={deleteTaste}>Hapus taste ini</button>}
            </div>
            {search.taste && data && data.taste !== search.taste && !loading && <p className="muted small">Taste ini belum cukup pilihan, jadi pakai taste tim.</p>}
            <label className="lab">Gender</label>
            <div className="seg">
              {(['m', 'f', 'all'] as const).map((g) => (
                <button key={g} aria-pressed={search.g === g} onClick={() => set({ g })}>{g === 'all' ? 'Semua' : GENDER[g]}</button>
              ))}
            </div>
            {days.length > 0 && <>
              <label className="lab">Tanggal daftar</label>
              <div className="viewrow">
                <select value={search.day ?? ''} onChange={(e) => set({ day: e.target.value || undefined })}>
                  <option value="">Semua tanggal</option>
                  {days.map(([d, n]) => <option key={d} value={d}>{dayName(d)} · {n} orang</option>)}
                </select>
                {search.day && <button className="chip" onClick={() => { const i = days.findIndex(([d]) => d === search.day); if (i < days.length - 1) set({ day: days[i + 1][0] }) }}>‹</button>}
                {search.day && <button className="chip" onClick={() => { const i = days.findIndex(([d]) => d === search.day); if (i > 0) set({ day: days[i - 1][0] }) }}>›</button>}
              </div>
            </>}
            <label className="lab">Umur</label>
            <div className="agerow">
              <input type="number" min={10} max={70} placeholder="dari" value={search.umin ?? ''} onChange={(e) => set({ umin: Number(e.target.value) || undefined })} aria-label="Umur dari" />
              <span className="muted">–</span>
              <input type="number" min={10} max={70} placeholder="sampai" value={search.umax ?? ''} onChange={(e) => set({ umax: Number(e.target.value) || undefined })} aria-label="Umur sampai" />
              {(search.umin || search.umax) && <button className="chip" onClick={() => set({ umin: undefined, umax: undefined })}>Semua umur</button>}
            </div>
            {(search.umin || search.umax) && noAge > 0 && <p className="muted small">{noAge} orang tanpa umur di form tidak ditampilkan.</p>}
            <label className="lab">Tag</label>
            <select value={search.tag ?? ''} onChange={(e) => set({ tag: e.target.value || undefined })}>
              <option value="">Semua orang</option>
              {tagCounts.map(([t, c]) => <option key={t} value={t}>{t} · {c}</option>)}
              <option value="-">Belum ditandai</option>
            </select>
          </section>

          {build && <Builder marks={marks} onSave={saveTaste} onCancel={() => { setBuild(false); setMarks(new Map()) }} />}
          <section className="panel">
            <div className="cutrow">
              <div><label className="lab">Batas skor</label><div className="big">{cut}</div></div>
              <div className="pct">{scored.length ? Math.round((100 * dropped.length) / scored.length) : 0}%<span>tersaring</span></div>
            </div>
            <Histogram faces={scored} cut={cut} onCut={setCut} />
            <input type="range" min={0} max={100} value={cut} onChange={(e) => setCut(Number(e.target.value))} aria-label="Batas skor" />
            <div className="presets">
              <span className="muted">Saring terbawah</span>
              {[10, 25, 50].map((p) => <button key={p} className="chip" onClick={() => setCut(cutForBottom(p))}>{p}%</button>)}
              <button className="chip" onClick={() => setCut(0)}>Reset</button>
            </div>
            <div className="stats">
              <div><b className="good">{kept.length}</b><span>Lolos</span></div>
              <div><b className="bad">{dropped.length}</b><span>Tersaring</span></div>
              <div><b>{active.length}</b><span>Total</span></div>
            </div>
            {active.length > scored.length && <p className="muted small">{active.length - scored.length} belum ada skor.</p>}
            {nDecided > 0 && !(search.tag && DECISIONS.includes(search.tag)) && <p className="muted small">{nDecided} sudah diputuskan (tidak dihitung di sini).</p>}
            <button className="primary wide report" disabled={!data?.faces.length} onClick={downloadReport}>Unduh laporan keputusan</button>
            <button className="primary wide" disabled={!faces.length} onClick={downloadExcel}>Unduh Excel ({faces.length} orang + status)</button>
            <div className="presets dl">
              <span className="muted">Atau</span>
              <button className="chip" disabled={!faces.length} onClick={downloadCsv}>CSV semua</button>
              <button className="chip" disabled={!kept.length} onClick={download}>CSV {kept.length} yang lolos</button>
            </div>
          </section>
          <p className="muted small">
            Skor 0–100 = seberapa besar peluang orang ini dipilih {data?.taste ? data.taste : 'tim'} dibanding pelamar rata-rata. Geser batas untuk menyaring yang jelas kurang cocok.
          </p>
        </aside>

        <main className="content">
          {error && <p className="err">{error}</p>}
          {loading && !data ? <div className="center muted">Memuat pelamar…</div> : (
            <>
              {build && <p className="build-hint">Ketuk wajah: sekali = <b className="good">Suka</b>, dua kali = <b className="bad">Tidak</b>, tiga kali = batal. Pilih yang jelas cocok dan jelas tidak cocok.</p>}
              {n > 0 && !build && (
                <section className="contrast">
                  <Strip title="Paling atas" tone="good" faces={scored.slice(0, n)} img={img} onOpen={setOpen} />
                  <Strip title="Paling bawah" tone="bad" faces={scored.slice(-n).reverse()} img={img} onOpen={setOpen} />
                </section>
              )}
              {!build && <input className="search" type="search" placeholder="Cari nama atau nomor pelamar…" defaultValue={search.q ?? ''}
                onChange={(e) => set({ q: e.target.value.trim() || undefined })} />}
              {!build && <nav className="tabs">
                {([['lolos', `Lolos · ${kept.length}`], ['tersaring', `Tersaring · ${dropped.length}`], ['semua', `Belum diputuskan · ${active.length}`], ...DTABS.map(([k, d]) => [k, `${decisionLabel(d)} · ${byDecision.get(d)?.length ?? 0}`] as const), ...(unread.length ? [['tidak-terbaca', `Foto tidak terbaca · ${unread.length}`] as const] : [])] as const).map(([t, label]) => (
                  <button key={t} aria-pressed={search.tab === t} onClick={() => set({ tab: t })}>{label}</button>
                ))}
              </nav>}
              {search.tab === 'tidak-terbaca' && !build ? (
                <Unread list={unread} onDownload={() => save(unreadableCsv(unread), `foto-tidak-terbaca-${search.source ?? 'semua'}${g}.csv`)} />
              ) : (
              <>
              {!build && (
                <div className="sortrow">
                  <button className="chip" onClick={() => set({ urut: search.urut === 'atas' ? 'bawah' : 'atas' })}>Urut: {search.urut === 'atas' ? 'skor tertinggi dulu' : 'skor terendah dulu'} ⇅</button>
                  <span className="muted small">{tabD ? 'Ketuk ↺ untuk mengembalikan ke daftar.' : 'Ketuk ✕ untuk membuang. Buka foto untuk Shortlist / Panggil casting / Ragu. Centang beberapa untuk sekaligus.'}</span>
                </div>
              )}
              {!build && picked.size > 0 && (
                <div className="selbar">
                  <b>{picked.size} dipilih</b>
                  {tabD
                    ? <button className="go keep" onClick={() => decide([...picked], null)}>↺ Kembalikan {picked.size} orang</button>
                    : <>
                      {DECISIONS.filter((d) => d !== REJECT).map((d) => <button key={d} className="chip" onClick={() => decide([...picked], d)}>{d}</button>)}
                      <button className="go" onClick={() => decide([...picked], REJECT)}>✕ Buang {picked.size} orang</button>
                    </>}
                  <button className="ghost" onClick={() => setPicked(new Set(shown.map((f) => f.id)))}>Pilih semua ({shown.length})</button>
                  <button className="ghost" onClick={() => setPicked(new Set())}>Batal pilih</button>
                </div>
              )}
              <div className={`grid${loading ? ' dim' : ''}`}>
                {shown.map((f) => (
                  <Tile key={f.id} f={f} tags={tags.get(f.id)} img={img} out={f.skor == null || f.skor < cut} onOpen={build ? mark : setOpen} showOut={search.tab === 'semua' && !build} mark={build ? marks.get(f.id) : undefined}
                    binned={!!tabD} picked={picked.has(f.id)}
                    onReject={build ? undefined : () => decide([f.id], tabD ? null : REJECT)}
                    onPick={build ? undefined : () => setPicked((s) => { const n = new Set(s); if (n.has(f.id)) n.delete(f.id); else n.add(f.id); return n })} />
                ))}
                {!shown.length && <p className="muted">Tidak ada pelamar di sini.</p>}
              </div>
              </>
              )}
            </>
          )}
        </main>
      </div>

      {open && <Viewer token={token} list={shown.includes(open) ? shown : scored} face={open} cut={cut} img={img} tags={tags.get(open.id) ?? []} allTags={tagCounts.map(([t]) => t).filter((t) => !DECISIONS.includes(t))} onTag={(t) => toggleTag(open, t)} onClose={() => setOpen(null)} onMove={setOpen}
        onDecide={(f, d) => decide([f.id], d)} />}
      {undo && (
        <div className="toast">
          <span>{undo.prev.length === 1 ? `#${undo.prev[0][0]}` : `${undo.prev.length} orang`} {undo.d ? `→ ${decisionLabel(undo.d)}` : 'dikembalikan ke daftar'}</span>
          <button onClick={undoLast}>Urungkan</button>
        </div>
      )}
    </div>
  )
}

function Unread({ list, onDownload }: { list: Unreadable[]; onDownload: () => void }) {
  const counts = useMemo(() => {
    const m = new Map<string, number>()
    for (const u of list) m.set(u.reason, (m.get(u.reason) ?? 0) + 1)
    return [...m].sort((a, b) => b[1] - a[1])
  }, [list])
  return (
    <section>
      <div className="unread-head">
        <p className="muted">
          Foto mereka tidak bisa dinilai, jadi belum ada skor. Cek manual di form lewat nomor barisnya.
        </p>
        <button className="chip" onClick={onDownload}>Unduh daftar (CSV)</button>
      </div>
      <div className="reasons">{counts.map(([r, n]) => <span key={r} className="chip static">{reasonName(r)} · {n}</span>)}</div>
      <table className="list">
        <thead><tr><th>Baris form</th><th>Nama</th><th>No. pelamar</th><th>Gender</th><th>Alasan</th></tr></thead>
        <tbody>
          {list.map((u) => (
            <tr key={u.id}><td><b>{u.row ?? '–'}</b></td><td>{displayName(u) ?? '–'}</td><td className="muted">#{u.id}</td><td>{u.gender ? GENDER[u.gender] : '–'}</td><td>{reasonName(u.reason)}</td></tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}

function Histogram({ faces, cut, onCut }: { faces: Face[]; cut: number; onCut: (c: number) => void }) {
  const bins = useMemo(() => {
    const b = Array.from({ length: 20 }, () => 0)
    for (const f of faces) b[Math.min(19, Math.floor(f.skor! / 5))]++
    return b
  }, [faces])
  const max = Math.max(1, ...bins)
  return (
    <div className="hist" aria-hidden>
      {bins.map((c, i) => (
        <button key={i} className={i * 5 + 5 <= cut ? 'out' : i * 5 < cut ? 'part' : ''} style={{ height: `${8 + (92 * c) / max}%` }}
          title={`Skor ${i * 5}–${i * 5 + 5}: ${c} orang`} onClick={() => onCut(i * 5)} />
      ))}
      <i style={{ left: `${cut}%` }} />
    </div>
  )
}

type ImgFn = (id: number, n?: number) => string

function Strip({ title, tone, faces, img, onOpen }: { title: string; tone: 'good' | 'bad'; faces: Face[]; img: ImgFn; onOpen: (f: Face) => void }) {
  return (
    <div className={`strip ${tone}`}>
      <h3>{title}</h3>
      <div className="strip-grid">
        {faces.map((f) => (
          <button key={f.id} className="mini" onClick={() => onOpen(f)}>
            <img src={img(f.id)} alt="" loading="lazy" />
            <span>{Math.round(f.skor!)}</span>
          </button>
        ))}
      </div>
    </div>
  )
}

function Tile({ f, tags, img, out, showOut, onOpen, mark, binned, picked, onReject, onPick }: { f: Face; tags?: string[]; img: ImgFn; out: boolean; showOut: boolean; onOpen: (f: Face) => void; mark?: 'suka' | 'tidak'; binned?: boolean; picked?: boolean; onReject?: () => void; onPick?: () => void }) {
  return (
    <div className={`tile${showOut && out ? ' out' : ''}${mark ? ` mark-${mark}` : ''}${picked ? ' picked' : ''}${onPick ? ' can-pick' : ''}${f.ig && f.tt ? ' soc2' : f.ig || f.tt ? ' soc1' : ''}`}>
    <button className="open" onClick={() => onOpen(f)}>
      <img src={img(f.id)} alt="" loading="lazy" />
      {mark && <span className="badge">{mark === 'suka' ? 'Suka' : 'Tidak'}</span>}
      {!mark && !!tags?.length && <span className="tagbadge" title={tags.join(', ')}>{tags[0]}{tags.length > 1 ? ` +${tags.length - 1}` : ''}</span>}
      <div className="meta">
        <b className={out ? 'bad' : 'good'}>{f.skor == null ? '–' : Math.round(f.skor)}</b>
        <span>#{f.id}</span>
      </div>
      {(displayName(f) || f.ig || f.tt) && <div className="name" title={displayName(f) ?? undefined}>{displayName(f) ?? '\u00a0'}</div>}
    </button>
    {(f.ig || f.tt) && <Socials f={f} />}
    {onPick && <button className="pick" aria-pressed={!!picked} aria-label="Pilih" onClick={onPick}>{picked ? '✓' : ''}</button>}
    {onReject && <button className={`rej${binned ? ' back' : ''}`} aria-label={binned ? 'Kembalikan' : 'Buang'} title={binned ? 'Kembalikan' : 'Buang (Tidak cocok)'} onClick={onReject}>{binned ? '↺' : '✕'}</button>}
    </div>
  )
}

// 2026-12-08 (Muajir: "in the list show aja icon tiktok dan instagram, clickable").
// Outside the open button: links can't sit inside a button.
function Socials({ f }: { f: Face }) {
  return (
    <span className="soc">
      {f.ig && (
        <a href={igUrl(f.ig)} target="_blank" rel="noopener noreferrer" title={`Instagram ${handleLabel(f.ig)}`} aria-label="Instagram">
          <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="18" height="18" rx="5" /><circle cx="12" cy="12" r="4" /><circle cx="17.5" cy="6.5" r="1" fill="currentColor" stroke="none" /></svg>
        </a>
      )}
      {f.tt && (
        <a href={ttUrl(f.tt)} target="_blank" rel="noopener noreferrer" title={`TikTok ${handleLabel(f.tt)}`} aria-label="TikTok">
          <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M16.6 2h-3.4v13.4a2.9 2.9 0 1 1-2.9-2.9c.3 0 .6 0 .9.1V9.1a6.4 6.4 0 1 0 5.4 6.3V8.6a8 8 0 0 0 4.4 1.3V6.5a4.5 4.5 0 0 1-4.4-4.5Z" /></svg>
        </a>
      )}
    </span>
  )
}

function Viewer({ token, list, face, cut, img, tags, allTags, onTag, onClose, onMove, onDecide }: { token: string; list: Face[]; face: Face; cut: number; img: ImgFn; tags: string[]; allTags: string[]; onTag: (t: string) => void; onClose: () => void; onMove: (f: Face) => void; onDecide: (f: Face, d: string | null) => void }) {
  const [typed, setTyped] = useState('')
  const [n, setN] = useState(-1) // -1 = face crop, 0.. = whole photos
  useEffect(() => setN(-1), [face])
  // Form answers (age, height, city, experience...) for the detail card.
  const [details, setDetails] = useState<[string, string][]>([])
  useEffect(() => {
    let live = true
    setDetails([])
    fetch(`/api/casting/detail?source=${encodeURIComponent(face.source)}&id=${face.id}`, { headers: { 'x-rater-token': token } })
      .then((r) => (r.ok ? (r.json() as Promise<{ details?: [string, string][] }>) : { details: [] }))
      .then((d: { details?: [string, string][] }) => { if (live) setDetails(d.details ?? []) }, () => {})
    return () => { live = false }
  }, [face, token])
  const i = list.indexOf(face)
  const go = useCallback((d: number) => { const j = i + d; if (j >= 0 && j < list.length) onMove(list[j]) }, [i, list, onMove])
  // Decide (tapping the current decision again clears it) and go straight to the next person.
  const dec = decisionOf(tags)
  const decideNext = useCallback((d: string | null) => { const next = list[i + 1] ?? list[i - 1]; onDecide(face, d); if (next && next !== face) onMove(next); else onClose() }, [i, list, face, onDecide, onMove, onClose])
  const drop = useCallback(() => decideNext(dec === REJECT ? null : REJECT), [decideNext, dec])
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.target instanceof HTMLInputElement) return; if (e.key === 'Escape') onClose(); if (e.key === 'ArrowLeft') go(-1); if (e.key === 'ArrowRight') go(1); if (e.key === 'x' || e.key === 'X') drop() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [go, onClose, drop])
  const row = formRow(face)
  const out = face.skor == null || face.skor < cut
  return (
    <div className="viewer" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="sheet">
        <button className="x ghost" onClick={onClose} aria-label="Tutup">✕</button>
        <img className="photo" src={img(face.id, n < 0 ? undefined : n)} alt="" />
        {face.n_photos > 0 && (
          <div className="thumbs">
            {[-1, ...Array.from({ length: face.n_photos }, (_, k) => k)].map((k) => (
              <button key={k} aria-pressed={k === n} onClick={() => setN(k)}><img src={img(face.id, k < 0 ? undefined : k)} alt="" /></button>
            ))}
          </div>
        )}
        <div className="info">
          <div className={`score ${out ? 'bad' : 'good'}`}>{face.skor == null ? '–' : Math.round(face.skor)}</div>
          <div>
            <div className="vname">{displayName(face) ?? 'Tanpa nama'}</div>
            {(face.ig || face.tt || face.video) && (
              <div className="socials">
                {face.ig && <a href={igUrl(face.ig)} target="_blank" rel="noopener noreferrer">Instagram {handleLabel(face.ig)}</a>}
                {face.tt && <a href={ttUrl(face.tt)} target="_blank" rel="noopener noreferrer">TikTok {handleLabel(face.tt)}</a>}
                {face.video && <a href={face.video} target="_blank" rel="noopener noreferrer">Video perkenalan</a>}
              </div>
            )}
            <div className="tag">{out ? 'Tersaring' : 'Lolos'}</div>
            <div className="muted small">#{face.id}{row ? ` · baris ${row} di form` : ''} · {face.gender ? GENDER[face.gender] : '–'} · {sourceName(face.source)}</div>
            {details.length > 0 && (
              <dl className="details">
                {details.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{/^https?:\/\//.test(v) ? <a href={v} target="_blank" rel="noopener noreferrer">{v}</a> : v}</dd></div>)}
              </dl>
            )}
          </div>
        </div>
        <div className="decide">
          {DECISIONS.map((d) => (
            <button key={d} className={`chip dchip${d === REJECT ? ' rejd' : ''}`} aria-pressed={dec === d} onClick={() => decideNext(dec === d ? null : d)}>
              {dec === d ? '✓ ' : ''}{d === REJECT ? '✕ Buang' : d}{d === REJECT && <kbd>X</kbd>}
            </button>
          ))}
        </div>
        <div className="tagbox">
          {[...new Set([...allTags, ...tags.filter((t) => !DECISIONS.includes(t))])].map((t) => (
            <button key={t} className="chip tagchip" aria-pressed={tags.includes(t)} onClick={() => onTag(t)}>{tags.includes(t) ? '✓ ' : '+ '}{t}</button>
          ))}
          <form onSubmit={(e) => { e.preventDefault(); const t = typed.trim(); if (t) { if (!tags.includes(t)) onTag(t); setTyped('') } }}>
            <input value={typed} onChange={(e) => setTyped(e.target.value)} placeholder="Tag lain…" maxLength={30} />
          </form>
        </div>
        <div className="nav">
          <button className="chip" disabled={i <= 0} onClick={() => go(-1)}>‹ Sebelumnya</button>
          <span className="muted small">{i + 1} / {list.length}</span>
          <button className="chip" disabled={i < 0 || i >= list.length - 1} onClick={() => go(1)}>Berikutnya ›</button>
        </div>
      </div>
    </div>
  )
}

const PHOTO_MIN = 10 // same as the worker: fewer examples than this is close to a coin flip

function Builder({ marks, onSave, onCancel }: { marks: Map<number, 'suka' | 'tidak'>; onSave: (name: string) => Promise<string>; onCancel: () => void }) {
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const suka = [...marks.values()].filter((v) => v === 'suka').length
  const tidak = marks.size - suka
  const ready = suka >= PHOTO_MIN && tidak >= PHOTO_MIN && name.trim().length > 0
  async function save() {
    setBusy(true); setError('')
    setError(await onSave(name.trim()).catch(() => 'Gagal menyimpan. Coba lagi.'))
    setBusy(false)
  }
  return (
    <section className="panel builder">
      <label className="lab">Taste baru dari foto</label>
      <div className="stats">
        <div><b className="good">{suka}</b><span>Suka</span></div>
        <div><b className="bad">{tidak}</b><span>Tidak</span></div>
      </div>
      <p className="muted small">Minimal {PHOTO_MIN} Suka dan {PHOTO_MIN} Tidak. Makin banyak contoh, makin bisa dipercaya.</p>
      <input placeholder="Nama taste, mis. Pemeran utama" value={name} onChange={(e) => setName(e.target.value)} maxLength={60} />
      <button className="primary wide" disabled={!ready || busy} onClick={save}>{busy ? 'Menyimpan…' : 'Simpan taste'}</button>
      <button className="ghost wide" onClick={onCancel}>Batal</button>
      {error && <p className="err">{error}</p>}
    </section>
  )
}

// 2026-12-09 (Muajir: "custom view ... saved views"): the whole filter set under a name, shared by everyone.
function Views({ views, onLoad, onSave, onRemove }: { views: { name: string; q: string; by: string }[]; onLoad: (q: string) => void; onSave: (name: string) => Promise<string>; onRemove: (name: string) => void }) {
  const [naming, setNaming] = useState(false)
  const [name, setName] = useState('')
  const [pick, setPick] = useState('')
  const [error, setError] = useState('')
  return (
    <section className="panel views">
      <label className="lab">Tampilan tersimpan</label>
      <div className="viewrow">
        <select value={pick} onChange={(e) => { setPick(e.target.value); const v = views.find((x) => x.name === e.target.value); if (v) onLoad(v.q) }}>
          <option value="">{views.length ? 'Pilih tampilan…' : 'Belum ada tampilan'}</option>
          {views.map((v) => <option key={v.name} value={v.name}>{v.name}</option>)}
        </select>
        {pick && <button className="chip" onClick={() => { onRemove(pick); setPick('') }} title="Hapus tampilan ini">Hapus</button>}
      </div>
      {naming ? (
        <form className="viewrow" onSubmit={async (e) => { e.preventDefault(); const n = name.trim(); if (!n) return; const err = await onSave(n); setError(err); if (!err) { setNaming(false); setName(''); setPick(n) } }}>
          <input autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="Nama, mis. Cowok 17–22" maxLength={40} />
          <button className="chip">Simpan</button>
          <button type="button" className="chip" onClick={() => setNaming(false)}>Batal</button>
        </form>
      ) : <button className="chip" onClick={() => setNaming(true)}>+ Simpan tampilan sekarang</button>}
      {error && <p className="err">{error}</p>}
    </section>
  )
}

const dayName = (d: string) => new Date(d + 'T12:00:00').toLocaleDateString('id-ID', { weekday: 'short', day: 'numeric', month: 'short' })
