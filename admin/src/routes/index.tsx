import { Fragment, useCallback, useEffect, useMemo, useState } from 'react'
import { createFileRoute, useNavigate } from '@tanstack/react-router'
import { Dialog, DialogBackdrop, DialogContent, DialogTitle } from '@ui-sdk/react/dialog'
import { Pick, Range, Seg, TabBar } from '#/lib/ui'
import { EXPORT_HEAD, GENDER, displayName, handleLabel, igUrl, ttUrl, IG_LOW, IG_STATUS, igFlag, PRESET_TAGS, exportCells, exportCsv, formRow, reasonName, sourceName, toCsv, unreadableCsv, type Casting, type ExportRow, type Face, type Unreadable } from '#/lib/data'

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
type DTab = 'shortlist' | 'panggil' | 'lolos-vc' | 'gagal-vc' | 'ragu' | 'dibuang'
type Search = { wil?: 'dom'; source?: string; taste?: string; tag?: string; q?: string; day?: string; prov?: string; pulau?: string; ada?: string; umin?: number; umax?: number; g: 'm' | 'f' | 'all'; cut: number; tab: 'lolos' | 'tersaring' | 'semua' | DTab | 'tidak-terbaca'; urut: 'bawah' | 'atas' }

const REJECT = 'Tidak cocok'
// 2026-12-09 (Muajir: "optionally maybe per island"): province -> island group, '-' if unknown.
const ISLANDS: [string, string[]][] = [
  ['Jawa', ['DKI Jakarta', 'Jawa Barat', 'Jawa Tengah', 'Jawa Timur', 'DI Yogyakarta', 'Banten']],
  ['Sumatera', ['Aceh', 'Sumatera Utara', 'Sumatera Barat', 'Riau', 'Kepulauan Riau', 'Jambi', 'Sumatera Selatan', 'Kepulauan Bangka Belitung', 'Bengkulu', 'Lampung']],
  ['Kalimantan', ['Kalimantan Barat', 'Kalimantan Tengah', 'Kalimantan Selatan', 'Kalimantan Timur', 'Kalimantan Utara']],
  ['Sulawesi', ['Sulawesi Utara', 'Sulawesi Tengah', 'Sulawesi Selatan', 'Sulawesi Tenggara', 'Sulawesi Barat', 'Gorontalo']],
  ['Bali & Nusa Tenggara', ['Bali', 'Nusa Tenggara Barat', 'Nusa Tenggara Timur']],
  ['Maluku & Papua', ['Maluku', 'Maluku Utara', 'Papua', 'Papua Barat', 'Papua Barat Daya', 'Papua Selatan', 'Papua Tengah', 'Papua Pegunungan']],
]
const islandOf = (prov?: string | null) => (prov && ISLANDS.find(([, ps]) => ps.includes(prov))?.[0]) || '-'
type Contact = { phone: string | null; wa: string | null; email: string | null; addr?: string | null }
const CONTACTS = new Map<number, Contact>()
const CACHE_PREFIX = 'casting.data:'
const LAST_SOURCE = 'casting.source'
// 2026-12-11 (Muajir): the team video-calls people in "Panggil casting" (= about to call); after the
// call they get one of two VC results, each its own tab. VC results are only offered to called people.
const CALL = 'Panggil casting'
const VC = ['Lolos VC', 'Tidak lolos VC']
const DECISIONS: string[] = ['Shortlist', CALL, 'Ragu', ...VC, REJECT]
const FIRST = ['Shortlist', CALL, 'Ragu']
const DTABS: [DTab, string][] = [['shortlist', 'Shortlist'], ['panggil', CALL], ['lolos-vc', VC[0]], ['gagal-vc', VC[1]], ['ragu', 'Ragu'], ['dibuang', REJECT]]
// Undoing a VC result puts the person back in Panggil casting, not back in the open list.
// Decision button colours (viewer): shortlist blue, call amber, unsure grey, VC pass green, VC fail red.
const DCOLOR: Record<string, string> = { Shortlist: 'blue', [CALL]: 'amber', Ragu: 'grey', 'Lolos VC': 'green', 'Tidak lolos VC': 'red' }
const undoOf = (d: string | null) => (d && VC.includes(d) ? CALL : null)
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
    // 2026-12-09 (Muajir: "kuota per region"): province, or '-' for unknown.
    prov: typeof s.prov === 'string' && s.prov.length < 40 ? s.prov : undefined,
    pulau: typeof s.pulau === 'string' && s.pulau.length < 40 ? s.pulau : undefined,
    // 2026-12-09 (Muajir chose "both, with a switch"): count regions by Domisili instead of Provinsi asal.
    wil: s.wil === 'dom' ? 'dom' : undefined,
    // 2026-12-09 (Muajir: "ga semua kandidat punya video ... filter yang ada foto lain, yang ada video"):
    // comma list of video / foto / sosmed.
    ada: typeof s.ada === 'string' && s.ada ? s.ada : undefined,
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
  return <Admin token={token} onLogout={() => { fetch('/api/logout', { method: 'POST' }).catch(() => {}); try { for (const k of Object.keys(localStorage)) if (k === TOKEN_KEY || k.startsWith(CACHE_PREFIX)) localStorage.removeItem(k) } catch {} setToken(null) }} />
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
    setError('')
    // 2026-12-09 (Muajir: "make loading feel instant"): open on the last batch without asking the
    // server first, and paint the last copy of this list at once while a fresh one loads.
    if (!search.source) { const last = localStorage.getItem(LAST_SOURCE); if (last) { set({ source: last }); return } }
    const q = new URLSearchParams()
    if (search.source) q.set('source', search.source)
    if (search.taste) q.set('taste', search.taste)
    const key = `${CACHE_PREFIX}${q}`
    try {
      const cached = localStorage.getItem(key)
      if (!cached) setLoading(true)
      else { const d = JSON.parse(cached) as Casting; setData(d); setViews(d.views ?? []); setTags(new Map(Object.entries(d.tags ?? {}).map(([k, v]) => [Number(k), v]))) }
    } catch {}
    fetch('/api/casting' + (q.size ? `?${q}` : ''), { headers: { 'x-rater-token': token } })
      .then(async (r) => {
        if (r.status === 401) return onLogout()
        const text = await r.text()
        const d = JSON.parse(text) as Casting
        if (!live) return
        // No source picked yet: open on the newest batch.
        if (!search.source && d.sources.length) return set({ source: d.sources[0].source })
        if (search.source && !d.sources.some((s) => s.source === search.source)) { localStorage.removeItem(LAST_SOURCE) }
        else if (search.source) localStorage.setItem(LAST_SOURCE, search.source)
        try {
          for (const k of Object.keys(localStorage)) if (k.startsWith(CACHE_PREFIX) && k !== key) localStorage.removeItem(k)
          localStorage.setItem(key, text)
        } catch {}
        setData(d)
        setViews(d.views ?? [])
        setTags(new Map(Object.entries(d.tags ?? {}).map(([k, v]) => [Number(k), v])))
      })
      .catch(() => live && setError('Gagal memuat. Coba muat ulang halaman.'))
      .finally(() => live && setLoading(false))
    return () => { live = false }
  }, [search.source, search.taste, token, reload]) // eslint-disable-line react-hooks/exhaustive-deps

  const img = (id: number, n?: number) => `/img/${id}${n == null ? '' : `/${n}`}?t=${encodeURIComponent(token)}`
  const dom = search.wil === 'dom'
  const regionOf = (f: Face) => (dom ? f.dprov : f.prov) || null
  const faces = useMemo(() => (data?.faces ?? []).filter((f) => (search.g === 'all' || f.gender === search.g)
    && (!search.tag || (search.tag === '-' ? !tags.get(f.id)?.length : tags.get(f.id)?.includes(search.tag)))
    && (!search.day || f.day === search.day)
    && (!search.prov || (search.prov === '-' ? !regionOf(f) : regionOf(f) === search.prov))
    && (!search.pulau || islandOf(regionOf(f)) === search.pulau)
    && (!search.ada || search.ada.split(',').every((k) => HAS[k]?.(f) ?? true))
    && (!(search.umin || search.umax) || (f.age != null && f.age >= (search.umin ?? 0) && f.age <= (search.umax ?? 999)))
    && (!search.q || fuzzy(search.q, `${f.id} ${f.name ?? ''} ${f.nick ?? ''} ${f.ig ?? ''} ${f.tt ?? ''} ${f.kota ?? ''} ${f.prov ?? ''}`))), [data, search.g, search.tag, search.q, search.umin, search.umax, search.day, search.prov, search.pulau, search.ada, dom, tags])
  const noAge = useMemo(() => (data?.faces ?? []).filter((f) => (search.g === 'all' || f.gender === search.g) && f.age == null).length, [data, search.g])
  const hasCount = useMemo(() => Object.fromEntries(Object.entries(HAS).map(([k, fn]) => [k, (data?.faces ?? []).filter((f) => (search.g === 'all' || f.gender === search.g) && fn(f)).length])), [data, search.g])
  const adaOn = (k: string) => (search.ada ?? '').split(',').includes(k)
  const toggleAda = (k: string) => { const cur = (search.ada ?? '').split(',').filter(Boolean); const nx = cur.includes(k) ? cur.filter((x) => x !== k) : [...cur, k]; set({ ada: nx.join(',') || undefined }) }
  // Sign-ups per day (this gender), newest first.
  // 2026-12-09 (Muajir: "tanggal 8 131 orang tapi kosong"): the Video filter was on and nobody that
  // day had one. Counts now follow the "Yang punya" and age filters, so the number matches the list.
  const days = useMemo(() => {
    const c = new Map<string, number>(), all = new Set<string>()
    for (const f of data?.faces ?? []) {
      if (!f.day || !(search.g === 'all' || f.gender === search.g)) continue
      all.add(f.day)
      if (search.ada && !search.ada.split(',').every((k) => HAS[k]?.(f) ?? true)) continue
      if ((search.umin || search.umax) && !(f.age != null && f.age >= (search.umin ?? 0) && f.age <= (search.umax ?? 999))) continue
      c.set(f.day, (c.get(f.day) ?? 0) + 1)
    }
    return [...all].map((d) => [d, c.get(d) ?? 0] as [string, number]).sort((a, b) => b[0].localeCompare(a[0]))
  }, [data, search.g, search.ada, search.umin, search.umax])
  // People per province (this gender), most first; '-' = could not tell from the form.
  const provs = useMemo(() => {
    const c = new Map<string, number>()
    for (const f of data?.faces ?? []) if (search.g === 'all' || f.gender === search.g) c.set(regionOf(f) || '-', (c.get(regionOf(f) || '-') ?? 0) + 1)
    return [...c].sort((a, b) => (a[0] === '-' ? 1 : b[0] === '-' ? -1 : b[1] - a[1]))
  }, [data, search.g, dom])
  // 2026-12-09 (Muajir: "yang dipanggil, shortlist etc berapa di regional tertentu"): decisions per province
  // for this source and gender (other filters ignored, so quotas read the same whatever the list shows).
  const [recap, setRecap] = useState<'' | 'prov' | 'pulau'>('')
  // Columns: decisions…, then (undecided only) Lolos and Tersaring at the current cutoff, then Total.
  const recapRows = useMemo(() => {
    const m = new Map<string, number[]>(), D = DECISIONS.length
    for (const f of data?.faces ?? []) {
      if (!(search.g === 'all' || f.gender === search.g)) continue
      const k = recap === 'pulau' ? islandOf(regionOf(f)) : regionOf(f) || '-', row = m.get(k) ?? Array(D + 3).fill(0)
      const d = decisionOf(tags.get(f.id))
      if (d) row[DECISIONS.indexOf(d)]++; else if (f.skor != null && f.skor >= cut) row[D]++; else row[D + 1]++
      row[D + 2]++; m.set(k, row)
    }
    return [...m].sort((a, b) => (a[0] === '-' ? 1 : b[0] === '-' ? -1 : (b[1][0] + b[1][1]) - (a[1][0] + a[1][1]) || b[1][D + 2] - a[1][D + 2]))
  }, [data, search.g, tags, recap, cut, dom])
  // What is narrowing the list right now (besides gender and day), for the empty-list hint.
  const narrowing = [search.ada && `Yang punya: ${search.ada.split(',').map((k) => HAS_LABEL.find(([x]) => x === k)?.[1] ?? k).join(', ')}`,
    (search.umin || search.umax) && 'Umur', search.pulau && `Pulau ${search.pulau}`, search.q && `Cari "${search.q}"`, search.tag && 'Tag'].filter(Boolean) as string[]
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
  // 2026-12-11 (Muajir: "masa harus klik ... dulu", make it simple): the next step's buttons sit right on each tile,
  // so calling and recording the VC result needs no viewer. Open lists → Panggil casting; Panggil casting → VC result.
  const quick = (f: Face): [string, () => void][] | undefined =>
    tabD === CALL ? VC.map((d, k) => [k ? '✕ Tidak' : '✓ Lolos', () => decide([f.id], d)] as [string, () => void])
      : !tabD || tabD === 'Shortlist' ? [[CALL, () => decide([f.id], CALL)]] : undefined
  const tabList = search.tab === 'lolos' ? kept : search.tab === 'tersaring' ? dropped : tabD ? byDecision.get(tabD) ?? [] : active
  const shown = useMemo(() => (build ? faces : search.urut === 'atas' ? tabList
    : [...tabList].sort((a, b) => (a.skor ?? 999) - (b.skor ?? 999))), [build, faces, tabList, search.urut])
  const current = data?.tastes?.find((t) => t.key === data.taste)
  // 2026-12-09 (Muajir: "daripada ajarin 1x klik etc, better ada tombol pas hover"): Suka / Tidak
  // buttons on the photo; pressing the chosen one again clears it.
  const markAs = (f: Face, v: 'suka' | 'tidak') => setMarks((m) => {
    const n = new Map(m)
    if (m.get(f.id) === v) n.delete(f.id); else n.set(f.id, v)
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
  const rows = (): ExportRow[] => faces.map((f) => ({ f, status: decisionOf(tags.get(f.id)) ? decisionLabel(decisionOf(tags.get(f.id))!) : f.skor == null ? 'Belum ada skor' : f.skor >= cut ? 'Di atas batas' : 'Di bawah batas', tags: tags.get(f.id) ?? [] }))
  async function downloadExcel() {
    const { default: writeXlsxFile } = await import('write-excel-file/browser')
    const bold = (v: string) => ({ value: v, fontWeight: 'bold' as const })
    const people = [EXPORT_HEAD.map(bold), ...rows().map(exportCells)]
    const sheets = [{ data: people, sheet: 'Pelamar', stickyRowsCount: 1, columns: [12, 28, 14, 30, 30, 10, 8, 6, 22, 20, 24, 7, 14, 28].map((width) => ({ width })) }]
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
    // 2026-12-09 (Muajir: "kuota per region", "summary per provinsi ... berapa yang lolos", "per island"):
    // decisions per province and per island, plus undecided Lolos / Tersaring at the current cutoff.
    const regionSheet = (name: string, keyOf: (f: Face) => string) => {
      const keys = [...new Set(all.map(keyOf))].sort((a, b) => (a === 'Tidak diketahui' ? 1 : b === 'Tidak diketahui' ? -1 : a.localeCompare(b)))
      const rows = keys.map((k) => {
        const inK = all.filter((f) => keyOf(f) === k), open = inK.filter((f) => !decisionOf(tags.get(f.id)))
        return [k, ...DECISIONS.map((d) => inK.filter((f) => decisionOf(tags.get(f.id)) === d).length),
          open.filter((f) => f.skor != null && f.skor >= cut).length, open.filter((f) => f.skor == null || f.skor < cut).length, inK.length]
      })
      sheets.push({ data: [[name, ...DECISIONS.map(decisionLabel), `Di atas batas (${cut})`, 'Di bawah batas', 'Total'].map(bold), ...rows], sheet: `Per ${name.toLowerCase()}`, stickyRowsCount: 1, columns: [26, 12, 16, 10, 12, 14, 12, 10].map((width) => ({ width })) })
    }
    regionSheet(dom ? 'Provinsi domisili' : 'Provinsi', (f) => regionOf(f) || 'Tidak diketahui')
    regionSheet(dom ? 'Pulau domisili' : 'Pulau', (f) => { const i = islandOf(regionOf(f)); return i === '-' ? 'Tidak diketahui' : i })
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
      {/* 2026-12-11 (Muajir: "when the data in the page is loading, there should be some small indicator") */}
      {loading && <div className="loadbar" role="progressbar" aria-label="Memuat data" />}
      <header className="top">
        <div className="brand"><span>Casting</span>{loading && <span className="loadnote">Memuat data…</span>}</div>
        <button className="ghost" onClick={onLogout}>Keluar</button>
      </header>

      <div className="layout">
        <aside className="side">
          <Views views={views} onLoad={(q) => { try { navigate({ search: JSON.parse(q), replace: true }) } catch {} }}
            onSave={(name) => saveView(name, false)} onRemove={(name) => saveView(name, true)} />
          <section className="panel">
            <label className="lab">Sumber pelamar</label>
            <Pick label="Sumber pelamar" value={search.source ?? ''} onChange={(v) => set({ source: v || undefined, cut: 0 })}
              options={(data?.sources ?? []).map((s) => ({ value: s.source, label: `${sourceName(s.source)} · ${s.n + (s.source === search.source ? data?.unreadable?.length ?? 0 : 0)}` }))} />
            <label className="lab">Taste</label>
            <Pick label="Taste" value={search.taste ?? ''} onChange={(v) => set({ taste: v || undefined })}
              options={[{ value: '', label: 'Tim (semua penilai)' }]}
              groups={[
                { label: 'Dari contoh foto', options: (data?.tastes ?? []).filter((t) => t.kind === 'foto').map((t) => ({ value: t.key, label: `${t.name} · ${t.n} foto` })) },
                { label: 'Taste penilai', options: (data?.tastes ?? []).filter((t) => t.kind === 'rater').map((t) => ({ value: t.key, label: `${t.name} · ${t.n} pilihan` })) },
              ]} />
            <div className="presets taste-actions">
              {!build && <button className="chip" onClick={() => { setBuild(true); setMarks(new Map()) }}>+ Buat taste dari foto</button>}
              {current?.kind === 'foto' && !build && <button className="chip" onClick={deleteTaste}>Hapus taste ini</button>}
            </div>
            {search.taste && data && data.taste !== search.taste && !loading && <p className="muted small">Taste ini belum cukup pilihan, jadi pakai taste tim.</p>}
            <label className="lab">Gender</label>
            <Seg label="Gender" value={search.g} onChange={(g) => set({ g })} options={[{ value: 'm', label: GENDER.m }, { value: 'f', label: GENDER.f }, { value: 'all', label: 'Semua' }]} />
            {days.length > 0 && <>
              {provs.length > 1 && <>
                <label className="lab">Provinsi</label>
                <Seg label="Hitung provinsi dari" value={dom ? 'dom' : 'asal'} onChange={(v) => set({ wil: v === 'dom' ? 'dom' : undefined, prov: undefined, pulau: undefined })}
                  options={[{ value: 'asal', label: 'Asal' }, { value: 'dom', label: 'Domisili' }]} />
                <div style={{ height: 8 }} />
                <Pick label={dom ? 'Provinsi domisili' : 'Provinsi asal'} value={search.prov ?? ''} onChange={(v) => set({ prov: v || undefined })}
                  options={[{ value: '', label: 'Semua provinsi' }, ...provs.map(([p, n]) => ({ value: p, label: `${p === '-' ? 'Tidak diketahui' : p} · ${n}` }))]} />
                {search.pulau && <div className="presets" style={{ marginTop: 8 }}><button className="chip" aria-pressed onClick={() => set({ pulau: undefined })}>Pulau {search.pulau} ✕</button></div>}
              </>}
              <label className="lab">Tanggal daftar</label>
              <div className="viewrow">
                <Pick label="Tanggal daftar" value={search.day ?? ''} onChange={(v) => set({ day: v || undefined })}
                  options={[{ value: '', label: 'Semua tanggal' }, ...days.map(([d, n]) => ({ value: d, label: `${dayName(d)} · ${n} orang` }))]} />
                {search.day && <button className="chip" onClick={() => { const i = days.findIndex(([d]) => d === search.day); if (i < days.length - 1) set({ day: days[i + 1][0] }) }}>‹</button>}
                {search.day && <button className="chip" onClick={() => { const i = days.findIndex(([d]) => d === search.day); if (i > 0) set({ day: days[i - 1][0] }) }}>›</button>}
              </div>
            </>}
            <label className="lab">Yang punya</label>
            <div className="presets adarow">
              {HAS_LABEL.map(([k, l]) => <button key={k} className="chip" aria-pressed={adaOn(k)} onClick={() => toggleAda(k)}>{adaOn(k) ? '✓ ' : ''}{l} · {hasCount[k] ?? 0}</button>)}
            </div>
            <div className="labrow"><label className="lab">Umur</label><span className="val">{ageLabel(search.umin, search.umax)}</span></div>
            {/* 2026-12-09 (Muajir: "umur kalau bisa ada pre selected nya"): ready-made bands, then fine-tune on the slider. */}
            <div className="presets agepre">
              {AGE_PRESETS.map(([l, lo, hi]) => (
                <button key={l} className="chip" aria-pressed={(search.umin ?? 0) === (lo ?? 0) && (search.umax ?? 0) === (hi ?? 0)} onClick={() => set({ umin: lo, umax: hi })}>{l}</button>
              ))}
            </div>
            <Range min={AGE_MIN} max={AGE_MAX} labels={['Umur dari', 'Umur sampai']} value={[search.umin ?? AGE_MIN, search.umax ?? AGE_MAX]}
              onChange={(v) => { const [lo, hi] = v as [number, number]; set({ umin: lo > AGE_MIN ? lo : undefined, umax: hi < AGE_MAX ? hi : undefined }) }} />
            {(search.umin || search.umax) && noAge > 0 && <p className="muted small">{noAge} orang tanpa umur di form tidak ditampilkan.</p>}
            <label className="lab">Tag</label>
            <Pick label="Tag" value={search.tag ?? ''} onChange={(v) => set({ tag: v || undefined })}
              options={[{ value: '', label: 'Semua orang' }, ...tagCounts.map(([t, c]) => ({ value: t, label: `${t} · ${c}` })), { value: '-', label: 'Belum ditandai' }]} />
          </section>

          <section className="panel">
            <div className="cutrow">
              <div><label className="lab">Batas skor</label><div className="big">{cut}</div></div>
              <div className="pct">{scored.length ? Math.round((100 * dropped.length) / scored.length) : 0}%<span>di bawah batas</span></div>
            </div>
            <Histogram faces={scored} cut={cut} onCut={setCut} />
            <Range min={0} max={100} labels={['Batas skor']} value={cut} onChange={(v) => setCut(v as number)} />
            <div className="presets">
              <span className="muted">Saring terbawah</span>
              {[10, 25, 50].map((p) => <button key={p} className="chip" onClick={() => setCut(cutForBottom(p))}>{p}%</button>)}
              <button className="chip" onClick={() => setCut(0)}>Reset</button>
            </div>
            <div className="stats">
              <div><b className="good">{kept.length}</b><span>Di atas batas</span></div>
              <div><b className="bad">{dropped.length}</b><span>Di bawah batas</span></div>
              <div><b>{active.length}</b><span>Total</span></div>
            </div>
            {/* 2026-12-10 (Siska: "total peserta tidak terupdate"): the list refreshes once a morning. */}
            {data?.updated && <p className="muted small">Data terakhir diperbarui {new Date(data.updated).toLocaleString('id-ID', { weekday: 'long', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: 'Asia/Jakarta' })} WIB{search.source?.startsWith('sctv') ? ' · otomatis tiap pagi 06.47' : ''}</p>}
            {active.length > scored.length && <p className="muted small">{active.length - scored.length} belum ada skor.</p>}
            {nDecided > 0 && !(search.tag && DECISIONS.includes(search.tag)) && <p className="muted small">{nDecided} sudah diputuskan (tidak dihitung di sini).</p>}
            <button className="primary wide report" disabled={!data?.faces.length} onClick={downloadReport}>Unduh laporan keputusan</button>
            <button className="primary wide secondary" disabled={!faces.length} onClick={downloadExcel}>Unduh Excel ({faces.length} orang + status)</button>
            <div className="presets dl">
              <span className="muted">Atau</span>
              <button className="chip" disabled={!faces.length} onClick={downloadCsv}>CSV semua</button>
              <button className="chip" disabled={!kept.length} onClick={download}>CSV {kept.length} di atas batas</button>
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
              {/* 2026-12-09 (Muajir: "mana tombol simpan taste"): counts, name and Simpan sit above the photos, not at the bottom of the side panel. */}
              {build && <Builder marks={marks} onSave={saveTaste} onCancel={() => { setBuild(false); setMarks(new Map()) }} />}
              {n > 0 && !build && (
                <section className="contrast">
                  <Strip title="Paling atas" tone="good" faces={scored.slice(0, n)} img={img} onOpen={setOpen} />
                  <Strip title="Paling bawah" tone="bad" faces={scored.slice(-n).reverse()} img={img} onOpen={setOpen} />
                </section>
              )}
              {/* 2026-12-11 (Muajir: "pipeline visualizations as summary"): where everyone is right now, click a stage = its tab. */}
              {!build && (
                <nav className="pipe" aria-label="Alur casting">
                  {([['semua', 'Belum diputuskan', active.length], ['shortlist', 'Shortlist', byDecision.get('Shortlist')?.length ?? 0], ['panggil', 'Panggil casting', byDecision.get(CALL)?.length ?? 0], ['lolos-vc', 'Lolos VC', byDecision.get(VC[0])?.length ?? 0]] as const).map(([t, l, c], k) => (
                    <Fragment key={t}>{k > 0 && <span className="arr">→</span>}<button aria-current={search.tab === t ? 'true' : undefined} onClick={() => set({ tab: t })}><b>{c}</b>{l}</button></Fragment>
                  ))}
                  <span className="side">
                    {([['gagal-vc', 'Tidak lolos VC', byDecision.get(VC[1])?.length ?? 0], ['ragu', 'Ragu', byDecision.get('Ragu')?.length ?? 0], ['dibuang', 'Dibuang', byDecision.get(REJECT)?.length ?? 0]] as const).map(([t, l, c]) => (
                      <button key={t} aria-current={search.tab === t ? 'true' : undefined} onClick={() => set({ tab: t })}><b>{c}</b>{l}</button>
                    ))}
                  </span>
                </nav>
              )}
              {!build && <input className="search" type="search" placeholder="Cari nama, panggilan, IG/TikTok atau nomor…" defaultValue={search.q ?? ''}
                onChange={(e) => set({ q: e.target.value.trim() || undefined })} />}
              {!build && <TabBar label="Daftar" value={search.tab} onChange={(t) => set({ tab: t })}
                // 2026-12-16 (Siska read "Tersaring" as "passed the filter"): cutoff tabs say Di atas / Di bawah batas.
                tabs={[['lolos', `Di atas batas · ${kept.length}`], ['tersaring', `Di bawah batas · ${dropped.length}`], ['semua', `Belum diputuskan · ${active.length}`], ...DTABS.map(([k, d]) => [k, `${decisionLabel(d)} · ${byDecision.get(d)?.length ?? 0}`] as const), ...(unread.length ? [['tidak-terbaca', `Foto tidak terbaca · ${unread.length}`] as const] : [])] as readonly (readonly [Search['tab'], string])[]} />}
              {search.tab === 'tidak-terbaca' && !build ? (
                <Unread list={unread} onDownload={() => save(unreadableCsv(unread), `foto-tidak-terbaca-${search.source ?? 'semua'}${g}.csv`)} />
              ) : (
              <>
              {!build && (
                <>
                <div className="sortrow">
                  <button className="chip" aria-pressed={recap === 'prov'} onClick={() => setRecap((r) => (r === 'prov' ? '' : 'prov'))}>Rekap per provinsi</button>
                  <button className="chip" aria-pressed={recap === 'pulau'} onClick={() => setRecap((r) => (r === 'pulau' ? '' : 'pulau'))}>Rekap per pulau</button>
                  <button className="chip" onClick={() => set({ urut: search.urut === 'atas' ? 'bawah' : 'atas' })}>Urut: {search.urut === 'atas' ? 'skor tertinggi dulu' : 'skor terendah dulu'} ⇅</button>
                  <span className="muted small">{tabD ? '↺ mengembalikan ke daftar' : '✕ buang · buka foto untuk Foto → Video → Instagram · centang untuk banyak sekaligus'}</span>
                </div>
                {recap && (
                  <div className="recap">
                    <table className="list">
                      <thead><tr><th>{recap === 'pulau' ? 'Pulau' : 'Provinsi'}</th>{DECISIONS.map((d) => <th key={d}>{decisionLabel(d)}</th>)}<th title="Belum diputuskan, skor di atas batas">Di atas batas</th><th title="Belum diputuskan, skor di bawah batas">Di bawah batas</th><th>Total</th></tr></thead>
                      <tbody>
                        {recapRows.map(([p, r]) => (
                          <tr key={p} aria-selected={recap === 'pulau' ? search.pulau === p : search.prov === p}
                            onClick={() => recap === 'pulau' ? set({ pulau: search.pulau === p ? undefined : p, prov: undefined }) : set({ prov: search.prov === p ? undefined : p, pulau: undefined })}>
                            <td>{p === '-' ? 'Tidak diketahui' : p}</td>{r.map((n, k) => <td key={k} className={n ? '' : 'zero'}>{n}</td>)}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                </>
              )}
              {!build && picked.size > 0 && (
                <div className="selbar">
                  <b>{picked.size} dipilih</b>
                  {tabD
                    ? <>
                      {tabD === CALL && VC.map((d) => <button key={d} className="chip" onClick={() => decide([...picked], d)}>{d}</button>)}
                      <button className="go keep" onClick={() => decide([...picked], undoOf(tabD))}>↺ Kembalikan {picked.size} orang</button>
                    </>
                    : <>
                      {FIRST.map((d) => <button key={d} className="chip" onClick={() => decide([...picked], d)}>{d}</button>)}
                      <button className="go" onClick={() => decide([...picked], REJECT)}>✕ Buang {picked.size} orang</button>
                    </>}
                  <button className="ghost" onClick={() => setPicked(new Set(shown.map((f) => f.id)))}>Pilih semua ({shown.length})</button>
                  <button className="ghost" onClick={() => setPicked(new Set())}>Batal pilih</button>
                </div>
              )}
              <div className={`grid${loading ? ' dim' : ''}${picked.size ? ' picking' : ''}`}>
                {shown.map((f) => (
                  <Tile key={f.id} f={f} tags={tags.get(f.id)} img={img} out={f.skor == null || f.skor < cut} onOpen={setOpen} onMark={build ? (v) => markAs(f, v) : undefined} showOut={search.tab === 'semua' && !build} mark={build ? marks.get(f.id) : undefined}
                    binned={!!tabD} picked={picked.has(f.id)}
                    actions={build ? undefined : quick(f)}
                    onReject={build ? undefined : () => decide([f.id], tabD ? undoOf(tabD) : REJECT)}
                    onPick={build ? undefined : () => setPicked((s) => { const n = new Set(s); if (n.has(f.id)) n.delete(f.id); else n.add(f.id); return n })} />
                ))}
                {!shown.length && (
                  <div className="empty">
                    <p>Tidak ada pelamar di sini.</p>
                    {narrowing.length > 0 && !loading && <>
                      <p className="muted small">Disaring oleh {narrowing.join(' · ')}.</p>
                      <button className="chip" onClick={() => set({ ada: undefined, umin: undefined, umax: undefined, q: undefined, tag: undefined, pulau: undefined })}>Hapus filter ini</button>
                    </>}
                  </div>
                )}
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

function Tile({ f, tags, img, out, showOut, onOpen, mark, onMark, binned, picked, onReject, onPick, actions }: { actions?: [string, () => void][]; f: Face; tags?: string[]; img: ImgFn; out: boolean; showOut: boolean; onOpen: (f: Face) => void; mark?: 'suka' | 'tidak'; onMark?: (v: 'suka' | 'tidak') => void; binned?: boolean; picked?: boolean; onReject?: () => void; onPick?: () => void }) {
  return (
    <div className={`tile${showOut && out ? ' out' : ''}${mark ? ` mark-${mark}` : ''}${picked ? ' picked' : ''}${onPick ? ' can-pick' : ''}${f.ig && f.tt ? ' soc2' : f.ig || f.tt ? ' soc1' : ''}${actions?.length ? ' acts' : ''}`}>
    <button className="open" onClick={() => onOpen(f)}>
      <img src={img(f.id)} alt="" loading="lazy" onError={(e) => { e.currentTarget.style.visibility = 'hidden' }} />
      {f.unread && <span className="unreadbadge" title={reasonName(f.unread)}>Foto tidak terbaca</span>}
      {igFlag(f) && <span className="igbadge" style={f.unread ? { top: 58 } : undefined} title="Wajah di Instagram tidak mirip foto form">Cek IG</span>}
      {mark && <span className="badge">{mark === 'suka' ? 'Suka' : 'Tidak'}</span>}
      {!mark && !!tags?.length && <span className="tagbadge" title={tags.join(', ')}>{tags[0]}{tags.length > 1 ? ` +${tags.length - 1}` : ''}</span>}
      <div className="meta">
        <b className={out ? 'bad' : 'good'}>{f.skor == null ? '–' : Math.round(f.skor)}</b>
        <span>#{f.id}</span>
      </div>
      {(displayName(f) || f.ig || f.tt) && <div className="name" title={displayName(f) ?? undefined}>{displayName(f) ?? '\u00a0'}</div>}
      {(f.kota || f.prov) && <div className="place" title={[f.kota, f.prov].filter(Boolean).join(', ')}>{f.kota || f.prov}</div>}
    </button>
    {(f.ig || f.tt) && <Socials f={f} />}
    {onMark && (
      <span className="markbtns">
        <button className="suka" aria-pressed={mark === 'suka'} onClick={() => onMark('suka')}>Suka</button>
        <button className="tidak" aria-pressed={mark === 'tidak'} onClick={() => onMark('tidak')}>Tidak</button>
      </span>
    )}
    {!!actions?.length && <span className="tacts">{actions.map(([l, fn]) => <button key={l} onClick={fn}>{l}</button>)}</span>}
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
  // 2026-12-09 (Muajir: "Foto → Video → IG ... we should optimize the UI / UX around this flow"):
  // the viewer walks one person through the team's own order. Bad photo = Buang; good = Lanjut to the
  // intro video; good video = Lanjut to Instagram to confirm, then the final decision.
  const [step, setStep] = useState(0)
  // 2026-12-11 (Muajir: "Foto video instagram vc"): a 4th step, VC: contact + the VC result.
  // Called people were already screened: open them straight on VC.
  useEffect(() => { setN(-1); const d = decisionOf(tags); setStep(d === CALL || (d && VC.includes(d)) ? 3 : 0) }, [face]) // eslint-disable-line react-hooks/exhaustive-deps
  // Form answers (age, height, city, experience...) for the detail card.
  // 2026-12-09 (Muajir: "the height change because new data loaded"): answers are cached and the
  // neighbours are fetched ahead, and the card keeps its size while one loads.
  const [details, setDetails] = useState<[string, string][] | null>(DETAILS.get(face.id) ?? null)
  const i = list.indexOf(face)
  useEffect(() => {
    let live = true
    const load = (f: Face) => {
      if (DETAILS.has(f.id)) return Promise.resolve(DETAILS.get(f.id)!)
      return fetch(`/api/casting/detail?source=${encodeURIComponent(f.source)}&id=${f.id}`, { headers: { 'x-rater-token': token } })
        .then((r) => (r.ok ? (r.json() as Promise<{ details?: [string, string][] }>) : { details: [] }))
        .then((d: { details?: [string, string][] }) => { DETAILS.set(f.id, d.details ?? []); return d.details ?? [] }, () => [] as [string, string][])
    }
    setDetails(DETAILS.get(face.id) ?? null)
    load(face).then((d) => { if (live) setDetails(d) })
    for (const nb of [list[i + 1], list[i + 2], list[i - 1]]) if (nb) { load(nb); new Image().src = img(nb.id) }
    return () => { live = false }
  }, [face, token]) // eslint-disable-line react-hooks/exhaustive-deps
  // Contact (phone, WhatsApp, email): behind the casting password, see server.ts. Cached and fetched
  // ahead for the neighbours, and the row keeps its height while loading (Muajir: "layout shift").
  const [contact, setContact] = useState<Contact | 'pass' | null>(CONTACTS.get(face.id) ?? null)
  useEffect(() => {
    let live = true
    const loadC = (f: Face): Promise<Contact | 'pass'> => {
      if (CONTACTS.has(f.id)) return Promise.resolve(CONTACTS.get(f.id)!)
      return fetch(`/api/casting/contact?source=${encodeURIComponent(f.source)}&id=${f.id}`, { headers: { 'x-rater-token': token } })
        .then(async (r) => {
          if (r.status === 401) return 'pass' as const
          const d = (await r.json()) as { contact?: Contact | null }
          const c = d.contact ?? { phone: null, wa: null, email: null }
          CONTACTS.set(f.id, c); return c
        }, () => ({ phone: null, wa: null, email: null }))
    }
    setContact(CONTACTS.get(face.id) ?? null)
    loadC(face).then((c) => { if (live) setContact(c) })
    for (const nb of [list[i + 1], list[i + 2], list[i - 1]]) if (nb) loadC(nb)
    return () => { live = false }
  }, [face, token]) // eslint-disable-line react-hooks/exhaustive-deps
  const go = useCallback((d: number) => { const j = i + d; if (j >= 0 && j < list.length) onMove(list[j]) }, [i, list, onMove])
  // Decide (tapping the current decision again clears it) and go straight to the next person.
  const dec = decisionOf(tags)
  const decideNext = useCallback((d: string | null) => { const next = list[i + 1] ?? list[i - 1]; onDecide(face, d); if (next && next !== face) onMove(next); else onClose() }, [i, list, face, onDecide, onMove, onClose])
  // Panggil casting on step 3 doesn't jump to the next applicant: it goes on to step 4 (VC) for the same person.
  const pick = useCallback((d: string) => { if (dec === d) decideNext(undoOf(d)); else if (d === CALL && step === 2) { onDecide(face, CALL); setStep(3) } else decideNext(d) }, [dec, step, face, onDecide, decideNext])
  const drop = useCallback(() => decideNext(dec === REJECT ? null : REJECT), [decideNext, dec])
  const next = useCallback(() => setStep((s) => Math.min(2, s + 1)), [])
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return
      if (e.key === 'Escape') onClose()
      if (e.key === 'ArrowLeft') go(-1)
      if (e.key === 'ArrowRight') go(1)
      if (e.key === 'x' || e.key === 'X') drop()
      if (e.key === 'Enter' && step < 2) { e.preventDefault(); next() }
      const ch = step === 3 ? VC : FIRST
      if (step >= 2 && e.key >= '1' && e.key <= String(ch.length)) pick(ch[Number(e.key) - 1])
    }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [go, onClose, drop, next, step, pick])
  const embed = face.video?.replace(/\/view.*$/, '/preview')
  const row = formRow(face)
  const out = face.skor == null || face.skor < cut
  return (
    <Dialog open onOpenChange={(o) => { if (!o) onClose() }}>
      <DialogBackdrop className="viewer-bg" />
      <DialogContent className="sheet">
        <DialogTitle className="sr-only">{displayName(face) ?? `#${face.id}`}</DialogTitle>
        <button className="x ghost" onClick={onClose} aria-label="Tutup">✕</button>
        <ol className="steps">
          {['Foto', 'Video', 'Instagram', 'VC'].map((l, k) => (
            <li key={l}><button aria-current={step === k ? 'step' : undefined} data-done={k < step ? '' : undefined} onClick={() => setStep(k)}><span>{k + 1}</span>{l}</button></li>
          ))}
        </ol>
        {step === 0 && <>
          <img className="photo" src={img(face.id, n < 0 ? undefined : n)} alt="" />
          {face.n_photos > 0 && (
            <div className="thumbs">
              {[-1, ...Array.from({ length: face.n_photos }, (_, k) => k)].map((k) => (
                <button key={k} aria-pressed={k === n} onClick={() => setN(k)}><img src={img(face.id, k < 0 ? undefined : k)} alt="" /></button>
              ))}
            </div>
          )}
        </>}
        {step === 1 && (embed
          ? <div className="vwrap">
              {face.vkind && face.vkind !== 'video' && <p className="vnote">Bukan video: yang diunggah di kolom video adalah {KIND_LABEL[face.vkind] ?? face.vkind}.</p>}
              <iframe key={embed} className="video" src={embed} allow="autoplay; fullscreen" title="Video perkenalan" />
            </div>
          : <div className="empty-step">Tidak ada video perkenalan di form.</div>)}
        {step === 2 && face.igc?.[0] === 'ok' ? (
          <div className="ig-check">
            <div className="ig-form">
              <img src={img(face.id)} alt="" />
              <small>Foto form</small>
              <p className={`ig-verdict ${igFlag(face) ? 'warn' : 'ok'}`}>{igFlag(face) ? 'Wajah di Instagram tidak mirip foto form. Cek dulu.' : 'Wajah di Instagram mirip foto form.'}</p>
              {face.ig && <a className="bigbtn ghostbtn" href={igUrl(face.ig)} target="_blank" rel="noopener noreferrer">Buka {handleLabel(face.ig)} ↗</a>}
              {face.tt && <a className="bigbtn ghostbtn" href={ttUrl(face.tt)} target="_blank" rel="noopener noreferrer">Buka TikTok {handleLabel(face.tt)} ↗</a>}
            </div>
            <div className="ig-grid">
              {face.igc[2].map((v, k) => {
                const src = `/img/${face.id}/ig/${k}?t=${encodeURIComponent(token)}`
                return (
                  <a key={k} href={src} target="_blank" rel="noopener noreferrer" className={v == null ? 'none' : v >= IG_LOW ? 'same' : v >= 0.25 ? 'maybe' : 'diff'} title={v == null ? 'Tidak ada wajah' : v >= IG_LOW ? 'Mirip' : v >= 0.25 ? 'Ragu' : 'Beda'}>
                    <img src={src} alt="" loading="lazy" />
                  </a>
                )
              })}
            </div>
          </div>
        ) : step === 2 && (
          <div className="ig-step">
            <img src={img(face.id)} alt="" />
            <div>
              {face.ig ? <a className="bigbtn" href={igUrl(face.ig)} target="_blank" rel="noopener noreferrer">Buka Instagram {handleLabel(face.ig)} ↗</a> : <p className="muted">Tidak ada Instagram di form.</p>}
              {face.tt && <a className="bigbtn ghostbtn" href={ttUrl(face.tt)} target="_blank" rel="noopener noreferrer">Buka TikTok {handleLabel(face.tt)} ↗</a>}
              {face.igc && IG_STATUS[face.igc[0]] && <p className="muted small">{IG_STATUS[face.igc[0]]}.</p>}
              <p className="muted small">Cek akunnya, lalu pilih keputusan di bawah.</p>
            </div>
          </div>
        )}
        {step === 3 && (
          <div className="ig-step">
            <img src={img(face.id)} alt="" />
            <div>
              {contact && contact !== 'pass' && contact.wa ? <a className="bigbtn" href={`https://wa.me/${contact.wa}`} target="_blank" rel="noopener noreferrer">VC lewat WhatsApp ↗</a>
                : <p className="muted">{contact === 'pass' ? 'Keluar lalu masuk lagi untuk melihat kontak.' : contact ? 'Tidak ada WhatsApp di form.' : 'Memuat kontak…'}</p>}
              {contact && contact !== 'pass' && contact.phone && <a className="bigbtn ghostbtn" href={`tel:${contact.wa ? '+' + contact.wa : contact.phone}`}>Telepon {contact.phone}</a>}
              <p className="muted small">{dec === CALL || (dec && VC.includes(dec)) ? 'Setelah VC, pilih hasilnya di bawah.' : 'Belum di Panggil casting. Hasil VC tetap bisa langsung dipilih.'}</p>
            </div>
          </div>
        )}
        <div className="actions">
          <button className={`act rej${dec === REJECT ? ' on' : ''}`} onClick={drop}>{dec === REJECT ? '↺ Kembalikan' : '✕ Buang'}<kbd>X</kbd></button>
          {step < 2
            ? <button className="act go" onClick={next}>Lanjut: {step === 0 ? 'Video' : 'Instagram'} →<kbd>Enter</kbd></button>
            : (step === 3 ? VC : FIRST).map((d, k) => (
              <button key={d} className="act pickd" data-d={DCOLOR[d]} aria-pressed={dec === d} onClick={() => pick(d)}>{dec === d ? '✓ ' : ''}{d}<kbd>{k + 1}</kbd></button>
            ))}
        </div>
        <div className="info">
          <div className={`score ${out ? "bad" : "good"}`}><small>Skor</small>{face.skor == null ? "–" : Math.round(face.skor)}</div>
          <div>
            <div className="vname">{displayName(face) ?? 'Tanpa nama'}</div>
            {(face.ig || face.tt || face.video) && (
              <div className="socials">
                {face.ig && <a href={igUrl(face.ig)} target="_blank" rel="noopener noreferrer">Instagram {handleLabel(face.ig)}</a>}
                {face.tt && <a href={ttUrl(face.tt)} target="_blank" rel="noopener noreferrer">TikTok {handleLabel(face.tt)}</a>}
                {face.video && <a href={face.video} target="_blank" rel="noopener noreferrer">{isVideo(face) ? 'Video perkenalan' : `File di kolom video (${KIND_LABEL[face.vkind ?? ''] ?? 'bukan video'})`}</a>}
              </div>
            )}
            <div className="contact">
              {contact === 'pass' ? <span className="muted small">Keluar lalu masuk lagi untuk melihat kontak.</span>
                : contact && (contact.phone || contact.email) ? <>
                  {contact.wa && <a className="wa" href={`https://wa.me/${contact.wa}`} target="_blank" rel="noopener noreferrer">WhatsApp</a>}
                  {contact.phone && <a href={`tel:${contact.wa ? '+' + contact.wa : contact.phone}`}>{contact.phone}</a>}
                  {contact.email && <a href={`mailto:${contact.email}`}>{contact.email}</a>}
                </> : contact ? <span className="muted small">Tidak ada kontak di form.</span> : null}
            </div>
            <div className="tag">{out ? 'Di bawah batas' : 'Di atas batas'}</div>
            <div className="muted small">#{face.id}{row ? ` · baris ${row} di form` : ''} · {face.gender ? GENDER[face.gender] : '–'} · {sourceName(face.source)}</div>
            <dl className={`details${details ? '' : ' loading'}`}>
              {(details ? [...details, ...(contact && contact !== 'pass' && contact.addr ? [['Domisili', contact.addr]] : [])] : DETAIL_SKELETON).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{/^https?:\/\//.test(v) ? <a href={v} target="_blank" rel="noopener noreferrer">{v}</a> : v}</dd></div>)}
            </dl>
          </div>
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
      </DialogContent>
    </Dialog>
  )
}

const PHOTO_MIN = 10 // same as the worker: fewer examples than this is close to a coin flip

function Builder({ marks, onSave, onCancel }: { marks: Map<number, 'suka' | 'tidak'>; onSave: (name: string) => Promise<string>; onCancel: () => void }) {
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const suka = [...marks.values()].filter((v) => v === 'suka').length
  const tidak = marks.size - suka
  const ready = suka >= PHOTO_MIN && name.trim().length > 0
  async function save() {
    setBusy(true); setError('')
    setError(await onSave(name.trim()).catch(() => 'Gagal menyimpan. Coba lagi.'))
    setBusy(false)
  }
  return (
    <section className="builder">
      <p className="build-hint">Arahkan ke foto, lalu pilih <b className="good">Suka</b> atau <b className="bad">Tidak</b>. Minimal {PHOTO_MIN} Suka. Pilihan Tidak opsional, tapi membuat taste lebih tajam. Klik foto untuk lihat lebih besar.</p>
      <div className="build-bar">
        <span className="cnt"><b className={suka >= PHOTO_MIN ? 'good' : ''}>{suka}</b>/{PHOTO_MIN} Suka</span>
        <span className="cnt"><b className={tidak ? 'bad' : ''}>{tidak}</b> Tidak</span>
        <input placeholder="Nama taste, mis. Pemeran utama" value={name} onChange={(e) => setName(e.target.value)} maxLength={60} />
        <button className="primary" disabled={!ready || busy} onClick={save}>{busy ? 'Menyimpan…' : 'Simpan taste'}</button>
        <button className="ghost" onClick={onCancel}>Batal</button>
      </div>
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
        <Pick label="Tampilan tersimpan" value={pick} onChange={(n) => { setPick(n); const v = views.find((x) => x.name === n); if (v) onLoad(v.q) }}
          options={[{ value: '', label: views.length ? 'Pilih tampilan…' : 'Belum ada tampilan' }, ...views.map((v) => ({ value: v.name, label: v.name }))]} />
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

// Age slider bounds: the ends mean "no limit" (form answers run ~13 to 40+).
const AGE_MIN = 13, AGE_MAX = 40
const AGE_PRESETS: [string, number | undefined, number | undefined][] = [['Semua', undefined, undefined], ['≤ 17', undefined, 17], ['18–20', 18, 20], ['21–25', 21, 25], ['26–30', 26, 30], ['31+', 31, undefined]]
const ageLabel = (lo?: number, hi?: number) => (!lo && !hi ? 'Semua umur' : !lo ? `≤ ${hi}` : !hi ? `${lo}+` : lo === hi ? `${lo}` : `${lo}–${hi}`)

// 2026-12-09 (Muajir: "not all video is video, some is image, some is pdf"): only real videos count.
const isVideo = (f: Face) => !!f.video && (f.vkind ? f.vkind === 'video' : true)
const KIND_LABEL: Record<string, string> = { image: 'foto', pdf: 'PDF (sering CV)', doc: 'dokumen' }
const HAS: Record<string, (f: Face) => boolean> = { video: isVideo, foto: (f) => f.n_photos > 1, cv: (f) => f.vkind === 'pdf' || f.vkind === 'doc', sosmed: (f) => !!(f.ig || f.tt), cekig: igFlag }
const HAS_LABEL: [string, string][] = [['video', 'Video'], ['foto', 'Foto lain'], ['cv', 'CV / dokumen'], ['sosmed', 'IG / TikTok'], ['cekig', 'Cek IG (wajah beda)']]

// 2026-12-09 (Muajir: "search already fuzzy?"): typo-tolerant search over number, name, nickname
// and IG/TikTok. Every typed word must match some word: as a part of it, or within 1 typo
// (2 for words of 8+ letters) of its start. Numbers must match exactly.
const norm = (x: string) => x.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, ' ').trim()
function near(a: string, b: string, max: number) {
  // edit distance between a and the best prefix of b, stopping early once it can't be <= max
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j)
  for (let i = 1; i <= a.length; i++) {
    const cur = [i]
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1))
    if (Math.min(...cur) > max) return false
    prev = cur
  }
  return Math.min(...prev) <= max
}
function fuzzy(q: string, text: string) {
  const words = norm(text).split(' '), joined = words.join('')
  return norm(q).split(' ').filter(Boolean).every((w) => joined.includes(w) || words.some((t) => t.includes(w) || (w.length >= 3 && !/\d/.test(w) && near(w, t, w.length >= 8 ? 2 : 1))))
}

const DETAILS = new Map<number, [string, string][]>()
const DETAIL_SKELETON: [string, string][] = ['Daftar', 'Umur', 'Tinggi / berat', 'Provinsi', 'Kota'].map((k) => [k, ' '])
