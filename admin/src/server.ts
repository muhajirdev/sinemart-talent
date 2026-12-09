import handler, { createServerEntry } from '@tanstack/react-start/server-entry'
import { env } from 'cloudflare:workers'

// Sign-in, scores and photos live in the main app: pass those straight through.
// 2026-12-09 (management: "add password di web"): signing in also needs the shared
// password (secret CASTING_PASSWORD). No secret set = nobody gets in.
async function login(request: Request) {
  const body = (await request.json().catch(() => ({}))) as { name?: string; password?: string }
  const want = (env as { CASTING_PASSWORD?: string }).CASTING_PASSWORD
  if (!want || body.password !== want) return Response.json({ error: 'password' }, { status: 401 })
  const res = await env.TALENT.fetch(new Request(request.url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ name: body.name ?? '' }) }))
  const out = new Response(res.body, res)
  if (res.ok) out.headers.append('set-cookie', `cp=${await pass(want)}; Path=/api/; HttpOnly; Secure; SameSite=Strict; Max-Age=${PASS_DAYS * 86400}`)
  return out
}

// 2026-12-09 (Muajir: "kontak email phone number render ... wa.me"): phones and emails only for people
// who typed the casting password. Signing in leaves a signed cookie (valid PASS_DAYS, and void once the
// password changes); the contact call needs it, and only then do we add the key the main app checks.
const PASS_DAYS = 30
async function sign(exp: string, secret: string) {
  const k = await crypto.subtle.importKey('raw', new TextEncoder().encode(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign'])
  const mac = await crypto.subtle.sign('HMAC', k, new TextEncoder().encode(exp))
  return [...new Uint8Array(mac)].map((b) => b.toString(16).padStart(2, '0')).join('')
}
async function pass(secret: string) { const exp = String(Date.now() + PASS_DAYS * 86400e3); return `${exp}.${await sign(exp, secret)}` }
async function hasPass(request: Request) {
  const secret = (env as { CASTING_PASSWORD?: string }).CASTING_PASSWORD
  const c = /(?:^|;\s*)cp=(\d+)\.([0-9a-f]{64})/.exec(request.headers.get('cookie') ?? '')
  return !!secret && !!c && Number(c[1]) > Date.now() && (await sign(c[1], secret)) === c[2]
}
async function contact(request: Request) {
  const key = (env as { CONTACTS_KEY?: string }).CONTACTS_KEY
  if (!key || !(await hasPass(request))) return Response.json({ error: 'pass' }, { status: 401 })
  const headers = new Headers(request.headers)
  headers.set('x-contacts-key', key)
  headers.delete('cookie')
  const res = await env.TALENT.fetch(new Request(request.url, { headers }))
  const out = new Response(res.body, res)
  out.headers.set('cache-control', 'no-store')
  return out
}

export default createServerEntry({
  async fetch(request, opts) {
    const path = new URL(request.url).pathname
    const res = path === '/api/login' && request.method === 'POST' ? await login(request)
      : path === '/api/logout' ? new Response(null, { status: 204, headers: { 'set-cookie': 'cp=; Path=/api/; HttpOnly; Secure; SameSite=Strict; Max-Age=0' } })
      : path === '/api/casting/contact' ? await contact(request)
      : path.startsWith('/api/') || path.startsWith('/img/')
      ? await env.TALENT.fetch(request)
      : await handler.fetch(request, opts)
    const out = new Response(res.body, res)
    out.headers.set('x-robots-tag', 'noindex, nofollow, noimageindex')
    // 2026-12-09 (Muajir: "make loading feel instant"): a photo never changes for an id, so the
    // browser keeps it a week (private: only this signed-in browser) instead of refetching.
    if (path.startsWith('/img/') && res.ok) out.headers.set('cache-control', 'private, max-age=604800, immutable')
    return out
  },
})
