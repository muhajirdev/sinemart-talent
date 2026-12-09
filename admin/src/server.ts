import handler, { createServerEntry } from '@tanstack/react-start/server-entry'
import { env } from 'cloudflare:workers'

// Sign-in, scores and photos live in the main app: pass those straight through.
// 2026-12-09 (management: "add password di web"): signing in also needs the shared
// password (secret CASTING_PASSWORD). No secret set = nobody gets in.
async function login(request: Request) {
  const body = (await request.json().catch(() => ({}))) as { name?: string; password?: string }
  const want = (env as { CASTING_PASSWORD?: string }).CASTING_PASSWORD
  if (!want || body.password !== want) return Response.json({ error: 'password' }, { status: 401 })
  return env.TALENT.fetch(new Request(request.url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ name: body.name ?? '' }) }))
}

export default createServerEntry({
  async fetch(request, opts) {
    const path = new URL(request.url).pathname
    const res = path === '/api/login' && request.method === 'POST' ? await login(request)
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
