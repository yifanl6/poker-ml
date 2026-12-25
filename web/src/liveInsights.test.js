import { afterEach, expect, it, vi } from "vitest"
import { loadInsights } from "./liveInsights"

afterEach(() => vi.unstubAllGlobals())

function mockStream() {
  let stream
  const body = new ReadableStream({
    start(controller) {
      stream = controller
    },
  })
  vi.stubGlobal("fetch", async () => new Response(body))
  return {
    send: (text) => stream.enqueue(new TextEncoder().encode(text)),
    close: () => stream.close(),
  }
}

it("displays equity before any action values, even with JSON split across chunks", async () => {
  const stream = mockStream()
  const seen = []
  const loading = loadInsights("table", 4, new AbortController().signal, (r) => seen.push(r))
  stream.send('{"revision":4,"equ')
  stream.send('ity":0.7}\n{"revision":4,')
  await vi.waitFor(() => expect(seen).toEqual([{ revision: 4, equity: 0.7 }]))
  stream.send('"equity":0.7,"values":[]}\n')
  stream.close()
  await loading
  expect(seen[1].values).toEqual([])
})

it("ignores later messages when the turn changes", async () => {
  const stream = mockStream()
  const controller = new AbortController()
  const update = vi.fn(() => controller.abort())
  const loading = loadInsights("table", 4, controller.signal, update)
  stream.send('{"revision":4,"equity":0.7}\n{"revision":4,"values":[]}\n')
  stream.close()
  await loading
  expect(update).toHaveBeenCalledTimes(1)
})

it("supports cached single reports and rejects an interrupted update", async () => {
  for (const complete of [true, false]) {
    const stream = mockStream()
    const report = { revision: 3, equity: 0.5, ...(complete ? { values: [] } : {}) }
    const update = vi.fn()
    const loading = loadInsights("table", 3, new AbortController().signal, update)
    stream.send(JSON.stringify(report))
    stream.close()
    if (complete) await loading
    else await expect(loading).rejects.toThrow("Action values")
    expect(update).toHaveBeenCalledWith(report)
  }
})
