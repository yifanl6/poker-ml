import React, { useEffect, useState } from "react"
import { Layers, Pin, Plus, RotateCcw, Undo2, X } from "lucide-react"
import { Card, CardPicker } from "./Table"
import { Modal } from "./Modal"
import { Term } from "./Glossary"
import { fmt, pct, request, seats, streetNames, suits } from "./hands"
import "./sandbox.css"

const example = { hero: ["Ah", "8h"], board: ["Kh", "Th", "6c"], opponents: [["Ks", "Kd"]] }
const street = (board) => streetNames[board.length ? board.length - 2 : 0]
const label = (cards) => (cards ? cards.map((c) => c[0] + suits[c[1]]).join(" ") : "Random")
const player = (i) => (i ? "Opponent " + i : "You")

function fromReplay({ hand, cursor }) {
  const active = new Set(seats)
  const board = []
  for (const action of hand.actions.slice(0, cursor)) {
    const [seat, move, value] = action.split(" ")
    if (move === "f") active.delete(seat)
    if (move === "db") board.push(...value.match(/../g))
  }
  if (!active.has(hand.hero) || active.size < 2) return null
  return { hero: hand.cards.match(/../g), board, opponents: Array(active.size - 1).fill(null) }
}

function Editor({ target, close, apply }) {
  const [cards, setCards] = useState(target.initial)
  return (
    <Modal title={target.name} close={close}>
      <div className="spread">
        <strong>Choose {target.count === 1 ? "one card" : target.count + " cards"}</strong>
        <button className="secondary" onClick={() => setCards([])}>
          Clear selection
        </button>
      </div>
      <CardPicker count={target.count} used={target.used} selected={cards} setSelected={setCards} />
      <button className="primary" disabled={cards.length !== target.count} onClick={() => apply(cards)}>
        Apply cards
      </button>
    </Modal>
  )
}

function Results({ spot, update }) {
  const [response, setResponse] = useState(null)
  const [pin, setPin] = useState(null)
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const data = await request("/v1/sandbox", spot, "POST", controller.signal)
        if (!controller.signal.aborted) setResponse({ spot, data })
      } catch (e) {
        if (!controller.signal.aborted) setResponse({ spot, error: e.message })
      }
    }, 120)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [spot, retry])
  const current = response?.spot === spot ? response : null
  const data = current?.data
  const hero = data?.players[0]
  const delta = pin && hero ? (hero.equity - pin.equity) * 100 : null
  return (
    <section className="panel labResults" aria-label="Showdown results">
      <div className="spread">
        <h2>
          <Term name="Equity">Showdown equity</Term>
        </h2>
        <button
          className="secondary"
          disabled={!hero}
          onClick={() => setPin({ spot, equity: hero.equity })}
        >
          <Pin />
          {pin ? "Replace pin" : "Pin result"}
        </button>
      </div>
      {current?.error ? (
        <div role="alert" className="error">
          {current.error}{" "}
          <button
            onClick={() => {
              setResponse(null)
              setRetry((n) => n + 1)
            }}
          >
            Retry
          </button>
        </div>
      ) : !hero ? (
        <p role="status">Calculating equity…</p>
      ) : (
        <>
          <div className="labTotal" role="status">
            <strong>{pct(hero.equity)}</strong>
            <span>
              {data.method === "exact" ? "Exact" : "Estimated"} · {fmt(data.deals)}{" "}
              {data.deals === 1 ? "deal" : "deals"}
            </span>
          </div>
          <div className="labBar" aria-hidden="true">
            {["win", "tie", "loss"].map((k) => (
              <span key={k} style={{ width: hero[k] * 100 + "%" }} />
            ))}
          </div>
          <div className="labBreakdown">
            {["Win", "Split", "Lose"].map((name, i) => (
              <div key={name}>
                <span>{name}</span>
                <strong>{pct([hero.win, hero.tie, hero.loss][i])}</strong>
              </div>
            ))}
          </div>
          <div className="labShares">
            <h3>Expected share of the pot</h3>
            {data.players.map((row, i) => (
              <div key={i}>
                <span>{player(i)}</span>
                <div>
                  <div style={{ width: row.equity * 100 + "%" }} />
                </div>
                <strong>{pct(row.equity)}</strong>
              </div>
            ))}
          </div>
          <p>
            Everyone reaches showdown. A split adds only your share to equity. Random hands use the
            remaining deck, regardless of betting.
          </p>
          {data.method === "sampled" && (
            <p>
              These <Term name="Sims">simulated deals</Term> use a fixed seed so you can repeat a
              comparison. Small differences may be sampling noise.
            </p>
          )}
        </>
      )}
      {pin ? (
        <div className="labPin">
          <div className="spread">
            <h3>
              <Pin />
              Pinned · {pct(pin.equity)}
            </h3>
            <button className="icon" aria-label="Remove pin" onClick={() => setPin(null)}>
              <X />
            </button>
          </div>
          <p>
            {label(pin.spot.hero)} · {label(pin.spot.board) || "Preflop"}
          </p>
          <p>Against {pin.spot.opponents.map(label).join(", ")}</p>
          {delta !== null && (
            <strong>
              {delta > 0 ? "+" : ""}
              {delta.toFixed(1)} percentage points
            </strong>
          )}
          <button className="secondary" onClick={() => update(pin.spot)}>
            Restore pinned cards
          </button>
        </div>
      ) : (
        <p className="labHint">Pin this result, then change a card to see the difference.</p>
      )}
    </section>
  )
}

export function Sandbox({ replay }) {
  const [spot, setSpot] = useState(example)
  const [target, setTarget] = useState(null)
  const { hero, board, opponents } = spot
  const copy = fromReplay(replay)
  function edit(name, initial, count, save) {
    const used = [...hero, ...board, ...opponents.flat()].filter((c) => c && !initial.includes(c))
    setTarget({ name, initial, count, save, used })
  }
  function editBoard(start, count, name) {
    edit(name, board.slice(start, start + count), count, (cards) =>
      setSpot({ ...spot, board: [...board.slice(0, start), ...cards, ...board.slice(start + count)] }),
    )
  }
  function changeOpponent(i, cards) {
    setSpot({ ...spot, opponents: opponents.map((hand, j) => (i === j ? cards : hand)) })
  }
  return (
    <main className="sandbox">
      <div className="heading">
        <div>
          <h1>Sandbox</h1>
          <p>Change the cards and compare your chances at showdown.</p>
        </div>
        <div className="tools">
          <button className="secondary" disabled={!copy} onClick={() => setSpot(copy)}>
            <Layers />
            Use replay
          </button>
          <button className="secondary" onClick={() => setSpot(example)}>
            <RotateCcw />
            Reset example
          </button>
        </div>
      </div>
      <div className="labGrid">
        <section className="panel labEditor" aria-label="Scenario">
          <div className="labBoard">
            <div className="spread">
              <h2>
                <Term name={street(board)} />
              </h2>
              {board.length > 0 && (
                <button
                  onClick={() =>
                    setSpot({ ...spot, board: board.length === 3 ? [] : board.slice(0, -1) })
                  }
                >
                  <Undo2 />
                  Remove {street(board).toLowerCase()}
                </button>
              )}
            </div>
            <div className="labStreets">
              {[
                [0, 3, "Flop"],
                [3, 1, "Turn"],
                [4, 1, "River"],
              ].map(([start, count, name]) => (
                <button
                  key={name}
                  aria-label={(board[start] ? "Edit " : "Add ") + name.toLowerCase()}
                  disabled={board.length < start}
                  onClick={() => editBoard(start, count, name)}
                >
                  <span>{name}</span>
                  <div>
                    {Array.from({ length: count }, (_, i) =>
                      board[start + i] ? (
                        <Card key={i} code={board[start + i]} />
                      ) : (
                        <span key={i} className="card empty">
                          <Plus />
                        </span>
                      ),
                    )}
                  </div>
                </button>
              ))}
            </div>
            <p>Select a street to add or change cards.</p>
          </div>
          <div className="labHands">
            <div className="spread">
              <h2>
                <Term name="Hole cards" />
              </h2>
              <small>{opponents.length + 1} of 6 players</small>
            </div>
            {[hero, ...opponents].map((hand, i) => (
              <div className="labHand" key={i}>
                <strong>{player(i)}</strong>
                <button
                  className="labPair"
                  aria-label={i ? "Edit opponent " + i : "Edit your cards"}
                  onClick={() =>
                    edit(i ? player(i) : "Your cards", hand || [], 2, (cards) =>
                      i ? changeOpponent(i - 1, cards) : setSpot({ ...spot, hero: cards }),
                    )
                  }
                >
                  {hand ? (
                    hand.map((c) => <Card code={c} key={c} small />)
                  ) : (
                    <>
                      <span>?</span>
                      <span>?</span>
                    </>
                  )}
                  {hand ? "Edit" : "Random"}
                </button>
                {!!i && hand && <button onClick={() => changeOpponent(i - 1, null)}>Make random</button>}
                {!!i && opponents.length > 1 && (
                  <button
                    className="icon"
                    aria-label={"Remove opponent " + i}
                    onClick={() =>
                      setSpot({ ...spot, opponents: opponents.filter((_, j) => i - 1 !== j) })
                    }
                  >
                    <X />
                  </button>
                )}
              </div>
            ))}
            {opponents.length < 5 && (
              <button
                className="secondary"
                onClick={() => setSpot({ ...spot, opponents: [...opponents, null] })}
              >
                <Plus />
                Add opponent
              </button>
            )}
          </div>
          <p className="labSource">
            {copy
              ? "Use replay copies your cards, visible board and active opponent count from “" +
                replay.title +
                "” at step " +
                replay.cursor +
                "."
              : "Go to a replay step where you and at least one opponent are still in the hand to copy it."}
          </p>
        </section>
        <Results spot={spot} update={setSpot} />
      </div>
      {target && (
        <Editor
          target={target}
          close={() => setTarget(null)}
          apply={(cards) => {
            target.save(cards)
            setTarget(null)
          }}
        />
      )}
    </main>
  )
}
