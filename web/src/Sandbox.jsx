import React, { useEffect, useState } from "react"
import { Layers, Pin, Plus, RotateCcw, Undo2, X, Shuffle } from "lucide-react"
import { Card, CardPicker, Portrait, TableStage } from "./Table"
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

const initialWager = { pot: "400", bet: "200" }
const seatOrder = [[], [0, 3], [0, 2, 4], [0, 1, 3, 5], [0, 1, 2, 4, 5], [0, 1, 2, 3, 4, 5]]

function callPrice({ pot, bet }, opponents) {
  if (![pot, bet].every((value) => /^\d+$/.test(value) && Number(value) <= 1_000_000_000)) return null
  const current = Number(pot) + Number(bet) * opponents
  const final = current + Number(bet)
  return { current, final, call: Number(bet), needed: final ? Number(bet) / final : 0 }
}

function Wager({ wager, setWager, price }) {
  return (
    <div className="seatHint labWager">
      {["pot", "bet"].map((key) => (
        <label key={key}>
          {key === "pot" ? "Pot before bet" : "Opponent bet"}
          <input
            inputMode="numeric"
            value={wager[key]}
            onChange={(e) => setWager({ ...wager, [key]: e.target.value })}
          />
        </label>
      ))}
      <div className="labSizes">
        {[
          ["½ pot", 0.5],
          ["Pot", 1],
          ["No bet", 0],
        ].map(([name, scale]) => (
          <button
            key={name}
            className="secondary"
            disabled={scale > 0 && (!/^\d+$/.test(wager.pot) || +wager.pot > 1e9)}
            onClick={() =>
              setWager({ ...wager, bet: scale ? String(Math.round(+wager.pot * scale)) : "0" })
            }
          >
            {name}
          </button>
        ))}
      </div>
      {!price && (
        <p role="alert" className="error">
          Use whole chips from 0 to 1,000,000,000.
        </p>
      )}
    </div>
  )
}

function CallSummary({ price, hero, multiway }) {
  if (!price) return null
  if (!price.call)
    return (
      <p className="labHint">
        No bet to call. Enter a wager to compare the price of calling with your equity.
      </p>
    )
  const ev = hero.equity * price.final - price.call
  return (
    <div className="labPrice">
      <div className="spread">
        <h3>
          <Term name="Pot odds" />
        </h3>
        <b>{(price.current / price.call).toFixed(2)} to 1</b>
      </div>
      <div className="spread">
        <span>
          Call {fmt(price.call)} · final pot {fmt(price.final)}
        </span>
        <strong>{pct(price.needed)} needed</strong>
      </div>
      <div className="spread">
        <Term name="EV">Call EV</Term>
        <strong>
          {ev >= 0 ? "+" : ""}
          {ev.toLocaleString("en-US", { maximumFractionDigits: 1 })} chips
        </strong>
      </div>
      <p>
        {multiway && "All other opponents match the bet. "}One pot, no further bets or rake.
        Card probabilities stay the same when you change the bet.
      </p>
    </div>
  )
}

function Results({ spot, wager, price, update }) {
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
    <section className="playInsights labResults" aria-label="Showdown results">
      <div className="spread">
        <h2>
          <Term name="Equity">Showdown equity</Term>
        </h2>
        <button
          className="secondary"
          disabled={!hero || !price}
          onClick={() => setPin({ spot, wager, equity: hero.equity })}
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
          <CallSummary price={price} hero={hero} multiway={spot.opponents.length > 1} />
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
          <p>Splits count for your share. Random hands are drawn uniformly from the remaining deck.</p>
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
          <p>
            Pot before bet {fmt(+pin.wager.pot)} · Bet {fmt(+pin.wager.bet)}
          </p>
          {delta !== null && (
            <strong>
              {delta > 0 ? "+" : ""}
              {delta.toFixed(1)} percentage points
            </strong>
          )}
          <button className="secondary" onClick={() => update(pin.spot, pin.wager)}>
            Restore pinned scenario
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
  const [wager, setWager] = useState(initialWager)
  const [target, setTarget] = useState(null)
  const { hero, board, opponents } = spot
  const copy = fromReplay(replay)
  const price = callPrice(wager, opponents.length)
  function restore(spot, wager) {
    setSpot(spot)
    setWager(wager)
  }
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
  const boardControls = [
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
      {Array.from({ length: count }, (_, i) =>
        board[start + i] ? (
          <Card key={i} code={board[start + i]} />
        ) : (
          <span key={i} className="card empty">
            {count === 1 ? name.slice(0, 3) : <Plus />}
          </span>
        ),
      )}
    </button>
  ))
  return (
    <main className="practice sandbox">
      <div className="practiceHead">
        <div>
          <h1>Sandbox</h1>
          <span className="gameType">
            <Term name="NL">NL Hold’em</Term> · {opponents.length + 1} of 6 players
          </span>
          <div className="tools">
            <button className="secondary" disabled={!copy} onClick={() => setSpot(copy)}>
              <Layers />
              Use replay
            </button>
            <button className="secondary" onClick={() => restore(example, initialWager)}>
              <RotateCcw />
              Reset example
            </button>
          </div>
        </div>
      </div>
      <div className="practiceGrid previewGrid">
        <section className="liveSpace" aria-label="Scenario">
          <div className="streetBar">
            <span>
              <Term name={street(board)} />
            </span>
            {board.length > 0 && (
              <button
                onClick={() => setSpot({ ...spot, board: board.length === 3 ? [] : board.slice(0, -1) })}
              >
                <Undo2 />
                Remove {street(board).toLowerCase()}
              </button>
            )}
            {opponents.length < 5 && (
              <button
                className="latest"
                onClick={() => setSpot({ ...spot, opponents: [...opponents, null] })}
              >
                <Plus />
                Add opponent
              </button>
            )}
          </div>
          <TableStage label="Sandbox poker table" pot={price?.current} board={boardControls}>
            {[hero, ...opponents].map((hand, i) => (
              <div key={i} className={"seat spot" + seatOrder[opponents.length][i] + (i ? "" : " hero")}>
                <div className="badge">
                  <button
                    className="labPlayer"
                    aria-label={i ? "Edit opponent " + i : "Edit your cards"}
                    onClick={() =>
                      edit(i ? player(i) : "Your cards", hand || [], 2, (cards) =>
                        i ? changeOpponent(i - 1, cards) : setSpot({ ...spot, hero: cards }),
                      )
                    }
                  >
                    <Portrait id={i ? i - 1 : 5} />
                    <span>
                      {player(i)}
                      {hand ? (
                        <span className="labPair">
                          {hand.map((c) => (
                            <Card code={c} key={c} small />
                          ))}
                        </span>
                      ) : (
                        <small>Random</small>
                      )}
                    </span>
                  </button>
                  {!!i && (
                    <div className="labEdit">
                      {hand && (
                        <button
                          aria-label="Make random"
                          title="Make random"
                          onClick={() => changeOpponent(i - 1, null)}
                        >
                          <Shuffle />
                        </button>
                      )}
                      {opponents.length > 1 && (
                        <button
                          aria-label={"Remove opponent " + i}
                          onClick={() =>
                            setSpot({ ...spot, opponents: opponents.filter((_, j) => i - 1 !== j) })
                          }
                        >
                          <X />
                        </button>
                      )}
                    </div>
                  )}
                </div>
                {!!i && !!price?.call && (
                  <span className="turnLabel">
                    {i === 1 ? "Bet " : "Call "}
                    {fmt(price.call)}
                  </span>
                )}
              </div>
            ))}
          </TableStage>
          <div>
            <p className="labHint">
              Select a player or street to edit cards.{" "}
              {copy
                ? "Use replay copies visible cards and opponent count from “" +
                  replay.title +
                  "” at step " +
                  replay.cursor +
                  "."
                : "Choose an active hand in Replay to copy cards."}
            </p>
            <Wager {...{ wager, setWager, price }} />
          </div>
        </section>
        <Results spot={spot} wager={wager} price={price} update={restore} />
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
