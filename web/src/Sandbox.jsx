import React, { useEffect, useRef, useState } from "react"
import { Layers, Minus, Pin, Plus, RotateCcw, Undo2, X, Shuffle } from "lucide-react"
import { Card, CardPicker, Chip, HoleCards, Portrait, TableStage } from "./Table"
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

// Draw one fixed pair without replacement. Reject the short tail so every
// remaining card has the same number of possible random byte values.
function dealPair(used) {
  const deck = Object.keys(suits)
    .flatMap((suit) => Array.from("23456789TJQKA", (rank) => rank + suit))
    .filter((card) => !used.includes(card))
  const draw = () => {
    const limit = 256 - (256 % deck.length)
    let n
    do {
      n = crypto.getRandomValues(new Uint8Array(1))[0]
    } while (n >= limit)
    return deck.splice(n % deck.length, 1)[0]
  }
  return [draw(), draw()]
}

function Editor({ target, close, apply }) {
  const [cards, setCards] = useState(target.initial)
  return (
    <Modal title={target.name} close={close}>
      {target.opponent && (
        <div className="labRandomChoices">
          <div>
            <button className="secondary" onClick={() => apply(null)}>
              <Shuffle />
              Keep random
            </button>
            <p>Use a new possible hand in each simulation.</p>
          </div>
          <div>
            <button className="secondary" onClick={() => apply(dealPair(target.used))}>
              <Layers />
              Deal a random pair
            </button>
            <p>Reveal two cards and keep them fixed.</p>
          </div>
        </div>
      )}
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

const newSeat = (bet = "0") => ({ stack: "10000", bet, folded: false })
const initialWager = {
  pot: "400",
  seats: [newSeat(), newSeat("200")],
  dealer: null,
  small: "50",
  big: "100",
}
const seatOrder = [[], [0, 3], [0, 2, 4], [0, 1, 3, 5], [0, 1, 2, 4, 5], [0, 1, 2, 3, 4, 5]]

const validChips = (value) => /^\d+$/.test(value) && +value <= 1e9
// Seats are ordered clockwise, starting at the bottom. Folds leave the button in place.
function positionAt({ dealer, seats }, index) {
  if (dealer === null) return null
  const count = seats.length
  const offset = (index - dealer + count) % count
  if (count === 2) return offset === 0 ? "BTN/SB" : "BB"
  return ["BTN", "SB", "BB", ...["UTG", "HJ", "CO"].slice(6 - count)][offset]
}

function blindError({ small, big }) {
  if (![small, big].every((n) => validChips(n) && +n > 0))
    return "Use whole blinds between 1 and 1,000,000,000 chips."
  if (+small >= +big) return "Small blind must be less than big blind."
  return ""
}

function postBlinds(wager) {
  const invalid = blindError(wager)
  const seats = wager.seats.map((row, index) => {
    const position = positionAt(wager, index)
    const blind = position === "BB" ? "big" : position?.endsWith("SB") ? "small" : null
    if (!blind || invalid) return row.posted ? { ...row, bet: "0", posted: null } : row
    const amount = validChips(row.stack) ? Math.min(+row.stack, +wager[blind]) : 0
    return { ...row, bet: String(amount), posted: blind }
  })
  return { ...wager, seats }
}

function DealerSettings({ wager, setWager }) {
  const configure = (patch) => setWager(postBlinds({ ...wager, ...patch }))
  const error = blindError(wager)
  return (
    <div className="labDealer" role="group" aria-label="Dealer and blinds">
      <label>
        Dealer
        <select
          value={wager.dealer ?? ""}
          onChange={(e) => configure({ dealer: e.target.value === "" ? null : Number(e.target.value) })}
        >
          <option value="">Choose dealer</option>
          {wager.seats.map((_, i) => (
            <option key={i} value={i}>
              {player(i)}
            </option>
          ))}
        </select>
      </label>
      {["small", "big"].map((key) => (
        <label key={key}>
          {key === "small" ? "Small blind" : "Big blind"}
          <input
            inputMode="numeric"
            value={wager[key]}
            aria-invalid={!!error}
            onChange={(e) => configure({ [key]: e.target.value })}
          />
        </label>
      ))}
      {error ? (
        <p role="alert" className="error">
          {error}
        </p>
      ) : (
        <p>
          {wager.dealer === null
            ? "Choose a dealer to set positions and post both blinds."
            : wager.seats.length === 2
              ? "Heads-up, the dealer posts the small blind."
              : "Changing the dealer or blinds sets both blind bets."}
        </p>
      )}
    </div>
  )
}

function wagerError({ pot, seats, dealer, small, big }) {
  if (dealer !== null && blindError({ small, big })) return blindError({ small, big })
  if (!validChips(pot) || seats.some((row) => !validChips(row.bet) || !validChips(row.stack)))
    return "Use whole chips from 0 to 1,000,000,000."
  const over = seats.findIndex((row) => +row.bet > +row.stack)
  if (over >= 0) return player(over) + " — bet exceeds total chips."
  if (seats.every((row) => row.folded)) return "Keep at least one player in the hand."
  return ""
}

function Wager({ wager, setWager }) {
  function preset(scale) {
    const amount = scale ? Math.round(+wager.pot * scale) : 0
    setWager({
      ...wager,
      seats: wager.seats.map((row, i) =>
        !i || row.folded ? row : { ...row, bet: String(Math.min(amount, +row.stack)), posted: null },
      ),
    })
  }
  return (
    <div className="seatHint labWager">
      <label>
        Pot before bets
        <input
          inputMode="numeric"
          value={wager.pot}
          onChange={(e) => setWager({ ...wager, pot: e.target.value })}
        />
      </label>
      <div>
        <small>Set all active opponents</small>
        <div className="labSizes">
          {[
            ["½ pot", 0.5],
            ["Pot", 1],
            ["No bet", 0],
          ].map(([name, scale]) => (
            <button
              key={name}
              className="secondary"
              disabled={
                (!!scale && !validChips(wager.pot)) || wager.seats.some((s) => !validChips(s.stack))
              }
              onClick={() => preset(scale)}
            >
              {name}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

function SeatSettings({ wager, setWager, error }) {
  const rows = useRef(null)
  const count = wager.seats.length
  useEffect(() => {
    // Only move the list itself, never the table or equity panel.
    rows.current.scrollTop = rows.current.scrollHeight
  }, [count])
  const change = (index, patch) =>
    setWager({
      ...wager,
      seats: wager.seats.map((row, i) => {
        if (i !== index) return row
        if ("bet" in patch) return { ...row, ...patch, posted: null }
        if (row.posted && "stack" in patch && validChips(patch.stack))
          return { ...row, ...patch, bet: String(Math.min(+patch.stack, +wager[row.posted])) }
        return { ...row, ...patch }
      }),
    })
  return (
    <section className="playInsights labSettings" aria-label="Stacks and bets">
      <h3>Stacks and bets</h3>
      <div className="labRow">
        <span>Player</span>
        <span>Total chips</span>
        <Term name="Bet" />
        <Term name="Fold" />
      </div>
      <div ref={rows} className="labRows" tabIndex={0} role="group" aria-label="Player amounts">
        {wager.seats.map((row, i) => (
          <div className="labRow" key={i}>
            <span>
              {player(i)}
              {wager.dealer !== null && <small className="labRowPosition">{positionAt(wager, i)}</small>}
            </span>
            <input
              aria-label={i ? player(i) + " total chips" : "Your total chips"}
              inputMode="numeric"
              value={row.stack}
              onChange={(e) => change(i, { stack: e.target.value })}
            />
            <input
              aria-label={i ? player(i) + " bet" : "Your bet"}
              inputMode="numeric"
              value={row.bet}
              onChange={(e) => change(i, { bet: e.target.value })}
            />
            <input
              aria-label={i ? "Fold " + player(i) : "Fold your hand"}
              type="checkbox"
              checked={row.folded}
              onChange={(e) => change(i, { folded: e.target.checked })}
            />
          </div>
        ))}
      </div>
      {error && !blindError(wager) && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <p>
        Total chips include this round’s bet. Folded bets stay in the pot. Active players match the
        highest live bet up to their stack.
      </p>
    </section>
  )
}

function CallSummary({ price, hero, wager }) {
  const call = price.calls[0]
  const live = wager.seats.filter((s) => !s.folded).length
  const ev = hero.payout - call
  const message =
    live === 1
      ? wager.seats[0].folded
        ? player(wager.seats.findIndex((s) => !s.folded)) + " wins without a showdown."
        : "You win without a showdown."
      : wager.seats[0].folded
        ? "You folded. Your bet stays in the pot."
        : !call
          ? "No bet to call."
          : null
  return (
    <div className="labPrice">
      {message ? (
        <p>{message}</p>
      ) : (
        <>
          <div className="spread">
            <h3>
              <Term name="Pot odds" />
            </h3>
            <b>{((hero.eligible - call) / call).toFixed(2)} to 1</b>
          </div>
          <div className="spread">
            <span>
              Call {fmt(call)} · eligible pot {fmt(hero.eligible)}
            </span>
            <strong>{pct(call / hero.eligible)} needed</strong>
          </div>
          <div className="spread">
            <Term name="EV">Call EV</Term>
            <strong>
              {ev >= 0 ? "+" : ""}
              {ev.toLocaleString("en-US", { maximumFractionDigits: 1 })} chips
            </strong>
          </div>
        </>
      )}
      <div className="spread">
        <b>Projected pot</b>
        <strong>{fmt(price.final)}</strong>
      </div>
      {price.pots.length > 1 &&
        price.pots.map((pot, i) => (
          <div className="labLayer" key={i}>
            <span>
              {i ? "Side pot " + i : "Main pot"} · {fmt(pot.amount)}
            </span>
            <small>{pot.eligible.map(player).join(", ")}</small>
          </div>
        ))}
      {price.refunds.map(
        (n, i) =>
          n > 0 && (
            <p key={i}>
              {player(i)} · {fmt(n)} uncalled chips returned
            </p>
          ),
      )}
      <p>No further raises or rake. Split pots pay each winner a proportional share.</p>
    </div>
  )
}

function Results({ spot, wager, error, update }) {
  const [response, setResponse] = useState(null)
  const [pin, setPin] = useState(null)
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    if (error) return
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const data = await request(
          "/v1/sandbox",
          {
            ...spot,
            pot: +wager.pot,
            seats: wager.seats.map(({ stack, bet, folded }) => ({ stack: +stack, bet: +bet, folded })),
          },
          "POST",
          controller.signal,
        )
        if (!controller.signal.aborted) setResponse({ spot, wager, data })
      } catch (e) {
        if (!controller.signal.aborted) setResponse({ spot, wager, error: e.message })
      }
    }, 120)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [spot, wager, error, retry])
  const current = response?.spot === spot && response.wager === wager ? response : null
  const data = current?.data
  const hero = data?.players[0]
  const price = data?.betting
  const equity = hero?.eligible ? hero.payout / hero.eligible : hero?.equity
  const delta = pin && hero ? (equity - pin.equity) * 100 : null
  return (
    <section className="playInsights labResults" aria-label="Showdown results">
      <div className="spread">
        <h2>
          <Term name="Equity">Showdown equity</Term>
        </h2>
        <button
          className="secondary"
          disabled={!hero || !price}
          onClick={() => setPin({ spot, wager, equity })}
        >
          <Pin />
          {pin ? "Replace pin" : "Pin result"}
        </button>
      </div>
      <div className="labTotal" role="status">
        {hero ? (
          <>
            <strong>{wager.seats[0].folded ? "Folded" : pct(equity)}</strong>
            <span>
              {data.method === "exact" ? "Exact" : "Estimated"} · {fmt(data.deals)}{" "}
              {data.deals === 1 ? "deal" : "deals"}
            </span>
          </>
        ) : (
          <span>
            {error
              ? "Check stacks and bets below."
              : current?.error
                ? "Equity unavailable"
                : "Calculating equity…"}
          </span>
        )}
      </div>
      <div className="labDetails" role="group" aria-label="Equity breakdown" tabIndex={0}>
        {current?.error && (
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
        )}
        {hero && (
          <>
            {!wager.seats[0].folded && (
              <>
                {price.pots.length > 1 && (
                  <small>
                    Equity covers your eligible pots. Win, split and loss refer to the main pot.
                  </small>
                )}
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
              </>
            )}
            <CallSummary price={price} hero={hero} wager={wager} />
            <div className="labShares">
              <h3>Expected share of the pot</h3>
              {data.players.map((row, i) => (
                <div key={i}>
                  <span>{player(i)}</span>
                  <div>
                    <div style={{ width: row.pot_share * 100 + "%" }} />
                  </div>
                  <strong>{pct(row.pot_share)}</strong>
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
            {pin.wager.dealer !== null && (
              <p>
                Dealer · {player(pin.wager.dealer)} · Blinds {pin.wager.small} / {pin.wager.big}
              </p>
            )}
            <p>
              Pot before bets {fmt(+pin.wager.pot)} · Bets{" "}
              {pin.wager.seats.map((r) => fmt(+r.bet) + (r.folded ? " (folded)" : "")).join(" / ")}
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
      </div>
    </section>
  )
}

function SandboxSeat({ index, spot, hand, row, position, edit, randomize, remove }) {
  const valid = validChips(row.stack) && validChips(row.bet) && +row.stack >= +row.bet
  const remaining = valid ? +row.stack - +row.bet : null
  const status = row.folded ? "Folded" : remaining === 0 ? "All-in" : null
  return (
    <div className={"seat spot" + spot + (index ? "" : " hero") + (row.folded ? " folded" : "")}>
      <div className="badge">
        <button
          type="button"
          className="labPlayer"
          aria-label={index ? "Edit opponent " + index : "Edit your cards"}
          onClick={edit}
        >
          <HoleCards cards={hand} />
          {!hand && <small className="labRandom">Random</small>}
          <Portrait id={index ? index - 1 : 5} />
          <span className="identity">
            <strong>{player(index)}</strong>
            <span className="labBalance">
              <Chip size={12} />
              {valid ? fmt(remaining) : "—"} left
            </span>
            <span className="labBalance">
              <Chip size={12} color="#71dbb6" />
              {valid ? fmt(+row.bet) : "—"} in
            </span>
          </span>
        </button>
        {position && (
          <span className={"labPosition " + (position.endsWith("SB") ? "SB" : position)}>
            {position === "BTN/SB" ? (
              <>
                <Term name="BTN" /> / <Term name="SB" />
              </>
            ) : (
              <Term name={position} />
            )}
          </span>
        )}
        {position?.startsWith("BTN") && (
          <span className="buttonChip">
            <Term name="BTN">D</Term>
          </span>
        )}
        {index > 0 && (hand || remove) && (
          <div className="labEdit">
            {hand && (
              <button
                aria-label="Make random"
                title="Use a random hand in each simulation"
                onClick={randomize}
              >
                <Shuffle />
              </button>
            )}
            {remove && (
              <button
                aria-label={"Remove opponent " + index}
                title={"Remove opponent " + index}
                onClick={remove}
              >
                <X />
              </button>
            )}
          </div>
        )}
      </div>
      {status && <span className="foldLabel">{status}</span>}
    </div>
  )
}

export function Sandbox({ replay }) {
  const [spot, setSpot] = useState(example)
  const [wager, setWager] = useState(initialWager)
  const [target, setTarget] = useState(null)
  const [removing, setRemoving] = useState(false)
  const { hero, board, opponents } = spot
  const copy = fromReplay(replay)
  const error = wagerError(wager)
  const current = error ? null : +wager.pot + wager.seats.reduce((n, row) => n + Number(row.bet), 0)
  function addOpponent() {
    setSpot({ ...spot, opponents: [...opponents, null] })
    setWager(postBlinds({ ...wager, seats: [...wager.seats, newSeat()] }))
  }
  function removeOpponent(index) {
    setRemoving(false)
    if (opponents.length <= 1 || index < 1 || index > opponents.length) return
    const rows = wager.seats.filter((_, j) => j !== index)
    if (rows.every((row) => row.folded)) rows[0] = { ...rows[0], folded: false }
    setSpot({ ...spot, opponents: opponents.filter((_, j) => j !== index - 1) })
    // If the dealer leaves, their clockwise neighbor inherits the button.
    const dealer =
      wager.dealer === null
        ? null
        : (wager.dealer > index ? wager.dealer - 1 : wager.dealer) % rows.length
    setWager(postBlinds({ ...wager, dealer, seats: rows }))
  }
  function importReplay() {
    setSpot(copy)
    setWager(
      postBlinds({
        ...wager,
        dealer: wager.dealer > copy.opponents.length ? 0 : wager.dealer,
        seats: [copy.hero, ...copy.opponents].map((_, i) => ({
          ...(wager.seats[i] ?? newSeat()),
          folded: false,
        })),
      }),
    )
  }
  function restore(spot, wager) {
    setSpot(spot)
    setWager(wager)
  }
  function edit(name, initial, count, save, opponent = false) {
    const used = [...hero, ...board, ...opponents.flat()].filter((c) => c && !initial.includes(c))
    setTarget({ name, initial, count, save, used, opponent })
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
            <button
              className="secondary"
              disabled={opponents.every((hand) => !hand)}
              onClick={() => setSpot({ ...spot, opponents: opponents.map(() => null) })}
            >
              <Shuffle />
              Randomize all opponents
            </button>
            <button className="secondary" disabled={!copy} onClick={importReplay}>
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
          <div>
            <DealerSettings wager={wager} setWager={setWager} />
            <div className="streetBar">
              <span>
                <Term name={street(board)} />
              </span>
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
              <div className="labSeatControls">
                <button disabled={opponents.length === 5} onClick={addOpponent}>
                  <Plus />
                  Add opponent
                </button>
                <button
                  disabled={opponents.length === 1}
                  title={
                    opponents.length === 1
                      ? "Keep at least one opponent"
                      : "Choose an opponent to remove"
                  }
                  onClick={() => setRemoving(true)}
                >
                  <Minus />
                  Remove opponent
                </button>
              </div>
            </div>
          </div>
          <TableStage label="Sandbox poker table" pot={current} board={boardControls}>
            {[hero, ...opponents].map((hand, i) => (
              <SandboxSeat
                key={i}
                index={i}
                spot={seatOrder[opponents.length][i]}
                hand={hand}
                row={wager.seats[i]}
                position={positionAt(wager, i)}
                edit={() =>
                  edit(
                    i ? player(i) : "Your cards",
                    hand || [],
                    2,
                    (cards) => (i ? changeOpponent(i - 1, cards) : setSpot({ ...spot, hero: cards })),
                    i > 0,
                  )
                }
                randomize={() => changeOpponent(i - 1, null)}
                remove={opponents.length > 1 ? () => removeOpponent(i) : null}
              />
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
            <Wager {...{ wager, setWager }} />
          </div>
        </section>
        <aside className="labSidebar" aria-label="Sandbox controls and results">
          <Results {...{ spot, wager, error }} update={restore} />
          <SeatSettings {...{ wager, setWager, error }} />
        </aside>
      </div>
      {removing && (
        <Modal title="Remove opponent" close={() => setRemoving(false)}>
          <p>
            Choose a seat to remove its cards and bet from the scenario. To keep the bet in the pot, use
            Fold instead.
          </p>
          {opponents.map((hand, i) => {
            const index = i + 1
            const row = wager.seats[index]
            const position = positionAt(wager, index)
            return (
              <button className="example" key={index} onClick={() => removeOpponent(index)}>
                <Minus />
                <span>
                  <strong>
                    {player(index)}
                    {position && " · " + position}
                  </strong>
                  <small>
                    {label(hand)} · {validChips(row.bet) ? fmt(+row.bet) + " in" : "Invalid bet"}
                    {row.folded && " · Folded"}
                  </small>
                </span>
              </button>
            )
          })}
        </Modal>
      )}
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
