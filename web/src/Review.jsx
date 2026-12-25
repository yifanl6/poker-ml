import React, { useEffect, useState } from "react"
import { PlayerReads } from "./PlayerReads"
import { PageHeader } from "./PageHeader"
import { GlossaryContext, Term } from "./Glossary"
import { personalities, tableModes } from "./opponents"
import { DecisionSimulation } from "./DecisionSimulation"
import { Timeline } from "./Controls"
import { Card, PokerTable, StreetBar } from "./Table"
import { seats, pretty, request, fmt, suits } from "./hands"

export function Blinds({ game }) {
  const s = game.state
  const blind = (position) => {
    const p = s.players.find((p) => p.position === position)
    const value = position === "SB" ? s.small : s.big
    return (
      <span>
        <b className={"position " + position}>
          <Term name={position} />
        </b>{" "}
        {position === "SB" ? "Small blind" : "Big blind"} {fmt(value)} · {game.names[p.seat]}
      </span>
    )
  }
  return (
    <div className="playBlinds">
      {blind("SB")}
      {blind("BB")}
    </div>
  )
}

function Result({ game }) {
  const { result, players, hero } = game.state
  const me = players.find((p) => p.seat === hero)
  const delta = me.stack - me.start
  return (
    <section className="playSummary" role="status">
      <strong>
        Hand complete · You {delta > 0 ? "+" : ""}
        {fmt(delta)} chips
      </strong>
      {result.pots.map(({ amount, winners, refund }, i) => (
        <div key={i}>
          {refund ? "Returned" : i ? "Side pot " + i : "Main pot"} · {fmt(amount)} →{" "}
          {winners.map((s) => game.names[s]).join(" + ")}
        </div>
      ))}
      {Object.entries(result.shown).map(([seat, hand]) => (
        <div key={seat} className="inline">
          {hand.cards.map((c) => (
            <Card key={c} code={c} small />
          ))}{" "}
          {game.names[seat]} · {hand.rank}
        </div>
      ))}
    </section>
  )
}

export function HandLog({ game, jump }) {
  const { events, result, players, hero, hero_cards } = game.state
  return (
    <aside className="panel playLog">
      <div className="inline">
        {hero_cards.map((c) => (
          <Card key={c} code={c} small />
        ))}
        <strong>
          {game.names[hero]} · Seat {seats.indexOf(hero) + 1} ·{" "}
          {players.find((p) => p.seat === hero).position}
        </strong>
      </div>
      {result && <Result game={game} />}
      <h3>Action log</h3>
      <div className="playEvents" key={game.revision}>
        {events
          .slice()
          .reverse()
          .map((e, i) => (
            <button
              type="button"
              className="spread"
              key={i}
              disabled={!jump}
              onClick={() => jump(Math.max(0, events.length - 2 - i))}
            >
              <span>{e.seat ? game.names[e.seat] : pretty(e.action)}</span>
              <strong>
                {e.cards
                  ? e.cards.map(([r, s]) => r + suits[s]).join(" ")
                  : (e.action === "raise" ? "Raise to" : pretty(e.action)) +
                    (e.amount ? " " + fmt(e.amount) : "")}
              </strong>
            </button>
          ))}
      </div>
    </aside>
  )
}

const signed = (n) => (n > 0 ? "+" : "") + fmt(n)

function summarize({ frames }) {
  const final = frames.at(-1)
  const me = final.players.find((p) => p.seat === final.hero)
  const decisions = frames.flatMap((frame, i) =>
    i < frames.length - 1 && frame.actor === frame.hero ? [i] : [],
  )
  return {
    position: me.position,
    delta: final.result ? me.stack - me.start : null,
    decisions,
  }
}

function SaveReview({ gameId }) {
  const [status, setStatus] = useState("Save review")
  const [error, setError] = useState("")
  async function save() {
    setStatus("Saving…")
    setError("")
    try {
      await request("/v1/play/" + gameId + "/save", {})
      setStatus("Saved to Saved hands")
    } catch (e) {
      setStatus("Save review")
      setError(e.message)
    }
  }
  return (
    <>
      {error && <small role="alert">{error}</small>}
      <button className="primary" disabled={status !== "Save review"} onClick={save}>
        {status}
      </button>
    </>
  )
}

export function Review({ review, gameId, reviewId, exit }) {
  const { reading } = React.useContext(GlossaryContext)
  const { names, hands } = review
  const [index, setIndex] = useState(hands.length - 1)
  const [cursor, setCursor] = useState(hands.at(-1).frames.length - 1)
  const [speed, setSpeed] = useState(1)
  const [playing, setPlaying] = useState(false)
  const { frames, events } = hands[index]
  const length = frames.length - 1
  const state = { ...frames[cursor], events: events.slice(0, cursor + 2) }
  const game = {
    names,
    state,
    revision: cursor,
    profiles: hands[index].profiles,
    table_mode: review.table_mode,
    bot_personalities: review.bot_personalities,
  }
  const summaries = React.useMemo(() => hands.map(summarize), [hands])
  const completed = summaries.filter((h) => h.delta !== null)
  const net = completed.reduce((sum, h) => sum + h.delta, 0)
  const { decisions, delta } = summaries[index]
  const prev = decisions.findLast((i) => i < cursor)
  const next = decisions.find((i) => i > cursor)
  const markers = [0, ...events.flatMap((e, i) => (e.cards ? [i - 1] : []))]
  const jump = (i) => {
    setPlaying(false)
    setCursor(i)
  }
  useEffect(() => {
    if (!playing || reading) return
    if (cursor >= length) {
      setPlaying(false)
      return
    }
    const timer = setTimeout(() => setCursor(cursor + 1), 1300 / speed)
    return () => clearTimeout(timer)
  }, [playing, cursor, length, speed, reading])
  return (
    <>
      <PageHeader title="Session review">
        {gameId && <SaveReview gameId={gameId} />}
        <button className="secondary" onClick={exit}>
          {gameId ? "New table" : "Back to saved hands"}
        </button>
      </PageHeader>
      <div className="pageContent">
        <div className="reviewSummary panel">
          <label>
            Review hand
            <select
              value={index}
              onChange={(e) => {
                setIndex(+e.target.value)
                jump(0)
              }}
            >
              {summaries.map((h, i) => (
                <option key={i} value={i}>
                  #{i + 1} · {h.position} ·{" "}
                  {h.delta === null ? "Unfinished" : signed(h.delta) + " chips"}
                </option>
              ))}
            </select>
          </label>
          <span>
            {completed.length} of {hands.length} completed
          </span>
          <strong>
            Net {signed(net)} chips · {signed(+(net / state.big).toFixed(2))} BB
          </strong>
          {completed.length < hands.length && (
            <small>Unfinished hands are excluded from net chips.</small>
          )}
        </div>
        {review.table_mode && (
          <div className="reviewLineup">
            <strong>{tableModes[review.table_mode][0]} table</strong>
            {Object.entries(review.bot_personalities ?? {}).map(([seat, style]) => (
              <span key={seat}>
                {names[seat]} · {personalities[style][0]}
              </span>
            ))}
          </div>
        )}
        <Blinds game={game} />
        <div className="workspace">
          <div className="left">
            <div className="liveSpace">
              <StreetBar state={state} />
              <PokerTable game={game} state={state} />
              <div className="moveRow reviewControls">
                <strong aria-live="polite">
                  {cursor === length
                    ? delta === null
                      ? "Hand stopped here"
                      : "Your result · " + signed(delta) + " chips"
                    : state.actor === state.hero
                      ? "Your decision · " +
                        (state.to_call ? fmt(state.to_call) + " to call" : "Check available")
                      : state.actor
                        ? names[state.actor] + " to act"
                        : "Betting round complete"}
                </strong>
                <div className="inline">
                  <button className="secondary" disabled={prev === undefined} onClick={() => jump(prev)}>
                    Previous decision
                  </button>
                  <button className="secondary" disabled={next === undefined} onClick={() => jump(next)}>
                    Next decision
                  </button>
                </div>
              </div>
            </div>
            <Timeline {...{ cursor, length, markers, jump, playing, setPlaying, speed, setSpeed }} />
            <p className="reviewHint">
              Jump to your decision to simulate alternatives, or step forward to see your move.
            </p>
          </div>
          <div className="reviewDetails">
            {!playing && decisions.includes(cursor) && (
              <DecisionSimulation
                key={index + "-" + cursor}
                endpoint={gameId ? "/v1/play/" + gameId : "/v1/reviews/" + reviewId}
                game={game}
                handNumber={index + 1}
                cursor={cursor}
              />
            )}
            <PlayerReads profiles={game.profiles} names={names} hero={state.hero} />
            <HandLog game={game} jump={jump} />
          </div>
        </div>
      </div>
    </>
  )
}
