import React, { useState } from "react"
import {
  Activity,
  History,
  ChevronDown,
  ChevronUp,
  ChartNoAxesColumn,
  Users,
  BrainCircuit,
  Trophy,
} from "lucide-react"
import { Term } from "./Glossary"
import { fmt, pct, pretty, describe, streetNames, nameOf } from "./hands"

function Ring({ n, title, color }) {
  return (
    <div className="metric">
      <div className="ring">
        <svg viewBox="0 0 100 100">
          <circle cx="50" cy="50" r="44" stroke="#2b3647" />
          <circle
            cx="50"
            cy="50"
            r="44"
            stroke={color}
            pathLength="100"
            strokeDasharray={n * 100 + " 100"}
            strokeLinecap="round"
          />
        </svg>
        <strong>{pct(n)}</strong>
      </div>
      <Term name={title === "Ahead now" ? title : "Equity"}>{title}</Term>
    </div>
  )
}
function Values({ analysis: a, reply, setReply }) {
  const [show, setShow] = useState(false)
  const values = a.values,
    aggr = values.filter((v) => v.to),
    passive = values.filter((v) => !v.to)
  const best = a.best_eligible_move
  const supported = aggr.filter((v) => v.eligible)
  const highest = supported.sort((a, b) => b.ev_bb - a.ev_bb)[0]
  const display = (v, label, expand = false) => (
    <button
      key={v.move}
      className={"valueRow " + (v.move === best ? "best " : "") + (expand ? "expandable" : "")}
      disabled={!expand}
      onClick={() => setShow(!show)}
    >
      <span>
        {label}
        {expand && (show ? <ChevronUp /> : <ChevronDown />)}
      </span>
      {v.move === best && <em>Best EV</em>}
      {!v.eligible && !expand && <small>{v.support === "outside" ? "Outside range" : "Sparse"}</small>}
      <b className={v.ev_bb < 0 ? "loss" : ""}>
        {v.ev_bb > 0 ? "+" : ""}
        {v.ev_bb.toFixed(2)} <small>BB</small>
      </b>
    </button>
  )
  return (
    <div className="block">
      <div className="spread">
        <h3>
          <ChartNoAxesColumn />
          Action values
        </h3>
        <small>
          <Term name="EV" /> in <Term name="BB" />
        </small>
      </div>
      {passive.map((v) => display(v, pretty(v.action) + (v.cost ? " " + fmt(v.cost) : "")))}
      {aggr.length > 0 &&
        (highest ? (
          display(highest, pretty(highest.move), true)
        ) : (
          <button className="valueRow expandable" onClick={() => setShow(!show)}>
            <span>
              {pretty(aggr[0].action)} {show ? <ChevronUp /> : <ChevronDown />}
            </span>
            <span className="warning">Limited data</span>
          </button>
        ))}
      {show && (
        <div className="extra">
          {aggr.filter((v) => v !== highest).map((v) => display(v, fmt(v.to)))}
          <p>
            A ranked size must be inside the observed range with at least 30 nearby hands from 10
            recording families.
          </p>
        </div>
      )}
      <details className="assumptions">
        <summary>Simulation settings</summary>
        <div className="spread">
          Response to a new wager
          <select
            aria-label="Reply to further aggression"
            value={reply}
            onChange={(e) => setReply(e.target.value)}
          >
            <option value="fold">Fold</option>
            <option value="call">Call</option>
          </select>
        </div>
        <p>
          Sizes with limited data are excluded from ranking. One more opposing bet or raise at half pot,
          then no later betting. Values depend on the assumed responses.{" "}
          {a.equity.method === "exact"
            ? "Exact heads-up river enumeration."
            : fmt(a.equity.deals) +
              " simulated deals. Equity standard error " +
              pct(a.equity.showdown_mc_se) +
              "."}
        </p>
      </details>
    </div>
  )
}
function ActionLog({ game, jump }) {
  const events = describe(game.hand.actions)
  return (
    <div className="log">
      <button onClick={() => jump(0)}>
        <span>Start of hand</span>
        <b>Blinds 50 / 100</b>
      </button>
      {events.map((e) => (
        <button
          key={e.index}
          onClick={() => jump(e.index)}
          className={
            (e.index === game.cursor ? "current " : e.index > game.cursor ? "future " : "") +
            (e.seat === "d" ? "street" : "")
          }
        >
          <span>
            <small>{e.index}</small>
            {e.seat === "d" ? streetNames[e.stage] : nameOf(game, e.seat)}
          </span>
          <b>{e.text}</b>
        </button>
      ))}
    </div>
  )
}
export function Analysis({ game, result, jump, reply, setReply, busy }) {
  const [log, setLog] = useState(false)
  const { state: s, gru, public_action: act, equity: eq } = result
  return (
    <aside className="panel analysis">
      <div className="tabs">
        <button className={!log ? "selected" : ""} onClick={() => setLog(false)}>
          <Activity />
          Analysis
        </button>
        <button className={log ? "selected" : ""} onClick={() => setLog(true)}>
          <History />
          Action log
        </button>
      </div>
      {s.result && (
        <div className="block neural">
          <h3>
            <Trophy />
            Hand result
          </h3>
          <div className="spread">
            {s.result.name}
            <b>+{fmt(s.result.profit)} net</b>
          </div>
          <p>
            {s.status === "showdown" ? "Showdown" : "Won by folds"} · {fmt(s.result.total)} chips paid.
            {s.result.refund > 0 && " " + fmt(s.result.refund) + " uncalled chips returned."}
          </p>
        </div>
      )}
      {log ? (
        <ActionLog game={game} jump={jump} />
      ) : s.result ? null : (
        <>
          {eq && (
            <div className="block overview">
              <div className="spread">
                <h3>
                  <Term name="Equity">Hero equity</Term>
                </h3>
                <span className="method">
                  <Term name="Sims">{eq.method === "exact" ? "Exact" : fmt(eq.deals) + " sims"}</Term>
                </span>
              </div>
              <div className="rings">
                <Ring title="Ahead now" n={eq.current_ahead} color="#829efa" />
                <Ring title="Showdown equity" n={eq.showdown_share} color="#46dfb4" />
              </div>
            </div>
          )}
          {gru && (
            <div className="block neural">
              <h3>
                <BrainCircuit />
                <Term name="GRU">GRU prediction</Term>
              </h3>
              <div className="spread">
                {gru.target === "target_bet" ? nameOf(game, gru.opponent) + " bets" : "Hero ahead now"}
                <b>{pct(gru.probability)}</b>
              </div>
              <small>Heads-up · three-model ensemble</small>
            </div>
          )}
          {eq ? (
            <>
              <Values analysis={result} reply={reply} setReply={setReply} />
              <div className="block ranges">
                <h3>
                  <Users />
                  <Term name="Range">Opponent ranges</Term>
                </h3>
                {Object.entries(eq.top_range_classes).map(([seat, hands]) => (
                  <div key={seat} className="rangeLine">
                    <div className="spread">
                      <strong>{nameOf(game, seat)}</strong>
                      <small>
                        <Term name={s.players.find((p) => p.seat === seat).position} />
                      </small>
                    </div>
                    <div className="combos">
                      {Object.entries(hands).map(([pair, v]) => (
                        <span key={pair}>
                          {pair}
                          <small>{pct(v)}</small>
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
                <p>Top five estimated starting hand classes per opponent.</p>
              </div>
            </>
          ) : act ? (
            <div className="block rates">
              <h3>{nameOf(game, act.actor)} · next action</h3>
              {Object.entries(act.probabilities)
                .filter(([key, n]) => n > 0)
                .map(([key, n]) => (
                  <div key={key}>
                    <div className="spread">
                      {pretty(key)}
                      <strong>{pct(n)}</strong>
                    </div>
                    <div className="bar">
                      <i style={{ width: pct(n) }} />
                    </div>
                  </div>
                ))}
              <p>
                Public action model · {fmt(Object.values(act.context_counts).reduce((a, b) => a + b, 0))}{" "}
                related training decisions. These frequencies exclude hero's cards.
              </p>
              {busy ? (
                <p>Calculating action values…</p>
              ) : (
                <p>See equity and values at hero’s next postflop decision.</p>
              )}
            </div>
          ) : (
            <div className="block">
              <h3>{s.status === "awaiting_board" ? "Waiting for cards" : "Hand complete"}</h3>
              <p>
                {s.status === "awaiting_board"
                  ? "Deal the next street or advance the replay."
                  : "The opponent’s cards are unknown on this line, so the winner can’t be determined."}
              </p>
            </div>
          )}
        </>
      )}
    </aside>
  )
}
