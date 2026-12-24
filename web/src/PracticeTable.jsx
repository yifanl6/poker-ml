import React, { useState } from "react"
import { Chip, Card, Portrait } from "./Table"
import { personalities, tableModes } from "./opponents"
import { Blinds } from "./Review"
import { fmt, pct, pretty, seats } from "./hands"

export function PracticeHeader({ small, big, number, mode, children }) {
  return (
    <div className="practiceHead">
      <div>
        <h1>{number ? "Live 6-max table" : "Set up your table"}</h1>
        <div className="gameType">
          NL Hold’em · {fmt(+small)} / {fmt(+big)} · <span>{number ? "Hand #" + number : "6-max"}</span>
          {mode && " · " + tableModes[mode][0]}
        </div>
        <div className="tools">{children}</div>
      </div>
    </div>
  )
}

function Chair({ p, index, game, choose }) {
  const s = game.state
  const hero = p.seat === s.hero
  const turn = p.seat === s.actor
  const bot = seats.filter((seat) => seat !== s.hero).indexOf(p.seat)
  const style = personalities[game.bot_personalities?.[p.seat]]
  const cards = hero ? s.hero_cards : s.result?.shown[p.seat]?.cards
  const status = choose
    ? hero
      ? "You"
      : "Bot"
    : p.folded
      ? "Folded"
      : p.all_in
        ? "All-in"
        : turn
          ? "Turn"
          : s.result?.awards[index]
            ? "Paid"
            : p.last_action && !p.last_action.includes("blind")
              ? pretty(p.last_action)
              : "In hand"
  const Tag = choose ? "button" : "div"
  return (
    <div
      className={[
        "chair",
        "spot" + ((index + 1) % 6),
        hero ? "hero" : "",
        turn ? "onTurn" : "",
        p.folded ? "out" : "",
      ].join(" ")}
    >
      {!p.folded && (!choose || hero) && (
        <div className="pocket">
          {[0, 1].map((i) => (cards?.[i] ? <Card key={i} code={cards[i]} /> : <i key={i} />))}
        </div>
      )}
      <Tag
        className="nameplate"
        {...(choose
          ? { type: "button", "aria-label": "Take seat " + (index + 1), onClick: () => choose(p.seat) }
          : {})}
      >
        <Portrait id={hero ? 5 : bot} />
        <span className="chairData">
          <span>
            <b title={game.names[p.seat]}>{game.names[p.seat]}</b>
            <em className={p.position}>{p.position}</em>
          </span>
          <span>
            <span>{fmt(p.stack)}</span>
            <span className={p.folded ? "chairStatus foldLabel" : "chairStatus"}>{status}</span>
          </span>
          {style && (
            <small className="botStyle" title={style[1]}>
              {style[0]}
            </small>
          )}
          {!hero && game.table_mode === "hidden" && <small className="botStyle">Hidden</small>}
        </span>
      </Tag>
      {p.position === "BTN" && (
        <span className="dealer" title="Dealer">
          D
        </span>
      )}
      {p.street_commitment > 0 && (
        <span className="committed">
          <Chip size={13} color="#bdbbff" />
          {fmt(p.street_commitment)}
        </span>
      )}
    </div>
  )
}

export function PracticeTable({ game, choose }) {
  const s = game.state
  return (
    <div className="arena">
      <div className="oval" aria-label="Six-seat poker table">
        <div className="cloth" />
        <div className="community">
          <div className="potCount">
            <Chip color="#50e8b5" />
            <Chip color="#c1baff" />
            {s.result ? "Paid" : "Pot"} <b>{fmt(s.result?.total ?? s.pot)}</b>
          </div>
          <div className="sharedCards">
            {["", "FLOP", "", "TRN", "RIV"].map((label, i) =>
              s.board[i] ? (
                <Card key={i} code={s.board[i]} />
              ) : (
                <span className="streetSlot" key={i}>
                  {label}
                </span>
              ),
            )}
          </div>
          <div className="feltBrand">RIVERLENS</div>
        </div>
        {s.players.map((p, i) => (
          <Chair key={p.seat} p={p} index={i} game={game} choose={choose} />
        ))}
      </div>
    </div>
  )
}

function Responses({ move, game }) {
  const r = move.reply
  return (
    <section>
      <div className="spread">
        <h3>Opponent response</h3>
        <span className="modelTag">
          {personalities[game.bot_personalities?.[r.seat]]?.[0] ?? "Bot model"}
        </span>
      </div>
      <p>
        {game.names[r.seat]} facing your {move.action} {move.action === "raise" ? "to " : ""}
        {fmt(move.to)}
      </p>
      {[
        [r.call, "Call"],
        [r.raise_to, "Raise"],
        [r.fold, "Fold"],
      ].map(([n, label]) => (
        <div key={label} className="forecast">
          <span>{label}</span>
          <div>
            <i style={{ width: pct(n) }} />
          </div>
          <span>{pct(n)}</span>
        </div>
      ))}
    </section>
  )
}

export function Insights({ game, report, retry }) {
  const [size, setSize] = useState(null)
  const s = game.state
  const me = s.players.find((p) => p.seat === s.hero)
  const best = report?.values?.reduce((a, b) =>
    b.ev_bb > a.ev_bb || (a.ev_bb === b.ev_bb && b.action === "check") ? b : a,
  )
  const selected =
    report?.values?.find((v) => v.to && v.to === size) ?? report?.values?.find((v) => v.reply)
  return (
    <aside className="playInsights">
      {report?.error ? (
        <section>
          <p role="alert">{report.error}</p>
          <button className="secondary" onClick={retry}>
            Retry analysis
          </button>
        </section>
      ) : !report ? (
        <section role="status">Estimating equity…</section>
      ) : (
        <>
          <section>
            <div className="spread">
              <h3>Hero equity</h3>
              <span className="modelTag">
                {fmt(report.deals)} {report.exact ? "deals · exact" : "sims"}
              </span>
            </div>
            <div className="equityPair">
              <div>
                <b>{report.current_ahead == null ? "—" : pct(report.current_ahead)}</b>
                <small>Ahead now{s.board.length === 0 ? " · postflop" : ""}</small>
              </div>
              <div>
                <b>{pct(report.equity)}</b>
                <small>Showdown equity</small>
              </div>
            </div>
          </section>
          <section>
            <div className="spread">
              <h3>Action values</h3>
              <small>EV in BB</small>
            </div>
            <div className="playValues">
              {report.values.map((v) => {
                const Row = v.reply ? "button" : "div"
                const label =
                  pretty(v.action) +
                  (v.to ? " " + fmt(v.to) : v.action === "call" ? " " + fmt(s.to_call) : "")
                return (
                  <Row
                    key={label}
                    className={v === best ? "topEV" : ""}
                    {...(v.reply
                      ? {
                          "aria-label": "Preview response to " + label,
                          "aria-pressed": v === selected,
                          onClick: () => setSize(v.to),
                        }
                      : {})}
                  >
                    {label}
                    {v === best && <em>Best EV</em>}
                    <b>
                      {v.ev_bb > 0 ? "+" : ""}
                      {v.ev_bb.toFixed(2)} BB
                    </b>
                  </Row>
                )
              })}
            </div>
          </section>
          {selected && <Responses move={selected} game={game} />}
          <div className="assumptions">
            {game.table_mode === "hidden" && (
              <p>Forecasts use public actions without the hidden styles.</p>
            )}
            {selected && <p>Select a wager above to compare bot responses.</p>}
            <p>
              Estimated EV counts raises as calls and assumes no later betting. Actual play can differ.
            </p>
          </div>
        </>
      )}
      <section className="mySeat">
        <div className="inline">
          {s.hero_cards.map((c) => (
            <Card key={c} code={c} small />
          ))}
          <strong>
            {game.names[s.hero]} · Seat {seats.indexOf(s.hero) + 1} · {me.position}
          </strong>
        </div>
        <Blinds game={game} />
      </section>
    </aside>
  )
}
