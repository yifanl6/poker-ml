import React, { useState } from "react"
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  Layers,
  Undo2,
} from "lucide-react"
import { fmt, streetNames, describe, nameOf, pretty } from "./hands"

export function Playback({ game, jump, playing, setPlaying, speed, setSpeed }) {
  const actions = game.hand.actions,
    length = actions.length,
    cursor = game.cursor
  const events = describe(actions)
  const markers = [0, ...events.filter((e) => e.seat === "d").map((e) => e.index)]
  const active = markers.filter((i) => i <= cursor).length - 1
  return (
    <section className="playback panel">
      <div className="controls">
        <button aria-label="First action" disabled={!cursor} onClick={() => jump(0)}>
          <SkipBack />
        </button>
        <button aria-label="Previous action" disabled={!cursor} onClick={() => jump(cursor - 1)}>
          <ChevronLeft />
        </button>
        <button
          className="play"
          disabled={!length}
          aria-label={playing ? "Pause" : "Play"}
          onClick={() => {
            if (cursor === length) jump(0)
            setPlaying(!playing)
          }}
        >
          {playing ? <Pause /> : <Play />}
        </button>
        <button aria-label="Next action" disabled={cursor === length} onClick={() => jump(cursor + 1)}>
          <ChevronRight />
        </button>
        <button aria-label="Last action" disabled={cursor === length} onClick={() => jump(length)}>
          <SkipForward />
        </button>
      </div>
      <div className="track">
        <div className="markers">
          {streetNames.map((street, i) => (
            <button
              key={street}
              className={i === active ? "on" : ""}
              disabled={markers[i] === undefined}
              onClick={() => jump(markers[i])}
            >
              {street}
            </button>
          ))}
        </div>
        <input
          aria-label="Replay position"
          type="range"
          min="0"
          max={length}
          value={cursor}
          disabled={!length}
          onChange={(e) => jump(+e.target.value)}
          style={{ "--pct": (length ? (100 * cursor) / length : 0) + "%" }}
        />
      </div>
      <div className="count">
        {cursor} <span>/ {length}</span>
      </div>
      <button
        className="speed"
        aria-label="Change playback speed"
        onClick={() => setSpeed(speed === 2 ? 0.5 : speed === 0.5 ? 1 : 2)}
      >
        {speed}×
      </button>
    </section>
  )
}
export function Moves({ game, state: s, append, deal, reset }) {
  const [open, setOpen] = useState(false)
  const [amount, setAmount] = useState(s.min_to)
  const wager = s.legal_actions.find((a) => a === "bet" || a === "raise")
  const me = s.actor === s.hero,
    price = s.to_call
  const valid = Number.isInteger(amount) && amount >= s.min_to && amount <= s.max_to
  const send = (action) => {
    setOpen(false)
    append(s.actor + " " + action)
  }
  if (!s.actor)
    return (
      <div className="moveRow">
        <strong>
          {s.status === "awaiting_board"
            ? "Betting round complete"
            : s.status === "showdown"
              ? "Showdown · pot unawarded"
              : nameOf(game, s.players.find((p) => !p.folded).seat) + " wins the pot"}
        </strong>
        {s.status === "awaiting_board" ? (
          <button className="primary" onClick={deal}>
            <Layers />
            Deal {streetNames[streetNames.indexOf(pretty(s.street)) + 1]}
          </button>
        ) : (
          <button className="secondary" onClick={reset}>
            <Undo2 />
            Replay hand
          </button>
        )}
      </div>
    )
  return (
    <div className="moveRow">
      <div className="acting">
        <span className="spark"></span>
        <div>
          <strong>{me ? "Your action" : nameOf(game, s.actor) + " to act"}</strong>
          <small>{price ? fmt(price) + " to call" : "No bet to call"}</small>
        </div>
      </div>
      <div className="moveBtns">
        {price > 0 && (
          <button className="fold" onClick={() => send("f")}>
            Fold
          </button>
        )}
        <button className="primary" onClick={() => send("cc")}>
          {price ? "Call " + fmt(price) : "Check"}
        </button>
        {wager && (
          <button className="raise" aria-expanded={open} onClick={() => setOpen(!open)}>
            {pretty(wager)} <ChevronDown size={16} />
          </button>
        )}
      </div>
      {open && (
        <div className="sizeBox pop">
          <div className="spread">
            <label htmlFor="total">{pretty(wager)} to</label>
            <input
              id="total"
              type="number"
              value={amount ?? ""}
              min={s.min_to}
              max={s.max_to}
              onChange={(e) => setAmount(e.target.value === "" ? null : +e.target.value)}
            />
          </div>
          <input
            aria-label="Wager total"
            type="range"
            min={s.min_to}
            max={s.max_to}
            value={amount ?? s.min_to}
            onChange={(e) => setAmount(+e.target.value)}
          />
          <div className="presets">
            {[
              ["Min", s.min_to],
              ["½ pot", Math.round(0.5 * (s.pot + price))],
              ["Pot", s.pot + price],
              ["All-in", s.max_to],
            ].map(([label, v], i) => (
              <button
                key={label}
                onClick={() =>
                  setAmount(
                    Math.min(
                      s.max_to,
                      Math.max(
                        s.min_to,
                        (i === 1 || i === 2
                          ? s.players.find((p) => p.seat === s.actor).street_commitment + price
                          : 0) + v,
                      ),
                    ),
                  )
                }
              >
                {label}
              </button>
            ))}
          </div>
          <button disabled={!valid} className="primary" onClick={() => send("cbr " + amount)}>
            {valid
              ? pretty(wager) + " to " + fmt(amount)
              : "Enter " + fmt(s.min_to) + "–" + fmt(s.max_to)}
          </button>
        </div>
      )}
    </div>
  )
}
