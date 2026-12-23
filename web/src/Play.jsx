import React, { useEffect, useRef, useState } from "react"
import { Moves } from "./Controls"
import { CardPicker, PokerTable } from "./Table"
import { Modal } from "./Modal"
import { Review, Blinds, HandLog } from "./Review"
import { seats, positions, pretty, request } from "./hands"

const storageKey = "riverlens.play"
const chairs = ["Lower left", "Upper left", "Top", "Upper right", "Lower right", "Bottom"]

function Setup({ start, busy, cancel, initial, ended }) {
  const [selected, setSelected] = useState(initial?.cards?.match(/../g) || [])
  const [custom, setCustom] = useState(!!initial?.bot_stacks)
  const [chips, setChips] = useState(initial?.chips ?? 10000)
  const [small, setSmall] = useState(initial?.small ?? 50)
  const [big, setBig] = useState(initial?.big ?? 100)
  const [name, setName] = useState(initial?.name ?? "You")
  const limits = { type: "number", min: 1, max: 1000000000, step: 1 }
  const valid = name.trim() && +small > 0 && +small < +big && selected.length !== 1

  function submit(event) {
    event.preventDefault()
    if (!valid || busy) return
    const data = new FormData(event.currentTarget)
    start({
      name: name.trim(),
      chips: +chips,
      small: +small,
      big: +big,
      seat: data.get("seat") || null,
      cards: selected.join("") || null,
      bot_stacks: custom ? data.getAll("bot").map((v) => Number(v || chips)) : null,
    })
  }

  return (
    <form className="panel playSetup" onSubmit={submit}>
      <div className="setupGrid">
        <label>
          Your name
          <input required maxLength={24} value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <label>
          Starting chips
          <input {...limits} required value={chips} onChange={(e) => setChips(e.target.value)} />
        </label>
        <label>
          Small blind
          <input {...limits} required value={small} onChange={(e) => setSmall(e.target.value)} />
        </label>
        <label>
          Big blind
          <input {...limits} required value={big} onChange={(e) => setBig(e.target.value)} />
        </label>
        <label>
          Starting seat
          <select name="seat" defaultValue={initial?.seat || ""}>
            <option value="">Random seat</option>
            {seats.map((seat, i) => (
              <option key={seat} value={seat}>
                {i + 1} · {chairs[i]} · {positions[i]}
              </option>
            ))}
          </select>
        </label>
      </div>
      {+small >= +big && <small role="alert">The big blind must exceed the small blind.</small>}
      <label className="inline">
        <input type="checkbox" checked={custom} onChange={(e) => setCustom(e.target.checked)} />
        Set individual bot stacks
      </label>
      {custom && (
        <div className="setupGrid">
          {["Alex", "Maya", "Leo", "Sam", "Nina"].map((bot, i) => (
            <label key={bot}>
              {bot}
              <input
                {...limits}
                name="bot"
                placeholder={String(chips)}
                defaultValue={initial?.bot_stacks?.[i]}
              />
            </label>
          ))}
        </div>
      )}
      <div className="spread">
        <strong>Your first hand</strong>
        <button
          type="button"
          className="secondary"
          disabled={!selected.length}
          onClick={() => setSelected([])}
        >
          Random cards
        </button>
      </div>
      <small>
        {!selected.length
          ? "Leave empty for a random deal or choose two cards."
          : selected.length === 1
            ? "Choose one more card."
            : "Selected " + selected.join(" · ")}
      </small>
      <CardPicker selected={selected} setSelected={setSelected} />
      <div className="spread">
        <button className="primary" disabled={!valid || busy}>
          Deal hand
        </button>
        {cancel && (
          <button type="button" className="secondary" disabled={busy} onClick={cancel}>
            {ended ? "Back to review" : "Resume table"}
          </button>
        )}
      </div>
    </form>
  )
}

function LiveTable({ game, step, busy, change, end }) {
  const s = game.state
  const busted = s.players.filter((p) => !p.stack)
  const paused = game.status === "paused"
  return (
    <>
      <div className="heading">
        <h1>Hand #{game.number}</h1>
        <div className="tools">
          <button
            className="secondary"
            disabled={busy}
            onClick={() => step(paused ? "resume" : "pause")}
          >
            {paused ? "Resume" : "Pause"}
          </button>
          <button className="fold" disabled={busy} onClick={end}>
            End game
          </button>
          <button className="secondary" disabled={busy} onClick={change}>
            New table
          </button>
        </div>
      </div>
      <Blinds game={game} />
      <div className="workspace">
        <div className="left">
          <div className="playingArea panel">
            <div className="tableTop">
              <span className="pill">{pretty(s.street)}</span>
            </div>
            <PokerTable game={game} state={s} />
            {paused ? (
              <div className="moveRow" role="status">
                <strong>Game paused</strong>
                <span>
                  {s.result
                    ? "Between hands"
                    : s.actor
                      ? game.names[s.actor] + " to act"
                      : "Before the next street"}
                </span>
              </div>
            ) : s.result ? (
              <div className="moveRow">
                <strong>
                  {busted.length
                    ? busted.map((p) => game.names[p.seat]).join(", ") +
                      " will rebuy at starting stacks."
                    : "Stacks carry over"}
                </strong>
                <button disabled={busy} className="primary" onClick={() => step("next")}>
                  {busted.length ? "Rebuy & next hand" : "Next hand"}
                </button>
              </div>
            ) : s.actor === s.hero ? (
              <div inert={busy}>
                <Moves key={game.revision} state={s} game={game} onMove={step} />
              </div>
            ) : (
              <div className="moveRow" role="status">
                {s.actor ? game.names[s.actor] + " to act…" : "Dealing…"}
              </div>
            )}
          </div>
        </div>
        <HandLog game={game} />
      </div>
    </>
  )
}

export function PlayPage() {
  const [game, setGame] = useState(null)
  const [initial, setInitial] = useState(null)
  const [confirmEnd, setConfirmEnd] = useState(false)
  const [editing, setEditing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [resumeId, setResumeId] = useState(() => sessionStorage.getItem(storageKey))
  const pending = useRef(false)

  useEffect(() => {
    if (!resumeId) return
    const controller = new AbortController()
    request("/v1/play/" + resumeId, undefined, "GET", controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return
        setGame(data)
        setError("")
        setResumeId(null)
      })
      .catch((e) => {
        if (controller.signal.aborted) return
        if (e.status === 404) {
          sessionStorage.removeItem(storageKey)
          setGame(null)
        }
        setError(e.message)
        setResumeId(null)
      })
    return () => controller.abort()
  }, [resumeId])

  async function update(path, body) {
    if (pending.current) return
    pending.current = true
    setBusy(true)
    setError("")
    try {
      const data = await request(path, body)
      sessionStorage.setItem(storageKey, data.id)
      setGame(data)
      setEditing(false)
    } catch (e) {
      setError(e.message)
    } finally {
      pending.current = false
      setBusy(false)
    }
  }
  const step = (action, to) =>
    update("/v1/play/" + game.id + "/step", { revision: game.revision, action, to })
  useEffect(() => {
    if (!game || game.status !== "active" || confirmEnd || editing || busy || error || resumeId) return
    const s = game.state
    if (s.result || s.actor === s.hero) return
    const fast = s.players.find((p) => p.seat === s.hero).folded
    const timer = setTimeout(() => step("advance"), fast ? 125 : 500)
    return () => clearTimeout(timer)
  }, [game, confirmEnd, editing, busy, error, resumeId])

  if (resumeId)
    return (
      <main>
        <p role="status">Resuming your table…</p>
      </main>
    )
  return (
    <main className="playPage">
      {error && (
        <div className="error" role="alert">
          {error}
          {sessionStorage.getItem(storageKey) && (
            <button
              onClick={() => {
                setEditing(false)
                setResumeId(sessionStorage.getItem(storageKey))
              }}
            >
              Refresh table
            </button>
          )}
        </div>
      )}
      {!game || editing ? (
        <>
          <div className="heading">
            <h1>Play</h1>
            <span>6 seats · You and five bots</span>
          </div>
          <Setup
            initial={initial}
            ended={game?.status === "ended"}
            busy={busy}
            start={(config) => {
              setInitial(config)
              update("/v1/play", config)
            }}
            cancel={
              game &&
              (() => {
                setEditing(false)
                setError("")
              })
            }
          />
        </>
      ) : game.status === "ended" ? (
        <Review review={game.review} gameId={game.id} exit={() => setEditing(true)} />
      ) : (
        <LiveTable
          game={game}
          step={step}
          busy={busy || !!error}
          change={() => setEditing(true)}
          end={() => setConfirmEnd(true)}
        />
      )}
      {confirmEnd && (
        <Modal title="End this game?" close={() => setConfirmEnd(false)}>
          <p>
            You can review every hand after ending the game. You won’t be able to resume play at this
            table.
          </p>
          {!game.state.result && (
            <p>This hand will be marked unfinished and excluded from your net chips.</p>
          )}
          <div className="spread">
            <button className="secondary" onClick={() => setConfirmEnd(false)}>
              Cancel
            </button>
            <button
              className="fold"
              onClick={() => {
                setConfirmEnd(false)
                step("end")
              }}
            >
              End and review
            </button>
          </div>
        </Modal>
      )}
    </main>
  )
}
