import React, { useEffect, useRef, useState } from "react"
import { PageHeader } from "./PageHeader"
import { Moves } from "./Controls"
import { CardPicker, PokerTable, StreetBar } from "./Table"
import { History, Pause, Play, Plus, Square, Shuffle } from "lucide-react"
import { loadInsights } from "./liveInsights"
import { PracticeHeader, Insights } from "./PracticeTable"
import { PlayerReads } from "./PlayerReads"
import { personalities, tableModes } from "./opponents"
import "./practice.css"
import { GlossaryContext, Term } from "./Glossary"
import { Modal } from "./Modal"
import { Review, Blinds, HandLog } from "./Review"
import { seats, positions, pretty, request, fmt } from "./hands"

const storageKey = "riverlens.play"
const chairs = ["Lower left", "Upper left", "Top", "Upper right", "Lower right", "Bottom"]

function Setup({ start, busy, cancel, initial, ended }) {
  const [selected, setSelected] = useState(initial?.cards?.match(/../g) || [])
  const [custom, setCustom] = useState(!!initial?.bot_stacks)
  const [mode, setMode] = useState(initial?.table_mode ?? "mixed")
  const [styles, setStyles] = useState(initial?.bot_personalities ?? Array(5).fill("balanced"))
  const [chips, setChips] = useState(initial?.chips ?? 10000)
  const [small, setSmall] = useState(initial?.small ?? 50)
  const [big, setBig] = useState(initial?.big ?? 100)
  const [name, setName] = useState(initial?.name ?? "You")
  const [seat, setSeat] = useState(initial?.seat || "")
  const [bots, setBots] = useState(initial?.bot_stacks ?? ["", "", "", "", ""])
  const hero = seat || "p6"
  const names = ["Alex", "Maya", "Leo", "Sam", "Nina"]
  const others = seats.filter((s) => s !== hero)
  const preview = {
    table_mode: mode,
    bot_personalities:
      mode === "custom" ? Object.fromEntries(others.map((s, i) => [s, styles[i]])) : null,
    names: Object.fromEntries(
      seats.map((s) => [s, s === hero ? name.trim() || "You" : names[others.indexOf(s)]]),
    ),
    state: {
      hero,
      big: +big,
      small: +small,
      hero_cards: selected,
      board: [],
      pot: 0,
      players: seats.map((s, i) => ({
        seat: s,
        position: positions[i],
        stack: custom && s !== hero ? Number(bots[others.indexOf(s)] || chips) : +chips,
      })),
    },
  }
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
      table_mode: mode,
      bot_personalities: mode === "custom" ? styles : null,
      bot_stacks: custom ? data.getAll("bot").map((v) => Number(v || chips)) : null,
    })
  }

  return (
    <>
      <PracticeHeader small={small} big={big}>
        {cancel && (
          <button type="button" className="secondary" disabled={busy} onClick={cancel}>
            {ended ? "Back to review" : "Resume table"}
          </button>
        )}
      </PracticeHeader>
      <div className="pageContent practiceGrid previewGrid">
        <div className="liveSpace">
          <div className="streetBar">
            <span>Table preview</span> You and five bots
          </div>
          <PokerTable game={preview} state={preview.state} choose={setSeat} />
          <div className="seatHint">
            <span className="spark" />
            {seat
              ? "Seat " + seat.slice(1) + " selected · " + positions[seats.indexOf(seat)]
              : "Random seat · Your position will be drawn on deal"}
          </div>
        </div>
        <form className="tableSettings" onSubmit={submit}>
          <div className="panel playSetup">
            <h3>Table settings</h3>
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
                <select name="seat" value={seat} onChange={(e) => setSeat(e.target.value)}>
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
            <div className="opponentSetup">
              <label>
                Table mode
                <select
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                  aria-describedby="modeDetails"
                >
                  {Object.entries(tableModes).map(([key, [label]]) => (
                    <option key={key} value={key}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
              <small id="modeDetails">
                {tableModes[mode][1]} Styles stay fixed until you start a new table.
              </small>
              {mode === "custom" &&
                names.map((bot, i) => (
                  <label className="botChoice" key={bot}>
                    {bot}
                    <select
                      aria-label={bot + " personality"}
                      value={styles[i]}
                      onChange={(e) =>
                        setStyles(styles.map((value, j) => (i === j ? e.target.value : value)))
                      }
                    >
                      {Object.entries(personalities).map(([key, [label]]) => (
                        <option key={key} value={key}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
              <details>
                <summary>How the six styles play</summary>
                {Object.entries(personalities).map(([key, [label, description]]) => (
                  <p key={key}>
                    <strong>{label}</strong> · {description}
                  </p>
                ))}
              </details>
            </div>
            <label className="inline">
              <input type="checkbox" checked={custom} onChange={(e) => setCustom(e.target.checked)} />
              Set individual bot stacks
            </label>
            {custom && (
              <div className="setupGrid">
                {names.map((bot, i) => (
                  <label key={bot}>
                    {bot}
                    <input
                      {...limits}
                      name="bot"
                      placeholder={String(chips)}
                      value={bots[i]}
                      onChange={(e) => setBots(bots.map((b, j) => (i === j ? e.target.value : b)))}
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
                <Shuffle />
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
            <p>Select any seat on the table to sit there, or keep the starting seat random.</p>
          </div>
          <button type="submit" className="primary" disabled={!valid || busy}>
            <Plus />
            Deal hand
          </button>
        </form>
      </div>
    </>
  )
}

function LiveTable({ game, step, busy, change, end }) {
  const s = game.state
  const busted = s.players.filter((p) => !p.stack)
  const paused = game.status === "paused"
  const turn = !paused && s.actor === s.hero && !s.result
  const [log, setLog] = useState(false)
  const [insights, setInsights] = useState(null)
  const [attempt, retry] = useState(0)
  const report = insights?.revision === game.revision ? insights : null
  useEffect(() => {
    if (!turn) return
    const controller = new AbortController()
    const { signal } = controller
    loadInsights(game.id, game.revision, signal, (data) => {
      if (!signal.aborted) setInsights(data)
    }).catch((e) => {
      if (signal.aborted) return
      setInsights((previous) => ({
        ...(previous?.revision === game.revision ? previous : {}),
        revision: game.revision,
        error: e.message,
      }))
    })
    return () => controller.abort()
  }, [game.id, game.revision, turn, attempt])
  const recent = s.events.at(-1)
  const quick =
    s.min_to == null
      ? []
      : [
          ...new Set(
            [0.5, 0.75].map((f) =>
              Math.max(s.min_to, Math.min(s.max_to, s.high + Math.round(f * (s.pot + s.to_call)))),
            ),
          ),
        ]
  return (
    <>
      <PracticeHeader small={s.small} big={s.big} number={game.number} mode={game.table_mode}>
        <button className="secondary" disabled={busy} onClick={() => step(paused ? "resume" : "pause")}>
          {paused ? <Play /> : <Pause />}
          {paused ? "Resume" : "Pause"}
        </button>
        <button className="secondary" disabled={busy} onClick={end}>
          <Square />
          End game
        </button>
        <button className="primary" disabled={busy} onClick={change}>
          <Plus />
          New table
        </button>
      </PracticeHeader>
      <div className="pageContent practiceGrid">
        <div className="liveSpace">
          <StreetBar state={s}>
            {turn && !!report?.pot_ratio && (
              <span>
                <Term name="Pot odds">Pot odds {report.pot_ratio.toFixed(1)} : 1</Term>
              </span>
            )}
            <span className="latest">
              {recent.seat && game.names[recent.seat] + " · "}
              {pretty(recent.action)} {recent.amount ? fmt(recent.amount) : ""}
            </span>
            {turn && (
              <button
                className="logSwitch"
                aria-pressed={log}
                onClick={() => setLog(!log)}
                aria-label={log ? "Show analysis" : "Show action log"}
                title={log ? "Show analysis" : "Show action log"}
              >
                <History />
              </button>
            )}
          </StreetBar>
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
                  ? busted.map((p) => game.names[p.seat]).join(", ") + " will rebuy at starting stacks."
                  : "Stacks carry over"}
              </strong>
              <button disabled={busy} className="primary" onClick={() => step("next")}>
                <Plus />
                {busted.length ? "Rebuy & next hand" : "Next hand"}
              </button>
            </div>
          ) : turn ? (
            <div inert={busy}>
              <Moves key={game.revision} game={game} state={s} onMove={step} quick={quick} />
            </div>
          ) : (
            <div className="moveRow" role="status">
              {s.actor ? game.names[s.actor] + " to act…" : "Dealing…"}
            </div>
          )}
        </div>
        {turn && !log ? (
          <Insights
            key={game.revision}
            game={game}
            report={report}
            retry={() => {
              setInsights((previous) => (previous?.deals ? { ...previous, error: null } : null))
              retry(attempt + 1)
            }}
          />
        ) : (
          <div className="liveLog">
            <HandLog game={game} />
            <Blinds game={game} />
            <PlayerReads profiles={game.profiles} names={game.names} hero={s.hero} />
          </div>
        )}
      </div>
    </>
  )
}

export function PlayPage() {
  const { reading } = React.useContext(GlossaryContext)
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
    if (
      reading ||
      !game ||
      game.status !== "active" ||
      confirmEnd ||
      editing ||
      busy ||
      error ||
      resumeId
    )
      return
    const s = game.state
    if (s.result || s.actor === s.hero) return
    const fast = s.players.find((p) => p.seat === s.hero).folded
    const timer = setTimeout(() => step("advance"), fast ? 125 : 500)
    return () => clearTimeout(timer)
  }, [game, confirmEnd, editing, busy, error, resumeId, reading])

  if (resumeId)
    return (
      <main>
        <PageHeader title="Live 6-max table" />
        <p className="pageContent" role="status">
          Resuming your table…
        </p>
      </main>
    )
  return (
    <main className={game?.status === "ended" && !editing ? "playPage" : "playPage practice"}>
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
