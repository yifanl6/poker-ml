import React, { useEffect, useState } from "react"
import { PageHeader } from "./PageHeader"
import {
  Gamepad2,
  FlaskConical,
  Bookmark,
  Plus,
  ChartNoAxesCombined,
  Layers,
  ChevronDown,
  CircleHelp,
  BookOpen,
  Undo2,
  Trash2,
  Check,
  RefreshCw,
} from "lucide-react"
import {
  examples,
  displayTitle,
  replayOrigin,
  replayState,
  request,
  seats,
  positions,
  nameOf,
  describe,
} from "./hands"
import { Moves, Playback } from "./Controls"
import { Card, PokerTable, StreetBar, CardPicker } from "./Table"
import { Analysis } from "./Analysis"
import { Modal } from "./Modal"
import { Glossary, GlossaryContext, Term } from "./Glossary"
import { Review } from "./Review"
import { PlayPage } from "./Play"
import { Sandbox } from "./Sandbox"
import { Research } from "./Research"

function Deck({ state, deal, confirm }) {
  const [hero, setHero] = useState("p6"),
    [selected, setSelected] = useState([])
  const count = deal ? (state.board.length ? 1 : 3) : 2
  const used = deal ? [...state.hero_cards, ...state.board] : []
  return (
    <>
      {!deal && (
        <label className="spread">
          Hero position
          <select value={hero} onChange={(e) => setHero(e.target.value)}>
            {seats.map((s, i) => (
              <option key={s} value={s}>
                {s} · {positions[i]}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className="spread">
        <strong>
          Select {count} {deal ? "community" : "hole"} card{count > 1 ? "s" : ""}
        </strong>
        <small>
          {selected.length} / {count}
        </small>
      </div>
      <CardPicker {...{ used, count, selected, setSelected }} />
      <button
        className="primary"
        disabled={selected.length !== count}
        onClick={() => confirm(hero, selected.join(""))}
      >
        {deal ? "Deal cards" : "Start hand"}
      </button>
    </>
  )
}

function LibraryView({ saved, load, remove, unavailable }) {
  const [id, setId] = useState(null)
  const [reviews, setReviews] = useState([])
  const [review, setReview] = useState(null)
  const [error, setError] = useState("")
  useEffect(() => {
    const controller = new AbortController()
    request("/v1/reviews", undefined, "GET", controller.signal)
      .then(setReviews)
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message)
      })
    return () => controller.abort()
  }, [])
  async function openReview(key) {
    try {
      setError("")
      setReview({ id: key, recording: await request("/v1/reviews/" + key) })
    } catch (e) {
      setError(e.message)
    }
  }
  async function removeReview(key) {
    try {
      setError("")
      await request("/v1/reviews/" + key, null, "DELETE")
      setReviews((items) => items.filter((r) => r.id !== key))
    } catch (e) {
      setError(e.message)
    }
  }
  const deletingReview = reviews.some((r) => r.id === id)
  if (review)
    return (
      <main className="playPage">
        <Review review={review.recording} reviewId={review.id} exit={() => setReview(null)} />
      </main>
    )
  return (
    <main>
      <PageHeader title="Saved hands" />
      <div className="pageContent">
        {error && !unavailable && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
        {reviews.map((r) => (
          <div className="savedRow panel" key={r.id}>
            <button onClick={() => openReview(r.id)}>
              <Gamepad2 />
              <div>
                <h3>{r.player} · Practice review</h3>
                <small>
                  {r.count} {r.count === 1 ? "hand" : "hands"} ·{" "}
                  {new Date(r.created_at).toLocaleString()}
                </small>
              </div>
            </button>
            <button
              className="icon"
              aria-label={"Delete review " + r.player}
              onClick={() => setId(r.id)}
            >
              <Trash2 />
            </button>
          </div>
        ))}
        {unavailable ? (
          <p className="error">{unavailable}</p>
        ) : !saved.length && !reviews.length ? (
          <p>Save a hand from Replay or a session review from Play to see it here.</p>
        ) : null}
        {saved.map((s) => (
          <div className="savedRow panel" key={s.id}>
            <button onClick={() => load(s)}>
              <div className="inline">
                {s.hand.cards.match(/../g).map((c) => (
                  <Card key={c} code={c} small />
                ))}
              </div>
              <div>
                <h3>{s.title}</h3>
                <small>
                  Action {s.cursor} of {s.hand.actions.length} ·{" "}
                  {new Date(s.created_at).toLocaleDateString()}
                </small>
              </div>
            </button>
            <button className="icon" aria-label={"Delete " + s.title} onClick={() => setId(s.id)}>
              <Trash2 />
            </button>
          </div>
        ))}
      </div>
      {id && (
        <Modal
          title={deletingReview ? "Delete this review?" : "Delete this saved hand?"}
          close={() => setId(null)}
        >
          <p>This permanently removes it from the local library.</p>
          <button
            className="fold"
            onClick={() => {
              if (deletingReview) removeReview(id)
              else remove(id)
              setId(null)
            }}
          >
            {deletingReview ? "Delete review" : "Delete hand"}
          </button>
        </Modal>
      )}
    </main>
  )
}

const routes = {
  Play: "#play",
  Sandbox: "#sandbox",
  Replay: "#replay",
  Research: "#research",
  "Saved hands": "#saved",
}
const currentPage = () =>
  window.location.hash.startsWith("#research/")
    ? "Research"
    : Object.keys(routes).find((p) => routes[p] === window.location.hash) || "Replay"

function App() {
  const [page, setPage] = useState(currentPage),
    [game, setGame] = useState(examples[0]),
    [modal, setModal] = useState("")
  const [original, setOriginal] = useState(null),
    [result, setResult] = useState(null),
    [busy, setBusy] = useState(true)
  const [error, setError] = useState(""),
    [retry, setRetry] = useState(0),
    [reply, setReply] = useState("fold")
  const [saved, setSaved] = useState([]),
    [libraryError, setLibraryError] = useState("")
  const [playing, setPlaying] = useState(false),
    [speed, setSpeed] = useState(1),
    [saving, setSaving] = useState(false)
  const [toast, setToast] = useState(""),
    [title, setTitle] = useState("")
  const [definition, setDefinition] = useState(null)
  const reading = modal === "glossary"
  const define = (name, example) => {
    setDefinition({ name, example })
    setModal("glossary")
  }
  // Only settle the response for this exact playhead. Rewinding hides reveals immediately.
  const state = result?.game === game ? replayState(game, result.state) : result?.state
  const open = (which) => {
    setPlaying(false)
    setModal(which)
    if (which === "save") setTitle((game.title + (original ? " · Variation" : "")).slice(0, 80))
  }
  const close = () => setModal("")
  const jump = (cursor) => {
    setPlaying(false)
    setGame((g) => ({ ...g, cursor }))
  }
  const load = (record) => {
    setOriginal(null)
    setResult(null)
    setGame({ ...record })
    navigate("Replay")
    setReply("fold")
    close()
  }
  const navigate = (p) => {
    setPlaying(false)
    setPage(p)
    window.location.hash = routes[p]
  }
  useEffect(() => {
    const syncRoute = () => {
      setPlaying(false)
      setModal("")
      setPage(currentPage())
    }
    window.addEventListener("hashchange", syncRoute)
    return () => window.removeEventListener("hashchange", syncRoute)
  }, [])
  const append = (raw) => {
    const { cursor, hand } = game
    if (cursor < hand.actions.length && hand.actions[cursor] === raw) {
      jump(cursor + 1)
      return
    }
    if (!original && cursor < hand.actions.length) setOriginal(game)
    setPlaying(false)
    setGame({
      ...game,
      hand: { ...hand, actions: [...hand.actions.slice(0, cursor), raw] },
      cursor: cursor + 1,
    })
  }
  useEffect(() => {
    request("/v1/hands")
      .then((list) => {
        setSaved(list.map((item) => ({ ...item, title: displayTitle(item) })))
        setLibraryError("")
      })
      .catch((e) => setLibraryError(e.message))
  }, [page, retry])
  useEffect(() => {
    if (page !== "Replay") return
    const controller = new AbortController(),
      signal = controller.signal
    const hand = { ...game.hand, actions: game.hand.actions.slice(0, game.cursor) }
    setBusy(true)
    setError("")
    async function refresh() {
      try {
        const r = await request("/v1/predict", hand, "POST", signal)
        if (signal.aborted) return
        setResult({ ...r, game })
        if (r.state.actor === hand.hero && r.state.street !== "preflop") {
          const info = await request("/v1/analyze", { ...hand, reply }, "POST", signal)
          if (!signal.aborted) setResult({ ...info, game })
        }
      } catch (e) {
        if (!signal.aborted) {
          setError(e.message)
          setPlaying(false)
        }
      } finally {
        if (!signal.aborted) setBusy(false)
      }
    }
    refresh()
    return () => controller.abort()
  }, [game, reply, retry, page])
  useEffect(() => {
    if (!playing || busy || reading) return
    if (game.cursor >= game.hand.actions.length) {
      setPlaying(false)
      return
    }
    const id = setTimeout(() => setGame((g) => ({ ...g, cursor: g.cursor + 1 })), 1300 / speed)
    return () => clearTimeout(id)
  }, [playing, game, busy, speed, reading])
  useEffect(() => {
    function keys(e) {
      if (page !== "Replay" || modal || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName))
        return
      if (e.key === "ArrowLeft" && game.cursor > 0) jump(game.cursor - 1)
      if (e.key === "ArrowRight" && game.cursor < game.hand.actions.length) jump(game.cursor + 1)
      if (e.code === "Space" && e.target.tagName !== "BUTTON") {
        e.preventDefault()
        setPlaying((p) => !p)
      }
    }
    window.addEventListener("keydown", keys)
    return () => window.removeEventListener("keydown", keys)
  }, [game, page, modal])
  useEffect(() => {
    if (toast) {
      const id = setTimeout(() => setToast(""), 3500)
      return () => clearTimeout(id)
    }
  }, [toast])
  async function save(e) {
    e.preventDefault()
    if (!title.trim() || saving) return
    setSaving(true)
    try {
      const item = await request("/v1/hands", {
        title: title.trim(),
        cursor: game.cursor,
        hand: game.hand,
        source: game.source || null,
      })
      setSaved([item, ...saved])
      setLibraryError("")
      close()
      setToast("Hand saved")
    } catch (err) {
      setLibraryError(err.message)
    } finally {
      setSaving(false)
    }
  }
  async function remove(id) {
    try {
      await request("/v1/hands/" + id, null, "DELETE")
      setSaved(saved.filter((r) => r.id !== id))
      setToast("Hand deleted")
    } catch (e) {
      setLibraryError(e.message)
    }
  }
  const last = describe(game.hand.actions)[game.cursor - 1]
  const origin = replayOrigin(game)
  return (
    <GlossaryContext.Provider value={{ define, reading }}>
      <header>
        <div className="topbar">
          <button onClick={() => navigate("Replay")} className="wordmark">
            <svg width="37" height="37" viewBox="0 0 40 40" aria-hidden="true">
              <path
                d="M20 2C16 9 3 13 3 23a9 9 0 0 0 15 7l-3 7h10l-3-7a9 9 0 0 0 15-7C37 13 24 9 20 2"
                fill="currentColor"
              />
              <path
                d="M8 22h7l3-7 4 12 3-7 2 2h5"
                fill="none"
                stroke="#0b111b"
                strokeWidth="2.4"
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            </svg>
            <span>
              River<b>Lens</b>
            </span>
          </button>
          <nav>
            {[
              ["Play", Gamepad2],
              ["Sandbox", FlaskConical],
              ["Replay", Layers],
              ["Saved hands", Bookmark],
              ["Research", ChartNoAxesCombined],
            ].map(([p, Icon]) => (
              <button key={p} onClick={() => navigate(p)} aria-current={page === p ? "page" : undefined}>
                <Icon />
                {p}
              </button>
            ))}
          </nav>
          <button
            type="button"
            className="glossaryToggle"
            aria-label="Glossary"
            aria-haspopup="dialog"
            onClick={() => define(null)}
          >
            <BookOpen aria-hidden="true" />
            <span>Glossary</span>
          </button>
          <button className="icon help" onClick={() => open("help")} aria-label="Help">
            <CircleHelp />
          </button>
        </div>
      </header>
      {page === "Play" ? (
        <PlayPage />
      ) : page === "Sandbox" ? (
        <Sandbox replay={game} />
      ) : page === "Research" ? (
        <Research />
      ) : page === "Saved hands" ? (
        <LibraryView saved={saved} load={load} remove={remove} unavailable={libraryError} />
      ) : (
        <main>
          <PageHeader
            title={
              <button
                className="handTitle"
                onClick={() => open("examples")}
                aria-haspopup="dialog"
                title="Choose a replay"
              >
                <span>{game.title}</span>
                <ChevronDown />
              </button>
            }
            details={
              <>
                {origin && <span className="replaySource">{origin} · 2019 Pluribus study</span>}
                <span>
                  <Term name="NL">NL Hold’em</Term> · 6-max · 50 / 100
                </span>
              </>
            }
          >
            {original && (
              <button
                className="secondary"
                aria-label="Original"
                title="Restore recording"
                onClick={() => load(original)}
              >
                <Undo2 />
                <span>Original</span>
              </button>
            )}
            <button className="secondary" aria-label="Save hand" onClick={() => open("save")}>
              <Bookmark />
              <span>Save hand</span>
            </button>
            <button className="primary" onClick={() => open("new")}>
              <Plus />
              New hand
            </button>
          </PageHeader>
          <div className="pageContent">
            {error && (
              <div className="error">
                {error}
                <button onClick={() => setRetry(retry + 1)}>
                  <RefreshCw />
                  Retry
                </button>
              </div>
            )}
            {result ? (
              <div className="workspace">
                <div className="left">
                  <div className="liveSpace">
                    <StreetBar state={state}>
                      <span className="latest">
                        {last
                          ? last.seat === "d"
                            ? last.text
                            : nameOf(game, last.seat) + " · " + last.text
                          : "Blinds posted"}
                      </span>
                    </StreetBar>
                    <PokerTable state={state} game={game} />
                    <div inert={busy || !!error || playing}>
                      <Moves
                        key={game.cursor + "-" + game.title}
                        game={game}
                        state={state}
                        append={append}
                        deal={() => open("deal")}
                        reset={() => jump(0)}
                      />
                    </div>
                  </div>
                  <Playback {...{ game, jump, playing, setPlaying, speed, setSpeed }} />
                </div>
                <Analysis {...{ game, jump, reply, setReply, busy }} result={{ ...result, state }} />
              </div>
            ) : !error ? (
              <p role="status">Loading the poker table…</p>
            ) : null}
          </div>
        </main>
      )}
      {reading && <Glossary initial={definition} close={close} />}
      {modal === "help" && page === "Play" && (
        <Modal title="Play against five bots" close={close}>
          <p>
            Choose your seat and two cards for the first deal or leave either random. The button moves
            one seat each hand. SB and BB mark the small and big blinds.
          </p>
          <p>
            A raise amount is the total you commit on this street. Bots use their own cards and public
            information. They never see your cards, the remaining deck or showdown equity.
          </p>
          <p>
            Open Table history to see each player’s stats before this hand. Bots can put more pressure
            on frequent folders and adjust to your raises. Their own wins and losses can temporarily
            change how they play. A new table resets these reads.
          </p>
          <p>
            Select a wager in Action values to preview a bot response. Buttons below the table play the
            move. The history icon switches between analysis and the action log.
          </p>
          <p>
            Stacks carry over. Busted seats rebuy their starting chips on the next deal. This practice
            table is temporary and ends when the server restarts.
          </p>
          <p>
            Pause freezes the table. End game opens a review of every hand, including any unfinished one.
            Select one of your decisions and try Adaptive betting to explore reraises and later bets.
            Choose Save review to keep the session in Saved hands.
          </p>
        </Modal>
      )}
      {modal === "help" && page === "Research" && (
        <Modal title="Reading the research notebook" close={close}>
          <p>
            Choose Opponent bets to forecast the next action, or Hero ahead to estimate who leads after
            the bet. The same choice applies across the chapters.
          </p>
          <p>
            Select a feature set or tree depth to explore its results. In GRU optimization, choose a fold
            and move the epoch slider to follow training.
          </p>
          <p>
            Use Final comparison to explore calibration. Notebook links open the original experiments on
            GitHub. Strategy simulation is a separate exercise with hypothetical defenders.
          </p>
        </Modal>
      )}
      {modal === "help" && page === "Sandbox" && (
        <Modal title="Explore a scenario" close={close}>
          <p>
            Play follows a game against bots. Sandbox lets you pick a starting hand and board, then
            change one thing at a time. Remove opponent clears that player’s cards and bet. Use Fold to
            take a player out of contention while keeping their bet in the pot.
          </p>
          <p>
            Select an opponent to choose cards, deal a random pair that stays face up, or keep the hand
            random across simulations. Randomize all opponents returns every opponent to face-down cards.
            The amounts in each badge show chips left and chips already in this round.
          </p>
          <p>
            Use replay copies the visible board, your cards and the number of active opponents. Adjust
            stacks and bets in the panel below equity. Each panel scrolls separately.
          </p>
          <p>
            Choose a dealer to mark the positions clockwise and set the two blind bets. Heads-up, the
            dealer posts the small blind. Changing positions or blind amounts sets the blind bets again.
            You can edit them afterward. Include each bet only once when entering the pot.
          </p>
          <p>
            Enter the pot from earlier streets. Total chips is each player’s stack at the start of this
            round. Bet is what they’ve already committed this round. Folded chips stay in the pot. Known
            folded cards remain unavailable. Everyone still playing calls up to their stack. Side pots
            exclude players who could not match the higher bets. Uncalled chips return to the bettor.
          </p>
          <p>
            Pin a result, then try a different turn or river. The difference is in percentage points. A
            split counts only your share of the pot toward equity.
          </p>
        </Modal>
      )}
      {modal === "help" && (page === "Replay" || page === "Saved hands") && (
        <Modal title="Replay a hand" close={close}>
          <p>
            Recordings start at preflop with the blinds posted. Last action shows the winner, the pot
            paid out and any uncalled chips returned. Rewind to hide showdown cards.
          </p>
          <p>
            Use the left and right arrow keys to step through a hand. Press Space to play or pause. Click
            a street or a row in the action log to jump there.
          </p>
          <p>
            Choose a legal action to try a different line. Original restores the recording. Save hand
            stores the whole line, your hole cards and your current step in local PostgreSQL.
          </p>
          <p>
            Analysis uses only the actions through the current step. Showdown equity includes future
            board cards and split pots. Expected values depend on assumed opponent responses. These
            research estimates do not establish profitability.
          </p>
          <a target="_blank" rel="noreferrer" href="/docs">
            API documentation ↗
          </a>
        </Modal>
      )}
      {modal === "examples" && (
        <Modal title="Choose a replay" close={close}>
          <p>
            These four hands come from the{" "}
            <a
              href="https://www.csd.cs.cmu.edu/news/carnegie-mellon-and-facebook-ai-beats-professionals-in-sixplayer-poker"
              target="_blank"
              rel="noreferrer"
            >
              2019 Pluribus study
            </a>
            . The AI played 10,000 hands against five poker professionals at a time. Each replay follows
            the cards and betting recorded in the{" "}
            <a
              href="https://github.com/uoftcprg/phh-dataset/tree/e01f44652afcbb6052a0af19beb1ed3eda80fea4/data/pluribus"
              target="_blank"
              rel="noreferrer"
            >
              Poker Hand History dataset
            </a>
            .
          </p>
          {examples.map((e) => (
            <button key={e.source} className="example" onClick={() => load(e)}>
              <Card code={e.hand.cards.slice(0, 2)} small />
              <Card code={e.hand.cards.slice(2)} small />
              <span>
                <strong>{e.title}</strong>
                <small>
                  {e.players[seats.indexOf(e.hand.hero)]} · {positions[seats.indexOf(e.hand.hero)]} ·{" "}
                  {e.hand.actions.length} events
                </small>
              </span>
            </button>
          ))}
        </Modal>
      )}
      {(modal === "new" || modal === "deal") && (
        <Modal title={modal === "new" ? "New hand" : "Deal community cards"} close={close}>
          <Deck
            state={state}
            deal={modal === "deal"}
            confirm={(hero, cards) => {
              if (modal === "new")
                load({ title: "Custom hand", hand: { hero, cards, actions: [] }, cursor: 0 })
              else {
                append("d db " + cards)
                close()
              }
            }}
          />
        </Modal>
      )}
      {modal === "save" && (
        <Modal title="Save hand" close={close}>
          <form onSubmit={save}>
            <input
              aria-label="Hand name"
              value={title}
              autoFocus
              maxLength={80}
              onChange={(e) => setTitle(e.target.value)}
            />
            <p>Store the full replay and your position at event {game.cursor} in the local library.</p>
            {libraryError && <p className="error">{libraryError}</p>}
            <button disabled={saving || !title.trim()} className="primary">
              <Bookmark />
              Save hand
            </button>
          </form>
        </Modal>
      )}
      {toast && (
        <div className="toast" role="status">
          <Check />
          {toast}
        </div>
      )}
    </GlossaryContext.Provider>
  )
}
export default App
