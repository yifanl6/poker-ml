// @vitest-environment jsdom
import React from "react"
import { it, expect, afterEach, beforeEach, vi } from "vitest"
import { render, fireEvent, screen, cleanup, within } from "@testing-library/react"
import App from "./App"
import { examples, describe } from "./hands"

const origin = `http://127.0.0.1:${Number(process.env.TEST_API_PORT || 8000)}`
const realFetch = globalThis.fetch
const button = (name) => screen.getByRole("button", { name })
const click = (name) => fireEvent.click(button(name))
const live = process.env.TEST_LIVE === "1" ? it : it.skip
const ids = []
beforeEach(() => {
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true
  }
  HTMLDialogElement.prototype.close = function () {
    this.open = false
  }
  vi.stubGlobal("fetch", async (path, opts) => {
    const response = await realFetch(origin + path, opts)
    if (opts?.method === "POST" && path === "/v1/hands" && response.ok)
      ids.push((await response.clone().json()).id)
    return response
  })
})
afterEach(async () => {
  cleanup()
  window.history.replaceState(null, "", "/")
  vi.unstubAllGlobals()
  for (const id of ids.splice(0)) await realFetch(origin + "/v1/hands/" + id, { method: "DELETE" })
})
it("maps blinds, prior calls and board markers into the timeline", () => {
  const sequence = describe(examples[0].hand.actions)
  expect(sequence[5].text).toBe("Call 125")
  expect(sequence[7].text).toBe("Check")
  expect(sequence[8].text).toBe("Bet 362")
  expect(sequence[11].text).toBe("Q♥")
})
live("validates all bundled replay cutoffs against the API", async () => {
  for (const g of examples) {
    for (let i = 0; i <= g.hand.actions.length; i++) {
      const res = await fetch("/v1/state", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...g.hand, actions: g.hand.actions.slice(0, i) }),
      })
      expect(res.status).toBe(200)
      const state = await res.json()
      expect(state.event_count).toBe(i)
      expect(state.pot + state.players.reduce((n, p) => n + p.stack, 0)).toBe(60000)
    }
  }
})
live("steps back and forward, changes the current branch, then restores it", async () => {
  render(<App />)
  await screen.findByText("Showdown equity")
  click("Previous action")
  await screen.findByText("MrBlue to act")
  click("Next action")
  await screen.findByText("Your action")
  await screen.findByText("Showdown equity")
  click("Raise")
  fireEvent.change(screen.getByLabelText("Raise to"), { target: { value: "1087" } })
  click("Raise to 1,087")
  await screen.findByText("MrBrown to act")
  click("Original")
  await screen.findByText("Your action")
  click("Action log")
  await screen.findByText("Bet 362")
})
live("creates a custom hand, saves to Postgres then reloads with its playhead", async () => {
  render(<App />)
  await screen.findByText("Your action")
  click("New hand")
  click("Ad")
  click("Ks")
  click("Start hand")
  await screen.findByText("Player 3 to act")
  click("Fold")
  await screen.findByText("Player 4 to act")
  click("Save hand")
  const name = "RiverLens test " + Date.now()
  fireEvent.change(screen.getByLabelText("Hand name"), { target: { value: name } })
  fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save hand" }))
  await screen.findByText("Hand saved")
  click("Saved hands")
  fireEvent.click(await screen.findByText(name))
  await screen.findByText("Player 4 to act")
  expect(screen.getByRole("slider").value).toBe("1")
})
live("opens the research link directly and preserves back navigation from replay", async () => {
  window.history.replaceState(null, "", "/#research")
  render(<App />)
  await screen.findByText("Model comparison")
  click("Replay")
  await screen.findByText("Your action")
  expect(window.location.hash).toBe("#replay")
  window.history.back()
  await screen.findByText("Model comparison")
})
live("switches targets, calibration models and synthetic defenders", async () => {
  render(<App />)
  click("Research")
  await screen.findByText("0.7482", { selector: ".stats strong" })
  click("Hero ahead")
  expect(screen.getByText("5,278")).toBeTruthy()
  click(/XGBoost/)
  expect(screen.getByText("0.7659", { selector: ".stats strong" })).toBeTruthy()
  click("Strategy simulation")
  click("Loose defender")
  expect(screen.getByText("-1.00 BB")).toBeTruthy()
})
live("deals a new board after preflop and protects already visible cards", async () => {
  render(<App />)
  await screen.findByText("Your action")
  fireEvent.change(screen.getByRole("slider"), { target: { value: "6" } })
  await screen.findByText("Betting round complete")
  click("Deal Flop")
  expect(button("Ah").disabled).toBe(true)
  click("As")
  click("Qc")
  click("7s")
  click("Deal cards")
  await screen.findByText("MrBrown to act")
  expect(screen.getByLabelText("As")).toBeTruthy()
  expect(screen.getByLabelText("Qc")).toBeTruthy()
  expect(screen.getByLabelText("7s")).toBeTruthy()
})
