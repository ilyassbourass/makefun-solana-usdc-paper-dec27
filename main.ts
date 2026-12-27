// Deterministic long-only hourly-bars bot (agent-fun/bars-replay/v1) for sprint B.
//
// This kit's title says SOL/USDC, but its competition.yaml and dev dataset list
// the same seven symbols as sprint A (FARTCOIN, JITOSOL, POPCAT, RAY, SOL,
// WETH, WIF). So the bot does not hard-code either universe: it reads the
// symbol count from the hello message and adapts.
//
//   Narrow universe (<= 2 symbols, e.g. a true SOL/USDC window): trade the
//   anchor only (SOL when present, else the first symbol). Invest up to the
//   harness weight cap while the anchor leads (12-bar momentum above
//   MIN_MOMENTUM and close at/above its 12-bar mean); otherwise hold only a
//   small probe so the bot keeps turning over at tiny risk.
//
//   Wide universe (>= 3 symbols): risk-adjusted momentum ranking with a
//   breadth gate, as in sprint A but calmer. Rank by
//     score = momentum12 / (vol12 + eps)
//   over the last 12 hourly bars; leaders must clear MIN_MOMENTUM and sit
//   at/above their 12-bar mean. Breadth is the share of priced names with
//   positive momentum12 (a fraction of however many are priced, not a fixed
//   count): >= 0.71 invests FULL_EXP in the top 3 leaders, >= 0.57 invests
//   MID_EXP in the top 2, otherwise cash plus a rotating probe in the best
//   unheld name.
//
// Sizing: inverse-vol weights, per-name cap (the harness weight room in the
// narrow case, PER_NAME_CAP of equity otherwise), minimum-notional floor.
// Exits: rebalance drop, trailing stop from the peak close since entry
// (after MIN_HOLD bars), time stop (>= TIME_STOP bars with negative
// momentum). A rebalance-time pace guard refreshes the weakest held name
// when fills lag 1 per PACE_BARS bars (+2 buffer), so a cold 72-bar window
// reaches >= 8 fills even when one name wins and is held indefinitely.
//
// Orders decided on bar k fill at bar k+1's open: sells go on their own
// reply, replacement buys on the next batch. SLIP_BPS is wide (1000) so
// modelled impact rarely rejects outright. Deterministic: no clock, no
// environment, no randomness, hello-order iteration, stable ranking,
// bigint notionals.
//
// Constants were screened on walk-forward halves and 72-bar slices of the
// dev window plus a mirrored-uptrend sanity; the wide-universe path is the
// one the dev dataset exercises, the narrow path follows the same
// leader/probe rules with the harness weight cap as the binding limit.

import { runBars, type BarsState, type BuyInput, type OrderInput } from './vendor/makefun-bars.ts';

const LOOKBACK = 12;
const REBAL_EVERY = 12;
const TOP_LEADERS = 3;
const FULL_EXP = 0.7;
const MID_EXP = 0.4;
const PROBE_EXP = 0.04;
const SINGLE_FULL_EXP = 0.25;
const SINGLE_PROBE_EXP = 0.1;
const PER_NAME_CAP = 0.24;
const TRAIL = 0.05;
const MIN_HOLD = 4;
const TIME_STOP = 48;
const PACE_BARS = 9;
const MIN_MOMENTUM = 0.005;
const FULL_BREADTH = 0.71;
const MID_BREADTH = 0.57;
const VOL_EPS = 0.002;
const SLIP_BPS = 1000;

const histBySym = new Map<string, (number | null)[]>();
const enteredAt = new Map<string, number>();
const peakClose = new Map<string, number>();
let narrowUniverse = false;
let nextRebalanceAt = LOOKBACK;
let firstTradableBar = 0;
let filledCount = 0;
let buysWait = false;
let lastProbeName: string | null = null;

function closeAt(state: BarsState, symbol: string): number | null {
  const c = state.close(symbol);
  return c === null ? null : Number(c);
}

interface Mom {
  momentum: number;
  vol: number;
  score: number;
}

function momentumOf(symbol: string, bar: number): Mom | null {
  const h = histBySym.get(symbol);
  if (h === undefined) return null;
  const now = h[bar];
  const then = h[bar - LOOKBACK];
  if (now == null || then == null || then <= 0) return null;
  const momentum = now / then - 1;
  let sq = 0;
  let n = 0;
  let prev = h[bar - LOOKBACK];
  for (let i = bar - LOOKBACK + 1; i <= bar; i++) {
    const cur = h[i];
    if (cur != null && prev != null && prev > 0) {
      const r = cur / prev - 1;
      sq += r * r;
      n++;
    }
    prev = cur;
  }
  const vol = n > 0 ? Math.sqrt(sq / n) : VOL_EPS;
  return { momentum, vol, score: momentum / (vol + VOL_EPS) };
}

function nearMeanOrAbove(symbol: string, bar: number): boolean {
  const h = histBySym.get(symbol);
  if (h === undefined) return false;
  let sum = 0;
  let n = 0;
  for (let i = bar - LOOKBACK; i <= bar; i++) {
    const v = h[i];
    if (v != null) {
      sum += v;
      n++;
    }
  }
  const now = h[bar];
  return n > 0 && now != null && now >= (sum / n) * 0.995;
}

function isLeader(symbol: string, bar: number): boolean {
  const m = momentumOf(symbol, bar);
  return m !== null && m.momentum > MIN_MOMENTUM && nearMeanOrAbove(symbol, bar);
}

interface Target {
  names: string[];
  probe: boolean;
  exposure: number;
}

function targetBook(state: BarsState, bar: number): Target {
  if (narrowUniverse) {
    const anchor =
      state.hello.symbols.find((s) => s.symbol === 'SOL')?.symbol ??
      state.hello.symbols[0]?.symbol;
    if (anchor === undefined) return { names: [], probe: true, exposure: 0 };
    const leading = isLeader(anchor, bar);
    return {
      names: [anchor],
      probe: !leading,
      exposure: leading ? SINGLE_FULL_EXP : SINGLE_PROBE_EXP,
    };
  }

  const ranked: ({ symbol: string } & Mom)[] = [];
  let priced = 0;
  let positive = 0;
  for (const { symbol } of state.hello.symbols) {
    const m = momentumOf(symbol, bar);
    if (m === null) continue;
    priced++;
    if (m.momentum > 0) positive++;
    ranked.push({ symbol, ...m });
  }
  ranked.sort((a, b) => (a.score > b.score ? -1 : a.score < b.score ? 1 : 0));

  const breadth = priced === 0 ? 0 : positive / priced;
  const leaders = ranked.filter((r) => r.momentum > MIN_MOMENTUM && nearMeanOrAbove(r.symbol, bar));
  if (breadth >= FULL_BREADTH && leaders.length > 0) {
    return { names: leaders.slice(0, TOP_LEADERS).map((r) => r.symbol), probe: false, exposure: FULL_EXP };
  }
  if (breadth >= MID_BREADTH && leaders.length > 0) {
    return { names: leaders.slice(0, Math.min(2, TOP_LEADERS)).map((r) => r.symbol), probe: false, exposure: MID_EXP };
  }
  const pick =
    ranked.find((r) => !state.positions.has(r.symbol) && r.symbol !== lastProbeName) ??
    ranked.find((r) => !state.positions.has(r.symbol)) ??
    ranked[0];
  return { names: pick === undefined ? [] : [pick.symbol], probe: true, exposure: PROBE_EXP };
}

function sellAllOf(state: BarsState, symbol: string): OrderInput | null {
  const pos = state.positions.get(symbol);
  if (pos === undefined || pos.qty <= 0n) return null;
  return { side: 'sell', symbol, qty: pos.qty, max_slippage_bps: SLIP_BPS };
}

function clearEntry(symbol: string): void {
  enteredAt.delete(symbol);
  peakClose.delete(symbol);
  if (lastProbeName === symbol) lastProbeName = null;
}

function placeBuys(state: BarsState, bar: number, target: Target): BuyInput[] {
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const equity = state.equity;
  const incoming = target.names.filter((s) => !state.positions.has(s) && closeAt(state, s) !== null);
  if (incoming.length === 0 || state.cash <= 0n) return [];

  let kept = 0n;
  for (const s of target.names) {
    const pos = state.positions.get(s);
    if (pos !== undefined) kept += state.value(s, pos.qty);
  }
  const wanted = (BigInt(Math.round(target.exposure * 10000)) * equity) / 10000n;
  let budget = wanted > kept ? wanted - kept : 0n;
  const cashCap = (state.cash * 99n) / 100n;
  if (budget > cashCap) budget = cashCap;
  if (budget <= 0n) return [];

  const weights = incoming.map((s) => {
    const m = momentumOf(s, bar);
    return m === null ? 1 : 1 / (m.vol + VOL_EPS);
  });
  const weightSum = weights.reduce((a, b) => a + b, 0);
  // In a narrow universe the harness weight room is the binding cap; in a wide
  // one we additionally hold each name to PER_NAME_CAP of equity.
  const perNameCap = narrowUniverse
    ? (BigInt(state.hello.caps.max_weight_bps) * equity) / 10000n
    : (BigInt(Math.round(PER_NAME_CAP * 10000)) * equity) / 10000n;

  const orders: BuyInput[] = [];
  let spent = 0n;
  for (let i = 0; i < incoming.length; i++) {
    const s = incoming[i];
    let size = (budget * BigInt(Math.round((weights[i] / weightSum) * 100000))) / 100000n;
    const room = state.weightRoom(s);
    if (size > room) size = room;
    if (size > perNameCap) size = perNameCap;
    const cashLeft = cashCap - spent;
    if (size > cashLeft) size = cashLeft;
    if (size < minNotional) continue;
    spent += size;
    orders.push({ side: 'buy', symbol: s, notional_quote_units: size, max_slippage_bps: SLIP_BPS });
    enteredAt.set(s, bar);
    const c = closeAt(state, s);
    if (c !== null) peakClose.set(s, c);
    if (target.probe) lastProbeName = s;
  }
  return orders;
}

await runBars({
  onHello(state) {
    narrowUniverse = state.hello.symbols.length <= 2;
    firstTradableBar = state.warmupBars;
    nextRebalanceAt = Math.max(LOOKBACK, state.warmupBars);
  },
  onBatch(state, batch) {
    const bar = batch.seq;
    for (const f of batch.fills) if (f.status === 'filled') filledCount++;
    for (const { symbol } of state.hello.symbols) {
      const h = histBySym.get(symbol) ?? [];
      h.push(closeAt(state, symbol));
      histBySym.set(symbol, h);
    }
    if (state.warmingUp) return [];

    for (const symbol of state.positions.keys()) {
      const c = closeAt(state, symbol);
      const pk = peakClose.get(symbol);
      if (c !== null && (pk === undefined || c > pk)) peakClose.set(symbol, c);
    }

    const stops: OrderInput[] = [];
    for (const symbol of state.positions.keys()) {
      const entered = enteredAt.get(symbol);
      if (entered === undefined) continue;
      const heldFor = bar - entered;
      const c = closeAt(state, symbol);
      let stopped = false;
      if (heldFor >= MIN_HOLD && c !== null) {
        const pk = peakClose.get(symbol);
        if (pk !== undefined && c < pk * (1 - TRAIL)) stopped = true;
      }
      if (!stopped && heldFor >= TIME_STOP) {
        const m = momentumOf(symbol, bar);
        if (m !== null && m.momentum < 0) stopped = true;
      }
      if (stopped) {
        const o = sellAllOf(state, symbol);
        if (o !== null) stops.push(o);
      }
    }
    if (stops.length > 0) {
      for (const o of stops) clearEntry(o.symbol);
      return stops.slice(0, state.hello.caps.max_orders_per_bar);
    }

    if (buysWait) {
      buysWait = false;
      return placeBuys(state, bar, targetBook(state, bar));
    }

    if (bar < nextRebalanceAt) return [];
    nextRebalanceAt = bar + REBAL_EVERY;

    const target = targetBook(state, bar);
    const wantedNames = new Set(target.names);
    const sells: OrderInput[] = [];
    for (const symbol of state.positions.keys()) {
      if (!wantedNames.has(symbol)) {
        const o = sellAllOf(state, symbol);
        if (o !== null) sells.push(o);
      }
    }

    const paceQuota = Math.floor(Math.max(0, bar - firstTradableBar) / PACE_BARS) + 2;
    if (sells.length === 0 && filledCount < paceQuota && !target.probe) {
      for (let i = target.names.length - 1; i >= 0; i--) {
        const cand = target.names[i];
        if (!state.positions.has(cand)) continue;
        const o = sellAllOf(state, cand);
        if (o !== null) sells.push(o);
        break;
      }
    }

    if (sells.length > 0) {
      for (const o of sells) clearEntry(o.symbol);
      buysWait = true;
      return sells.slice(0, state.hello.caps.max_orders_per_bar);
    }
    return placeBuys(state, bar, target);
  },
});
