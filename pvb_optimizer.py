"""
pvb_optimizer.py
================
PV + bidirectional home-battery flexibility-value optimiser for the German
market, MiSpeL-aware, co-optimising the day-ahead (DA) and intraday (ID)
markets and the §14a EnWG controllable-consumption grid-fee regime.

WHAT IT COMPUTES
----------------
Three dispatch regimes over the same horizon, then the value deltas:

  1. Passive            self-consumption only; battery stores PV surplus and
                        serves later load. No grid charging, no trading.
  2. DA-optimised       battery + grid optimised against DA wholesale prices.
  3. DA + ID (seq.)     DA schedule committed, then the battery is re-dispatched
                        against ID prices; deviations from the DA position settle
                        at ID. This is the realistic source of incremental ID
                        flexibility value.

Flexibility value  = cost(Passive) − cost(DA+ID).
Incremental ID value = cost(DA-only) − cost(DA+ID).

MiSpeL MODELLING (the part a generic battery LP omits)
------------------------------------------------------
Battery energy is tracked in three "colours", and discharge routing is
constrained by colour so that grid fees and levies are attributed correctly:

  e_pv   PV-sourced       -> may serve load (avoids full retail) or export
  e_grc  grid, "consume"  -> grid-charged for self-supply; the §14a grid fee +
                             levies are paid at the IMPORT instant on this draw;
                             may only discharge to load
  e_gra  grid, "arbitrage"-> grid-charged purely to re-feed the grid; under the
                             storage privilege (storage that is fully re-fed is
                             exempt from grid fees/levies, given the MiSpeL
                             metering concept) this draw carries wholesale price
                             ONLY; may only discharge to grid

Household base load keeps the standard (non-§14a) grid fee — the controllable
battery is assumed separately metered. The §14a time-variable grid fee (Module
3) and % reduction (Module 2) apply to e_grc charging; Module 1 is a lump-sum
bill credit (dispatch-neutral), applied in the report.

LIMITATIONS (stated honestly)
-----------------------------
* The ID stage assumes ID prices are known (deterministic perfect foresight on
  ID). Real desks face forecast error, so realised ID value is LOWER than shown.
* Simultaneous charge+discharge is left to the LP; positive cycle cost and
  round-trip losses make it strictly dominated, so it does not occur.
* Single representative period (default 1 day @ 15 min). Set NUM_DAYS to tile.
* Swap the synthetic series in mispel_common for your metered data.

Run:  python pvb_optimizer.py
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import pulp

import mispel_common as mc

# --------------------------------------------------------------------------- #
# Scenario configuration
# --------------------------------------------------------------------------- #
NUM_DAYS = 1
SEASON = "summer"           # 'summer' | 'winter'
PV_KWP = 8.0
DAILY_LOAD_KWH = 9.0

BATT = mc.BatteryConfig(
    capacity_kwh=10.0, p_charge_max_kw=5.0, p_discharge_max_kw=5.0,
    eff_charge=0.95, eff_discharge=0.95,
    soc_min_frac=0.05, soc_max_frac=1.0, soc_init_frac=0.30,
    cycle_cost_eur_per_kwh=0.04,
)
GFC = mc.GridFeeConfig(
    grid_fee_base=0.090,
    s14a_module2_reduction=0.0,       # try 0.20 to add a 20% energy-fee cut
    s14a_module1_annual_eur=190.0,
    other_levies=0.060, elec_tax=0.0205,
    s14a_enrolled=True,
    pv_feed_in_tariff=0.080,
)

EPS_SUM_CD = True  # add a tiny anti-simultaneity nudge via cycle cost (already in obj)


# --------------------------------------------------------------------------- #
# Build the shared physical model (vars + constraints), objective set per call
# --------------------------------------------------------------------------- #
def build_pvb_model(pv, load, prob_name="pvb"):
    n = len(pv)
    cap = BATT.capacity_kwh
    ec, ed = BATT.eff_charge, BATT.eff_discharge
    dt = mc.DT_H

    p = pulp.LpProblem(prob_name, pulp.LpMinimize)
    R = lambda name: pulp.LpVariable.dicts(name, range(n), lowBound=0)

    # PV allocation (AC kW)
    pv_load, pv_batt, pv_grid = R("pv_load"), R("pv_batt"), R("pv_grid")
    # grid import routes (AC kW)
    g_load = R("g_load")                       # grid -> base load (standard fee)
    g_batt_c = R("g_batt_c")                   # grid -> battery, consume colour (§14a fee)
    g_batt_a = R("g_batt_a")                   # grid -> battery, arbitrage colour (privileged)
    # discharge routes (AC kW)
    d_pv_load, d_pv_grid = R("d_pv_load"), R("d_pv_grid")
    d_grc_load = R("d_grc_load")               # grid-consume colour -> load only
    d_gra_grid = R("d_gra_grid")               # grid-arb colour -> grid only
    # coloured SoC (kWh, DC)
    e_pv = pulp.LpVariable.dicts("e_pv", range(n), lowBound=0)
    e_grc = pulp.LpVariable.dicts("e_grc", range(n), lowBound=0)
    e_gra = pulp.LpVariable.dicts("e_gra", range(n), lowBound=0)

    init_grc = BATT.soc_init_frac * cap        # initial energy treated as grid-consume
    for t in range(n):
        # PV balance
        p += pv_load[t] + pv_batt[t] + pv_grid[t] == pv[t]
        # Load balance
        p += pv_load[t] + d_pv_load[t] + d_grc_load[t] + g_load[t] == load[t]
        # Charge / discharge power limits (AC)
        p += pv_batt[t] + g_batt_c[t] + g_batt_a[t] <= BATT.p_charge_max_kw
        p += d_pv_load[t] + d_pv_grid[t] + d_grc_load[t] + d_gra_grid[t] <= BATT.p_discharge_max_kw

        prev_pv = e_pv[t - 1] if t > 0 else 0.0
        prev_grc = e_grc[t - 1] if t > 0 else init_grc
        prev_gra = e_gra[t - 1] if t > 0 else 0.0
        # Coloured SoC dynamics (DC); AC<->DC via efficiencies
        p += e_pv[t] == prev_pv + pv_batt[t] * ec * dt - (d_pv_load[t] + d_pv_grid[t]) / ed * dt
        p += e_grc[t] == prev_grc + g_batt_c[t] * ec * dt - d_grc_load[t] / ed * dt
        p += e_gra[t] == prev_gra + g_batt_a[t] * ec * dt - d_gra_grid[t] / ed * dt
        # Aggregate SoC window
        p += e_pv[t] + e_grc[t] + e_gra[t] >= BATT.soc_min_frac * cap
        p += e_pv[t] + e_grc[t] + e_gra[t] <= BATT.soc_max_frac * cap

    # Terminal SoC >= initial (no end-of-horizon drain inflating value)
    p += e_pv[n - 1] + e_grc[n - 1] + e_gra[n - 1] >= BATT.soc_init_frac * cap

    H = dict(
        n=n, pv_load=pv_load, pv_batt=pv_batt, pv_grid=pv_grid,
        g_load=g_load, g_batt_c=g_batt_c, g_batt_a=g_batt_a,
        d_pv_load=d_pv_load, d_pv_grid=d_pv_grid,
        d_grc_load=d_grc_load, d_gra_grid=d_gra_grid,
        e_pv=e_pv, e_grc=e_grc, e_gra=e_gra,
    )
    return p, H


# Per-step economic expression helpers -------------------------------------- #
def _wholesale_export_kw(H, t):
    # wholesale-remunerated export = battery PV-to-grid + battery arb-to-grid
    return H["d_pv_grid"][t] + H["d_gra_grid"][t]

def _metered_import_kw(H, t):
    return H["g_load"][t] + H["g_batt_c"][t] + H["g_batt_a"][t]

def _net_wholesale_qty_kw(H, t):
    # quantity traded on the wholesale market (excl. FiT-remunerated direct PV export)
    return _metered_import_kw(H, t) - _wholesale_export_kw(H, t)

def _cycle_throughput_kw(H, t):
    return (H["d_pv_load"][t] + H["d_pv_grid"][t]
            + H["d_grc_load"][t] + H["d_gra_grid"][t])

def _grid_fee_terms(H, t, adder_std, adder_s14a, adder_arb, dt):
    # base load on standard fee; consume-colour battery draw on §14a fee;
    # arbitrage-colour draw: exempt under storage privilege, else standard fee
    return (adder_std[t] * H["g_load"][t] * dt
            + adder_s14a[t] * H["g_batt_c"][t] * dt
            + adder_arb[t] * H["g_batt_a"][t] * dt)

def _pv_export_revenue(H, t, price, fit, dt):
    px = fit if fit is not None else price[t]
    return px * H["pv_grid"][t] * dt


# --------------------------------------------------------------------------- #
# Solver 1: single wholesale market (used for DA-only)
# --------------------------------------------------------------------------- #
def solve_pvb_market(pv, load, price, name="DA"):
    n = len(pv); dt = mc.DT_H
    adder_std = GFC.adder_standard_series(n)
    adder_s14a = GFC.adder_s14a_series(n)
    adder_arb = GFC.adder_arb_series(n)
    fit = GFC.pv_feed_in_tariff
    p, H = build_pvb_model(pv, load, f"pvb_{name}")

    obj = []
    for t in range(n):
        obj += [
            price[t] * _metered_import_kw(H, t) * dt                       # buy
            - price[t] * _wholesale_export_kw(H, t) * dt                   # sell (battery/PV via batt)
            - _pv_export_revenue(H, t, price, fit, dt)                     # direct PV export (FiT)
            + _grid_fee_terms(H, t, adder_std, adder_s14a, adder_arb, dt)            # grid fees + levies
            + BATT.cycle_cost_eur_per_kwh * _cycle_throughput_kw(H, t) * dt
        ]
    p += pulp.lpSum(obj)
    p.solve(pulp.PULP_CBC_CMD(msg=0))
    cost = pulp.value(p.objective)
    commit = np.array([pulp.value(_net_wholesale_qty_kw(H, t)) for t in range(n)])
    return cost, commit, _extract(H)


# --------------------------------------------------------------------------- #
# Solver 2: ID stage given a committed DA wholesale position
# --------------------------------------------------------------------------- #
def solve_pvb_id(pv, load, da_commit, da_price, id_price, name="DA+ID"):
    n = len(pv); dt = mc.DT_H
    adder_std = GFC.adder_standard_series(n)
    adder_s14a = GFC.adder_s14a_series(n)
    adder_arb = GFC.adder_arb_series(n)
    fit = GFC.pv_feed_in_tariff
    p, H = build_pvb_model(pv, load, f"pvb_{name}")

    obj = []
    for t in range(n):
        q_phys = _net_wholesale_qty_kw(H, t)          # net wholesale qty re-decided now
        wholesale = (da_price[t] * da_commit[t] * dt          # DA leg locked
                     + id_price[t] * (q_phys - da_commit[t]) * dt)  # ID deviation
        obj += [
            wholesale
            - _pv_export_revenue(H, t, id_price, fit, dt)        # FiT credit (or ID px)
            + _grid_fee_terms(H, t, adder_std, adder_s14a, adder_arb, dt)
            + BATT.cycle_cost_eur_per_kwh * _cycle_throughput_kw(H, t) * dt
        ]
    p += pulp.lpSum(obj)
    p.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.value(p.objective), _extract(H)


# --------------------------------------------------------------------------- #
# Passive baseline (deterministic simulation, no trading, no grid charging)
# --------------------------------------------------------------------------- #
def simulate_pvb_passive(pv, load, price):
    n = len(pv); dt = mc.DT_H; cap = BATT.capacity_kwh
    ec, ed = BATT.eff_charge, BATT.eff_discharge
    adder_std = GFC.adder_standard_series(n)
    fit = GFC.pv_feed_in_tariff
    soc = BATT.soc_init_frac * cap
    soc_min, soc_max = BATT.soc_min_frac * cap, BATT.soc_max_frac * cap

    cost = 0.0
    sched = {k: np.zeros(n) for k in ("g_load", "pv_grid", "d_pv_load", "pv_batt", "soc")}
    for t in range(n):
        pv_t, load_t = pv[t], load[t]
        pv_to_load = min(pv_t, load_t)
        res_pv = pv_t - pv_to_load
        res_load = load_t - pv_to_load
        # charge battery with surplus PV
        head = (soc_max - soc) / ec                       # AC kWh acceptable
        ch_ac = min(res_pv * dt, BATT.p_charge_max_kw * dt, head)
        soc += ch_ac * ec
        res_pv -= ch_ac / dt
        sched["pv_batt"][t] = ch_ac / dt
        # leftover PV exported (FiT)
        export = res_pv
        sched["pv_grid"][t] = export
        # serve residual load from battery, then grid
        if res_load > 0:
            avail = (soc - soc_min) * ed                  # AC kWh deliverable
            dis_ac = min(res_load * dt, BATT.p_discharge_max_kw * dt, avail)
            soc -= dis_ac / ed
            res_load -= dis_ac / dt
            sched["d_pv_load"][t] = dis_ac / dt
        g = max(res_load, 0.0)
        sched["g_load"][t] = g
        sched["soc"][t] = soc
        # economics
        cost += (price[t] * g * dt + adder_std[t] * g * dt
                 - (fit if fit is not None else price[t]) * export * dt)
    return cost, sched


# --------------------------------------------------------------------------- #
def _extract(H):
    n = H["n"]
    out = {}
    for k, v in H.items():
        if k == "n":
            continue
        out[k] = np.array([pulp.value(v[t]) for t in range(n)])
    out["soc"] = out["e_pv"] + out["e_grc"] + out["e_gra"]
    return out


# --------------------------------------------------------------------------- #
def main():
    n = NUM_DAYS * mc.STEPS_PER_DAY
    pv = mc.make_pv_profile(n, kwp=PV_KWP, season=SEASON)
    load = mc.make_load_profile(n, daily_kwh=DAILY_LOAD_KWH)
    da = mc.make_da_price(n)
    idp = mc.make_id_price(da)

    mc.print_block("PV + BATTERY (PVB) — MiSpeL-aware flexibility value")
    print(f"Horizon: {NUM_DAYS} day(s) @ 15 min  |  PV {PV_KWP} kWp ({SEASON})  "
          f"|  Battery {BATT.capacity_kwh} kWh / {BATT.p_charge_max_kw} kW")
    print(f"§14a enrolled: {GFC.s14a_enrolled}  "
          f"(Module2 cut {GFC.s14a_module2_reduction:.0%}, "
          f"Module1 €{GFC.s14a_module1_annual_eur}/yr)")
    print(f"PV {pv.sum()*mc.DT_H:.1f} kWh  |  Load {load.sum()*mc.DT_H:.1f} kWh  "
          f"|  DA mean {da.mean()*1000:.0f} €/MWh  |  ID mean {idp.mean()*1000:.0f} €/MWh")

    cost_pass, _ = simulate_pvb_passive(pv, load, da)
    cost_da, commit, _ = solve_pvb_market(pv, load, da, "DA")
    cost_daid, sch = solve_pvb_id(pv, load, commit, da, idp, "DA+ID")

    results = {
        "Passive (self-consumption only)": cost_pass,
        "DA-optimised": cost_da,
        "DA + ID (sequential)": cost_daid,
    }
    df = mc.value_table(results, n, GFC)

    mc.print_block("Net cost and flexibility value")
    print(df.to_string(index=False))

    inc_id = cost_da - cost_daid
    mc.print_block("Decomposition")
    print(f"Flexibility value (Passive - DA+ID)      : "
          f"€{cost_pass-cost_daid:8.2f} / horizon   "
          f"(€{mc.annualise(cost_pass-cost_daid, n):,.0f} / yr)")
    print(f"  of which DA optimisation                : "
          f"€{cost_pass-cost_da:8.2f} / horizon")
    print(f"  of which incremental ID re-dispatch     : "
          f"€{inc_id:8.2f} / horizon   "
          f"(€{mc.annualise(inc_id, n):,.0f} / yr)")

    # MiSpeL colour split of battery throughput (DA+ID solution)
    chg_pv = sch["pv_batt"].sum() * mc.DT_H
    chg_grc = sch["g_batt_c"].sum() * mc.DT_H
    chg_gra = sch["g_batt_a"].sum() * mc.DT_H
    mc.print_block("MiSpeL energy provenance (DA+ID battery charging, kWh)")
    print(f"PV-sourced            : {chg_pv:6.2f}")
    print(f"Grid (self-consume)   : {chg_grc:6.2f}   [pays §14a grid fee at import]")
    print(f"Grid (arbitrage/re-fed): {chg_gra:6.2f}   [storage privilege: wholesale only]")

    out = pd.DataFrame({
        "step": np.arange(n),
        "hour": mc._frac_hour_of_step(n),
        "da_eur_mwh": da * 1000, "id_eur_mwh": idp * 1000,
        "pv_kw": pv, "load_kw": load,
        "g_load_kw": sch["g_load"], "g_batt_consume_kw": sch["g_batt_c"],
        "g_batt_arb_kw": sch["g_batt_a"],
        "dis_pv_load_kw": sch["d_pv_load"], "dis_pv_grid_kw": sch["d_pv_grid"],
        "dis_grc_load_kw": sch["d_grc_load"], "dis_gra_grid_kw": sch["d_gra_grid"],
        "pv_grid_kw": sch["pv_grid"], "soc_kwh": sch["soc"],
    })
    out.to_csv("pvb_schedule.csv", index=False)
    print("\nFull 15-min schedule written to pvb_schedule.csv")


if __name__ == "__main__":
    main()
