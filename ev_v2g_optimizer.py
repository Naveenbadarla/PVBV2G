"""
ev_v2g_optimizer.py
===================
Bidirectional EV (V2G / V2H) flexibility-value optimiser for the German market,
MiSpeL-aware, co-optimising day-ahead (DA) and intraday (ID) markets under the
§14a EnWG controllable-consumption (wallbox) grid-fee regime.

No PV in this model (it is the standalone EV/V2G case). The pack must always be
charged enough to cover the daily trip; V2G/V2H only ever uses surplus.

WHAT IT COMPUTES
----------------
  1. Uncontrolled   plug-in-and-charge at full power to the departure target;
                    house load from grid; no V2G/V2H. The natural baseline.
  2. DA-optimised   smart (bi-directional) dispatch against DA prices.
  3. DA + ID (seq.) DA schedule committed, then re-dispatched against ID.

Flexibility value      = cost(Uncontrolled) − cost(DA+ID).
Incremental ID value   = cost(DA-only)      − cost(DA+ID).

MiSpeL MODELLING
----------------
Grid-charged pack energy is split into two colours so fees attribute correctly:

  e_drive  charged for DRIVING / V2H consumption -> pays the §14a wallbox grid
           fee + levies at the IMPORT instant; depletes via the trip and via
           discharge to house load (V2H).
  e_arb    charged purely to re-feed the grid (V2G arbitrage) -> under the
           storage privilege carries the wholesale price only; discharges to
           grid only, and MUST be fully re-fed before departure (energy left in
           the pack at departure would be driven away, not re-fed, so the
           privilege would not apply — enforced as e_arb = 0 at departure).

House base load keeps the standard (non-§14a) grid fee (separately metered).
Charging/discharging is possible only while the EV is plugged in.

LIMITATIONS
-----------
* ID stage assumes ID prices known (perfect ID foresight) -> realised value is
  lower with forecast error.
* Deterministic single daily trip pattern; edit EVConfig / make_ev_availability.
* Battery-degradation cost is a flat €/kWh throughput; refine with a cycle-depth
  model if traction-pack warranty terms matter.

Run:  python ev_v2g_optimizer.py
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import pulp

import mispel_common as mc

# --------------------------------------------------------------------------- #
NUM_DAYS = 1
DAILY_LOAD_KWH = 9.0

EV = mc.EVConfig(
    capacity_kwh=60.0, p_charge_max_kw=11.0, p_discharge_max_kw=11.0,
    eff_charge=0.92, eff_discharge=0.92,
    soc_min_frac=0.20, soc_max_frac=1.0, soc_init_frac=0.50,
    cycle_cost_eur_per_kwh=0.06,
    depart_hour=8, return_hour=17, trip_kwh=12.0, required_depart_soc_frac=0.80,
)
GFC = mc.GridFeeConfig(
    grid_fee_base=0.090, s14a_module2_reduction=0.0, s14a_module1_annual_eur=190.0,
    other_levies=0.060, elec_tax=0.0205, s14a_enrolled=True,
    storage_privilege_on_arbitrage=True, pv_feed_in_tariff=None,
)


# --------------------------------------------------------------------------- #
def _departure_prev_steps(n):
    """Index of the last plugged step before each departure (where the pack must
    meet the departure-SoC target and arbitrage energy must be cleared)."""
    h = mc._frac_hour_of_step(n)
    steps = []
    for t in range(n - 1):
        if (h[t] < EV.depart_hour) and (h[t + 1] >= EV.depart_hour):
            steps.append(t)
    # handle a horizon ending exactly at departure boundary
    return steps


def build_ev_model(load, plugged, trip_draw, prob_name="ev"):
    n = len(load); cap = EV.capacity_kwh
    ec, ed = EV.eff_charge, EV.eff_discharge; dt = mc.DT_H
    Pc, Pd = EV.p_charge_max_kw, EV.p_discharge_max_kw

    p = pulp.LpProblem(prob_name, pulp.LpMinimize)
    R = lambda name: pulp.LpVariable.dicts(name, range(n), lowBound=0)

    g_load = R("g_load")          # grid -> house load (standard fee)
    g_drive = R("g_drive")        # grid -> pack, drive/V2H colour (§14a fee)
    g_arb = R("g_arb")            # grid -> pack, arbitrage colour (privileged)
    d_drive_load = R("d_drive_load")   # V2H: drive colour -> house load
    d_arb_grid = R("d_arb_grid")       # V2G: arb colour -> grid
    e_drive = pulp.LpVariable.dicts("e_drive", range(n), lowBound=0)
    e_arb = pulp.LpVariable.dicts("e_arb", range(n), lowBound=0)

    dep_prev = set(_departure_prev_steps(n))
    init_drive = EV.soc_init_frac * cap

    for t in range(n):
        avail = plugged[t]
        # grid coupling only while plugged
        p += g_drive[t] + g_arb[t] <= Pc * avail
        p += d_drive_load[t] + d_arb_grid[t] <= Pd * avail
        # house load balance (V2H or grid)
        p += d_drive_load[t] + g_load[t] == load[t]

        prev_d = e_drive[t - 1] if t > 0 else init_drive
        prev_a = e_arb[t - 1] if t > 0 else 0.0
        # coloured SoC dynamics; trip energy depletes the drive colour directly
        p += e_drive[t] == prev_d + g_drive[t] * ec * dt - d_drive_load[t] / ed * dt - trip_draw[t]
        p += e_arb[t] == prev_a + g_arb[t] * ec * dt - d_arb_grid[t] / ed * dt
        # aggregate SoC window
        p += e_drive[t] + e_arb[t] >= EV.soc_min_frac * cap
        p += e_drive[t] + e_arb[t] <= EV.soc_max_frac * cap
        # departure requirements
        if t in dep_prev:
            p += e_drive[t] >= EV.required_depart_soc_frac * cap   # enough to drive
            p += e_arb[t] == 0                                     # arb fully re-fed

    p += e_drive[n - 1] + e_arb[n - 1] >= EV.soc_init_frac * cap   # no end drain

    H = dict(n=n, g_load=g_load, g_drive=g_drive, g_arb=g_arb,
             d_drive_load=d_drive_load, d_arb_grid=d_arb_grid,
             e_drive=e_drive, e_arb=e_arb)
    return p, H


# economic helpers ---------------------------------------------------------- #
def _imp_kw(H, t):      return H["g_load"][t] + H["g_drive"][t] + H["g_arb"][t]
def _exp_kw(H, t):      return H["d_arb_grid"][t]
def _net_q_kw(H, t):    return _imp_kw(H, t) - _exp_kw(H, t)
def _throughput(H, t):  return H["d_drive_load"][t] + H["d_arb_grid"][t]

def _fee_terms(H, t, a_std, a_s14a, a_arb, dt):
    return (a_std[t] * H["g_load"][t] * dt
            + a_s14a[t] * H["g_drive"][t] * dt
            + a_arb[t] * H["g_arb"][t] * dt)


def solve_ev_market(load, plugged, trip_draw, price, name="DA"):
    n = len(load); dt = mc.DT_H
    a_std, a_s14a, a_arb = (GFC.adder_standard_series(n),
                            GFC.adder_s14a_series(n), GFC.adder_arb_series(n))
    p, H = build_ev_model(load, plugged, trip_draw, f"ev_{name}")
    obj = []
    for t in range(n):
        obj += [price[t] * _imp_kw(H, t) * dt
                - price[t] * _exp_kw(H, t) * dt
                + _fee_terms(H, t, a_std, a_s14a, a_arb, dt)
                + EV.cycle_cost_eur_per_kwh * _throughput(H, t) * dt]
    p += pulp.lpSum(obj)
    p.solve(pulp.PULP_CBC_CMD(msg=0))
    commit = np.array([pulp.value(_net_q_kw(H, t)) for t in range(n)])
    return pulp.value(p.objective), commit, _extract(H)


def solve_ev_id(load, plugged, trip_draw, da_commit, da_price, id_price, name="DA+ID"):
    n = len(load); dt = mc.DT_H
    a_std, a_s14a, a_arb = (GFC.adder_standard_series(n),
                            GFC.adder_s14a_series(n), GFC.adder_arb_series(n))
    p, H = build_ev_model(load, plugged, trip_draw, f"ev_{name}")
    obj = []
    for t in range(n):
        q = _net_q_kw(H, t)
        wholesale = da_price[t] * da_commit[t] * dt + id_price[t] * (q - da_commit[t]) * dt
        obj += [wholesale + _fee_terms(H, t, a_std, a_s14a, a_arb, dt)
                + EV.cycle_cost_eur_per_kwh * _throughput(H, t) * dt]
    p += pulp.lpSum(obj)
    p.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.value(p.objective), _extract(H)


def simulate_ev_uncontrolled(load, plugged, trip_draw, price):
    """Plug-in-and-charge to the departure target at full power; no V2G/V2H."""
    n = len(load); dt = mc.DT_H; cap = EV.capacity_kwh
    ec = EV.eff_charge
    a_std = GFC.adder_standard_series(n)
    target = EV.required_depart_soc_frac * cap
    soc = EV.soc_init_frac * cap
    cost = 0.0
    sched = {k: np.zeros(n) for k in ("g_load", "g_drive", "soc")}
    for t in range(n):
        # trip depletion
        soc = max(soc - trip_draw[t], 0.0)
        # charge if plugged and below target
        g_pack = 0.0
        if plugged[t] and soc < target:
            head_ac = (cap - soc) / ec
            g_pack = min(EV.p_charge_max_kw * dt, (target - soc) / ec, head_ac) / dt
            soc += g_pack * ec * dt
        # house load from grid (no V2H)
        g_l = load[t]
        sched["g_drive"][t] = g_pack; sched["g_load"][t] = g_l; sched["soc"][t] = soc
        cost += (price[t] * (g_pack + g_l) * dt
                 + a_std[t] * g_l * dt
                 + GFC.adder_s14a_series(n)[t] * g_pack * dt)
    return cost, sched


def _extract(H):
    n = H["n"]; out = {}
    for k, v in H.items():
        if k == "n":
            continue
        out[k] = np.array([pulp.value(v[t]) for t in range(n)])
    out["soc"] = out["e_drive"] + out["e_arb"]
    return out


# --------------------------------------------------------------------------- #
def main():
    n = NUM_DAYS * mc.STEPS_PER_DAY
    load = mc.make_load_profile(n, daily_kwh=DAILY_LOAD_KWH)
    plugged, trip_draw = mc.make_ev_availability(n, EV)
    da = mc.make_da_price(n); idp = mc.make_id_price(da)

    mc.print_block("EV / V2G — MiSpeL-aware flexibility value")
    print(f"Horizon: {NUM_DAYS} day(s) @ 15 min  |  EV {EV.capacity_kwh} kWh / "
          f"{EV.p_charge_max_kw} kW bidirectional")
    print(f"Trip {EV.trip_kwh} kWh, away {EV.depart_hour:02d}:00-{EV.return_hour:02d}:00, "
          f"depart SoC >= {EV.required_depart_soc_frac:.0%}")
    print(f"§14a wallbox: enrolled={GFC.s14a_enrolled} "
          f"(Module2 {GFC.s14a_module2_reduction:.0%}); "
          f"storage privilege on V2G arbitrage: {GFC.storage_privilege_on_arbitrage}")
    print(f"House load {load.sum()*mc.DT_H:.1f} kWh  |  "
          f"DA mean {da.mean()*1000:.0f} €/MWh  |  ID mean {idp.mean()*1000:.0f} €/MWh")

    c_unc, _ = simulate_ev_uncontrolled(load, plugged, trip_draw, da)
    c_da, commit, _ = solve_ev_market(load, plugged, trip_draw, da, "DA")
    c_daid, sch = solve_ev_id(load, plugged, trip_draw, commit, da, idp, "DA+ID")

    results = {
        "Uncontrolled charging": c_unc,
        "DA-optimised (V2G/V2H)": c_da,
        "DA + ID (sequential)": c_daid,
    }
    df = mc.value_table({"Passive (self-consumption only)": c_unc, **{k: v for k, v in results.items() if k != "Uncontrolled charging"}}, n, GFC)
    df.loc[df["scenario"] == "Passive (self-consumption only)", "scenario"] = "Uncontrolled charging"

    mc.print_block("Net cost and flexibility value")
    print(df.to_string(index=False))

    inc_id = c_da - c_daid
    mc.print_block("Decomposition")
    print(f"Flexibility value (Uncontrolled - DA+ID) : "
          f"€{c_unc-c_daid:8.2f} / horizon   (€{mc.annualise(c_unc-c_daid, n):,.0f} / yr)")
    print(f"  of which smart DA dispatch              : €{c_unc-c_da:8.2f} / horizon")
    print(f"  of which incremental ID re-dispatch     : "
          f"€{inc_id:8.2f} / horizon   (€{mc.annualise(inc_id, n):,.0f} / yr)")

    chg_drive = sch["g_drive"].sum() * mc.DT_H
    chg_arb = sch["g_arb"].sum() * mc.DT_H
    v2h = sch["d_drive_load"].sum() * mc.DT_H
    v2g = sch["d_arb_grid"].sum() * mc.DT_H
    mc.print_block("MiSpeL provenance & bidirectional flows (DA+ID, kWh)")
    print(f"Grid charge - drive/V2H colour : {chg_drive:6.2f}  [§14a wallbox fee at import]")
    print(f"Grid charge - V2G arb colour   : {chg_arb:6.2f}  [storage privilege: wholesale only]")
    print(f"V2H discharge to house load    : {v2h:6.2f}")
    print(f"V2G discharge to grid          : {v2g:6.2f}")

    out = pd.DataFrame({
        "step": np.arange(n), "hour": mc._frac_hour_of_step(n),
        "plugged": plugged, "trip_kwh": trip_draw,
        "da_eur_mwh": da * 1000, "id_eur_mwh": idp * 1000, "load_kw": load,
        "g_load_kw": sch["g_load"], "g_drive_kw": sch["g_drive"], "g_arb_kw": sch["g_arb"],
        "v2h_kw": sch["d_drive_load"], "v2g_kw": sch["d_arb_grid"], "soc_kwh": sch["soc"],
    })
    out.to_csv("ev_v2g_schedule.csv", index=False)
    print("\nFull 15-min schedule written to ev_v2g_schedule.csv")


if __name__ == "__main__":
    main()
