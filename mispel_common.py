"""
mispel_common.py
================
Shared scaffolding for the two MiSpeL-aware flexibility-value optimisers
(PV+battery and EV/V2G). Holds:

  * synthetic but plausible German market/asset data (DA, ID, PV, load, EV use)
  * the grid-fee / levy / §14a EnWG configuration
  * a small reporting + plotting helper

MiSpeL = "Marktintegration von Speichern und Ladepunkten". The market-integration
logic that the optimisers encode (and that a naive battery LP ignores) is:

  1. ENERGY PROVENANCE ("coloured" energy). Energy stored in the battery is
     tracked as PV-sourced vs grid-sourced. This matters because grid fees /
     levies are paid on the *physical* grid draw at charge time, and a storage
     system is not charged grid fees a second time when grid-charged energy is
     later re-fed to the grid (storage privilege). PV-sourced energy discharged
     to load avoids the *full retail* price; grid-sourced energy cycled back to
     grid is pure wholesale arbitrage.

  2. §14a EnWG controllable-consumption grid fees. The grid draw of the
     controllable device (home battery charging / wallbox) is settled on a
     REDUCED and TIME-VARIABLE grid-fee component:
        - Module 1: flat annual € reduction      -> affects the bill, NOT dispatch
        - Module 2: % reduction on ct/kWh grid fee -> lowers per-kWh draw cost
        - Module 3: time-variable grid fee (HT/NT/super-low windows)
                                                   -> creates a dispatch signal
     Only the *energy* (ct/kWh) grid-fee component is modelled per-interval;
     Module 1 is reported as a lump-sum bill adjustment.

Prices are wholesale (DA hourly, ID quarter-hourly). Retail import price for
serving load = wholesale + grid_fee[t]*(§14a factor) + other_levies + tax.
Export to grid is remunerated at the wholesale (DA/ID) price; PV direct export
can optionally take a feed-in tariff instead.

All numbers are illustrative defaults — replace the series / parameters with
your own metered data. Resolution is 15 min (the finer ID grid); the DA price
is a step function held constant across the four quarters of each hour.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Time grid
# --------------------------------------------------------------------------- #
DT_H = 0.25                      # interval length in hours (15 min)
STEPS_PER_DAY = int(24 / DT_H)   # 96


# --------------------------------------------------------------------------- #
# Grid-fee / levy / §14a configuration  (all in €/kWh unless noted)
# --------------------------------------------------------------------------- #
@dataclass
class GridFeeConfig:
    # Energy-based grid fee (Netzentgelt, arbeitsbezogen) for the standard,
    # non-§14a window. Module 3 time-variable windows scale this.
    grid_fee_base: float = 0.090          # €/kWh standard window

    # §14a Module 3 time-variable grid fee: multipliers on grid_fee_base by hour.
    # Super-low (NT) overnight, high (HT) in the evening grid-stress window.
    # Hours are local clock hours [0..23].
    s14a_module3_multiplier: dict = field(default_factory=lambda: {
        **{h: 0.40 for h in range(0, 6)},     # 00-06 super-low (NT)
        **{h: 1.00 for h in range(6, 16)},    # 06-16 standard
        **{h: 1.50 for h in range(16, 20)},   # 16-20 high (HT, grid stress)
        **{h: 1.00 for h in range(20, 24)},   # 20-24 standard
    })

    # §14a Module 2: flat % reduction on the (already Module-3-shaped) grid fee
    # applied to the controllable device's grid draw. 0.0 = no reduction.
    s14a_module2_reduction: float = 0.0

    # §14a Module 1: flat annual € reduction on the network bill (dispatch-neutral).
    # Pro-rated to the horizon in the report. Set per your DSO's published value.
    s14a_module1_annual_eur: float = 190.0

    # Other per-kWh adders on *physical* grid import (levies, surcharges, tax).
    # Not reduced by §14a (which only touches the grid-fee component).
    other_levies: float = 0.060           # €/kWh (concession, KWKG/§19, etc.)
    elec_tax: float = 0.0205              # €/kWh Stromsteuer

    # Whether the home battery / wallbox grid draw is enrolled under §14a.
    s14a_enrolled: bool = True

    # MiSpeL storage privilege: if True, grid energy charged purely to be re-fed
    # to the grid (arbitrage colour) is exempt from grid fees + levies (storage
    # that is fully re-fed, given the MiSpeL metering concept). This is legally
    # contested for behind-the-meter home batteries — set False to charge such
    # draw the standard grid fee + levies and see the arbitrage value collapse.
    storage_privilege_on_arbitrage: bool = True

    # Feed-in tariff for PV *direct* export (€/kWh). Set None to remunerate PV
    # export at the wholesale price instead. Battery-to-grid is always wholesale.
    pv_feed_in_tariff: float | None = 0.080

    def grid_fee_series(self, n_steps: int) -> np.ndarray:
        """Per-interval grid-fee component (€/kWh) applied to controllable draw,
        including Module 3 time shape and the Module 2 reduction if enrolled."""
        mult = np.array([self.s14a_module3_multiplier[h]
                         for h in _hour_of_step(n_steps)])
        fee = self.grid_fee_base * mult
        if self.s14a_enrolled:
            fee = fee * (1.0 - self.s14a_module2_reduction)
        return fee

    def adder_s14a_series(self, n_steps: int) -> np.ndarray:
        """Non-wholesale adder (€/kWh) on the CONTROLLABLE device's metered grid
        draw (battery/wallbox charging for self-consumption):
        §14a-shaped/reduced grid fee + levies + tax. Keyed to the import instant.
        Energy charged purely for re-feed (storage privilege) is exempt and is
        modelled with a separate variable that carries no adder."""
        return self.grid_fee_series(n_steps) + self.other_levies + self.elec_tax

    def adder_standard_series(self, n_steps: int) -> np.ndarray:
        """Non-wholesale adder (€/kWh) on ordinary household base-load grid draw,
        which is NOT the controllable device and keeps the standard (flat,
        non-reduced) grid fee + levies + tax. Assumes the controllable asset is
        separately metered (the MiSpeL measurement concept)."""
        return np.full(n_steps, self.grid_fee_base + self.other_levies + self.elec_tax)

    def adder_arb_series(self, n_steps: int) -> np.ndarray:
        """Adder (€/kWh) on grid energy charged purely for re-feed (arbitrage
        colour). Zero under the storage privilege; otherwise the standard grid
        fee + levies + tax (treated as ordinary withdrawal)."""
        if self.storage_privilege_on_arbitrage:
            return np.zeros(n_steps)
        return self.adder_standard_series(n_steps)

    # Backwards-compatible alias
    def import_adder_series(self, n_steps: int) -> np.ndarray:
        return self.adder_s14a_series(n_steps)


# --------------------------------------------------------------------------- #
# Asset / battery configuration
# --------------------------------------------------------------------------- #
@dataclass
class BatteryConfig:
    capacity_kwh: float = 10.0
    p_charge_max_kw: float = 5.0
    p_discharge_max_kw: float = 5.0
    eff_charge: float = 0.95         # AC->DC in
    eff_discharge: float = 0.95      # DC->AC out
    soc_min_frac: float = 0.05
    soc_max_frac: float = 1.00
    soc_init_frac: float = 0.30
    cycle_cost_eur_per_kwh: float = 0.04   # degradation cost per kWh throughput (one side)


@dataclass
class EVConfig:
    capacity_kwh: float = 60.0
    p_charge_max_kw: float = 11.0
    p_discharge_max_kw: float = 11.0       # V2G/V2H inverter limit
    eff_charge: float = 0.92
    eff_discharge: float = 0.92
    soc_min_frac: float = 0.20             # user comfort floor
    soc_max_frac: float = 1.00
    soc_init_frac: float = 0.50
    cycle_cost_eur_per_kwh: float = 0.06   # higher: traction-pack degradation
    # Daily trip: leaves home, consumes energy, must be charged enough to leave.
    depart_hour: int = 8
    return_hour: int = 17
    trip_kwh: float = 12.0                 # energy consumed while away
    required_depart_soc_frac: float = 0.80 # must hold >= this at departure


# --------------------------------------------------------------------------- #
# Helpers for the time grid
# --------------------------------------------------------------------------- #
def _hour_of_step(n_steps: int) -> np.ndarray:
    """Clock hour [0..23] for each 15-min step, tiled over multiple days."""
    steps = np.arange(n_steps)
    return ((steps % STEPS_PER_DAY) * DT_H).astype(int) % 24


def _frac_hour_of_step(n_steps: int) -> np.ndarray:
    steps = np.arange(n_steps)
    return (steps % STEPS_PER_DAY) * DT_H


# --------------------------------------------------------------------------- #
# Synthetic data generation
# --------------------------------------------------------------------------- #
def make_da_price(n_steps: int, seed: int = 7) -> np.ndarray:
    """Day-ahead wholesale price (€/kWh), hourly resolution held over 15-min
    steps. Shape: overnight low, midday solar depression, evening peak."""
    rng = np.random.default_rng(seed)
    h = _frac_hour_of_step(n_steps)
    # base €/MWh shape
    base = (70
            - 35 * np.exp(-((h - 13) ** 2) / (2 * 2.5 ** 2))   # midday dip
            + 80 * np.exp(-((h - 19) ** 2) / (2 * 1.8 ** 2))   # evening peak
            + 15 * np.exp(-((h - 8) ** 2) / (2 * 1.5 ** 2)))   # morning bump
    # hold constant within each hour (DA is hourly), add small day-to-day noise
    hourly_idx = (np.arange(n_steps) // int(1 / DT_H))
    day_noise = rng.normal(0, 6, size=hourly_idx.max() + 1)[hourly_idx]
    eur_mwh = np.maximum(base + day_noise, -20.0)
    return eur_mwh / 1000.0


def make_id_price(da_price: np.ndarray, seed: int = 11) -> np.ndarray:
    """Intraday price (€/kWh) at 15-min resolution: DA plus mean-reverting
    quarter-hourly volatility and occasional ramp-driven spikes."""
    rng = np.random.default_rng(seed)
    n = len(da_price)
    noise = rng.normal(0, 12, size=n) / 1000.0          # ±12 €/MWh typical
    # add sharper deviations around steep PV/load ramps (morning & evening)
    h = _frac_hour_of_step(n)
    ramp = (25 * np.exp(-((h - 18.5) ** 2) / (2 * 1.0 ** 2))
            - 18 * np.exp(-((h - 11) ** 2) / (2 * 1.0 ** 2))) / 1000.0
    spike = (rng.random(n) < 0.03) * rng.normal(0, 40, size=n) / 1000.0
    return np.maximum(da_price + noise + ramp + spike, -0.05)


def make_pv_profile(n_steps: int, kwp: float = 8.0, season: str = "summer") -> np.ndarray:
    """PV generation (kW) per 15-min step. season in {'summer','winter'}."""
    h = _frac_hour_of_step(n_steps)
    peak = {"summer": 1.0, "winter": 0.45}[season]
    width = {"summer": 3.2, "winter": 2.2}[season]
    centre = 13.0
    shape = np.exp(-((h - centre) ** 2) / (2 * width ** 2))
    shape[(h < 5) | (h > 21)] = 0.0
    return kwp * peak * shape


def make_load_profile(n_steps: int, daily_kwh: float = 9.0, seed: int = 3) -> np.ndarray:
    """Household base load (kW) per 15-min step: overnight base, morning and
    evening peaks. Scaled to ~daily_kwh per day."""
    rng = np.random.default_rng(seed)
    h = _frac_hour_of_step(n_steps)
    shape = (0.25
             + 0.9 * np.exp(-((h - 7.5) ** 2) / (2 * 1.2 ** 2))
             + 1.3 * np.exp(-((h - 19.5) ** 2) / (2 * 1.6 ** 2)))
    shape = shape * (1 + rng.normal(0, 0.05, size=n_steps))
    shape = np.clip(shape, 0.05, None)
    # scale per day to target daily_kwh
    energy_per_day = shape[:STEPS_PER_DAY].sum() * DT_H
    return shape * (daily_kwh / energy_per_day)


def make_ev_availability(n_steps: int, ev: EVConfig):
    """Returns (plugged[t] in {0,1}, trip_draw[t] kWh) for the EV.
    Energy is consumed in one block over the away window each day."""
    h = _frac_hour_of_step(n_steps)
    plugged = ~((h >= ev.depart_hour) & (h < ev.return_hour))
    # distribute trip energy across the away steps as a "load" the pack must cover
    away = ((h >= ev.depart_hour) & (h < ev.return_hour))
    trip_draw = np.zeros(n_steps)
    away_steps_per_day = away[:STEPS_PER_DAY].sum()
    if away_steps_per_day > 0:
        trip_draw[away] = ev.trip_kwh / away_steps_per_day
    return plugged.astype(int), trip_draw


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def horizon_days(n_steps: int) -> float:
    return n_steps * DT_H / 24.0


def annualise(value_eur: float, n_steps: int) -> float:
    return value_eur * 365.0 / horizon_days(n_steps)


def print_block(title: str):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def value_table(results: dict, n_steps: int, gfc: GridFeeConfig) -> pd.DataFrame:
    """results: {scenario_name: net_cost_eur}. Lower cost = better.
    Builds a comparison vs the passive baseline and annualises."""
    base = results["Passive (self-consumption only)"]
    rows = []
    m1 = gfc.s14a_module1_annual_eur * horizon_days(n_steps) / 365.0 if gfc.s14a_enrolled else 0.0
    for name, cost in results.items():
        cost_after_m1 = cost - m1
        rows.append({
            "scenario": name,
            "net_cost_eur_horizon": round(cost_after_m1, 2),
            "saving_vs_passive_eur": round(base - cost, 2),
            "saving_vs_passive_eur_annual": round(annualise(base - cost, n_steps), 0),
        })
    df = pd.DataFrame(rows)
    return df
