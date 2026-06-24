"""
app.py — MiSpeL Flexibility-Value Explorer
==========================================
Streamlit front-end for the two LP optimisers in this repo:

  * pvb_optimizer.py      PV + home battery, bidirectional, DA+ID, §14a, MiSpeL
  * ev_v2g_optimizer.py   EV / V2G (+V2H), bidirectional, DA+ID, §14a, MiSpeL

Both share mispel_common.py (price/PV/load generators, configs, helpers).

The optimisers expose their asset/tariff settings as module-level config
objects (BATT / EV and GFC). This app builds those objects from the UI controls,
assigns them onto the imported modules, and calls the existing solver functions
unchanged — so the maths shown here is exactly the maths the scripts run.

Run locally:        streamlit run app.py
Deploy:             push this repo to GitHub -> Streamlit Community Cloud.

Notes shown to the user in-app: prices/PV/load are synthetic by default (swap in
metered series in mispel_common.py); the ID stage assumes perfect ID foresight,
so realised intraday value is an upper bound.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

import mispel_common as mc
import pvb_optimizer as pvb
import ev_v2g_optimizer as evo

st.set_page_config(page_title="MiSpeL Flexibility-Value Explorer",
                   page_icon="⚡", layout="wide")

# Consistent colours across charts
COLORS = {
    "PV": "#f4a300", "Load": "#444444",
    "Grid import": "#d6336c", "Grid export": "#2b8a3e",
    "Battery → load": "#1c7ed6", "Battery → grid": "#74c0fc",
    "Grid charge": "#d6336c", "V2H → load": "#1c7ed6", "V2G → grid": "#2b8a3e",
    "DA": "#5c5f66", "ID": "#e8590c",
}


# --------------------------------------------------------------------------- #
# Shared chart helpers
# --------------------------------------------------------------------------- #
def power_soc_chart(hour, series_dict, soc, soc_label="SoC (kWh)"):
    """Layered Altair chart: kW flows (left axis) + SoC (independent right axis)."""
    long = pd.concat([
        pd.DataFrame({"hour": hour, "kW": v, "series": name})
        for name, v in series_dict.items()
    ], ignore_index=True)
    present = [s for s in COLORS if s in series_dict]
    flows = (
        alt.Chart(long)
        .mark_line(interpolate="step-after", strokeWidth=1.8)
        .encode(
            x=alt.X("hour:Q", title="hour of horizon",
                    scale=alt.Scale(domain=[float(hour.min()), float(hour.max())])),
            y=alt.Y("kW:Q", title="power (kW)"),
            color=alt.Color("series:N",
                            scale=alt.Scale(domain=present,
                                            range=[COLORS[s] for s in present]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["hour", "series", alt.Tooltip("kW:Q", format=".2f")],
        )
    )
    soc_df = pd.DataFrame({"hour": hour, "soc": soc})
    soc_area = (
        alt.Chart(soc_df)
        .mark_area(opacity=0.12, color="#868e96")
        .encode(
            x="hour:Q",
            y=alt.Y("soc:Q", title=soc_label),
            tooltip=[alt.Tooltip("soc:Q", format=".1f")],
        )
    )
    return (
        alt.layer(soc_area, flows)
        .resolve_scale(y="independent")
        .properties(height=320)
    )


def price_chart(hour, da, idp):
    df = pd.concat([
        pd.DataFrame({"hour": hour, "€/MWh": da * 1000, "series": "DA"}),
        pd.DataFrame({"hour": hour, "€/MWh": idp * 1000, "series": "ID"}),
    ], ignore_index=True)
    return (
        alt.Chart(df)
        .mark_line(interpolate="step-after", strokeWidth=1.6)
        .encode(
            x=alt.X("hour:Q", title="hour of horizon"),
            y=alt.Y("€/MWh:Q", title="price (€/MWh)"),
            color=alt.Color("series:N",
                            scale=alt.Scale(domain=["DA", "ID"],
                                            range=[COLORS["DA"], COLORS["ID"]]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["hour", "series", alt.Tooltip("€/MWh:Q", format=".1f")],
        )
        .properties(height=200)
    )


def comparison_table(names, costs, n, gfc):
    """Build the value table directly (robust to scenario naming)."""
    base = costs[0]
    m1 = (gfc.s14a_module1_annual_eur * mc.horizon_days(n) / 365.0
          if gfc.s14a_enrolled else 0.0)
    rows = []
    for name, cost in zip(names, costs):
        rows.append({
            "scenario": name,
            "net cost €/horizon": round(cost - m1, 2),
            "saving vs baseline €": round(base - cost, 2),
            "saving vs baseline €/yr": round(mc.annualise(base - cost, n), 0),
        })
    return pd.DataFrame(rows)


def make_gfc(p):
    return mc.GridFeeConfig(
        grid_fee_base=p["grid_fee_base"],
        s14a_module2_reduction=p["m2"],
        s14a_module1_annual_eur=p["m1"],
        other_levies=p["levies"],
        elec_tax=p["tax"],
        s14a_enrolled=p["enrolled"],
        storage_privilege_on_arbitrage=p["storage_priv"],
        pv_feed_in_tariff=(p["fit"] if p["fit_on"] else None),
    )


# --------------------------------------------------------------------------- #
# Cached compute — PV + Battery
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def compute_pvb(num_days, season, pv_kwp, daily_load,
                cap, p_ch, p_dis, eff_c, eff_d, soc_min, soc_init, cycle_cost,
                gfc_params):
    n = num_days * mc.STEPS_PER_DAY
    pv = mc.make_pv_profile(n, kwp=pv_kwp, season=season)
    load = mc.make_load_profile(n, daily_kwh=daily_load)
    da = mc.make_da_price(n)
    idp = mc.make_id_price(da)

    pvb.BATT = mc.BatteryConfig(
        capacity_kwh=cap, p_charge_max_kw=p_ch, p_discharge_max_kw=p_dis,
        eff_charge=eff_c, eff_discharge=eff_d,
        soc_min_frac=soc_min, soc_max_frac=1.0, soc_init_frac=soc_init,
        cycle_cost_eur_per_kwh=cycle_cost,
    )
    pvb.GFC = make_gfc(gfc_params)

    c_pass, _ = pvb.simulate_pvb_passive(pv, load, da)
    c_da, commit, _ = pvb.solve_pvb_market(pv, load, da, "DA")
    c_daid, sch = pvb.solve_pvb_id(pv, load, commit, da, idp, "DA+ID")

    return dict(n=n, pv=pv, load=load, da=da, idp=idp,
                c_pass=c_pass, c_da=c_da, c_daid=c_daid, sch=sch)


# --------------------------------------------------------------------------- #
# Cached compute — EV / V2G
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def compute_ev(num_days, daily_load,
               cap, p_ch, p_dis, eff_c, eff_d, soc_min, soc_init, cycle_cost,
               depart_h, return_h, trip_kwh, req_dep, gfc_params):
    n = num_days * mc.STEPS_PER_DAY
    load = mc.make_load_profile(n, daily_kwh=daily_load)
    da = mc.make_da_price(n)
    idp = mc.make_id_price(da)

    evo.EV = mc.EVConfig(
        capacity_kwh=cap, p_charge_max_kw=p_ch, p_discharge_max_kw=p_dis,
        eff_charge=eff_c, eff_discharge=eff_d,
        soc_min_frac=soc_min, soc_max_frac=1.0, soc_init_frac=soc_init,
        cycle_cost_eur_per_kwh=cycle_cost,
        depart_hour=depart_h, return_hour=return_h,
        trip_kwh=trip_kwh, required_depart_soc_frac=req_dep,
    )
    evo.GFC = make_gfc(gfc_params)

    plugged, trip_draw = mc.make_ev_availability(n, evo.EV)
    c_unc, _ = evo.simulate_ev_uncontrolled(load, plugged, trip_draw, da)
    c_da, commit, _ = evo.solve_ev_market(load, plugged, trip_draw, da, "DA")
    c_daid, sch = evo.solve_ev_id(load, plugged, trip_draw, commit, da, idp, "DA+ID")

    return dict(n=n, load=load, da=da, idp=idp, plugged=plugged, trip=trip_draw,
                c_unc=c_unc, c_da=c_da, c_daid=c_daid, sch=sch)


# --------------------------------------------------------------------------- #
# Sidebar — shared market & regulatory settings
# --------------------------------------------------------------------------- #
st.sidebar.title("⚡ MiSpeL settings")
st.sidebar.caption("Shared market & regulatory stack. Asset specs are per-tab.")

num_days = st.sidebar.slider("Horizon (days)", 1, 7, 2,
                             help="The whole horizon is solved at 15-min resolution. "
                                  "Annual figures are a ×365 scaling of this sample — "
                                  "use a few representative days for a credible number.")
season = st.sidebar.selectbox("PV season (Model A only)", ["summer", "winter"], 0)

st.sidebar.subheader("§14a EnWG")
enrolled = st.sidebar.checkbox("Enrolled as controllable device", True)
m2 = st.sidebar.slider("Module 2 grid-fee reduction", 0.0, 0.5, 0.0, 0.05,
                       format="%.0f%%",
                       help="Flat % cut on the (Module-3-shaped) grid fee for the "
                            "controllable asset's draw.") if enrolled else 0.0
m1 = st.sidebar.number_input("Module 1 bill credit (€/yr)", 0.0, 1000.0, 190.0, 10.0,
                             help="Flat annual network-bill reduction. Dispatch-"
                                  "neutral; pro-rated to the horizon in the table.") \
    if enrolled else 0.0

st.sidebar.subheader("Regulated adders (€/kWh)")
grid_fee_base = st.sidebar.number_input("Grid fee (base)", 0.0, 0.30, 0.090, 0.005, format="%.3f")
levies = st.sidebar.number_input("Other levies", 0.0, 0.20, 0.060, 0.005, format="%.3f")
tax = st.sidebar.number_input("Electricity tax", 0.0, 0.10, 0.0205, 0.0005, format="%.4f")

st.sidebar.subheader("MiSpeL storage privilege")
storage_priv = st.sidebar.checkbox("Exempt re-fed (arbitrage) energy from fees", True,
                                   help="Core MiSpeL lever. ON: grid energy charged "
                                        "purely to be re-exported pays wholesale only. "
                                        "OFF: it pays the full grid fee + levies and "
                                        "arbitrage value collapses. Legally contested "
                                        "behind-the-meter.")

st.sidebar.subheader("PV feed-in (Model A)")
fit_on = st.sidebar.checkbox("Fixed feed-in tariff", True)
fit = st.sidebar.number_input("FiT (€/kWh)", 0.0, 0.30, 0.080, 0.005, format="%.3f",
                              disabled=not fit_on)

gfc_params = dict(grid_fee_base=grid_fee_base, m2=m2, m1=m1, levies=levies, tax=tax,
                  enrolled=enrolled, storage_priv=storage_priv, fit=fit, fit_on=fit_on)


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("MiSpeL Flexibility-Value Explorer")
st.markdown(
    "Bidirectional dispatch optimisation across the German **day-ahead** "
    "(hourly) and **intraday** (quarter-hourly) markets, with **§14a EnWG** "
    "grid fees and **MiSpeL** energy-provenance accounting — so levies attach "
    "to final consumption, while grid→storage→grid re-export gets the storage "
    "privilege. Flexibility value = optimised cost vs. a passive baseline."
)
st.info("Prices, PV and load are **synthetic** demonstration series (swap your "
        "metered/market data into `mispel_common.py`). The ID stage assumes "
        "perfect intraday foresight, so realised ID value is an upper bound.",
        icon="ℹ️")

tab_pvb, tab_ev = st.tabs(["☀️  PV + Battery", "🚗  EV / V2G"])

# =========================================================================== #
# TAB 1 — PV + BATTERY
# =========================================================================== #
with tab_pvb:
    st.subheader("PV + home battery")
    c1, c2, c3 = st.columns(3)
    with c1:
        pv_kwp = st.slider("PV size (kWp)", 0.0, 20.0, 8.0, 0.5, key="pv_kwp")
        daily_load = st.slider("Daily household load (kWh)", 2.0, 30.0, 9.0, 0.5, key="pvb_load")
    with c2:
        cap = st.slider("Battery capacity (kWh)", 2.0, 30.0, 10.0, 0.5, key="pvb_cap")
        p_pow = st.slider("Battery power (kW)", 1.0, 15.0, 5.0, 0.5, key="pvb_pow")
    with c3:
        eff = st.slider("Round-trip basis — one-way efficiency", 0.85, 0.99, 0.95, 0.01, key="pvb_eff")
        cycle = st.slider("Cycle cost (€/kWh throughput)", 0.0, 0.20, 0.04, 0.01, key="pvb_cycle")
    with st.expander("Advanced (SoC limits)"):
        a1, a2 = st.columns(2)
        soc_min = a1.slider("Min SoC", 0.0, 0.5, 0.05, 0.01, key="pvb_socmin")
        soc_init = a2.slider("Initial SoC", 0.0, 1.0, 0.30, 0.05, key="pvb_socinit")

    res = compute_pvb(num_days, season, pv_kwp, daily_load,
                      cap, p_pow, p_pow, eff, eff, soc_min, soc_init, cycle,
                      gfc_params)
    n = res["n"]
    flex = res["c_pass"] - res["c_daid"]
    flex_yr = mc.annualise(flex, n)
    id_inc = res["c_da"] - res["c_daid"]

    m1c, m2c, m3c, m4c = st.columns(4)
    m1c.metric("Baseline cost", f"€{res['c_pass']:.2f}", help="Passive PV self-consumption, per horizon")
    m2c.metric("Optimised (DA+ID)", f"€{res['c_daid']:.2f}",
               delta=f"−€{flex:.2f}", delta_color="inverse")
    m3c.metric("Flexibility value", f"€{flex_yr:,.0f}/yr")
    m4c.metric("of which intraday", f"€{mc.annualise(id_inc, n):,.0f}/yr")

    st.markdown("**Value decomposition**")
    st.dataframe(
        comparison_table(
            ["Passive (self-consumption)", "DA-optimised", "DA + ID"],
            [res["c_pass"], res["c_da"], res["c_daid"]], n, pvb.GFC),
        hide_index=True, use_container_width=True)

    sch = res["sch"]
    pv_c = sch["pv_batt"].sum() * mc.DT_H
    grc = sch["g_batt_c"].sum() * mc.DT_H
    gra = sch["g_batt_a"].sum() * mc.DT_H
    st.markdown("**MiSpeL energy provenance — battery charging (kWh)**")
    p1, p2, p3 = st.columns(3)
    p1.metric("PV-sourced", f"{pv_c:.1f}", help="Self-consumption; avoids retail stack")
    p2.metric("Grid · self-consume", f"{grc:.1f}", help="Pays §14a grid fee at import")
    p3.metric("Grid · arbitrage", f"{gra:.1f}",
              help="Re-fed to grid; storage privilege → wholesale only"
                   + ("" if storage_priv else "  (privilege OFF: full fees)"))

    hour = mc._frac_hour_of_step(n) + (np.arange(n) // mc.STEPS_PER_DAY) * 24
    st.markdown("**Dispatch**")
    st.altair_chart(
        power_soc_chart(hour, {
            "PV": res["pv"], "Load": res["load"],
            "Grid import": sch["g_load"] + sch["g_batt_c"] + sch["g_batt_a"],
            "Grid export": -(sch["pv_grid"] + sch["d_pv_grid"] + sch["d_gra_grid"]),
            "Battery → load": sch["d_pv_load"] + sch["d_grc_load"],
            "Battery → grid": -(sch["d_pv_grid"] + sch["d_gra_grid"]),
        }, sch["soc"]),
        use_container_width=True)
    st.altair_chart(price_chart(hour, res["da"], res["idp"]), use_container_width=True)

    out = pd.DataFrame({
        "step": np.arange(n), "hour": hour,
        "da_eur_mwh": res["da"] * 1000, "id_eur_mwh": res["idp"] * 1000,
        "pv_kw": res["pv"], "load_kw": res["load"],
        "g_load_kw": sch["g_load"], "g_batt_consume_kw": sch["g_batt_c"],
        "g_batt_arb_kw": sch["g_batt_a"], "dis_pv_load_kw": sch["d_pv_load"],
        "dis_pv_grid_kw": sch["d_pv_grid"], "dis_grc_load_kw": sch["d_grc_load"],
        "dis_gra_grid_kw": sch["d_gra_grid"], "pv_grid_kw": sch["pv_grid"],
        "soc_kwh": sch["soc"],
    })
    st.download_button("⬇️  Download 15-min schedule (CSV)",
                       out.to_csv(index=False).encode(),
                       "pvb_schedule.csv", "text/csv")

# =========================================================================== #
# TAB 2 — EV / V2G
# =========================================================================== #
with tab_ev:
    st.subheader("EV / V2G (with V2H)")
    c1, c2, c3 = st.columns(3)
    with c1:
        ev_cap = st.slider("Pack capacity (kWh)", 20.0, 110.0, 60.0, 5.0, key="ev_cap")
        ev_pow = st.slider("Wallbox power (kW)", 3.7, 22.0, 11.0, 0.5, key="ev_pow")
    with c2:
        ev_eff = st.slider("One-way efficiency", 0.85, 0.98, 0.92, 0.01, key="ev_eff")
        ev_cycle = st.slider("Pack cycle cost (€/kWh)", 0.0, 0.20, 0.06, 0.01, key="ev_cycle",
                             help="Traction-pack degradation. V2G arbitrage value is "
                                  "very sensitive to this.")
        ev_load = st.slider("Daily household load (kWh)", 2.0, 30.0, 9.0, 0.5, key="ev_load")
    with c3:
        depart_h, return_h = st.slider("Away window (h)", 0, 23, (8, 17), key="ev_away")
        trip_kwh = st.slider("Trip energy (kWh/day)", 0.0, 40.0, 12.0, 1.0, key="ev_trip")
        req_dep = st.slider("Required departure SoC", 0.3, 1.0, 0.80, 0.05, key="ev_req")
    with st.expander("Advanced (SoC limits)"):
        a1, a2 = st.columns(2)
        ev_socmin = a1.slider("Min SoC (comfort floor)", 0.0, 0.5, 0.20, 0.05, key="ev_socmin")
        ev_socinit = a2.slider("Initial SoC", 0.0, 1.0, 0.50, 0.05, key="ev_socinit")

    rev = compute_ev(num_days, ev_load, ev_cap, ev_pow, ev_pow, ev_eff, ev_eff,
                     ev_socmin, ev_socinit, ev_cycle,
                     depart_h, return_h, trip_kwh, req_dep, gfc_params)
    n = rev["n"]
    flex = rev["c_unc"] - rev["c_daid"]
    id_inc = rev["c_da"] - rev["c_daid"]

    m1c, m2c, m3c, m4c = st.columns(4)
    m1c.metric("Baseline (dumb)", f"€{rev['c_unc']:.2f}", help="Uncontrolled plug-and-charge")
    m2c.metric("Optimised (DA+ID)", f"€{rev['c_daid']:.2f}",
               delta=f"−€{flex:.2f}", delta_color="inverse")
    m3c.metric("Flexibility value", f"€{mc.annualise(flex, n):,.0f}/yr")
    m4c.metric("of which intraday", f"€{mc.annualise(id_inc, n):,.0f}/yr")

    st.markdown("**Value decomposition**")
    st.dataframe(
        comparison_table(
            ["Uncontrolled charging", "DA-optimised (V2G/V2H)", "DA + ID"],
            [rev["c_unc"], rev["c_da"], rev["c_daid"]], n, evo.GFC),
        hide_index=True, use_container_width=True)

    sch = rev["sch"]
    chg_d = sch["g_drive"].sum() * mc.DT_H
    chg_a = sch["g_arb"].sum() * mc.DT_H
    v2h = sch["d_drive_load"].sum() * mc.DT_H
    v2g = sch["d_arb_grid"].sum() * mc.DT_H
    st.markdown("**MiSpeL provenance & bidirectional flows (kWh)**")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Charge · drive/V2H", f"{chg_d:.1f}", help="§14a wallbox fee at import")
    p2.metric("Charge · V2G arb", f"{chg_a:.1f}",
              help="Storage privilege → wholesale only"
                   + ("" if storage_priv else "  (privilege OFF)"))
    p3.metric("V2H → load", f"{v2h:.1f}")
    p4.metric("V2G → grid", f"{v2g:.1f}")
    if chg_a < 0.05 and v2g < 0.05:
        st.caption("⚙️ No V2G arbitrage at these settings — the pack cycle cost "
                   "exceeds the available spread. Lower it or widen the horizon to "
                   "see arbitrage activate; value here is smart-charging + V2H.")

    hour = mc._frac_hour_of_step(n) + (np.arange(n) // mc.STEPS_PER_DAY) * 24
    st.markdown("**Dispatch**")
    away = (rev["plugged"] == 0).astype(float) * rev["sch"]["soc"].max()
    base_chart = power_soc_chart(hour, {
        "Grid charge": sch["g_drive"] + sch["g_arb"],
        "V2H → load": sch["d_drive_load"],
        "V2G → grid": -sch["d_arb_grid"],
    }, sch["soc"])
    st.altair_chart(base_chart, use_container_width=True)
    st.caption(f"Trip {trip_kwh:.0f} kWh/day · away "
               f"{depart_h:02d}:00–{return_h:02d}:00 · plugged "
               f"{rev['plugged'].mean():.0%} of the horizon.")
    st.altair_chart(price_chart(hour, rev["da"], rev["idp"]), use_container_width=True)

    out = pd.DataFrame({
        "step": np.arange(n), "hour": hour,
        "plugged": rev["plugged"], "trip_kwh": rev["trip"],
        "da_eur_mwh": rev["da"] * 1000, "id_eur_mwh": rev["idp"] * 1000,
        "home_load_kw": rev["load"], "g_load_kw": sch["g_load"],
        "g_drive_kw": sch["g_drive"], "g_arb_kw": sch["g_arb"],
        "v2h_kw": sch["d_drive_load"], "v2g_kw": sch["d_arb_grid"],
        "soc_kwh": sch["soc"],
    })
    st.download_button("⬇️  Download 15-min schedule (CSV)",
                       out.to_csv(index=False).encode(),
                       "ev_v2g_schedule.csv", "text/csv")

st.divider()
st.caption("LP solved with CBC (bundled in PuLP). Two colours of stored energy "
           "track provenance for correct fee attribution under MiSpeL. "
           "Edit asset/tariff defaults in the optimiser configs; swap synthetic "
           "series for metered data in mispel_common.py.")
