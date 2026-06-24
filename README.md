# MiSpeL Flexibility-Value Explorer

Bidirectional dispatch optimisation for German residential flexibility, valuing
**PV + battery** and **EV / V2G** assets across the **day-ahead** (hourly) and
**intraday** (quarter-hourly) markets, under **§14a EnWG** grid fees and the
**MiSpeL** storage market-integration logic.

The distinctive piece: stored energy is tracked in provenance "colours" so grid
fees and levies attach only to energy reaching *final consumption*, while
grid → storage → grid re-export receives the storage privilege (wholesale only).
Flexibility value = optimised cost − passive-baseline cost, split into
day-ahead and incremental intraday contributions.

## Files
| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI — two tabs (PV+Battery, EV/V2G) |
| `pvb_optimizer.py` | PV + home-battery LP (DA+ID, §14a, MiSpeL) |
| `ev_v2g_optimizer.py` | EV / V2G LP (DA+ID, §14a, MiSpeL, V2H) |
| `mispel_common.py` | Shared configs + price/PV/load generators + helpers |

The optimisers are runnable standalone (`python pvb_optimizer.py`) and print a
value decomposition + write a 15-min schedule CSV. The app imports their solver
functions unchanged.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
Push this repo to GitHub, then create an app on share.streamlit.io pointing at
`app.py`. CBC (the LP solver) ships inside PuLP, so no extra system packages are
needed. Keep the horizon modest (1–7 days) for snappy interactive solves; run
long seasonal horizons locally.

## Make it real
The default price, PV and load series are **synthetic**. Replace the generators
in `mispel_common.py` (`make_da_price`, `make_id_price`, `make_pv_profile`,
`make_load_profile`) with your metered/market data — same shapes (15-min steps,
€/kWh and kW) and everything downstream works. If you wire in proprietary data,
keep it out of the repo (`.gitignore` a `data/` folder).

## Caveats (by design)
- The intraday stage assumes perfect ID foresight → realised ID value is an
  upper bound.
- V2G arbitrage value is highly sensitive to the pack cycle cost — sweep it.
- The arbitrage-colour storage privilege is legally contested behind-the-meter;
  toggle it off in the sidebar to see arbitrage value collapse.
