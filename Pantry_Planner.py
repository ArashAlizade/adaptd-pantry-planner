"""ADAPT-D initial planner: non-retail (pantry) coverage model for Detroit.

Run:  streamlit run app.py
To add it to an existing multi-page Streamlit app, copy this file into pages/
and keep the data/ folder next to it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

DATA = Path(__file__).parent / "data"
SCENARIOS = ["Low demand / lean supply", "Low demand / abundant supply",
             "High demand / lean supply", "High demand / abundant supply"]

st.set_page_config(page_title="ADAPT-D pantry coverage planner", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    tracts = pd.read_csv(DATA / "tracts.csv", dtype={"geoid": str})
    existing = pd.read_csv(DATA / "existing_sites.csv")
    cand = pd.read_csv(DATA / "candidate_sites.csv")
    return tracts, existing, cand


@st.cache_data
def load_transit():
    import json
    tp = pd.read_csv(DATA / "transit_pairs.csv", dtype={"geoid": str})
    routes = json.load(open(DATA / "bus_routes.json"))
    return tp, routes


def miles(lat1, lon1, lat2, lon2):
    """Straight-line (haversine) distance matrix in miles."""
    p1, p2 = np.radians(lat1)[:, None], np.radians(lat2)[None, :]
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------ model
@st.cache_data(show_spinner=False)
def solve(demand_lo, demand_hi, supply_lo, supply_hi, lbs_per_visit, reach_walk, reach_car,
          circuity, hh_per_hour, hours_cap, new_hours, n_min, n_max, priority, walkup_only,
          include_hot_meal, cand_types, allow_new, use_transit):
    """Car/no-car model. Two demand groups per tract:
    - car households: reach_car miles, may use any site (incl. drive-up)
    - no-car households: reach_walk miles, walk-up/open sites only
    """
    tracts, existing, cand = load()
    ex = existing.copy()
    if not include_hot_meal:
        ex = ex[ex.subtype.str.strip() != "Hot Meal"]
    hrs = ex.weekly_hours_walkup if walkup_only else ex.weekly_hours
    ex = ex.assign(capacity=np.minimum(hrs, hours_cap) * hh_per_hour,
                   open_hours=np.minimum(ex.weekly_hours, hours_cap) * hh_per_hour,
                   walk_ok=(ex.weekly_hours_walkup > 0))
    ca = (cand[cand.subtype.isin(cand_types)].assign(capacity=new_hours * hh_per_hour, walk_ok=True)
          if allow_new else cand.iloc[0:0].assign(capacity=0.0, walk_ok=True))
    sites = pd.concat([ex, ca], ignore_index=True)
    nE, nC, nS, nT = len(ex), len(ca), len(ex) + len(ca), len(tracts)

    dist = miles(tracts.lat.values, tracts.lon.values, sites.lat.values, sites.lon.values) * circuity
    cap_pos = sites.capacity.values[None, :] > 0
    # group 0 = car households; group 1 = no-car households
    ok0 = (dist <= reach_car) & cap_pos
    ok1 = (dist <= reach_walk) & cap_pos & sites.walk_ok.values[None, :]
    if use_transit:                      # DDOT same-route bus connection extends no-car reach
        tp, _ = load_transit()
        t_idx = {g: a for a, g in enumerate(tracts.geoid)}
        s_idx = {sid: b for b, sid in enumerate(sites.site_id)}
        ok_bus = np.zeros_like(ok1)
        rows_b = tp.geoid.map(t_idx); cols_b = tp.site_id.map(s_idx)
        keep = rows_b.notna() & cols_b.notna()
        ok_bus[rows_b[keep].astype(int), cols_b[keep].astype(int)] = True
        ok1 |= ok_bus & cap_pos & sites.walk_ok.values[None, :]
    def nearest(ok, K=25):      # keep each tract's K nearest admissible sites - slashes model size
        d2 = np.where(ok, dist, np.inf)
        keep = np.zeros_like(ok)
        idx = np.argsort(d2, axis=1)[:, :K]
        for a in range(ok.shape[0]):
            cols = idx[a][np.isfinite(d2[a, idx[a]])]
            keep[a, cols] = True
        return keep
    ti0, sj0 = np.nonzero(nearest(ok0))
    ti1, sj1 = np.nonzero(nearest(ok1))
    ti = np.concatenate([ti0, ti1]); sj = np.concatenate([sj0, sj1])
    grp = np.concatenate([np.zeros(len(ti0), int), np.ones(len(ti1), int)])
    nP = len(ti)

    base = tracts.food_insecure_hh.values
    car_share = 1 - tracts.no_vehicle_share.values
    base_g = np.where(grp == 0, (base * car_share)[ti], (base * (1 - car_share))[ti])  # per-pair group size (for bounds via group-demand rows)
    dem_rate = {0: demand_lo, 1: demand_lo, 2: demand_hi, 3: demand_hi}
    sup = {0: supply_lo, 1: supply_hi, 2: supply_lo, 3: supply_hi}
    w = {"Coverage: most households served": np.ones(nT),
         "Need: highest food-insecurity rate first": 1 + tracts.food_insecure_rate.values / tracts.food_insecure_rate.max(),
         "Car-limited: fewest vehicles first": 1 + tracts.no_vehicle_share.values / tracts.no_vehicle_share.max()}[priority]

    # demand rows: one per tract x group
    drow = ti * 2 + grp
    dem_g = {s: np.concatenate([base * car_share, base * (1 - car_share)]).reshape(2, nT).T.reshape(-1) * dem_rate[s]
             for s in range(4)}  # length 2*nT, ordered tract0-car, tract0-nocar, tract1-car, ...

    def run(open_new, enforce_min=True):
        nY = 4 * nP
        nV = nY + nC
        c = np.zeros(nV)
        tie = 1 + 0.02 * (grp == 1)   # tie-break: prefer serving no-car households among equal totals
        for s in range(4):
            c[s * nP:(s + 1) * nP] = -(w[ti] * tie) / 4.0
        c[nY:] = 1e-3
        rows, cols, vals, ub, r = [], [], [], [], 0
        for s in range(4):
            off = s * nP
            rows += list(r + drow); cols += list(off + np.arange(nP)); vals += [1.0] * nP
            ub += list(dem_g[s]); r += 2 * nT
            rows += list(r + sj); cols += list(off + np.arange(nP)); vals += [1.0] * nP
            for k in range(nC):
                rows.append(r + nE + k); cols.append(nY + k); vals.append(-ca.capacity.values[k])
            ub += list(ex.capacity.values) + [0.0] * nC; r += nS
            rows += [r] * nP; cols += list(off + np.arange(nP)); vals += [1.0] * nP
            ub.append(sup[s] / lbs_per_visit); r += 1
        lb_con = [-np.inf] * r
        if nC:
            rows += [r] * nC; cols += list(nY + np.arange(nC)); vals += [1.0] * nC
            lb_con.append(min(n_min, nC) if enforce_min else 0); ub.append(min(n_max, nC)); r += 1
        A = coo_matrix((vals, (rows, cols)), shape=(r, nV)).tocsr()
        hi = np.concatenate([np.full(nY, np.inf), np.ones(nC)])
        lo = np.zeros(nV)
        if open_new is not None:
            lo[nY:] = hi[nY:] = open_new
        integ = np.concatenate([np.zeros(nY), np.ones(nC)])
        res = milp(c, constraints=LinearConstraint(A, lb_con, ub), bounds=Bounds(lo, hi),
                   integrality=integ, options={"time_limit": 60, "mip_rel_gap": 0.002})
        if res.x is None:
            return None
        return res.x[:nY].reshape(4, nP), np.round(res.x[nY:]).astype(int)

    if nC and n_max > 0:
        b = run(np.zeros(nC), enforce_min=False)
        o = run(None)
    else:
        b = o = run(None, enforce_min=False)
    if b is None or o is None:
        return None
    (yb, _), (yo, xo) = b, o

    def per_tract(y, g=None):
        out = []
        for s in range(4):
            yy = y[s] if g is None else np.where(grp == g, y[s], 0.0)
            out.append(np.bincount(ti, weights=yy, minlength=nT))
        return np.array(out)

    def per_site(y):
        return np.array([np.bincount(sj, weights=y[s], minlength=nS) for s in range(4)])

    open_idx = np.concatenate([np.arange(nE), nE + np.nonzero(xo)[0]])
    def reach_mask(g_ok, idx):
        m = np.zeros(nT, bool); sel = np.isin(sj, idx); m[ti[sel & (grp == g_ok)]] = True; return m
    dem_nc = {s: dem_g[s].reshape(nT, 2)[:, 1] for s in range(4)}
    return dict(tracts=tracts, sites=sites, nE=nE, x=xo,
                dem=np.array([dem_g[s].reshape(nT, 2).sum(1) for s in range(4)]),
                dem_nocar=np.array([dem_nc[s] for s in range(4)]),
                tb=per_tract(yb), to=per_tract(yo),
                tb_nc=per_tract(yb, 1), to_nc=per_tract(yo, 1),
                sb=per_site(yb), so=per_site(yo),
                reach_now=reach_mask(0, np.arange(nE)) | reach_mask(1, np.arange(nE)),
                reach_new=reach_mask(0, open_idx) | reach_mask(1, open_idx),
                reach_now_nc=reach_mask(1, np.arange(nE)), reach_new_nc=reach_mask(1, open_idx),
                pairs=nP)


# ------------------------------------------------------------------ sidebar
tracts, existing, cand = load()
st.title("ADAPT-D pantry coverage planner")
st.caption("Non-retail food network only (pantries, distributions, hot meals). Chooses new distribution "
           "locations to maximise food-insecure households served within reach. Initial version: "
           "inputs are public data and stated assumptions, not observed pantry use.")

sb = st.sidebar
sb.header("Locations")
allow_new = sb.checkbox("Allow new locations", True)
n_min, n_max = sb.slider("New locations to open (min, max)", 0, 60, (0, 15), disabled=not allow_new)
types = sorted(cand.subtype.unique())
cand_types = sb.multiselect("Candidate host types", types, default=types, disabled=not allow_new)
new_hours = sb.slider("Hours per week at each new location", 1.0, 12.0, 3.0, 0.5, disabled=not allow_new)

sb.header("Demand")
d_lo, d_hi = sb.slider("Food-insecure households seeking pantry food each week (%), low and high", 1, 40, (6, 21))
sb.caption("Default 6% = 26% use a pantry, once a month. 21% = 45.5% use one, twice a month (USDA ERS use rates; visit frequency assumed).")

sb.header("Supply")
s_lo, s_hi = sb.slider("Donated food available (thousand lb per week), lean and abundant", 25, 1000, (150, 450), 25)
lbs = sb.slider("Pounds per household visit", 15, 60, 32)
sb.caption("Supply range and pounds per visit are placeholders. Replace with operator figures.")

sb.header("Reach and capacity")
reach_walk = sb.slider("Reach without a car (miles, walking)", 0.25, 2.0, 0.5, 0.25)
reach_car = sb.slider("Reach with a car (miles, driving)", 1.0, 6.0, 3.0, 0.5)
use_transit = sb.checkbox("No-car households can also ride DDOT buses", True,
                          help="Adds a site to a no-car household's reach when one weekday DDOT route has a stop "
                               "within ~0.5 mi of both the home tract and the site (June 2026 route network).")
sb.caption("Households are split by Census vehicle access. No-car households can only use "
           "walk-up/open sites within walking reach or by a direct DDOT route; drive-up-only "
           "sites don't count for them.")
circ = sb.slider("Street-network detour factor", 1.0, 1.6, 1.3, 0.05,
                 help="Straight-line distance is multiplied by this to approximate walking distance on streets.")
hh_hr = sb.slider("Households served per site-hour", 5, 80, 25, 5)
h_cap = sb.slider("Cap on weekly hours counted per existing site", 2, 45, 12,
                  help="Stops appointment-only offices open all week from counting as 40 hours of distribution.")
walkup = sb.checkbox("Count only walk-up / open hours at existing sites", False,
                     help="Restricts even car households to walk-up hours. No-car households are always restricted.")
hot = sb.checkbox("Include hot-meal-only sites", False)

sb.header("Priority")
priority = sb.radio("Objective", ["Coverage: most households served",
                                  "Need: highest food-insecurity rate first",
                                  "Car-limited: fewest vehicles first"])

with st.spinner("Solving..."):
    R = solve(d_lo / 100, d_hi / 100, s_lo * 1000, s_hi * 1000, lbs, reach_walk, reach_car, circ, hh_hr, h_cap, new_hours,
              n_min, n_max, priority, walkup, hot, tuple(cand_types), allow_new, use_transit)
if R is None:
    st.error("No feasible plan. The minimum number of new locations may exceed the candidates selected.")
    st.stop()

T, S, nE = R["tracts"], R["sites"], R["nE"]
scen = st.radio("Scenario shown on the map and tables", SCENARIOS, index=2, horizontal=True)
k = SCENARIOS.index(scen)

# ------------------------------------------------------------------ headline
dem_k, base_k, opt_k = R["dem"][k].sum(), R["tb"][k].sum(), R["to"][k].sum()
fi_total = T.food_insecure_hh.sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Households seeking food / week", f"{dem_k:,.0f}")
c2.metric("Served by current network", f"{base_k:,.0f}", f"{base_k / dem_k:.0%} of demand", delta_color="off")
c3.metric("Served with new locations", f"{opt_k:,.0f}", f"+{max(opt_k - base_k, 0):,.0f} households")
c4.metric("New locations opened", int(R["x"].sum()), f"of {n_max} allowed" if allow_new else "none allowed", delta_color="off")
nc_hh = (T.food_insecure_hh * T.no_vehicle_share)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Any site in reach (all food-insecure households)",
          f"{T.food_insecure_hh[R['reach_now']].sum() / fi_total:.0%}",
          f"{T.food_insecure_hh[R['reach_new']].sum() / fi_total:.0%} with new sites", delta_color="off")
c2.metric("In reach for NO-CAR households",
          f"{nc_hh[R['reach_now_nc']].sum() / nc_hh.sum():.0%}",
          f"{nc_hh[R['reach_new_nc']].sum() / nc_hh.sum():.0%} with new sites", delta_color="off")
dem_nc_k, srv_nc_b, srv_nc_o = R["dem_nocar"][k].sum(), R["tb_nc"][k].sum(), R["to_nc"][k].sum()
c3.metric("No-car households seeking food / week", f"{dem_nc_k:,.0f}")
c4.metric("No-car households served", f"{srv_nc_o:,.0f}",
          f"{srv_nc_b:,.0f} with current network", delta_color="off")

# ================================================================== tabs
tab_map, tab_ins, tab_loc, tab_tech = st.tabs(
    ["Coverage map", "Results & insights", "Locations & gaps", "Technical details"])

scen_df = pd.DataFrame({"Scenario": SCENARIOS,
                        "Demand (households/week)": R["dem"].sum(1),
                        "Supply limit (households/week)": [s_lo * 1000 / lbs, s_hi * 1000 / lbs,
                                                           s_lo * 1000 / lbs, s_hi * 1000 / lbs],
                        "Served, current": R["tb"].sum(1), "Served, with new": R["to"].sum(1)})
scen_df["Gain"] = scen_df["Served, with new"] - scen_df["Served, current"]
scen_df["% met, current"] = scen_df["Served, current"] / scen_df["Demand (households/week)"]
scen_df["% met, with new"] = scen_df["Served, with new"] / scen_df["Demand (households/week)"]

tr = T.assign(demand=R["dem"][k], served=R["to"][k], demand_nc=R["dem_nocar"][k], served_nc=R["to_nc"][k])
tr["unmet"] = (tr.demand - tr.served).clip(lower=0)
tr["unmet_nc"] = (tr.demand_nc - tr.served_nc).clip(lower=0)
tr["unmet_share"] = np.where(tr.demand > 0, tr.unmet / tr.demand, 0)
nc_hh = T.food_insecure_hh * T.no_vehicle_share

# ------------------------------------------------------------------ map tab
with tab_map:
    fcol, mcol = st.columns([1, 4])
    with fcol:
        st.markdown("**Layers**")
        show_tr = st.checkbox("Census tracts", True)
        show_ex = st.checkbox("Existing sites", True)
        show_new = st.checkbox("New locations", True)
        show_bus = st.checkbox("DDOT bus routes", False)
        st.markdown("**Filters**")
        min_unmet = st.slider("Min % unmet to show a tract", 0, 100, 0, 5)
        min_dem = st.slider("Min households seeking/week", 0, 200, 0, 10)
        acc_opts = sorted(S.iloc[:nE].access.dropna().unique())
        acc_sel = st.multiselect("Existing-site access", acc_opts, default=acc_opts)
    m = tr[(tr.unmet_share * 100 >= min_unmet) & (tr.demand >= min_dem)].copy()
    m["radius"] = 60 + 22 * np.sqrt(m.demand)
    m["color"] = m.unmet_share.map(lambda u: [int(60 + 180 * u), int(150 - 110 * u), int(170 - 130 * u), 150])
    m["tip"] = m.apply(lambda r: f"Tract {r.geoid}: {r.demand:.0f} seeking ({r.demand_nc:.0f} no-car), "
                                 f"{r.served:.0f} served, {r.unmet_share:.0%} unmet", axis=1)
    ex_map = S.iloc[:nE].assign(served=R["so"][k][:nE])
    ex_map = ex_map[ex_map.access.isin(acc_sel)]
    ex_map["tip"] = ex_map.apply(lambda r: f"{r['name']} ({r.access}): {r.served:.0f} of {r.capacity:.0f} households/week", axis=1)
    new_map = S.iloc[nE:][R["x"] == 1].assign(served=R["so"][k][nE:][R["x"] == 1])
    new_map["tip"] = new_map.apply(lambda r: f"NEW: {r['name']} ({r.subtype}): {r.served:.0f} households/week", axis=1)
    layers = []
    if show_bus:
        _, broutes = load_transit()
        layers.append(pdk.Layer("PathLayer", pd.DataFrame(broutes), get_path="path", get_color=[70, 110, 220, 120],
                                get_width=30, width_min_pixels=1, pickable=True))
    if show_tr:
        layers.append(pdk.Layer("ScatterplotLayer", m, get_position="[lon, lat]", get_radius="radius",
                                get_fill_color="color", pickable=True))
    if show_ex:
        layers.append(pdk.Layer("ScatterplotLayer", ex_map, get_position="[lon, lat]", get_radius=90,
                                get_fill_color=[20, 20, 20, 230], get_line_color=[255, 255, 255], stroked=True,
                                line_width_min_pixels=1, pickable=True))
    if show_new:
        layers.append(pdk.Layer("ScatterplotLayer", new_map, get_position="[lon, lat]", get_radius=170,
                                get_fill_color=[255, 200, 0, 240], get_line_color=[0, 0, 0], stroked=True,
                                line_width_min_pixels=2, pickable=True))
    with mcol:
        st.pydeck_chart(pdk.Deck(layers=layers, map_style="light",
                                 tooltip={"text": "{tip}"} if (show_tr or show_ex or show_new or show_bus) else None,
                                 initial_view_state=pdk.ViewState(latitude=42.375, longitude=-83.10, zoom=10.3)))
        st.caption("Circles = census tracts (teal = demand met, red = unmet). Black = existing sites, "
                   f"yellow = model-chosen new locations, blue lines = DDOT weekday routes. Shown: {scen}.")

# ------------------------------------------------------------------ insights tab
with tab_ins:
    st.subheader("All four scenarios, one set of locations")
    st.dataframe(scen_df.style.format({c: "{:,.0f}" for c in scen_df.columns[1:6]} |
                                      {c: "{:.0%}" for c in scen_df.columns[6:]}), hide_index=True)
    st.subheader("What the model run says")
    bullets = []
    for i, row in scen_df.iterrows():
        sup_lim = row["Supply limit (households/week)"]
        if row["Served, with new"] >= sup_lim - 1:
            bullets.append(f"**{row.Scenario}:** food supply is the binding constraint "
                           f"({sup_lim:,.0f} households/week). Opening more sites cannot raise service; "
                           f"more pounds of food can.")
        elif row["% met, with new"] >= 0.999:
            bullets.append(f"**{row.Scenario}:** demand is fully met; the network has slack.")
        else:
            bullets.append(f"**{row.Scenario}:** reach and site capacity bind - "
                           f"{row['% met, with new']:.0%} of demand met. New locations gain "
                           f"{row.Gain:,.0f} households/week here.")
    pct_all_b = T.food_insecure_hh[R["reach_now"]].sum() / fi_total
    pct_nc_b = nc_hh[R["reach_now_nc"]].sum() / nc_hh.sum()
    pct_nc_o = nc_hh[R["reach_new_nc"]].sum() / nc_hh.sum()
    bullets.append(f"**Car-access gap:** {pct_all_b:.0%} of food-insecure households have some site in reach, "
                   f"but only {pct_nc_b:.0%} of no-car households have a usable walk-up site within "
                   f"{reach_walk:g} mi walking ({pct_nc_o:.0%} after adding the chosen locations).")
    if len(new_map):
        by_type = new_map.subtype.value_counts()
        zips = sorted(set(int(z) for z in new_map.zip.dropna()))
        bullets.append(f"**Chosen locations:** {int(R['x'].sum())} new sites - "
                       + ", ".join(f"{v} {k.lower()}{'s' if v > 1 else ''}" for k, v in by_type.items())
                       + (f"; ZIPs {', '.join(map(str, zips))}." if zips else "."))
    worst = tr.sort_values("unmet_nc", ascending=False).head(5)
    bullets.append("**Largest remaining no-car gaps (tracts):** "
                   + "; ".join(f"{r.geoid} ({r.unmet_nc:,.0f} hh/wk unmet)" for r in worst.itertuples()) + ".")
    for b in bullets:
        st.markdown("- " + b)
    st.caption("Generated from the current slider settings and solution. Demand and supply are "
               "assumption-driven estimates; see Technical details.")

# ------------------------------------------------------------------ locations tab
with tab_loc:
    a, b = st.columns(2)
    with a:
        st.subheader("New locations chosen")
        out = new_map[["name", "subtype", "address", "zip", "served", "capacity"]].rename(columns={
            "name": "Location", "subtype": "Type", "address": "Address", "zip": "ZIP",
            "served": "Households/week", "capacity": "Capacity"}).sort_values("Households/week", ascending=False)
        st.dataframe(out.style.format({"Households/week": "{:,.0f}", "Capacity": "{:,.0f}", "ZIP": "{:.0f}"},
                                      na_rep=""), hide_index=True)
        st.download_button("Download new locations (CSV)", out.to_csv(index=False), "adaptd_new_locations.csv")
    with b:
        st.subheader("Tracts with the most unmet NO-CAR demand")
        gap = tr.sort_values("unmet_nc", ascending=False).head(25)[
            ["geoid", "food_insecure_rate", "no_vehicle_share", "demand", "served", "unmet", "unmet_nc"]].rename(
            columns={"geoid": "Tract", "food_insecure_rate": "Food insecure", "no_vehicle_share": "No vehicle",
                     "demand": "Seeking/week", "served": "Served", "unmet": "Unmet", "unmet_nc": "Unmet (no car)"})
        st.dataframe(gap.style.format({"Food insecure": "{:.0%}", "No vehicle": "{:.0%}",
                                       "Seeking/week": "{:,.0f}", "Served": "{:,.0f}", "Unmet": "{:,.0f}",
                                       "Unmet (no car)": "{:,.0f}"}), hide_index=True)
        st.download_button("Download all tract results (CSV)",
                           tr.drop(columns=["unmet_share"]).to_csv(index=False), "adaptd_tract_results.csv")

# ------------------------------------------------------------------ technical tab
with tab_tech:
    st.markdown(f"""
### Optimization model
Capacitated maximal-covering location model with car/no-car demand groups and transit-extended
reach, solved as a mixed-integer linear program (HiGHS via scipy, 60 s limit, 0.5% gap).
""")
    st.markdown("**Sets and parameters**")
    st.markdown(
        "$T$: tracts; $E$: existing sites; $C$: candidate hosts; $G=\\{car, nocar\\}$; "
        "$\\Sigma$: 4 scenarios. $d_{is}^{g}$: weekly demand of group $g$ in tract $i$ "
        "($d^{car}=(1-\\nu_i)\\,d_{is}$, $d^{nocar}=\\nu_i\\,d_{is}$, with $\\nu_i$ the ACS "
        "no-vehicle share). $q_j$: site capacity (households/week). $B_s$: pounds available; "
        "$\\beta$: pounds per visit. $w_i \\ge 1$: priority weight. $\\varepsilon=10^{-3}$, $\\tau=0.02$.")
    st.markdown("**Admissible pairs** (transportation enters here)")
    st.latex(r"""P^{car}=\{(i,j):\ \delta\,dist_{ij}\le r_{car}\\}""")
    st.latex(r"""P^{nocar}=\{(i,j):\ (\delta\,dist_{ij}\le r_{walk}\ \lor\ bus_{ij}=1)\ \land\ walkok_j=1\}""")
    st.markdown(
        "$bus_{ij}=1$ when at least one weekday DDOT route (June 2026 network, 37 routes) has a stop "
        "within 0.4 mi straight-line (~0.5 mi street) of both the tract centre and the site: a "
        "single-ride, no-transfer approximation built from the City's DDOT stop and route layers. "
        f"$\\delta={circ:g}$ converts straight-line to street distance. "
        f"This run: {R['pairs']:,} admissible $(i,j,g)$ pairs.")
    st.markdown("**Decision variables**")
    st.latex(r"""x_j\in\{0,1\}\ (j\in C),\qquad y_{ijgs}\ge 0\ \ ((i,j)\in P^{g})""")
    st.markdown("**Objective**")
    st.latex(r"""\max\ \frac{1}{|\Sigma|}\sum_{s}\sum_{g}\sum_{(i,j)\in P^{g}} w_i\,(1+\tau\,[g=nocar])\,y_{ijgs}\ -\ \varepsilon\sum_{j\in C} x_j""")
    st.markdown("**Constraints** (for every scenario $s$)")
    st.latex(r"""\sum_{j:(i,j)\in P^{g}} y_{ijgs}\ \le\ d_{is}^{g} \qquad \forall i\in T,\ g\in G""")
    st.latex(r"""\sum_{g}\sum_{i:(i,j)\in P^{g}} y_{ijgs}\ \le\ q_j \quad (j\in E),\qquad \le\ q_j\,x_j \quad (j\in C)""")
    st.latex(r"""\sum_{g}\sum_{(i,j)\in P^{g}} y_{ijgs}\ \le\ B_s/\beta""")
    st.latex(r"""n_{min}\ \le\ \sum_{j\in C} x_j\ \le\ n_{max}""")
    st.markdown(
        "The $x_j$ are shared across scenarios (two-stage structure: locations now, assignment as "
        "recourse). $\\varepsilon$ breaks open/closed ties; $\\tau$ breaks car/no-car ties toward the "
        "group with no alternative. Baseline run: all $x_j=0$, minimum-count rule relaxed. "
        f"Current bounds: $n_{{min}}={n_min}$, $n_{{max}}={n_max}$; $r_{{walk}}={reach_walk:g}$ mi, "
        f"$r_{{car}}={reach_car:g}$ mi.")
    st.markdown("""

### Data
| Layer | Source | Vintage |
|---|---|---|
| {len(T)} census tracts: households, no-vehicle share | ACS 5-year | 2020-2024 |
| Adult food-insecurity rate per tract | CDC PLACES (model-based) | 2025 release |
| {len(existing)} existing sites and hours | City of Detroit Food Pantry Finder | layer edited Nov 2025 |
| {len(cand)} candidate hosts | City open data: schools, libraries, rec centers | 2026 / 2024 / 2016 |

### Assumptions set by the sliders
Demand rate ({d_lo}-{d_hi}% of food-insecure households/week), supply ({s_lo}k-{s_hi}k lb/week),
{lbs} lb per visit, {hh_hr} households per site-hour, {new_hours:g} h/week at new sites,
existing-site hours capped at {h_cap} h/week.

### Known limits
- Bus reach is a same-route, no-transfer approximation without timetables or wait times; SMART suburban routes not included. Replace with GTFS travel-time matrices for rigor.
- Gleaners / Forgotten Harvest mobile stops are missing from the existing-site layer; current coverage is understated.
- Demand and supply are estimates, not observed utilization; treat outputs as planning ranges.
- Recreation-center layer dates from 2016; verify before use as candidates.
""")
