"""Dashboard Streamlit: Analisis Operasional Pengantaran Zomato.

Pipeline cleaning & feature engineering mengikuti notebook.ipynb (bagian 4),
sehingga dashboard dapat berjalan langsung dari data mentah.
Jalankan:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Zomato Delivery Dashboard", page_icon="🛵", layout="wide")

DATA_DIR = Path(__file__).parent / "data"
RAW_CANDIDATES = ["Zomato Dataset.csv", "Zomato_Dataset.csv"]
TRAFFIC_ORDER = ["Low", "Medium", "High", "Jam"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LATE_THRESHOLD = 40

# Satu hue untuk magnitudo (sequential), satu warna aksen untuk sorotan
BLUE = "#257de0"
GREY = "#b8c4d2"
SEQ_BLUE = ["#eaf2fc", "#a9cbf3", "#5d9ee9", "#257de0", "#174f8f"]
SEQ_RED = ["#fdecec", "#f6b0b0", "#ec6f70", "#c93435", "#7d1d1e"]


# ----------------------------------------------------------------------------
# Data preparation (sama dengan notebook bagian 4)
# ----------------------------------------------------------------------------
def to_minutes(x):
    """String jam (HH:MM, HH:MM:SS, atau pecahan hari Excel) -> menit sejak 00:00."""
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    if ":" in x:
        p = x.split(":")
        return (int(p[0]) % 24) * 60 + int(p[1])
    try:
        return round(float(x) * 24 * 60) % 1440
    except ValueError:
        return np.nan


def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


@st.cache_data(show_spinner="Membersihkan data...")
def load_data() -> pd.DataFrame:
    raw = next((DATA_DIR / f for f in RAW_CANDIDATES if (DATA_DIR / f).exists()), None)
    if raw is None:
        raise FileNotFoundError(f"Dataset tidak ditemukan di {DATA_DIR} ({' / '.join(RAW_CANDIDATES)})")
    df = pd.read_csv(raw)

    # format teks
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype("string").str.strip()
    df["City"] = df["City"].replace({"Metropolitian": "Metropolitan"})
    df["Type_of_vehicle"] = df["Type_of_vehicle"].str.replace("_", " ").str.title()

    # data dummy (rating 6 / umur 15)
    df = df[~((df.Delivery_person_Ratings > 5) | (df.Delivery_person_Age < 18))].copy()

    # koordinat
    geo = ["Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"]
    for c in geo:
        df[c] = df[c].abs()
    invalid_geo = (df.Restaurant_latitude < 1) | (df.Delivery_location_latitude < 1)

    # tanggal & waktu
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], format="%d-%m-%Y")
    order_min = df["Time_Orderd"].map(to_minutes).astype(float)
    picked_min = df["Time_Order_picked"].map(to_minutes).astype(float)

    # feature engineering
    df["distance_km"] = haversine(df.Restaurant_latitude, df.Restaurant_longitude,
                                  df.Delivery_location_latitude, df.Delivery_location_longitude)
    df.loc[invalid_geo, "distance_km"] = np.nan
    df["prep_time"] = (picked_min - order_min) % 1440
    df.loc[df.prep_time > 60, "prep_time"] = np.nan
    df["order_hour"] = ((order_min.fillna(picked_min - 10) // 60) % 24).astype("Int64")
    df["day_name"] = df.Order_Date.dt.day_name()
    df["is_weekend"] = df.Order_Date.dt.day_of_week >= 5
    df = df.rename(columns={"Time_taken (min)": "time_taken"})
    df["is_late"] = df.time_taken > LATE_THRESHOLD

    cap = df.distance_km.quantile(0.995)
    df.loc[df.distance_km > cap, "distance_km"] = np.nan
    df["distance_bin"] = pd.cut(df.distance_km, bins=[0, 5, 10, 15, 25],
                                labels=["0-5 km", "5-10 km", "10-15 km", "15-25 km"])

    # imputasi
    for c in ["Delivery_person_Age", "Delivery_person_Ratings"]:
        df[c] = df[c].fillna(df.groupby("Delivery_person_ID")[c].transform("median")).fillna(df[c].median())
    for c in ["multiple_deliveries", "Weather_conditions", "Road_traffic_density", "City", "Festival"]:
        df[c] = df[c].fillna(df[c].mode()[0])
    df["multiple_deliveries"] = df["multiple_deliveries"].astype(int)

    df["rating_bin"] = pd.cut(df.Delivery_person_Ratings, [0, 4.0, 4.5, 4.8, 5.0],
                              labels=["≤4.0", "4.1-4.5", "4.6-4.8", "4.9-5.0"])
    df["age_bin"] = pd.cut(df.Delivery_person_Age, [17, 25, 30, 35, 40],
                           labels=["18-25", "26-30", "31-35", "36-40"])
    for c in ["Weather_conditions", "Road_traffic_density", "City", "Festival", "Type_of_order", "Type_of_vehicle"]:
        df[c] = df[c].astype(str)
    return df.drop(columns=["Time_Orderd", "Time_Order_picked"])


# ----------------------------------------------------------------------------
# Helpers grafik
# ----------------------------------------------------------------------------
def style(fig, height=340, ytitle="Rata-rata menit"):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
                      yaxis_title=ytitle, xaxis_title=None, bargap=0.35)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    fig.update_xaxes(showgrid=False)
    return fig


def avg_bar(data, col, title, order=None, highlight_max=True):
    g = (data.groupby(col, observed=True)
             .agg(avg_time=("time_taken", "mean"), orders=("ID", "count"), late=("is_late", "mean"))
             .reset_index())
    g[col] = g[col].astype(str)
    if order is not None:
        order = [str(o) for o in order if str(o) in set(g[col])]
        g = g.set_index(col).loc[order].reset_index()
    g["late_pct"] = g.late * 100
    colors = [BLUE if (highlight_max and v == g.avg_time.max()) else GREY for v in g.avg_time]
    fig = px.bar(g, x=col, y="avg_time", title=title, text=g.avg_time.round(1),
                 custom_data=["orders", "late_pct"])
    fig.update_traces(marker_color=colors, textposition="outside", cliponaxis=False,
                      hovertemplate="<b>%{x}</b><br>Rata-rata: %{y:.1f} menit<br>"
                                    "Order: %{customdata[0]:,}<br>> 40 menit: %{customdata[1]:.1f}%<extra></extra>")
    fig.update_xaxes(type="category")
    return style(fig), g


# ----------------------------------------------------------------------------
# Sidebar & filter
# ----------------------------------------------------------------------------
try:
    df_all = load_data()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.sidebar.header("Filter")
dmin, dmax = df_all.Order_Date.min().date(), df_all.Order_Date.max().date()
date_range = st.sidebar.date_input("Rentang tanggal", (dmin, dmax), min_value=dmin, max_value=dmax)


def multiselect(label, col, order=None):
    opts = order or sorted(df_all[col].dropna().unique().tolist())
    return st.sidebar.multiselect(label, opts, default=opts)


f_city = multiselect("Jenis kota", "City", ["Urban", "Metropolitan", "Semi-Urban"])
f_traffic = multiselect("Kepadatan lalu lintas", "Road_traffic_density", TRAFFIC_ORDER)
f_weather = multiselect("Cuaca", "Weather_conditions")
f_vehicle = multiselect("Jenis kendaraan", "Type_of_vehicle")
f_festival = multiselect("Festival", "Festival", ["No", "Yes"])
f_multi = multiselect("Antaran ganda", "multiple_deliveries", [0, 1, 2, 3])

start, end = (date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (dmin, dmax))
df = df_all[
    df_all.Order_Date.dt.date.between(start, end)
    & df_all.City.isin(f_city)
    & df_all.Road_traffic_density.isin(f_traffic)
    & df_all.Weather_conditions.isin(f_weather)
    & df_all.Type_of_vehicle.isin(f_vehicle)
    & df_all.Festival.isin(f_festival)
    & df_all.multiple_deliveries.isin(f_multi)
]
st.sidebar.caption(f"{len(df):,} dari {len(df_all):,} order setelah filter")

# ----------------------------------------------------------------------------
# Header & KPI
# ----------------------------------------------------------------------------
st.title("🛵 Analisis Operasional Pengantaran Zomato")
st.caption("Faktor-faktor yang memengaruhi lama pengantaran (`Time_taken`) · CRISP-DM · "
           f"data {dmin:%d %b %Y} – {dmax:%d %b %Y}")

if df.empty:
    st.warning("Tidak ada data untuk kombinasi filter ini.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
base_avg = df_all.time_taken.mean()
k1.metric("Total order", f"{len(df):,}")
k2.metric("Rata-rata waktu antar", f"{df.time_taken.mean():.1f} mnt",
          delta=f"{df.time_taken.mean() - base_avg:+.1f} vs semua data", delta_color="inverse")
k3.metric("Median waktu antar", f"{df.time_taken.median():.0f} mnt")
k4.metric(f"Order > {LATE_THRESHOLD} menit", f"{df.is_late.mean():.1%}")
k5.metric("Rata-rata jarak", f"{df.distance_km.mean():.1f} km")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 Faktor operasional", "⏰ Pola waktu", "🧑 Kurir & kendaraan", "⚠️ Kombinasi berisiko", "🗂️ Data"])

# ----------------------------------------------------------------------------
# Tab 1 — Faktor operasional
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Faktor apa yang paling memperlambat pengantaran?")
    factors = {"Road_traffic_density": TRAFFIC_ORDER, "multiple_deliveries": [0, 1, 2, 3],
               "Weather_conditions": None, "Festival": ["No", "Yes"],
               "City": ["Urban", "Metropolitan", "Semi-Urban"], "Type_of_order": None}
    rows = []
    for f in factors:
        g = df.groupby(f).time_taken.mean()
        if len(g) > 1:
            rows.append({"Faktor": f, "Kategori tercepat": g.idxmin(), "Tercepat (mnt)": g.min(),
                         "Kategori terlambat": g.idxmax(), "Terlambat (mnt)": g.max(),
                         "Selisih (mnt)": g.max() - g.min()})
    if rows:
        eff = pd.DataFrame(rows).sort_values("Selisih (mnt)", ascending=True)
        fig = px.bar(eff, x="Selisih (mnt)", y="Faktor", orientation="h",
                     title="Selisih rata-rata waktu antar (kategori terlambat − tercepat)",
                     text=eff["Selisih (mnt)"].round(1),
                     custom_data=["Kategori tercepat", "Kategori terlambat"])
        fig.update_traces(marker_color=BLUE, textposition="outside", cliponaxis=False,
                          hovertemplate="<b>%{y}</b><br>Selisih: %{x:.1f} menit<br>"
                                        "Tercepat: %{customdata[0]}<br>Terlambat: %{customdata[1]}<extra></extra>")
        st.plotly_chart(style(fig, height=300, ytitle=None), width="stretch")

    cols = st.columns(3)
    labels = {"Road_traffic_density": "Kepadatan lalu lintas", "multiple_deliveries": "Jumlah antaran ganda",
              "Weather_conditions": "Cuaca", "Festival": "Festival", "City": "Jenis kota",
              "Type_of_order": "Jenis pesanan (pembanding)"}
    for i, (col, order) in enumerate(factors.items()):
        if order is None:
            order = df.groupby(col).time_taken.mean().sort_values().index.tolist()
        fig, _ = avg_bar(df, col, labels[col], order)
        cols[i % 3].plotly_chart(fig, width="stretch")
    st.caption("Batang biru = kategori dengan rata-rata terlama. Arahkan kursor untuk melihat jumlah order dan % > 40 menit.")

# ----------------------------------------------------------------------------
# Tab 2 — Pola waktu
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Kapan permintaan memuncak, dan apakah waktu antar ikut memburuk?")
    hourly = (df.dropna(subset=["order_hour"]).groupby("order_hour")
                .agg(orders=("ID", "count"), avg_time=("time_taken", "mean")).reset_index())
    c1, c2 = st.columns(2)
    fig = px.bar(hourly, x="order_hour", y="orders", title="Volume order per jam")
    fig.update_traces(marker_color=BLUE, hovertemplate="Jam %{x}:00<br>%{y:,} order<extra></extra>")
    fig.update_xaxes(dtick=1, title="Jam pesanan")
    c1.plotly_chart(style(fig, ytitle="Jumlah order"), width="stretch")

    fig = px.line(hourly, x="order_hour", y="avg_time", markers=True, title="Rata-rata waktu antar per jam")
    fig.update_traces(line=dict(color=BLUE, width=2), marker=dict(size=8),
                      hovertemplate="Jam %{x}:00<br>%{y:.1f} menit<extra></extra>")
    fig.update_xaxes(dtick=1, title="Jam pesanan")
    c2.plotly_chart(style(fig), width="stretch")

    th = pd.crosstab(df.order_hour, df.Road_traffic_density, normalize="index")
    th = th[[t for t in TRAFFIC_ORDER if t in th.columns]] * 100
    fig = px.imshow(th.T, aspect="auto", color_continuous_scale=SEQ_RED, text_auto=".0f",
                    labels=dict(x="Jam pesanan", y="Lalu lintas", color="% order"),
                    title="Komposisi kepadatan lalu lintas per jam (% order pada jam tsb)")
    fig.update_xaxes(dtick=1)
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    daily = (df.groupby("day_name").agg(orders=("ID", "count"), avg_time=("time_taken", "mean"))
               .reindex(DAY_ORDER).dropna().reset_index())
    c1, c2 = st.columns(2)
    fig = px.bar(daily, x="day_name", y="orders", title="Volume order per hari")
    fig.update_traces(marker_color=GREY, hovertemplate="%{x}<br>%{y:,} order<extra></extra>")
    c1.plotly_chart(style(fig, ytitle="Jumlah order"), width="stretch")
    fig, _ = avg_bar(df, "day_name", "Rata-rata waktu antar per hari", DAY_ORDER)
    c2.plotly_chart(fig, width="stretch")

    with st.expander("Tabel per jam"):
        st.dataframe(hourly.round(1), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------
# Tab 3 — Kurir & kendaraan
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Apakah karakteristik kurir dan kendaraan berpengaruh?")
    c = st.columns(2)
    for i, (col, title) in enumerate([("rating_bin", "Rating kurir"), ("age_bin", "Umur kurir"),
                                      ("Vehicle_condition", "Kondisi kendaraan (0 = terburuk)"),
                                      ("distance_bin", "Jarak restoran → tujuan")]):
        order = df[col].cat.categories.tolist() if hasattr(df[col], "cat") else sorted(df[col].unique())
        fig, _ = avg_bar(df, col, title, order)
        c[i % 2].plotly_chart(fig, width="stretch")

    sample = df.dropna(subset=["distance_km"])
    sample = sample.sample(min(len(sample), 4000), random_state=42)
    fig = px.scatter(sample, x="Delivery_person_Ratings", y="time_taken", opacity=0.25,
                     title="Rating kurir vs waktu antar (sampel ≤ 4.000 order)",
                     labels={"Delivery_person_Ratings": "Rating kurir", "time_taken": "Menit"})
    fig.update_traces(marker=dict(color=BLUE, size=8, line=dict(width=0)))
    st.plotly_chart(style(fig, ytitle="Menit"), width="stretch")

    veh = (df.groupby("Type_of_vehicle")
             .agg(orders=("ID", "count"), avg_time=("time_taken", "mean"), avg_distance_km=("distance_km", "mean"))
             .round(2).reset_index())
    st.markdown("**Ringkasan per jenis kendaraan**")
    st.dataframe(veh, width="stretch", hide_index=True)

# ----------------------------------------------------------------------------
# Tab 4 — Kombinasi berisiko
# ----------------------------------------------------------------------------
with tab4:
    st.subheader(f"Kombinasi kondisi paling berisiko (> {LATE_THRESHOLD} menit)")
    pv = df.pivot_table(index="Weather_conditions", columns="Road_traffic_density",
                        values="is_late", aggfunc="mean")
    pv = pv[[t for t in TRAFFIC_ORDER if t in pv.columns]] * 100
    if "Jam" in pv.columns:
        pv = pv.loc[pv["Jam"].sort_values(ascending=False).index]
    fig = px.imshow(pv, aspect="auto", color_continuous_scale=SEQ_RED, text_auto=".1f",
                    labels=dict(x="Lalu lintas", y="Cuaca", color="% > 40 mnt"),
                    title="Persentase pengantaran lambat: Cuaca × Lalu lintas")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    min_orders = st.slider("Minimal jumlah order per kombinasi", 10, 500, 100, step=10)
    risk = (df.groupby(["Road_traffic_density", "Weather_conditions", "multiple_deliveries"])
              .agg(orders=("ID", "count"), late_rate=("is_late", "mean"), avg_time=("time_taken", "mean"))
              .query("orders >= @min_orders").sort_values("late_rate", ascending=False).reset_index())
    risk["late_rate"] = risk.late_rate * 100
    st.dataframe(
        risk.head(15), width="stretch", hide_index=True,
        column_config={
            "Road_traffic_density": "Lalu lintas", "Weather_conditions": "Cuaca",
            "multiple_deliveries": "Antaran ganda", "orders": st.column_config.NumberColumn("Order", format="%d"),
            "late_rate": st.column_config.ProgressColumn("% > 40 menit", format="%.1f%%", min_value=0, max_value=100),
            "avg_time": st.column_config.NumberColumn("Rata-rata menit", format="%.1f"),
        })

    st.markdown("""
#### Rekomendasi operasional
| Temuan | Rekomendasi |
|---|---|
| Antaran ganda memperlambat drastis | Batasi *batching* maksimal 1 antaran tambahan saat lalu lintas Medium–Jam |
| Jam 19–21 + traffic Jam = paling lambat | Tambah kurir aktif dan perbarui estimasi waktu di aplikasi secara dinamis |
| Cloudy/Fog + Jam → tingkat keterlambatan tinggi | Pakai cuaca sebagai input estimasi ETA dan alokasi kurir |
| Kendaraan kondisi 0 lebih lambat | Program perawatan kendaraan rutin |
| Festival & Semi-Urban lambat | Siapkan kapasitas tambahan saat festival; evaluasi cakupan area Semi-Urban |
""")

# ----------------------------------------------------------------------------
# Tab 5 — Data
# ----------------------------------------------------------------------------
with tab5:
    st.subheader("Data bersih (setelah filter)")
    show_cols = ["ID", "Order_Date", "order_hour", "City", "Road_traffic_density", "Weather_conditions",
                 "multiple_deliveries", "Festival", "Type_of_order", "Type_of_vehicle", "Vehicle_condition",
                 "Delivery_person_Age", "Delivery_person_Ratings", "distance_km", "prep_time", "time_taken", "is_late"]
    st.dataframe(df[show_cols].head(1000), width="stretch", hide_index=True)
    st.caption("Menampilkan 1.000 baris pertama. Unduh untuk data lengkap.")
    st.download_button("⬇️ Unduh CSV", df[show_cols].to_csv(index=False).encode("utf-8"),
                       file_name="zomato_clean_filtered.csv", mime="text/csv")
    with st.expander("Langkah data cleaning"):
        st.table(pd.DataFrame({
            "Masalah": ["Duplikasi", "Data dummy (rating 6 / umur 15)", "Koordinat negatif",
                        "Koordinat 0 (tidak tercatat)", "Jam format pecahan Excel",
                        "Missing value kategori/numerik", "Ejaan 'Metropolitian'"],
            "Tindakan": ["Tidak ditemukan", "Dihapus", "Nilai absolut", "Jarak = NaN, baris dipertahankan",
                         "Dikonversi ke menit", "Median / modus", "Diganti 'Metropolitan'"],
        }))
