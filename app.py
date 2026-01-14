import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta
# --- Modell betöltése ---
@st.cache_resource
def load_model():
    with open("szennyviz_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# --- Oldal beállítások ---
st.set_page_config(
    page_title="Szennyvíztelep Biomérnöki Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS stílusok (ipari, letisztult) ---
st.markdown("""
    <style>
    .main > div {
        padding-top: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    h1 {
        color: #1f77b4;
        border-bottom: 3px solid #1f77b4;
        padding-bottom: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Cím ---
st.title("🌊 Szennyvíztelep Biomérnöki Dashboard")
st.markdown("AI-alapú *Soft Sensor* a kimenő víz KOI értékének valós idejű monitorozására")

# --- Sidebar: Bemeneti paraméterek ---
st.sidebar.header("🔧 Szimulációs Paraméterek")

ph = st.sidebar.slider("pH", 6.5, 8.5, 7.5, 0.1)
homerseklet = st.sidebar.slider("Hőfok (°C)", 10.0, 30.0, 20.0, 0.5)
oldott_oxigen = st.sidebar.slider("Oxigén (mg/L)", 0.5, 6.0, 2.5, 0.1)
zavarossag = st.sidebar.slider("Zavarosság (NTU)", 5.0, 100.0, 30.0, 1.0)

# --- Predikció ---
X_input = pd.DataFrame([{
    "ph": ph,
    "homerseklet": homerseklet,
    "oldott_oxigen": oldott_oxigen,
    "zavarossag": zavarossag
}])

koi_pred = model.predict(X_input)[0]

# --- Pénzügyi számítás: levegőztetés áramköltsége ---
aram_koltseg = oldott_oxigen * 1200  # Ft/óra

# --- KPI-k a tetején (5 oszlop) ---
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        label="pH",
        value=f"{ph:.2f}",
        delta=None
    )

with col2:
    st.metric(
        label="Hőfok",
        value=f"{homerseklet:.1f} °C",
        delta=None
    )

with col3:
    st.metric(
        label="Oxigén",
        value=f"{oldott_oxigen:.2f} mg/L",
        delta=None
    )

with col4:
    st.metric(
        label="Zavarosság",
        value=f"{zavarossag:.1f} NTU",
        delta=None
    )

with col5:
    st.metric(
        label="Becsült áramköltség",
        value=f"{aram_koltseg:,.0f} Ft/óra",
        delta="Magasabb oxigén = magasabb költség",
    )

st.markdown("---")

# --- Fő középső rész: Várható KOI érték ---
col_left, col_center, col_right = st.columns([1, 2, 1])

with col_center:
    # Referencia érték (normál esetben 50 mg/L alatt jó)
    koi_reference = 50.0
    delta_koi = koi_pred - koi_reference
    
    # Delta színezés: ha magas (feleslegesen magas KOI), piros
    delta_color = "normal"
    if delta_koi > 25:  # Ha 25 mg/L-nél több a referencia felett
        delta_color = "inverse"  # Piros háttér
    
    st.metric(
        label="Várható KOI (mg/L)",
        value=f"{koi_pred:.1f}",
        delta=f"{delta_koi:+.1f} vs referencia ({koi_reference:.0f})",
        delta_color=delta_color
    )
    
    # Állapot indikátor
    if koi_pred < 50:
        st.success("✅ Normál üzemmód - Tiszta víz")
    elif koi_pred <= 75:
        st.warning("⚠️ Figyelem - Határérték közelében")
    else:
        st.error("🚨 VESZÉLY - Szennyezés észlelve!")

st.markdown("---")

# --- Grafikon: Múltbeli trend (elmúlt 24 óra) ---
st.subheader("📈 KOI Trend - Elmúlt 24 óra")

# Mesterséges adatsor generálása az elmúlt 24 órára (óránkénti mérés)
now = datetime.now()
hours = [now - timedelta(hours=i) for i in range(23, -1, -1)]

# Trend generálása: kezdjünk egy alapértéktől és lépjünk a jelenlegi értékhez
np.random.seed(42)
base_value = koi_pred * 0.85  # Valamivel alacsonyabb kezdeti érték
trend_values = []

for i in range(24):
    # Szimulált trend: lassan közelít a jelenlegi értékhez kis véletlenszerű ingadozással
    progress = i / 23  # 0-tól 1-ig
    noise = np.random.normal(0, 2.0)  # Kis véletlenszerű ingadozás
    value = base_value + (koi_pred - base_value) * progress + noise
    trend_values.append(max(20, min(180, value)))  # 20-180 közé korlátozás

# DataFrame létrehozása
trend_df = pd.DataFrame({
    "Időpont": [h.strftime("%H:%M") for h in hours],
    "KOI (mg/L)": trend_values
})

trend_df.index = hours

# Vonaldiagram
st.line_chart(trend_df[["KOI (mg/L)"]])

# További információk
col_info1, col_info2 = st.columns(2)

with col_info1:
    st.caption(f"**Utolsó mérés:** {hours[-1].strftime('%Y-%m-%d %H:%M')}")
    st.caption(f"**Jelenlegi érték:** {koi_pred:.1f} mg/L")

with col_info2:
    avg_24h = np.mean(trend_values)
    st.caption(f"**24h átlag:** {avg_24h:.1f} mg/L")
    st.caption(f"**Maximum:** {max(trend_values):.1f} mg/L | **Minimum:** {min(trend_values):.1f} mg/L")

# --- AI Üzemeltetési Tanácsadó ---
st.markdown("---")
st.subheader("🤖 AI Üzemeltetési Tanácsadó")

with st.chat_message("assistant"):
    if koi_pred > 75:
        st.markdown(
            "⚠️ **KRITIKUS ÁLLAPOT!** A kimenő víz szennyezett. "
            "Azonnali beavatkozás szükséges!\n\n"
            "**Javaslat:** Növeld a levegőztetést (Oxigén > 3.0 mg/L) "
            "és csökkentsd a bejövő terhelést."
        )
    elif koi_pred < 40:
        st.markdown(
            "💰 **ENERGIA MEGTAKARÍTÁS LEHETSÉGES.** "
            "A víz minősége kiváló, de a rendszer jelenleg túl sok energiát fogyaszt.\n\n"
            "**Javaslat:** Csökkentsd az oldott oxigén szintjét 0.5 mg/L-lel "
            "a költségek optimalizálásához."
        )
    else:
        st.markdown(
            "✅ **OPTIMÁLIS ÜZEM.** A rendszer stabilan működik, "
            "a költség/hatékonyság arány megfelelő."
        )
