from pathlib import Path
import os
import json
import requests
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
DATA_PATH=ROOT/"dataset"/"pricepulse_demo.csv"
API = os.getenv("PRICEPULSE_API_URL", "http://127.0.0.1:8000").rstrip("/")
METRICS_PATH=ROOT/"models"/"metrics.json"

st.set_page_config(page_title="PricePulse AI",page_icon="ðŸ’¹",layout="wide")
st.markdown("""<style>
.stApp{background:#0b1220;color:#e8eef8}
[data-testid="stMetric"]{background:#141f32;padding:15px;border:1px solid #26364e;border-radius:12px}
.block-container{padding-top:1.4rem}
</style>""",unsafe_allow_html=True)
st.title("ðŸ’¹ PricePulse AI")
st.caption("Advanced Dynamic Pricing â€¢ XGBoost â€¢ SHAP Explainable AI")
try:
    health=requests.get(f"{API}/health",timeout=3).json()
    if health.get("status")!="online": raise RuntimeError("API offline")
except Exception:
    st.sidebar.error("API Offline â€” run run.bat")
    st.error("Start the backend using run.bat, then refresh this page.")
    st.stop()
st.sidebar.success("API Connection Online")
st.sidebar.header("Product inputs")
category=st.sidebar.selectbox("Product category",["Electronics","Fashion","Home","Beauty","Sports"])
base=st.sidebar.number_input("Current/base price (â‚¹)",min_value=10.0,value=999.0,step=50.0)
cost=st.sidebar.number_input("Unit cost (â‚¹)",min_value=1.0,value=600.0,step=25.0)
demand=st.sidebar.slider("Demand index",0,100,65)
stock=st.sidebar.number_input("Available inventory",min_value=0,value=75,step=5)
competitor=st.sidebar.number_input("Competitor price (â‚¹)",min_value=1.0,value=949.0,step=25.0)
season=st.sidebar.slider("Seasonality factor",0.5,1.8,1.0,0.05)
model_name=st.sidebar.selectbox("Prediction model",["XGBoost","Random Forest"])
payload={"category":category,"base_price":base,"unit_cost":cost,"demand_index":demand,
         "inventory":stock,"competitor_price":competitor,"seasonality":season,"model_name":model_name}
try:
    data=pd.read_csv(DATA_PATH)
    metrics=json.loads(METRICS_PATH.read_text(encoding="utf-8"))
except Exception:
    data=pd.DataFrame(); metrics={}
tabs=st.tabs(["Overview","AI Recommendation","SHAP Explanation","Price Optimizer","Prediction History","Model Comparison","Dataset"])
with tabs[0]:
    stats=requests.get(f"{API}/stats",timeout=5).json()
    a,b,c,d=st.columns(4)
    a.metric("Demo dataset",f"{len(data):,} records")
    b.metric("Saved predictions",f"{stats['total_predictions']:,}")
    c.metric("Average suggested price",f"â‚¹{stats['average_recommended_price']:,.0f}")
    d.metric("Selected model",metrics.get("selected_model","â€”"))
    st.subheader("Product pricing landscape")
    if not data.empty:
        fig=px.scatter(data.sample(min(300,len(data)),random_state=7),x="base_price",
            y="recommended_price",color="category",hover_data=["demand_index","inventory"])
        st.plotly_chart(fig,use_container_width=True)
    st.info("Demonstration data is synthetic. Live marketplace competitor feeds are not connected.")
with tabs[1]:
    st.subheader("AI price recommendation")
    if st.button("Generate recommendation",type="primary"):
        try:
            r=requests.post(f"{API}/predict",json=payload,timeout=30)
            r.raise_for_status(); st.session_state["latest"]=r.json()
        except Exception as e: st.error(f"Prediction failed: {e}")
    result=st.session_state.get("latest")
    if result:
        st.success(f"Prediction #{result['prediction_id']} saved")
        x,y,z=st.columns(3)
        x.metric("Recommended price",f"â‚¹{result['recommended_price']:,.2f}",f"{result['price_change_pct']:+.2f}%")
        y.metric("Estimated unit margin",f"â‚¹{result['estimated_margin']:,.2f}")
        z.metric("Margin rate",f"{result['margin_rate_pct']:.2f}%")
        st.caption(f"Model: {result['model_name']} â€¢ {result['note']}")
with tabs[2]:
    st.subheader("Why did the model recommend this price?")
    if st.button("Explain this product with SHAP"):
        try:
            r=requests.post(f"{API}/explain",json=payload,timeout=90); r.raise_for_status()
            st.session_state["shap_result"]=r.json()
        except Exception as e: st.error(f"Explanation failed: {e}")
    exp=st.session_state.get("shap_result")
    if exp:
        sdf=pd.DataFrame(exp["feature_impacts"])
        st.plotly_chart(px.bar(sdf.sort_values("impact"),x="impact",y="feature",color="direction",
            title="SHAP feature contributions",orientation="h"),use_container_width=True)
        st.dataframe(sdf,use_container_width=True,hide_index=True)
        st.caption("Positive SHAP values push the model estimate upward; negative values push it downward.")
with tabs[3]:
    st.subheader("Scenario-based price and revenue simulator")
    elasticity=st.slider("Illustrative price elasticity",min_value=-3.0,max_value=-0.1,value=-1.2,step=0.1)
    expected_units=st.number_input("Estimated units at current price",min_value=1,value=100)
    grid=[]
    for p in [base*x for x in [0.80,0.85,0.90,0.95,1.0,1.05,1.10,1.15,1.20]]:
        units=expected_units*(p/base)**elasticity
        revenue=p*units
        profit=(p-cost)*units
        grid.append({"price":round(p,2),"estimated_units":round(units,1),
                     "revenue":round(revenue,2),"gross_profit_estimate":round(profit,2)})
    opt=pd.DataFrame(grid)
    st.plotly_chart(px.line(opt,x="price",y=["revenue","gross_profit_estimate"],
        title="Illustrative revenue and gross-profit scenarios"),use_container_width=True)
    best=opt.loc[opt["gross_profit_estimate"].idxmax()]
    st.metric("Best scenario in this illustrative grid",f"â‚¹{best['price']:,.2f}",
              f"Estimated gross profit â‚¹{best['gross_profit_estimate']:,.0f}")
    st.dataframe(opt,use_container_width=True,hide_index=True)
    st.warning("This is a scenario calculator using your assumed elasticity and unit volume, not a validated demand forecast.")
with tabs[4]:
    hist=requests.get(f"{API}/history?limit=200",timeout=10).json()
    hdf=pd.DataFrame(hist["items"])
    if hdf.empty: st.info("No predictions saved yet.")
    else:
        st.metric("Saved predictions",hist["count"])
        st.dataframe(hdf,use_container_width=True,hide_index=True)
        st.download_button("Download history CSV",hdf.to_csv(index=False),"pricepulse_history.csv","text/csv")
with tabs[5]:
    st.subheader("Random Forest vs XGBoost")
    report=metrics.get("models",{})
    if report:
        mdf=pd.DataFrame(report).T.reset_index(names="model")
        st.dataframe(mdf,use_container_width=True,hide_index=True)
        st.plotly_chart(px.bar(mdf,x="model",y=["MAE","RMSE"],barmode="group",
            title="Error comparison (lower is better)"),use_container_width=True)
        st.success(f"Lowest test MAE: {metrics.get('selected_model')}")
        st.caption("Metrics are from a held-out split of synthetic demonstration data.")
with tabs[6]:
    st.subheader("Synthetic dataset explorer")
    if not data.empty:
        st.dataframe(data.head(100),use_container_width=True,hide_index=True)
        st.download_button("Download demo dataset",data.to_csv(index=False),"pricepulse_demo.csv","text/csv")


