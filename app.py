import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------
# Page Setup
# -----------------------
st.set_page_config(page_title="Investment Decision Tool", layout="wide")

st.title("📊 Investment Decision Support System")

st.markdown("""
### 🎯 Research Question  
Which companies offer the best balance between **profitability, valuation, and risk**?

### 👤 Target Users
- Retail investors seeking stock insights  
- Beginner financial analysts  
- Portfolio decision-makers  
""")

st.info("👈 Use the sidebar to select companies and explore insights.")

# -----------------------
# Load Data (100% Clean)
# -----------------------
@st.cache_data(ttl=3600)
def load_data():
    df = pd.read_csv("financial_data.csv")
    df = df.replace([np.inf, -np.inf], np.nan)

    df['revenue'] = df['revenue'].fillna(df['revenue'].median())
    df['eps'] = df['eps'].fillna(df['eps'].median())
    df = df.dropna(subset=['roe', 'net_income'])

    df['revenue_growth'] = df.groupby('tic')['revenue'].pct_change().fillna(0)
    df['volatility'] = df.groupby('tic')['revenue_growth'].transform(
        lambda x: x.rolling(3, min_periods=1).std()
    ).clip(lower=0.001)

    df['relative_pe'] = df['pe_ratio'] / df.groupby('year')['pe_ratio'].transform('mean')
    df['risk_adjusted_return'] = df['roe'] / df['volatility']
    df['sharpe_ratio'] = df['revenue_growth'] / df['volatility']

    industry_map = {
        'AAPL': 'Tech Hardware', 'MSFT': 'Software', 'GOOGL': 'Internet',
        'META': 'Social Media', 'AMZN': 'E-commerce', 'NVDA': 'Semiconductor',
        'INTC': 'Semiconductor', 'AVGO': 'Semiconductor', 'ORCL': 'Software', 'TSLA': 'Automotive'
    }
    df['industry'] = df['tic'].map(industry_map).fillna("Other Industry")

    return df.dropna()

df = load_data()

# -----------------------
# Sidebar
# -----------------------
st.sidebar.header("⚙️ User Controls")
selected_ticker = st.sidebar.selectbox("Select Company", df['tic'].unique())
compare_companies = st.sidebar.multiselect("Compare with others", df['tic'].unique())

selected_metrics = st.sidebar.multiselect(
    "Metrics",
    ['revenue','net_income','roe','debt_ratio','eps','pe_ratio','volatility','sharpe_ratio','profit_margin'],
    default=['revenue','roe','pe_ratio','volatility','sharpe_ratio','profit_margin']
)

company_df = df[df['tic'] == selected_ticker].copy()

# -----------------------
# KPI
# -----------------------
st.subheader("📌 Key Performance Snapshot")
latest = company_df.sort_values("year").iloc[-1]

col1, col2, col3, col4 = st.columns(4)
col1.metric("ROE", f"{latest['roe']:.1%}")
col2.metric("P/E", f"{latest['pe_ratio']:.1f}")
col3.metric("Volatility", f"{latest['volatility']:.3f}")
col4.metric("Profit Margin", f"{latest['profit_margin']:.1%}")

# -----------------------
# Financial Table
# -----------------------
st.subheader(f"🏢 {selected_ticker} | {latest['industry']}")
st.dataframe(
    company_df[['year','revenue','net_income','roe','debt_ratio','eps','profit_margin']].style.format({
        "roe": "{:.1%}",
        "profit_margin": "{:.1%}",
        "debt_ratio": "{:.1%}",
        "eps": "{:.2f}"
    }),
    use_container_width=True
)

# -----------------------
# Trend Charts
# -----------------------
for metric in selected_metrics:
    st.subheader(f"📈 {metric.title()} Trend")
    fig = px.line(company_df, x='year', y=metric, markers=True)
    st.plotly_chart(fig, use_container_width=True)

    if metric == "roe":
        st.write("📊 Analysis:", "High profitability." if company_df['roe'].mean() > 0.15 else "Low profitability.")
    elif metric == "profit_margin":
        st.write("📊 Analysis:", "Healthy margin." if company_df['profit_margin'].mean() > 0.2 else "Low margin.")
    elif metric == "debt_ratio":
        st.write("📊 Analysis:", "Low risk." if company_df['debt_ratio'].mean() < 0.5 else "High leverage.")
    elif metric == "sharpe_ratio":
        st.write("📊 Analysis:", "Good risk-adjusted return." if company_df['sharpe_ratio'].mean() > 1 else "Poor.")

# -----------------------
# ML Prediction
# -----------------------
st.subheader("📈 ML Prediction: Revenue Growth")

pred_df = df[['revenue_growth','volatility','roe','debt_ratio','profit_margin']].dropna()
X = pred_df[['volatility','roe','debt_ratio','profit_margin']]
y = pred_df['revenue_growth']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_choice = st.sidebar.selectbox("Choose Model", ["Random Forest", "Linear Regression"])

if model_choice == "Random Forest":
    model = RandomForestRegressor(n_estimators=100, random_state=42)
else:
    model = LinearRegression()

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.write(f"Model Performance | MSE: {mse:.4f} | R²: {r2:.2f}")

if r2 >= 0.5:
    st.success("✅ Strong prediction power — model is reliable")
elif r2 >= 0.2:
    st.info("ℹ️ Moderate prediction power")
else:
    st.warning("⚠️ Weak prediction — rely more on fundamentals")

fig = px.scatter(x=y_test, y=y_pred, labels={'x':'Actual Growth','y':'Predicted Growth'})
st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Hyperparameter Tuning
# -----------------------
st.subheader("⚙️ Model Hyperparameter Tuning")
best_model = model

if model_choice == "Random Forest":
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    grid_search = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3, scoring='neg_mean_squared_error', verbose=0)
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    st.write(f"Best Parameters: {grid_search.best_params_}")
    st.write(f"Optimized R²: {r2_score(y_test, best_model.predict(X_test)):.2f}")

# -----------------------
# Peer Comparison
# -----------------------
st.subheader("🏆 Peer Comparison")
if compare_companies:
    cmp_df = df[df['tic'].isin(compare_companies + [selected_ticker])]
    for m in ['roe','pe_ratio','volatility','sharpe_ratio','profit_margin']:
        fig = px.line(cmp_df, x='year', y=m, color='tic', title=f'{m} Comparison')
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("💡 Select companies in the sidebar to compare performance.")

# -----------------------
# Investment Map
# -----------------------
st.subheader("🚀 Investment Map: Profitability vs Valuation")
fig = px.scatter(df, x="roe", y="pe_ratio", color="industry", 
                 hover_data=["tic","volatility","sharpe_ratio"])
st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Ranking
# -----------------------
st.subheader("🏆 Smart Investment Ranking")
st.markdown("""
**Ranking Logic (Normalized):**  
Score = (ROE + Profit Margin + Sharpe Ratio) − (P/E + Volatility)  
Higher score = Better investment quality
""")

latest_all = df.sort_values('year').groupby('tic').tail(1).copy()

def norm(s): 
    return (s - s.mean()) / s.std() if s.std() > 0 else s * 0

latest_all['score'] = (
    norm(latest_all['roe']) 
    + norm(latest_all['profit_margin'])
    + norm(latest_all['sharpe_ratio'])
    - norm(latest_all['pe_ratio'])
    - norm(latest_all['volatility'])
) / 5

rank = latest_all.sort_values('score', ascending=False)
rank.insert(0, 'rank', range(1, len(rank) + 1))

st.dataframe(
    rank[['rank','tic','industry','score','roe','pe_ratio','volatility','sharpe_ratio','profit_margin']]
    .style.format({"roe":"{:.1%}","profit_margin":"{:.1%}","score":"{:.2f}"}),
    use_container_width=True
)

# -----------------------
# Conclusion
# -----------------------
st.subheader("📌 Final Investment Conclusion")
best = rank.iloc[0]
worst = rank.iloc[-1]
st.write(f"🏆 **Top Pick**: {best.tic} ({best.industry})")
st.write(f"⚠️ **Higher Risk**: {worst.tic}")

# -----------------------
# Limitations
# -----------------------
st.subheader("⚠️ Limitations & Future Improvements")
st.write("""
- Model uses only historical financial data (no macroeconomic factors).
- Annual data only (no quarterly or real-time updates).
- Ranking is a quantitative guide and does not constitute financial advice.
""")

# -----------------------
# Academic Disclosure
# -----------------------
st.markdown("---")
st.markdown("""
### 📚 Data & Academic Info
- **Data Source**: Yahoo Finance (2015–2024)
- **Cleaning Method**: Median imputation, outlier clipping, NaN removal
- **Tool Built for**: ACC102 Track4 Individual Assignment
""")

st.caption("Built with Streamlit • ACC102 Track4 • Investment Decision Tool")
