"""PricePulse Pro: an interactive pricing and demand-monitoring demo."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


st.set_page_config(
    page_title="PricePulse Pro | AI Dynamic Pricing Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
sns.set_theme(style="whitegrid", palette="deep")

CATEGORIES = ("Electronics", "Fashion", "Home & Kitchen", "Beauty", "Sports")
REGIONS = ("North", "South", "East", "West")
SEGMENTS = ("Budget", "Regular", "Premium")

BASE_PRICE_RANGE = {
    "Electronics": (120.0, 650.0),
    "Fashion": (25.0, 180.0),
    "Home & Kitchen": (35.0, 260.0),
    "Beauty": (15.0, 110.0),
    "Sports": (30.0, 240.0),
}

ELASTICITY = {
    "Electronics": 1.35,
    "Fashion": 1.65,
    "Home & Kitchen": 1.25,
    "Beauty": 1.15,
    "Sports": 1.45,
}

SEGMENT_PRICE_MULTIPLIER = {"Budget": 0.94, "Regular": 1.00, "Premium": 1.08}

NUMERIC_FEATURES = [
    "base_price",
    "competitor_price",
    "inventory_level",
    "click_events",
    "historical_orders",
    "seasonal_index",
]

RL_ACTIONS = (-0.10, -0.05, 0.00, 0.05, 0.10)
RL_ACTION_NAMES = ("-10%", "-5%", "0% (Hold)", "+5%", "+10%")


@st.cache_data
def make_demo_data(row_count=1500, seed=42):
    rng = np.random.default_rng(seed)

    categories = rng.choice(CATEGORIES, row_count, p=[0.24, 0.22, 0.20, 0.18, 0.16])
    regions = rng.choice(REGIONS, row_count, p=[0.28, 0.26, 0.24, 0.22])
    segments = rng.choice(SEGMENTS, row_count, p=[0.30, 0.48, 0.22])

    base_price = np.array([rng.uniform(*BASE_PRICE_RANGE[item]) for item in categories])
    competitor_price = np.clip(
        base_price * rng.normal(1.0, 0.08, row_count),
        10.0,
        None,
    )
    inventory = rng.integers(5, 320, row_count).astype(float)
    season = np.round(rng.uniform(0.75, 1.45, row_count), 2)

    clicks = np.clip(
        rng.poisson(145, row_count) * season + rng.normal(0, 24, row_count),
        15,
        600,
    ).astype(float)
    orders = np.clip(
        (clicks * rng.uniform(0.08, 0.22, row_count)).astype(int),
        1,
        150,
    ).astype(float)

    demand_score = np.clip(
        (clicks / 6.0) * 0.55
        + (orders / 1.5) * 0.30
        + season * 12.0,
        5.0,
        100.0,
    )

    spike_signal = (
        (clicks > 220).astype(int)
        + (inventory < 65).astype(int)
        + (season > 1.20).astype(int)
        + (orders > 38).astype(int)
    )
    sale_probability = 1.0 / (1.0 + np.exp(-(1.35 * spike_signal - 2.35)))
    flash_sale = (rng.random(row_count) < sale_probability).astype(int)

    segment_multiplier = np.array([SEGMENT_PRICE_MULTIPLIER[item] for item in segments])
    scarcity_multiplier = np.where(
        inventory < 50,
        1.09,
        np.where(inventory > 240, 0.92, 1.00),
    )
    sale_multiplier = np.where(flash_sale == 1, 1.06, 1.00)

    optimal_price = (
        0.58 * base_price
        + 0.34 * competitor_price
        + 0.07 * clicks
        + 0.12 * orders
        - 0.05 * inventory
        + 15.0 * (season - 1.0)
    )
    optimal_price = (
        optimal_price
        * segment_multiplier
        * scarcity_multiplier
        * sale_multiplier
        + rng.normal(0, 3.8, row_count)
    )
    optimal_price = np.round(np.clip(optimal_price, 10.0, None), 2)

    unit_cost = base_price * rng.uniform(0.52, 0.66, row_count)

    data = pd.DataFrame(
        {
            "sku_id": [f"SKU-{30000 + i}" for i in range(row_count)],
            "product_category": categories,
            "region": regions,
            "customer_segment": segments,
            "base_price": np.round(base_price, 2),
            "competitor_price": np.round(competitor_price, 2),
            "inventory_level": inventory,
            "click_events": np.round(clicks, 0),
            "historical_orders": orders,
            "seasonal_index": season,
            "demand_score": np.round(demand_score, 1),
            "flash_sale_flag": flash_sale,
            "optimal_price": optimal_price,
            "revenue": np.round(optimal_price * orders, 2),
            "static_revenue": np.round(base_price * orders * 0.90, 2),
            "profit_margin_pct": np.round(
                ((optimal_price - unit_cost) / optimal_price) * 100.0,
                2,
            ),
        }
    )

    for column in ("competitor_price", "inventory_level", "click_events", "region"):
        missing_rows = rng.choice(data.index, int(0.02 * row_count), replace=False)
        data.loc[missing_rows, column] = np.nan

    return data


def prepare_data(raw):
    data = raw.copy()

    for column in data.columns:
        if not data[column].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(data[column]):
            data[column] = data[column].fillna(data[column].median())
        else:
            data[column] = data[column].fillna(data[column].mode().iloc[0])

    data["price_gap_ratio"] = np.round(
        data["competitor_price"] / data["base_price"].clip(lower=1.0),
        3,
    )
    data["clicks_per_stock"] = np.round(
        data["click_events"] / data["inventory_level"].clip(lower=1.0),
        3,
    )
    data["conversion_rate"] = np.round(
        data["historical_orders"] / data["click_events"].clip(lower=1.0),
        3,
    )

    if "revenue" not in data:
        data["revenue"] = np.round(data["optimal_price"] * data["historical_orders"], 2)
    if "static_revenue" not in data:
        data["static_revenue"] = np.round(data["base_price"] * data["historical_orders"] * 0.90, 2)
    if "sku_id" not in data:
        data["sku_id"] = [f"UP-{i:05d}" for i in range(len(data))]

    return data


@st.cache_resource
def train_models(
    data,
    data_signature,
    test_size=0.20,
    rf_trees=120,
    boost_estimators=150,
    boost_learning_rate=0.08,
    cluster_count=4,
):
    engineered = NUMERIC_FEATURES + [
        "price_gap_ratio",
        "clicks_per_stock",
        "conversion_rate",
    ]
    feature_columns = engineered + ["product_category", "customer_segment"]
    features = pd.get_dummies(
        data[feature_columns],
        drop_first=True,
        dtype=float,
    )
    feature_names = features.columns.tolist()

    train_x, test_x, train_y, test_y = train_test_split(
        features,
        data["optimal_price"],
        test_size=test_size,
        random_state=42,
    )

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_x)
    test_scaled = scaler.transform(test_x)

    linear = LinearRegression()
    linear.fit(train_scaled, train_y)

    tree = DecisionTreeRegressor(max_depth=6, random_state=42)
    tree.fit(train_x, train_y)

    forest = RandomForestRegressor(
        n_estimators=rf_trees,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    forest.fit(train_x, train_y)

    if HAS_XGBOOST:
        boosted = XGBRegressor(
            n_estimators=boost_estimators,
            learning_rate=boost_learning_rate,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            objective="reg:squarederror",
        )
        boost_name = "XGBoost Regressor"
    else:
        boosted = HistGradientBoostingRegressor(
            max_iter=boost_estimators,
            learning_rate=boost_learning_rate,
            max_depth=5,
            random_state=42,
        )
        boost_name = "Gradient Boosting (XGBoost fallback)"

    boosted.fit(train_x, train_y)

    predictions = {
        "Linear Regression": linear.predict(test_scaled),
        "Decision Tree": tree.predict(test_x),
        "Random Forest": forest.predict(test_x),
        boost_name: boosted.predict(test_x),
    }

    leaderboard = []
    for name, predicted in predictions.items():
        leaderboard.append(
            {
                "Model": name,
                "MAE": round(mean_absolute_error(test_y, predicted), 2),
                "RMSE": round(np.sqrt(mean_squared_error(test_y, predicted)), 2),
                "R2": round(r2_score(test_y, predicted), 4),
            }
        )
    leaderboard = pd.DataFrame(leaderboard).sort_values("MAE")

    train_cx, test_cx, train_cy, test_cy = train_test_split(
        features,
        data["flash_sale_flag"],
        test_size=test_size,
        random_state=42,
        stratify=data["flash_sale_flag"],
    )
    classifier_scaler = StandardScaler()
    train_cx = classifier_scaler.fit_transform(train_cx)
    test_cx = classifier_scaler.transform(test_cx)

    classifier = LogisticRegression(max_iter=600, random_state=42)
    classifier.fit(train_cx, train_cy)
    classifier_predictions = classifier.predict(test_cx)

    cluster_columns = [
        "base_price",
        "inventory_level",
        "click_events",
        "historical_orders",
        "seasonal_index",
    ]
    cluster_scaler = StandardScaler()
    cluster_input = cluster_scaler.fit_transform(data[cluster_columns])
    clusterer = KMeans(n_clusters=cluster_count, n_init=10, random_state=42)
    clusterer.fit(cluster_input)

    forest_importance = pd.Series(
        forest.feature_importances_,
        index=feature_names,
    ).sort_values(ascending=False)

    if hasattr(boosted, "feature_importances_"):
        boost_importance = pd.Series(
            boosted.feature_importances_,
            index=feature_names,
        ).sort_values(ascending=False)
    else:
        boost_importance = forest_importance

    return {
        "feature_names": feature_names,
        "scaler": scaler,
        "classifier_scaler": classifier_scaler,
        "cluster_scaler": cluster_scaler,
        "linear": linear,
        "tree": tree,
        "forest": forest,
        "boosted": boosted,
        "boost_name": boost_name,
        "classifier": classifier,
        "clusterer": clusterer,
        "leaderboard": leaderboard,
        "test_actual": test_y,
        "forest_prediction": predictions["Random Forest"],
        "boost_prediction": predictions[boost_name],
        "forest_importance": forest_importance,
        "boost_importance": boost_importance,
        "classifier_accuracy": accuracy_score(test_cy, classifier_predictions),
        "classifier_confusion": confusion_matrix(test_cy, classifier_predictions),
        "cluster_labels": clusterer.labels_,
    }


def make_observation(
    base,
    competitor,
    inventory,
    clicks,
    orders,
    season,
    category,
    segment,
    feature_names,
):
    row = {name: 0.0 for name in feature_names}
    row.update(
        {
            "base_price": base,
            "competitor_price": competitor,
            "inventory_level": float(inventory),
            "click_events": float(clicks),
            "historical_orders": float(orders),
            "seasonal_index": season,
            "price_gap_ratio": competitor / max(base, 1.0),
            "clicks_per_stock": clicks / max(float(inventory), 1.0),
            "conversion_rate": orders / max(float(clicks), 1.0),
        }
    )

    category_column = f"product_category_{category}"
    segment_column = f"customer_segment_{segment}"
    if category_column in row:
        row[category_column] = 1.0
    if segment_column in row:
        row[segment_column] = 1.0

    return pd.DataFrame([row], columns=feature_names)


def recommend_price(
    ml_price,
    competitor,
    base,
    inventory,
    spike_risk,
    ml_weight=0.70,
):
    competitor_weight = 1.0 - ml_weight
    price = ml_weight * ml_price + competitor_weight * competitor
    notes = [
        f"Started with {ml_weight:.0%} model / {competitor_weight:.0%} competitor blend: "
        f"${price:.2f}"
    ]

    if inventory < 35:
        price *= 1.07
        notes.append("Low stock: added 7%")
    elif inventory > 250:
        price *= 0.93
        notes.append("High stock: removed 7%")

    if spike_risk >= 0.65:
        price *= 1.06
        notes.append(f"Flash-sale risk ({spike_risk:.0%}): added 6%")

    floor = max(base * 0.72, competitor * 0.85)
    ceiling = competitor * 1.18
    final_price = float(np.clip(price, floor, ceiling))
    if final_price != price:
        notes.append(f"Guardrail applied: ${floor:.2f}–${ceiling:.2f}")

    return {
        "final_price": round(final_price, 2),
        "floor": round(floor, 2),
        "ceiling": round(ceiling, 2),
        "uplift": round((final_price - base) / max(base, 1.0) * 100.0, 2),
        "notes": notes,
    }


def build_elasticity_curve(base, base_demand, unit_cost, elasticity, inventory_cap):
    prices = np.linspace(base * 0.70, base * 1.35, 66)
    demand = base_demand * (prices / base) ** (-elasticity)
    units = np.minimum(demand, float(inventory_cap))
    revenue = prices * units
    profit = (prices - unit_cost) * units

    curve = pd.DataFrame(
        {
            "price": np.round(prices, 2),
            "expected_units": np.round(units, 1),
            "revenue": np.round(revenue, 2),
            "profit": np.round(profit, 2),
        }
    )
    revenue_row = curve.loc[curve["revenue"].idxmax()]
    profit_row = curve.loc[curve["profit"].idxmax()]

    return curve, {
        "revenue_price": float(revenue_row["price"]),
        "maximum_revenue": float(revenue_row["revenue"]),
        "profit_price": float(profit_row["price"]),
        "maximum_profit": float(profit_row["profit"]),
    }


@st.cache_data
def make_order_stream(minutes=90, spike_threshold=2.0, seed=7):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-11-24 10:00:00", periods=minutes, freq="1min")

    time = np.arange(minutes)
    orders = 18 + 5 * np.sin(time / 12.0) + rng.normal(0, 2.2, minutes)
    orders[28:35] += np.array([12, 24, 34, 38, 28, 16, 8])
    orders[64:70] += np.array([15, 30, 42, 35, 22, 10])
    orders = np.clip(np.round(orders, 0), 3, None)

    stream = pd.DataFrame(
        {
            "timestamp": timestamps,
            "orders_per_min": orders,
        }
    )
    stream["rolling_5m_orders"] = stream["orders_per_min"].rolling(5, min_periods=1).sum()
    stream["baseline_mean"] = (
        stream["rolling_5m_orders"].expanding(min_periods=5).mean().bfill()
    )
    stream["baseline_std"] = (
        stream["rolling_5m_orders"]
        .expanding(min_periods=5)
        .std()
        .fillna(8.0)
        .clip(lower=6.0)
    )
    stream["z_score"] = np.round(
        (stream["rolling_5m_orders"] - stream["baseline_mean"])
        / stream["baseline_std"],
        2,
    )
    stream["flash_alert"] = stream["z_score"] >= spike_threshold
    stream["emergency_multiplier"] = np.where(stream["flash_alert"], 1.08, 1.00)
    stream["ewma_forecast"] = np.round(
        stream["rolling_5m_orders"].ewm(span=6).mean().shift(1).bfill(),
        1,
    )
    return stream


@st.cache_resource
def train_pricing_agent(episodes=350, alpha=0.15, gamma=0.90, seed=42):
    rng = np.random.default_rng(seed)
    q_table = np.zeros((27, len(RL_ACTIONS)))

    demand_levels = {0: 14.0, 1: 28.0, 2: 48.0}
    stock_levels = {0: 18.0, 1: 40.0, 2: 85.0}
    competitor_bias = {0: -0.05, 1: 0.00, 2: 0.06}

    def state_number(demand, inventory, competitor):
        return demand * 9 + inventory * 3 + competitor

    def take_step(demand, inventory, competitor, action_index):
        price = 100.0 * (1.0 + RL_ACTIONS[action_index])
        competitor_price = 100.0 * (1.0 + competitor_bias[competitor])
        demand = demand_levels[demand] * (price / competitor_price) ** (-1.45)
        inventory_cap = stock_levels[inventory]
        sold = min(demand, inventory_cap)

        revenue = price * sold
        stockout_penalty = max(0.0, demand - inventory_cap) * 35.0
        excess_penalty = max(0.0, inventory_cap - sold - 30.0) * 12.0
        return float(revenue - stockout_penalty - excess_penalty)

    learning_rewards = []
    static_rewards = []

    for episode in range(episodes):
        epsilon = max(0.05, 0.90 * (0.985 ** episode))
        episode_reward = 0.0
        static_reward = 0.0

        demand = int(rng.integers(0, 3))
        inventory = int(rng.integers(0, 3))
        competitor = int(rng.integers(0, 3))

        for _ in range(15):
            state = state_number(demand, inventory, competitor)
            if rng.random() < epsilon:
                action = int(rng.integers(0, len(RL_ACTIONS)))
            else:
                action = int(np.argmax(q_table[state]))

            reward = take_step(demand, inventory, competitor, action)
            static = take_step(demand, inventory, competitor, 2)

            next_demand = int(rng.integers(0, 3))
            next_inventory = int(
                np.clip(inventory + (1 if action >= 3 else (-1 if action <= 1 else 0)), 0, 2)
            )
            next_competitor = int(rng.integers(0, 3))
            next_state = state_number(next_demand, next_inventory, next_competitor)

            target = reward + gamma * np.max(q_table[next_state])
            q_table[state, action] += alpha * (target - q_table[state, action])

            episode_reward += reward
            static_reward += static
            demand, inventory, competitor = (
                next_demand,
                next_inventory,
                next_competitor,
            )

        learning_rewards.append(episode_reward)
        static_rewards.append(static_reward)

    policy = np.zeros((3, 3))
    for demand in range(3):
        for inventory in range(3):
            state = state_number(demand, inventory, 1)
            action = int(np.argmax(q_table[state]))
            policy[demand, inventory] = RL_ACTIONS[action] * 100.0

    agent_average = float(np.mean(learning_rewards[-50:]))
    static_average = float(np.mean(static_rewards[-50:]))
    uplift = (agent_average - static_average) / max(abs(static_average), 1.0) * 100.0

    return {
        "q_table": q_table,
        "learning_rewards": learning_rewards,
        "static_rewards": static_rewards,
        "policy": policy,
        "uplift": round(uplift, 2),
    }


st.sidebar.title("⚡ PricePulse Pro")
st.sidebar.caption("Dynamic pricing and revenue optimization")

uploaded = st.sidebar.file_uploader(
    "Upload E-Commerce CSV",
    type=["csv"],
    help="The CSV should include the PricePulse pricing columns.",
)
st.sidebar.subheader("Model and blending")
ml_weight = st.sidebar.slider(
    "ML vs. Competitor Blend (ML %)",
    0.40,
    1.00,
    0.70,
    0.05,
)
rf_trees = st.sidebar.slider("Random Forest Trees", 50, 250, 120, 10)
boost_estimators = st.sidebar.slider("Boosting Estimators", 50, 250, 150, 10)
boost_learning_rate = st.sidebar.slider(
    "Boosting Learning Rate",
    0.02,
    0.25,
    0.08,
    0.02,
)
cep_threshold = st.sidebar.slider(
    "Flash-Sale Z-Score Threshold",
    1.5,
    3.0,
    2.0,
    0.1,
)

if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
    except Exception as exc:
        st.sidebar.error(f"Could not read the CSV: {exc}")
        raw = make_demo_data()
else:
    raw = make_demo_data()

required_columns = set(NUMERIC_FEATURES + [
    "product_category",
    "region",
    "customer_segment",
    "flash_sale_flag",
    "optimal_price",
])
if not required_columns.issubset(raw.columns):
    st.sidebar.warning("The uploaded file is missing required columns. Using the demo data.")
    raw = make_demo_data()

data = prepare_data(raw)
data_signature = (len(data), round(float(data["optimal_price"].sum()), 2))
models = train_models(
    data,
    data_signature,
    rf_trees=rf_trees,
    boost_estimators=boost_estimators,
    boost_learning_rate=boost_learning_rate,
)
order_stream = make_order_stream(spike_threshold=cep_threshold)
agent = train_pricing_agent()

st.title("PricePulse Pro")
st.caption(
    "Random Forest • gradient boosting • competitor blending • "
    "elasticity optimization • flash-sale CEP • Q-learning"
)

best_model = models["leaderboard"].iloc[0]
dataset_uplift = (
    (data["revenue"].sum() - data["static_revenue"].sum())
    / max(data["static_revenue"].sum(), 1.0)
    * 100.0
)
alert_count = int(order_stream["flash_alert"].sum())

metric1, metric2, metric3, metric4, metric5 = st.columns(5)
metric1.metric(
    "Best Model MAE",
    f"${best_model['MAE']:.2f}",
    "Target < $8" if best_model["MAE"] < 8 else "Needs tuning",
)
metric2.metric("Best Model R²", f"{best_model['R2']:.4f}")
metric3.metric("Revenue Uplift", f"+{dataset_uplift:.1f}%")
metric4.metric("CEP Alerts", f"{alert_count} windows")
metric5.metric("RL vs Static", f"{agent['uplift']:+.1f}%")

tabs = st.tabs(
    [
        "Live Engine",
        "Models",
        "Elasticity",
        "Demand & CEP",
        "RL Agent",
        "Monitoring",
    ]
)

with tabs[0]:
    st.subheader("Price recommendation")

    left, middle, right = st.columns(3)
    with left:
        category = st.selectbox("Product category", CATEGORIES)
        segment = st.selectbox("Customer segment", SEGMENTS, index=1)
        engine = st.radio(
            "Prediction model",
            [models["boost_name"], "Random Forest"],
        )
    with middle:
        base = st.number_input("Base price ($)", 10.0, 1000.0, 260.0, 5.0)
        competitor = st.number_input(
            "Competitor price ($)",
            10.0,
            1000.0,
            275.0,
            5.0,
        )
        season = st.slider("Seasonal index", 0.75, 1.45, 1.20, 0.05)
    with right:
        inventory = st.slider("Inventory", 5, 320, 32, 1)
        clicks = st.slider("Recent clicks", 15, 600, 260, 5)
        orders = st.slider("Historical orders", 1, 150, 46, 1)

    observation = make_observation(
        base,
        competitor,
        inventory,
        clicks,
        orders,
        season,
        category,
        segment,
        models["feature_names"],
    )
    forest_price = float(models["forest"].predict(observation)[0])
    boost_price = float(models["boosted"].predict(observation)[0])
    chosen_price = boost_price if engine == models["boost_name"] else forest_price

    scaled_observation = models["classifier_scaler"].transform(observation)
    spike_risk = float(models["classifier"].predict_proba(scaled_observation)[0, 1])
    recommendation = recommend_price(
        chosen_price,
        competitor,
        base,
        inventory,
        spike_risk,
        ml_weight,
    )

    first, second, third, fourth = st.columns(4)
    first.metric(
        "Recommended price",
        f"${recommendation['final_price']:.2f}",
        f"{recommendation['uplift']:+.1f}% vs base",
    )
    second.metric("Boosting prediction", f"${boost_price:.2f}")
    third.metric("Random forest prediction", f"${forest_price:.2f}")
    fourth.metric(
        "Flash-sale risk",
        f"{spike_risk * 100:.1f}%",
        "Emergency" if spike_risk >= 0.65 else "Normal",
    )

    with st.expander("Decision trail", expanded=True):
        for note in recommendation["notes"]:
            st.write(f"- {note}")

with tabs[1]:
    st.subheader("Model comparison")
    st.dataframe(
        models["leaderboard"],
        use_container_width=True,
        hide_index=True,
    )

    plot_left, plot_right = st.columns(2)
    with plot_left:
        fig, axis = plt.subplots(figsize=(6.4, 4.3))
        axis.scatter(
            models["test_actual"],
            models["boost_prediction"],
            alpha=0.55,
            label=models["boost_name"],
        )
        axis.scatter(
            models["test_actual"],
            models["forest_prediction"],
            alpha=0.35,
            label="Random Forest",
        )
        low = models["test_actual"].min()
        high = models["test_actual"].max()
        axis.plot([low, high], [low, high], "r--", linewidth=1.8, label="Ideal fit")
        axis.set_title("Actual vs. predicted price")
        axis.set_xlabel("Actual")
        axis.set_ylabel("Predicted")
        axis.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with plot_right:
        importances = models["boost_importance"].head(10).reset_index()
        importances.columns = ["Feature", "Importance"]
        fig, axis = plt.subplots(figsize=(6.4, 4.3))
        sns.barplot(
            data=importances,
            y="Feature",
            x="Importance",
            hue="Feature",
            legend=False,
            ax=axis,
        )
        axis.set_title(f"Top pricing drivers ({models['boost_name']})")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tabs[2]:
    st.subheader("Revenue and profit optimizer")

    controls = st.columns(4)
    elastic_category = controls[0].selectbox(
        "Category",
        CATEGORIES,
        index=0,
        key="elastic_category",
    )
    reference_price = controls[1].number_input(
        "Reference price ($)",
        20.0,
        800.0,
        200.0,
        10.0,
    )
    unit_cost = controls[2].number_input("Unit cost ($)", 10.0, 600.0, 115.0, 5.0)
    inventory_cap = controls[3].slider("Inventory cap", 20, 400, 140, 10)
    elasticity = st.slider(
        "Price elasticity (absolute value)",
        0.50,
        2.50,
        float(ELASTICITY[elastic_category]),
        0.05,
    )

    curve, optimum = build_elasticity_curve(
        reference_price,
        120.0,
        unit_cost,
        elasticity,
        inventory_cap,
    )

    values = st.columns(4)
    values[0].metric("Revenue price", f"${optimum['revenue_price']:.2f}")
    values[1].metric("Maximum revenue", f"${optimum['maximum_revenue']:,.0f}")
    values[2].metric("Profit price", f"${optimum['profit_price']:.2f}")
    values[3].metric("Maximum profit", f"${optimum['maximum_profit']:,.0f}")

    fig, axis = plt.subplots(figsize=(10.5, 4.3))
    axis.plot(curve["price"], curve["revenue"], linewidth=2.4, label="Revenue")
    axis.plot(
        curve["price"],
        curve["profit"],
        linewidth=2.4,
        linestyle="--",
        label="Profit",
    )
    axis.axvline(
        optimum["revenue_price"],
        color="tab:blue",
        linestyle=":",
        label="Revenue optimum",
    )
    axis.axvline(
        optimum["profit_price"],
        color="tab:orange",
        linestyle=":",
        label="Profit optimum",
    )
    axis.set_title("Price response curve")
    axis.set_xlabel("Candidate price ($)")
    axis.set_ylabel("Projected dollars ($)")
    axis.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tabs[3]:
    st.subheader("Rolling demand and flash-sale detection")
    st.write(
        "The stream uses 5-minute rolling windows with a 1-minute slide. "
        "A Z-score above the threshold marks a possible flash-sale spike."
    )

    fig, axis = plt.subplots(figsize=(11, 4.4))
    axis.plot(
        order_stream["timestamp"],
        order_stream["rolling_5m_orders"],
        label="5-minute orders",
        linewidth=2.2,
    )
    axis.plot(
        order_stream["timestamp"],
        order_stream["ewma_forecast"],
        label="EWMA forecast",
        linestyle="--",
        linewidth=1.8,
    )
    spikes = order_stream[order_stream["flash_alert"]]
    axis.scatter(
        spikes["timestamp"],
        spikes["rolling_5m_orders"],
        color="crimson",
        s=55,
        zorder=5,
        label="CEP alert",
    )
    axis.set_title("Order stream")
    axis.set_xlabel("Timestamp")
    axis.set_ylabel("Orders in window")
    axis.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Recent alerts")
    st.dataframe(
        spikes[
            [
                "timestamp",
                "orders_per_min",
                "rolling_5m_orders",
                "z_score",
                "emergency_multiplier",
            ]
        ].tail(10),
        use_container_width=True,
        hide_index=True,
    )

with tabs[4]:
    st.subheader("Q-learning pricing agent")
    st.write(
        "The agent compares five price adjustments while balancing revenue, "
        "stockouts, and excess inventory."
    )

    rl_plot, policy_plot = st.columns(2)
    with rl_plot:
        agent_average = pd.Series(agent["learning_rewards"]).rolling(15).mean()
        static_average = pd.Series(agent["static_rewards"]).rolling(15).mean()
        fig, axis = plt.subplots(figsize=(6.4, 4.2))
        axis.plot(agent_average, label="Q-learning", linewidth=2.2)
        axis.plot(
            static_average,
            label="Static price",
            linestyle="--",
            linewidth=1.8,
        )
        axis.set_title("Learning curve")
        axis.set_xlabel("Episode")
        axis.set_ylabel("Reward")
        axis.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with policy_plot:
        fig, axis = plt.subplots(figsize=(6.4, 4.2))
        sns.heatmap(
            agent["policy"],
            annot=True,
            fmt="+.0f",
            cmap="RdYlGn",
            center=0,
            xticklabels=["Low", "Medium", "High"],
            yticklabels=["Low", "Medium", "High"],
            ax=axis,
        )
        axis.set_title("Learned policy (% adjustment)")
        axis.set_xlabel("Inventory")
        axis.set_ylabel("Demand")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    demand_control, inventory_control, competitor_control = st.columns(3)
    demand_name = demand_control.selectbox(
        "Demand",
        ["Low", "Medium", "High"],
        index=2,
    )
    inventory_name = inventory_control.selectbox(
        "Inventory",
        ["Low", "Medium", "High"],
        index=0,
    )
    competitor_name = competitor_control.selectbox(
        "Competitor position",
        ["Undercutting (-5%)", "Parity (0%)", "Higher (+6%)"],
        index=1,
    )

    demand_index = ["Low", "Medium", "High"].index(demand_name)
    inventory_index = ["Low", "Medium", "High"].index(inventory_name)
    competitor_index = [
        "Undercutting (-5%)",
        "Parity (0%)",
        "Higher (+6%)",
    ].index(competitor_name)
    state = demand_index * 9 + inventory_index * 3 + competitor_index
    action = int(np.argmax(agent["q_table"][state]))
    st.success(
        f"Recommended adjustment: **{RL_ACTION_NAMES[action]}** "
        f"for {demand_name.lower()} demand, {inventory_name.lower()} stock."
    )

with tabs[5]:
    st.subheader("Production alerts and SKU segments")

    monitored = data.copy()
    monitored["cluster"] = models["cluster_labels"]
    monitored["price_vs_competitor_pct"] = np.round(
        (
            (monitored["optimal_price"] - monitored["competitor_price"])
            / monitored["competitor_price"].clip(lower=1.0)
        )
        * 100.0,
        1,
    )

    monitored["alert_status"] = np.where(
        (monitored["inventory_level"] < 35)
        & (monitored["flash_sale_flag"] == 1),
        "Stockout + flash-sale spike",
        np.where(
            monitored["price_vs_competitor_pct"] > 12.0,
            "Above competitor by more than 12%",
            np.where(
                monitored["inventory_level"] > 260,
                "Excess inventory",
                "OK",
            ),
        ),
    )

    alert_counts = (
        monitored["alert_status"]
        .value_counts()
        .rename_axis("Alert")
        .reset_index(name="SKU count")
    )

    alerts_column, details_column = st.columns([1, 2])
    with alerts_column:
        st.markdown("#### Active alerts")
        st.dataframe(
            alert_counts,
            use_container_width=True,
            hide_index=True,
        )

        fig, axis = plt.subplots(figsize=(4.8, 3.8))
        ConfusionMatrixDisplay(
            models["classifier_confusion"],
            display_labels=["Normal", "Flash spike"],
        ).plot(ax=axis, cmap="Blues", colorbar=False)
        axis.set_title(
            f"Spike classifier ({models['classifier_accuracy'] * 100:.1f}% accuracy)"
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with details_column:
        st.markdown("#### SKUs needing attention")
        flagged = monitored[monitored["alert_status"] != "OK"][
            [
                "sku_id",
                "product_category",
                "base_price",
                "competitor_price",
                "optimal_price",
                "inventory_level",
                "price_vs_competitor_pct",
                "alert_status",
            ]
        ].head(20)
        st.dataframe(flagged, use_container_width=True, hide_index=True)

        st.markdown("#### K-means segment summary")
        segment_summary = (
            monitored
            .groupby("cluster")[
                [
                    "base_price",
                    "optimal_price",
                    "inventory_level",
                    "click_events",
                    "revenue",
                ]
            ]
            .mean()
            .round(2)
        )
        segment_summary["sku_count"] = monitored.groupby("cluster").size()
        st.dataframe(segment_summary, use_container_width=True)
