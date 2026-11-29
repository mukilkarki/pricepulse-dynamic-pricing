# PricePulse Pro

PricePulse Pro is an interactive Streamlit application for experimenting with dynamic pricing and revenue optimization. It builds on the original PricePulse modules and brings demand forecasting, competitor-aware pricing, elasticity analysis, flash-sale detection, and reinforcement learning into one dashboard.

The app is designed for exploration rather than as a production pricing system. It includes a built-in dataset, supports custom CSV uploads, and makes the impact of each pricing decision easy to inspect.

## What You Can Explore

### 1. Live Blended Pricing

The Live Blended Engine combines predicted demand with competitor context. Depending on the selected configuration, it calculates a blended price using both machine learning forecasts and market competition.

The recommendation can also account for inventory pressure, scarcity, clearance opportunities, and competitor guardrails. This makes it easier to see how a base price changes when business constraints are introduced.

### 2. Model Comparison

The Model Leaderboard compares:

- Linear Regression
- Decision Tree
- Random Forest
- XGBoost

Each model is evaluated with MAE, RMSE, and R2 scores. The page also shows the most influential features, helping explain which product or market characteristics appear to affect demand and price.

### 3. Elasticity and Revenue Optimization

This section estimates a constant-elasticity demand curve and searches for prices that improve business outcomes under inventory constraints. It presents:

- The revenue-maximizing price
- The profit-maximizing price
- The estimated demand at each candidate price

The goal is to show the trade-off between selling more units at a lower price and protecting margin with a higher price.

### 4. Flash-Sale Detection

PricePulse Pro simulates a minute-level order stream and summarizes activity in five-minute sliding windows. Z-score based Complex Event Processing identifies unusual spikes, while EWMA forecasting provides a short-horizon view of likely order volume.

Alerts are intended to demonstrate how streaming-style signals can be used to identify time-sensitive promotions or abnormal demand.

### 5. Reinforcement Learning Agent

A small, fully NumPy-based tabular Q-Learning agent learns pricing behavior across demand, inventory, and competitor position states. The agent can choose between five actions, ranging from a 10% decrease to a 10% increase.

After training, its simulated performance is compared with static pricing strategies so the user can observe differences in pricing decisions and rewards.

### 6. Monitoring and Segmentation

The final section brings operational signals together. It can highlight potential stockouts, flash-sale spikes, competitor divergence, and SKU groups identified by K-Means clustering.

This tab is useful for reviewing alerts and understanding how similar products may behave differently across the portfolio.

## Built-In Dataset

The application includes a generated 1,500-row dataset for quick setup and demonstrations. You can also upload a CSV file from the sidebar to work with your own data.

The uploaded file should contain product and sales fields relevant to the application, such as:

- Product or SKU identifier
- Category
- Current price
- Competitor price
- Inventory level
- Units sold or demand
- Optional date or timestamp

Exact column names and availability may vary depending on the workflow used.

## Getting Started

### Requirements

- Python 3.9 or newer
- pip
- Internet access during package installation

### Installation

Clone the repository and move into the project folder:

```bash
git clone <your-repository-url>
cd <your-project-folder>
```

Create and activate a virtual environment:

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS or Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements_advanced.txt
```

Start the Streamlit app:

```bash
streamlit run app_advanced.py
```

Open the local URL shown in your terminal, usually `http://localhost:8501`.

## Running with Your Own Data

1. Start the app.
2. Open the sidebar.
3. Upload a CSV file.
4. Review the detected fields and adjust any available options.
5. Explore the results across the dashboard tabs.

If no CSV is uploaded, PricePulse Pro uses the built-in sample dataset.

## Deploying to Streamlit Community Cloud

1. Add `app_advanced.py` and `requirements_advanced.txt` to a GitHub repository.
2. Rename `requirements_advanced.txt` to `requirements.txt` if it is placed in the repository root.
3. Create a new app in Streamlit Community Cloud.
4. Set `app_advanced.py` as the main file.
5. Deploy the application.

For a simpler setup, you can also rename `app_advanced.py` to `app.py` and use `app.py` as the main file.

## Project Structure

```text
app_advanced.py               # Streamlit application
requirements_advanced.txt     # Python dependencies
pricepulse_sample_dataset.csv # Optional/sample CSV data
```

## Notes

The analysis is a prototype for learning and experimentation. Model quality depends on the uploaded data, and generated or simulated data may not reflect real market behavior. Recommendations should be validated against historical results and real business constraints before any pricing decision is made.
