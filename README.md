# Floor Sense – AI-Based Manufacturing Efficiency Classification

Predicts whether a machine's efficiency is **High, Medium or Low** from sensor, production and 6G network data,
says **how sure it is**, explains **why**, and recommends **what to change**.

## Run it (5 steps)

1. Install Python 3.10+ from python.org.
2. Open a terminal in this folder.
3. `pip install -r requirements.txt`
4. `python train.py`  (about 30 seconds – trains the models and saves them in `models/`)
5. `streamlit run app.py`  (opens the dashboard in your browser)

## What is in each file

| File | Plain-words job |
|---|---|
| `data/Thales_Group_Manufacturing.csv` | The dataset given by the internship |
| `features.py` | Cleans the data and creates the extra "smart columns" (ratios and scores) |
| `train.py` | Trains Logistic Regression, Random Forest, XGBoost; runs the fairness tests |
| `core.py` | The engine: predictions, SHAP explanations, what-if and recommendation maths |
| `theme.py` | How the dashboard looks (colours, fonts, chart style) |
| `app.py` | The main page, sidebar filters and navigation |
| `views/` | One file per dashboard page |

## Dashboard pages (match the project brief)

- **Floor** – Efficiency Prediction Dashboard: live classification of all 50 machines + confidence, with replay.
- **Machines** – Machine-Level Insights: trends per machine, historical patterns.
- **Why** – Explainability Panel: feature importance and SHAP "why it dropped or improved".
- **What-if lab** – the sensitivity sliders, plus recommendations (our unique addition).
- **Monitor** – Operational Monitoring View: efficiency by operation mode, network vs sensor comparison.
- **Findings** – executive summary written from the live numbers.

Filters in the sidebar: machine selector, time window, operation mode, network quality, sensitivity sliders.

## Honest notes (put these in your paper too)

- The test set is the **last 20% of time**, which the model never saw during training.
- Efficiency in this dataset follows a simple rule on **error rate** and **production speed**, so near-perfect
  scores are expected, and a 3-line rule matches the AI model. The paper should say this openly.
- The 6G network metrics showed no effect on efficiency in this data.
- A machine's label often changes between consecutive readings, so this system classifies the *current* state;
  it does not forecast the next one.
