"""Create slide-ready charts (16:9, 300 DPI) from project_data.csv.

Run:  python make_presentation_charts.py
The PNG files are saved in the figures/ folder next to this script.
The data steps repeat the notebook exactly. `motivation` is never used (leakage).
"""
import os

import matplotlib
matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(HERE, "figures")

INK = "#1F2933"
MUTED = "#66737F"
GRAY = "#AAB4BE"
TEAL = "#1D6A73"
LIGHT_TEAL = "#7FB7BE"
RED = "#C8475C"
PEACH = "#EFA48B"

CONDITIONS = ["C1", "C2", "C3", "C4"]
CONDITION_COLORS = [PEACH, RED, LIGHT_TEAL, TEAL]
CONDITION_NAMES = [
    "C1\nGuilt +\nIndividual",
    "C2\nGuilt +\nSocial proof",
    "C3\nHealth +\nIndividual",
    "C4\nHealth +\nSocial proof",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 16,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRAY,
    "axes.titlesize": 19,
    "axes.titleweight": "bold",
    "axes.titlepad": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
})


# ---------- small helpers ----------
def new_figure(title, subtitle, columns=1, left=0.08, right=0.96, bottom=0.13,
               wspace=0.28, widths=None):
    """Make one 16:9 slide with a title, a subtitle, and 1 or more charts."""
    fig, axes = plt.subplots(1, columns, figsize=(40 / 3, 7.5), squeeze=False,
                             gridspec_kw={"width_ratios": widths})
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=0.75, wspace=wspace)
    fig.text(0.04, 0.945, title, fontsize=27, fontweight="bold", va="center")
    fig.text(0.04, 0.875, subtitle, fontsize=16, color=MUTED, va="center")
    return fig, list(axes[0])


def label_bars(ax, bars, labels, size=16):
    ax.bar_label(bars, labels=labels, padding=5, fontsize=size, fontweight="bold")


def hide_value_axis(ax):
    """Bars already show their values, so the y axis is not needed."""
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(FIGURES, name), dpi=300, facecolor="white")
    plt.close(fig)
    print("saved figures/" + name)


# ---------- data steps (same as the notebook) ----------
raw = pd.read_csv(os.path.join(HERE, "project_data.csv"))
raw.columns = [
    "timestamp", "consent", "past_donation_raw", "obstacle_raw",
    "trust", "fear", "urgent_need_raw", "regular_donor_raw", "birth_month_raw",
    "intention_jan_mar", "motivation_jan_mar",
    "intention_apr_jun", "motivation_apr_jun",
    "intention_oct_dec", "motivation_oct_dec",
    "intention_jul_sep", "motivation_jul_sep",
    "poster_recall_raw", "gender_raw", "age", "class_level_raw", "university_raw",
]

after_obstacle = raw[raw["obstacle_raw"] != "Evet"]
after_recall = after_obstacle[
    ~after_obstacle["poster_recall_raw"].str.contains("Hatırlamıyorum", na=False)]
df = after_recall[pd.to_numeric(after_recall["age"], errors="coerce").between(18, 25)].copy()

intention_columns = ["intention_jan_mar", "intention_apr_jun",
                     "intention_oct_dec", "intention_jul_sep"]
df["intention"] = df[intention_columns].bfill(axis=1).iloc[:, 0]
df["condition"] = df["birth_month_raw"].map({
    "Ekim-Kasım-Aralık": "C1", "Ocak-Şubat-Mart": "C2",
    "Nisan-Mayıs-Haziran": "C3", "Temmuz-Ağustos-Eylül": "C4"})
df["health"] = df["condition"].isin(["C3", "C4"]).astype(int)
df["social_proof"] = df["condition"].isin(["C2", "C4"]).astype(int)
df["past_donation"] = df["past_donation_raw"].map({"Hayır": 0, "Evet": 1})

train_df, other_df = train_test_split(
    df, test_size=0.4, random_state=42, stratify=df["condition"])
validation_df, test_df = train_test_split(
    other_df, test_size=0.5, random_state=42, stratify=other_df["condition"])
y_train = train_df["intention"]
y_validation = validation_df["intention"]
y_test = test_df["intention"]


def fit_model(features):
    """Fit on Train. Return the model, Validation MAE, and Validation MSE."""
    model = LinearRegression().fit(train_df[features], y_train)
    predictions = model.predict(validation_df[features])
    return (model, mean_absolute_error(y_validation, predictions),
            mean_squared_error(y_validation, predictions))


baseline = y_train.mean()
base_mae = mean_absolute_error(y_validation, [baseline] * len(y_validation))
base_mse = mean_squared_error(y_validation, [baseline] * len(y_validation))

features2 = ["health", "social_proof"]
features3 = ["health", "social_proof", "trust", "fear", "past_donation"]
model2, mae2, mse2 = fit_model(features2)
model3, mae3, mse3 = fit_model(features3)
_, sp_mae, sp_mse = fit_model(["social_proof"])
_, h_mae, h_mse = fit_model(["health"])

# Same selection rule as the notebook (Validation only).
if mae3 <= mae2 - 0.010 and mse3 <= mse2:
    chosen_name, chosen_model, chosen_features = "Run 3", model3, features3
else:
    chosen_name, chosen_model, chosen_features = "Run 2", model2, features2

test_predictions = chosen_model.predict(test_df[chosen_features])
test_mae = mean_absolute_error(y_test, test_predictions)
test_mse = mean_squared_error(y_test, test_predictions)
base_test_mae = mean_absolute_error(y_test, [baseline] * len(y_test))
base_test_mse = mean_squared_error(y_test, [baseline] * len(y_test))

os.makedirs(FIGURES, exist_ok=True)
n = len(df)

# ---------- 01: data collection and cleaning ----------
dates = pd.to_datetime(raw["timestamp"].str[:10], format="%Y/%m/%d")
daily = dates.value_counts().reindex(pd.date_range(dates.min(), dates.max()), fill_value=0)

fig, (ax1, ax2) = new_figure(
    f"From {len(raw)} responses to {n} usable rows",
    f"Survey timestamps: {dates.min():%d %b %Y} to {dates.max():%d %b %Y}",
    columns=2, left=0.05, right=0.97, wspace=0.55, widths=[1, 1])
bars = ax1.bar([f"{d:%d}\n{d:%b}" for d in daily.index], daily.values, color=LIGHT_TEAL)
label_bars(ax1, bars, [str(v) for v in daily.values])
ax1.set_ylim(0, daily.max() * 1.12)
ax1.set_title("Raw responses per day")
hide_value_axis(ax1)

steps = ["All responses", "Obstacle “Yes”\nremoved", "“Don’t remember”\nremoved",
         "Age 18–25\nkept"]
counts = [len(raw), len(after_obstacle), len(after_recall), n]
removed = [0, counts[0] - counts[1], counts[1] - counts[2], counts[2] - counts[3]]
texts = [str(counts[0])] + [f"{c}  (−{r})" for c, r in zip(counts[1:], removed[1:])]
bars = ax2.barh(steps, counts, color=[GRAY, LIGHT_TEAL, LIGHT_TEAL, TEAL], height=0.65)
label_bars(ax2, bars, texts)
ax2.invert_yaxis()
ax2.set_xlim(0, counts[0] * 1.3)
ax2.set_xticks([])
ax2.spines["bottom"].set_visible(False)
ax2.set_title("Cleaning funnel")
save(fig, "01_data_and_cleaning.png")

# ---------- 02: demographics ----------
fig, (ax1, ax2) = new_figure("Who is in the sample?",
                             f"Cleaned sample, n = {n}", columns=2, left=0.05)
ages = df["age"].astype(int).value_counts().reindex(range(18, 26), fill_value=0)
bars = ax1.bar([str(a) for a in ages.index], ages.values, color=TEAL)
label_bars(ax1, bars, [str(v) for v in ages.values])
ax1.set_title("Age")
ax1.set_xlabel("Years")
ax1.set_ylim(0, ages.max() * 1.15)
hide_value_axis(ax1)

gender = df["gender_raw"].map({"Erkek": "Male", "Kadın": "Female",
                               "Belirtmek istemiyorum": "Prefer not\nto say"}).value_counts()
bars = ax2.bar(gender.index, gender.values, color=[TEAL, LIGHT_TEAL, GRAY][:len(gender)])
label_bars(ax2, bars, [f"{v} ({v / n:.0%})" for v in gender.values])
ax2.set_title("Gender")
ax2.set_ylim(0, gender.max() * 1.15)
hide_value_axis(ax2)
save(fig, "02_demographics.png")

# ---------- 03: past donation, trust, fear ----------
fig, (ax1, ax2, ax3) = new_figure(
    "Donation history, trust, and fear", f"Cleaned sample, n = {n}",
    columns=3, left=0.04, right=0.97, bottom=0.17, wspace=0.18)
past = df["past_donation"].value_counts().reindex([0, 1], fill_value=0)
bars = ax1.bar(["Never\ndonated", "Donated\nbefore"], past.values, color=[GRAY, TEAL])
label_bars(ax1, bars, [f"{v} ({v / n:.0%})" for v in past.values])
ax1.set_title("Past donation")
ax1.set_ylim(0, past.max() * 1.15)
hide_value_axis(ax1)

for ax, column, title, color, scale in [
        (ax2, "trust", "Trust in Red Crescent", TEAL, "1 = strongly disagree, 5 = strongly agree"),
        (ax3, "fear", "Fear (needle, blood)", RED, "1 = none, 5 = very strong")]:
    values = df[column].value_counts().reindex(range(1, 6), fill_value=0)
    bars = ax.bar([str(i) for i in values.index], values.values, color=color)
    label_bars(ax, bars, [str(v) for v in values.values])
    ax.set_title(title)
    ax.set_xlabel(scale, fontsize=13, color=MUTED, labelpad=10)
    ax.set_ylim(0, values.max() * 1.15)
    hide_value_axis(ax)
save(fig, "03_donation_trust_fear.png")

# ---------- 04: condition sizes and mean intention ----------
grouped = df.groupby("condition")["intention"]
size = grouped.size().reindex(CONDITIONS)
mean = grouped.mean().reindex(CONDITIONS)
ci = 1.96 * grouped.sem().reindex(CONDITIONS)  # approximate 95% interval

fig, (ax1, ax2) = new_figure(
    "Intention by poster condition",
    f"Cleaned sample, n = {n}. Intention scale 1–7. Lines: approximate 95% interval.",
    columns=2, left=0.05, bottom=0.17, wspace=0.2)
bars = ax1.bar(CONDITION_NAMES, size.values, color=CONDITION_COLORS)
label_bars(ax1, bars, [str(v) for v in size.values])
ax1.set_title("People per condition")
ax1.set_ylim(0, size.max() * 1.2)
hide_value_axis(ax1)

bars = ax2.bar(CONDITION_NAMES, mean.values, color=CONDITION_COLORS)
ax2.errorbar(range(4), mean.values, yerr=ci.values, fmt="none", ecolor=INK, capsize=6)
for i in range(4):
    ax2.text(i, mean.iloc[i] + ci.iloc[i] + 0.15, f"{mean.iloc[i]:.2f}",
             ha="center", fontweight="bold")
ax2.set_title("Mean 30-day intention")
ax2.set_ylim(0, 7)
hide_value_axis(ax2)
for ax in (ax1, ax2):
    ax.tick_params(axis="x", labelsize=13)
save(fig, "04_conditions_intention.png")

# ---------- 05: manipulation check heatmap ----------
options = ["Suçluluk hissi uyandıran bir mesaja",
           "Kan vermenin kişisel faydalarına",
           "Başkalarının da bağış yaptığına"]
option_names = ["Guilt message", "Personal health\nbenefit", "Others also\ndonate"]
heat = []
for condition in CONDITIONS:
    answers = df.loc[df["condition"] == condition, "poster_recall_raw"]
    heat.append([answers.str.contains(option, regex=False).mean() * 100 for option in options])

fig, (ax,) = new_figure(
    "Manipulation check: what did people notice?",
    "% of each condition that selected the element (multiple choices allowed)",
    left=0.22, right=0.86, bottom=0.06)
image = ax.imshow(heat, cmap="GnBu", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(3), option_names)
ax.set_yticks(range(4), [name.replace("\n", " ") for name in CONDITION_NAMES])
ax.xaxis.tick_top()
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
for row in range(4):
    for col in range(3):
        value = heat[row][col]
        ax.text(col, row, f"{value:.0f}%", ha="center", va="center", fontsize=22,
                fontweight="bold", color="white" if value > 55 else INK)
bar_axis = fig.add_axes([0.89, 0.06, 0.018, 0.69])
fig.colorbar(image, cax=bar_axis, label="% selected")
save(fig, "05_manipulation_check.png")

# ---------- 06: split by condition ----------
fig, (ax,) = new_figure(
    "Train / Validation / Test split: 75 / 25 / 25",
    "Stratified by poster condition, random_state = 42", left=0.04)
parts = [("Train", train_df, TEAL), ("Validation", validation_df, LIGHT_TEAL),
         ("Test", test_df, GRAY)]
for i, (name, part, color) in enumerate(parts):
    values = part["condition"].value_counts().reindex(CONDITIONS)
    bars = ax.bar([x + (i - 1) * 0.27 for x in range(4)], values.values, width=0.26,
                  color=color, label=f"{name} (n = {len(part)})")
    label_bars(ax, bars, [str(v) for v in values.values])
ax.set_xticks(range(4), [name.replace("\n", " ", 1).replace("\n", " ") for name in CONDITION_NAMES],
              fontsize=14)
ax.set_ylim(0, train_df["condition"].value_counts().max() * 1.35)
ax.legend(loc="upper center", ncol=3)
hide_value_axis(ax)
save(fig, "06_split_by_condition.png")

# ---------- 07: Run 1 vs 2 vs 3 ----------
fig, (ax1, ax2) = new_figure(
    "Validation error falls from Run 1 to Run 3",
    "Validation set, n = 25. Lower is better.", columns=2, left=0.05, bottom=0.2, wspace=0.2)
run_names = ["Run 1\nTrain mean", "Run 2\nPoster inputs", "Run 3\n+ trust, fear,\npast donation"]
for ax, values, title in [(ax1, [base_mae, mae2, mae3], "Mean Absolute Error (MAE)"),
                          (ax2, [base_mse, mse2, mse3], "Mean Squared Error (MSE)")]:
    bars = ax.bar(run_names, values, color=[GRAY, LIGHT_TEAL, TEAL])
    label_bars(ax, bars, [f"{v:.3f}" for v in values], size=18)
    ax.set_title(title)
    ax.set_ylim(0, max(values) * 1.15)
    ax.tick_params(axis="x", labelsize=14)
    hide_value_axis(ax)
save(fig, "07_run_comparison.png")

# ---------- 08: Run 3 coefficients ----------
fig, (ax,) = new_figure(
    "Run 3 coefficients: health framing has the largest weight",
    f"Change in predicted intention (1–7) per +1 in the input, others fixed. "
    f"Intercept = {model3.intercept_:.3f}", left=0.28, bottom=0.11)
names = ["Health poster\n(vs. guilt)", "Social proof\n(vs. individual)", "Trust (1–5)",
         "Fear (1–5)", "Past donation\n(yes vs. no)"]
colors = [TEAL if c > 0 else RED for c in model3.coef_]
bars = ax.barh(names, model3.coef_, color=colors, height=0.65)
label_bars(ax, bars, [f"{c:+.3f}" for c in model3.coef_])
ax.invert_yaxis()
ax.axvline(0, color=INK, linewidth=1)
ax.set_xlim(-0.55, 2.9)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Coefficient (input scales differ)")
save(fig, "08_run3_coefficients.png")

# ---------- 09: failed social_proof-only experiment ----------
fig, (ax1, ax2) = new_figure(
    "What did not work: social proof on its own",
    "Validation set, n = 25. Social proof alone barely beats the baseline.",
    columns=2, left=0.05, bottom=0.2, wspace=0.2)
names = ["Baseline\n(Train mean)", "Social proof\nonly", "Health\nonly", "Run 2\n(both)"]
for ax, values, title in [(ax1, [base_mae, sp_mae, h_mae, mae2], "MAE"),
                          (ax2, [base_mse, sp_mse, h_mse, mse2], "MSE")]:
    bars = ax.bar(names, values, color=[GRAY, RED, TEAL, LIGHT_TEAL])
    label_bars(ax, bars, [f"{v:.3f}" for v in values])
    ax.set_title(title)
    ax.set_ylim(0, max(values) * 1.15)
    ax.tick_params(axis="x", labelsize=13)
    hide_value_axis(ax)
save(fig, "09_failed_experiment.png")

# ---------- 10: actual vs predicted and residuals on Test ----------
residuals = pd.DataFrame({
    "condition": test_df["condition"],
    "observed": y_test,
    "estimate": test_predictions,
})
residuals["residual"] = residuals["observed"] - residuals["estimate"]
condition_color = dict(zip(CONDITIONS, CONDITION_COLORS))

fig, (ax1, ax2) = new_figure(
    f"Final Test check ({chosen_name}, n = {len(test_df)})",
    f"MAE {test_mae:.3f} vs. baseline {base_test_mae:.3f}      "
    f"MSE {test_mse:.3f} vs. baseline {base_test_mse:.3f}",
    columns=2, left=0.07, right=0.97, bottom=0.2, wspace=0.25, widths=[1, 1.35])
ax1.plot([0.5, 7.5], [0.5, 7.5], "--", color=GRAY)
# A bigger dot means several rows share the same prediction and answer.
points = residuals.groupby(["condition", "estimate", "observed"]).size().reset_index(name="rows")
ax1.scatter(points["estimate"], points["observed"], s=110 * points["rows"], alpha=0.85,
            c=points["condition"].map(condition_color), edgecolors=INK, linewidths=0.6)
ax1.set_xticks(range(1, 8))
ax1.set_yticks(range(1, 8))
ax1.set_xlim(0.5, 7.5)
ax1.set_ylim(0.5, 7.5)
ax1.set_title("Actual vs. predicted")
ax1.set_xlabel("Predicted intention")
ax1.set_ylabel("Actual intention")
ax1.text(0.7, 7.3, "dashed = perfect\nbigger dot = more rows", ha="left", va="top", fontsize=12, color=MUTED)

ordered = residuals.sort_values("residual")
positions = list(range(len(ordered)))
ax2.bar(positions, ordered["residual"], color=ordered["condition"].map(condition_color))
ax2.axhline(0, color=INK, linewidth=1)
# Label the three largest misses; shift a label left if its neighbor is also labeled.
biggest = ordered["residual"].abs().sort_values(ascending=False).head(3).index
labeled = [ordered.index.get_loc(row) for row in biggest]
for x in labeled:
    value = ordered["residual"].iloc[x]
    crowded = value > 0 and x + 1 in labeled
    ax2.text(x - 0.7 if crowded else x, value + (0.12 if value > 0 else -0.12),
             f"{value:+.2f}", ha="right" if crowded else "center",
             va="bottom" if value > 0 else "top", fontsize=14, fontweight="bold")
ax2.set_xlim(-2.5, len(ordered) + 0.8)
ax2.set_ylim(ordered["residual"].min() - 0.7, ordered["residual"].max() + 0.7)
ax2.set_xticks([])
ax2.spines["bottom"].set_visible(False)
ax2.set_title("Residuals (actual − predicted)")
ax2.set_xlabel("Test rows, sorted")
fig.legend(handles=[Patch(color=c, label=name) for name, c in condition_color.items()],
           loc="lower center", ncol=4)
save(fig, "10_test_predictions_residuals.png")

# ---------- 11: live demo ranking ----------
profile = {"trust": 3, "fear": 2, "past_donation": 0}
posters = pd.DataFrame({"health": [0, 0, 1, 1], "social_proof": [0, 1, 0, 1]})
for column, value in profile.items():
    posters[column] = value
posters["predicted"] = model3.predict(posters[features3]).round(3)
posters["name"] = [name.replace("\n", " ") for name in CONDITION_NAMES]
posters["color"] = CONDITION_COLORS
posters = posters.sort_values("predicted", ascending=False)

fig, (ax,) = new_figure(
    "Live demo: which poster for this student?",
    "Run 3 estimates for trust = 3, fear = 2, never donated. Scale 1–7.",
    left=0.28, bottom=0.11)
bars = ax.barh(posters["name"], posters["predicted"], color=posters["color"], height=0.65)
label_bars(ax, bars, [f"{v:.3f}" for v in posters["predicted"]], size=19)
ax.invert_yaxis()
ax.set_xlim(0, 7)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Predicted donation intention (model estimate)")
save(fig, "11_live_demo_ranking.png")

# ---------- check numbers against the notebook ----------
print(f"Rows: {len(raw)} -> {n}")
print(f"Run 1 MAE/MSE: {base_mae:.9f} / {base_mse:.9f}")
print(f"Run 2 MAE/MSE: {mae2:.9f} / {mse2:.9f}")
print(f"Run 3 MAE/MSE: {mae3:.9f} / {mse3:.9f}")
print(f"Test ({chosen_name}) MAE/MSE: {test_mae:.9f} / {test_mse:.9f}")
print("Demo:", posters["predicted"].tolist())
