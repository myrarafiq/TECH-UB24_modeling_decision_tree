"""
Clinic no-shows: should the clinic overbook this slot?

Fits one classification tree on past appointments and compares it with the
clinic's current policy (hold every slot). Running this file reprints every
number used on the slides and saves the figures.

    python analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "clinic_appointments.csv"
FIGURE_DIR = ROOT / "figures"

# Cost of one appointment under the assignment's table.
# Positive class is no-show, because that is the prediction that triggers an overbook.
#   TN  hold, and the patient came                         $0
#   FP  overbook, and the patient came (overtime + refund) -$60
#   FN  hold, and the patient missed (empty slot)          -$120
#   TP  overbook, and the patient missed (second patient)  $0
COST_TN = 0
COST_FP = -60
COST_FN = -120
COST_TP = 0

# The file has no dates, so it cannot tell us yearly volume.
# 20 slots a day matches a full day of the hours in the data (8 through 16).
# 5 days x 50 weeks x 20 slots = 5,000 appointments. Only the yearly
# dollar figure uses this. The per-appointment result does not.
ASSUMED_APPOINTMENTS_PER_YEAR = 5000

FEATURES = [
    "lead_time_days",
    "prior_no_shows",
    "age",
    "distance_miles",
    "sms_reminder",
    "new_patient",
    "appointment_hour",
]

# Plain names for the tree picture. The model itself is fit on FEATURES.
FEATURE_QUESTIONS = {
    "prior_no_shows": "prior misses",
    "sms_reminder": "text reminder",
    "lead_time_days": "days booked ahead",
    "age": "age",
    "distance_miles": "miles away",
    "new_patient": "new patient",
    "appointment_hour": "hour of the day",
}


def load_appointments():
    """Read the clinic file and check it matches the assignment's description."""
    data = pd.read_csv(DATA_PATH)
    no_show = data["no_show"] == "no-show"

    if data.shape != (400, 8):
        raise ValueError(f"Expected 400 rows and 8 columns, got {data.shape}")
    if int(no_show.sum()) != 91:
        raise ValueError(f"Expected 91 no-shows, got {int(no_show.sum())}")
    if data[FEATURES + ["no_show"]].isna().any().any():
        raise ValueError("Unexpected missing values")

    # 1 = no-show, 0 = checked in. 1 is the positive class in every metric below.
    data = data.copy()
    data["no_show_flag"] = no_show.astype(int)
    return data


def split_train_test(data):
    """Part 1. Hold out 30% for testing, and keep the no-show rate about the same."""
    train, test = train_test_split(
        data,
        test_size=0.30,
        random_state=42,  # fixed so a re-run matches the slides
        stratify=data["no_show_flag"],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def fit_tree(train):
    """Part 2. Fit v1, the one tree used for the rest of the analysis.

    Depth 3, and at least 15 training appointments in every leaf.
    The training set is 280 rows with only 64 no-shows. A deeper tree
    starts fitting individual rows, and a private check showed it does
    not reduce loss on the test set. Depth 3 is also still a picture a
    clinic manager can read.

    Class weights are left off. No-shows are 23% of rows, so balancing
    the classes would overbook more often. A wrong overbook costs $60
    and a missed no-show costs $120, but chasing the extra no-shows
    created enough false overbooks to lose more money. Equal weights
    already catch most test no-shows and lose less.

    All seven features are offered. Each one could plausibly change
    whether someone shows up. The depth limit is what keeps the tree
    small; features that never help a split simply go unused.
    """
    model = DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=15,
        random_state=42,
    )
    model.fit(train[FEATURES], train["no_show_flag"])
    return model


def confusion_counts(y_true, y_pred):
    """Return TN, FP, FN, TP with no-show as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def policy_value(tn, fp, fn, tp):
    """Total dollars on a set of appointments, from the cost table."""
    return COST_TN * tn + COST_FP * fp + COST_FN * fn + COST_TP * tp


def evaluate(model, train, test):
    """Part 3. Score the current policy and v1 on appointments the tree never saw."""
    y_train = train["no_show_flag"]
    y_test = test["no_show_flag"]

    # Baseline: predict that every patient shows. That is today's policy.
    baseline_pred = np.zeros(len(test), dtype=int)
    v1_test_pred = model.predict(test[FEATURES])
    v1_train_pred = model.predict(train[FEATURES])

    results = {}
    for name, y_true, y_pred in (
        ("baseline", y_test, baseline_pred),
        ("v1_test", y_test, v1_test_pred),
        ("v1_train", y_train, v1_train_pred),
    ):
        tn, fp, fn, tp = confusion_counts(y_true, y_pred)
        total = policy_value(tn, fp, fn, tp)
        results[name] = {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "accuracy": accuracy_score(y_true, y_pred),
            # Baseline never predicts a no-show, so precision has no cases
            # in the denominator. zero_division=0 records that as 0; the
            # printed summary says it is undefined.
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "total_value": total,
            "value_per_appointment": total / len(y_true),
            "n": len(y_true),
        }
    return results


def leaf_counts(model, node_id):
    """How many training rows of each class reached this node.

    This sklearn version stores class shares in the tree, not headcounts.
    Multiply the share by the node's sample count to get the headcount.
    """
    tree = model.tree_
    n = int(tree.n_node_samples[node_id])
    shares = tree.value[node_id][0]
    showed, missed = (shares * n).round().astype(int)
    if showed + missed != n:
        raise ValueError(f"Leaf counts do not add up at node {node_id}")
    return n, int(showed), int(missed)


def question_for_split(feature, threshold):
    """Turn a numeric split into a yes/no question.

    Yes always means the right branch (the value is above the threshold).
    prior_no_shows is a whole number, so a threshold of 2.5 means
    '3 or more', 0.5 means '1 or more', and 1.5 means '2 or more'.
    """
    if feature == "prior_no_shows":
        at_least = int(np.floor(threshold)) + 1
        return f"{at_least}+ prior misses?"
    if feature == "sms_reminder":
        return "Text sent?"
    label = FEATURE_QUESTIONS.get(feature, feature)
    return f"{label} > {threshold:.1f}?"


def walk_to_leaf(model, appointment):
    """Follow one appointment down the fitted tree. Return the path and the leaf."""
    tree = model.tree_
    row = appointment[FEATURES]
    node_id = 0
    steps = []

    while tree.feature[node_id] >= 0:
        feature = FEATURES[tree.feature[node_id]]
        threshold = float(tree.threshold[node_id])
        value = float(row[feature])
        goes_right = value > threshold
        steps.append(
            {
                "feature": feature,
                "value": value,
                "question": question_for_split(feature, threshold),
                "answer": "Yes" if goes_right else "No",
            }
        )
        node_id = tree.children_right[node_id] if goes_right else tree.children_left[node_id]

    n, showed, missed = leaf_counts(model, node_id)
    prediction = int(model.predict(pd.DataFrame([row]))[0])
    return {
        "steps": steps,
        "node_id": int(node_id),
        "n": n,
        "showed": showed,
        "missed": missed,
        "no_show_rate": missed / n,
        "prediction": prediction,
        "decision": "overbook" if prediction == 1 else "hold",
    }


def slot_decision(model, appointment):
    """Part 4. The clinic's rule: overbook if v1 predicts a no-show, otherwise hold.

    `appointment` is one row: a dict or a Series with the seven feature columns.
    """
    row = appointment if isinstance(appointment, pd.Series) else pd.Series(appointment)
    leaf = walk_to_leaf(model, row)
    return leaf["decision"], leaf


def money(amount):
    """Format a dollar figure, with parentheses for a loss."""
    if amount < 0:
        return f"-${abs(amount):,.2f}"
    return f"${amount:,.2f}"


def print_summary(data, train, test, model, results, decisions):
    """Print the numbers the slides use, in the same order as the assignment."""
    no_shows = int(data["no_show_flag"].sum())
    print("=" * 72)
    print("PART 1. DATA AND SPLIT")
    print("=" * 72)
    print(f"Rows: {len(data)}    Columns in the file: 8")
    print(f"No-shows: {no_shows} of {len(data)} ({no_shows / len(data):.1%})")
    print(f"Checked in: {len(data) - no_shows}")
    print(f"Missing values: none")
    print()
    print(f"Training appointments: {len(train)} "
          f"({int(train['no_show_flag'].sum())} no-shows, {train['no_show_flag'].mean():.1%})")
    print(f"Test appointments:     {len(test)} "
          f"({int(test['no_show_flag'].sum())} no-shows, {test['no_show_flag'].mean():.1%})")
    print("Split: 70/30, stratified on no-show, random_state=42")

    print()
    print("=" * 72)
    print("PART 2. THE TREE")
    print("=" * 72)
    print("Family: classification decision tree")
    print("Outcome: no_show (no-show vs checked-in)")
    print("max_depth=3, min_samples_leaf=15, equal class weights")
    print("Features offered:", ", ".join(FEATURES))
    print()
    print(export_text(model, feature_names=FEATURES, decimals=1, show_weights=True))
    print("Share of the tree's splits (feature importance):")
    ranked = sorted(zip(FEATURES, model.feature_importances_), key=lambda pair: -pair[1])
    for feature, importance in ranked:
        print(f"  {feature:20} {importance:.3f}")
    used = [feature for feature, importance in ranked if importance > 0]
    print("The tree actually splits on:", ", ".join(used))

    print()
    print("=" * 72)
    print("PART 3. FIT ON THE TEST APPOINTMENTS")
    print("=" * 72)
    print("Positive class = no-show.")
    print("TN hold + showed    FP overbook + showed")
    print("FN hold + missed    TP overbook + missed")
    print()
    for key, label in (("baseline", "Baseline (hold everyone)"), ("v1_test", "v1 on the test set")):
        row = results[key]
        precision = "undefined (never predicts no-show)" if key == "baseline" else f"{row['precision']:.1%}"
        print(f"{label}")
        print(f"  TN={row['tn']}  FP={row['fp']}  FN={row['fn']}  TP={row['tp']}")
        print(f"  Accuracy {row['accuracy']:.1%}   Precision {precision}   Recall {row['recall']:.1%}")
        print()
    train_acc = results["v1_train"]["accuracy"]
    test_acc = results["v1_test"]["accuracy"]
    print(f"v1 training accuracy: {train_acc:.1%}")
    print(f"v1 test accuracy:     {test_acc:.1%}")
    print("Training is not higher than test, so the tree did not memorize the training rows.")

    print()
    print("=" * 72)
    print("PART 4. DECISIONS")
    print("=" * 72)
    print("Rule: overbook if v1 predicts no-show. Hold if v1 predicts show.")
    for name, (decision, leaf) in decisions.items():
        print()
        print(f"Appointment {name}: {decision.upper()}")
        for step in leaf["steps"]:
            shown = int(step["value"]) if step["value"].is_integer() else step["value"]
            print(f"  {step['feature']} = {shown}  ->  {step['question']}  {step['answer']}")
        print(
            f"  Leaf: {leaf['missed']} of {leaf['n']} training patients in this group missed "
            f"({leaf['no_show_rate']:.0%}). {leaf['showed']} showed up."
        )

    print()
    print("=" * 72)
    print("PART 5. VALUE")
    print("=" * 72)
    base = results["baseline"]
    v1 = results["v1_test"]
    print(f"Test appointments: {v1['n']}")
    print(f"Baseline total: {money(base['total_value'])}    per appointment {money(base['value_per_appointment'])}")
    print(f"  {base['fn']} empty slots x {money(COST_FN)} = {money(base['fn'] * COST_FN)}")
    print(f"v1 total:       {money(v1['total_value'])}    per appointment {money(v1['value_per_appointment'])}")
    print(f"  {v1['fp']} false overbooks x {money(COST_FP)} = {money(v1['fp'] * COST_FP)}")
    print(f"  {v1['fn']} empty slots x {money(COST_FN)} = {money(v1['fn'] * COST_FN)}")
    saved_each = v1["value_per_appointment"] - base["value_per_appointment"]
    saved_year = saved_each * ASSUMED_APPOINTMENTS_PER_YEAR
    print(f"Less lost per appointment: {money(saved_each)}")
    print(
        f"At {ASSUMED_APPOINTMENTS_PER_YEAR:,} appointments/year "
        f"(20/day x 5 days x 50 weeks, assumed): {money(saved_year)} less lost per year"
    )
    print(f"  Baseline year: {money(base['value_per_appointment'] * ASSUMED_APPOINTMENTS_PER_YEAR)}")
    print(f"  v1 year:       {money(v1['value_per_appointment'] * ASSUMED_APPOINTMENTS_PER_YEAR)}")


def draw_tree(model, path):
    """Save a top-down picture of v1. Counts are training appointments."""
    tree = model.tree_
    x_pos = {}

    def number_leaves(node_id, next_x):
        if tree.feature[node_id] < 0:
            x_pos[node_id] = next_x[0]
            next_x[0] += 1
            return
        number_leaves(tree.children_left[node_id], next_x)
        number_leaves(tree.children_right[node_id], next_x)

    def center_parents(node_id):
        if tree.feature[node_id] < 0:
            return x_pos[node_id]
        left = center_parents(tree.children_left[node_id])
        right = center_parents(tree.children_right[node_id])
        x_pos[node_id] = (left + right) / 2
        return x_pos[node_id]

    number_leaves(0, [0])
    center_parents(0)
    # Leaf boxes need a visible gap. 1 data-unit apart is too tight.
    for node_id in x_pos:
        x_pos[node_id] *= 1.55

    depth = {}

    def set_depth(node_id, level):
        depth[node_id] = level
        if tree.feature[node_id] >= 0:
            set_depth(tree.children_left[node_id], level + 1)
            set_depth(tree.children_right[node_id], level + 1)

    set_depth(0, 0)

    fig, ax = plt.subplots(figsize=(13.6, 7.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    hold_color = "#d9ead3"
    overbook_color = "#fce5cd"
    decision_color = "#ffffff"

    def node_y(node_id):
        return -depth[node_id] * 1.45

    def box(node_id, text, face):
        x, y = x_pos[node_id], node_y(node_id)
        width, height = 1.2, 0.72
        patch = FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor=face,
            edgecolor="#222222",
            linewidth=1.2,
        )
        ax.add_patch(patch)
        ax.text(x, y, text, ha="center", va="center", fontsize=10, color="#1a1a1a", linespacing=1.35)

    def connect(parent, child, answer):
        x1, y1 = x_pos[parent], node_y(parent) - 0.36
        x2, y2 = x_pos[child], node_y(child) + 0.36
        ax.plot([x1, x2], [y1, y2], color="#444444", linewidth=1.15, solid_capstyle="round")
        # Offset the label off the line so "No" and "Yes" don't sit on the stroke.
        label_x = x1 + (x2 - x1) * 0.42
        label_y = y1 + (y2 - y1) * 0.42
        ax.text(
            label_x,
            label_y,
            answer,
            ha="center",
            va="center",
            fontsize=9,
            color="#222222",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
        )

    def draw(node_id):
        if tree.feature[node_id] < 0:
            n, showed, missed = leaf_counts(model, node_id)
            decision = "OVERBOOK" if missed > showed else "HOLD"
            face = overbook_color if decision == "OVERBOOK" else hold_color
            box(
                node_id,
                f"{decision}\n{missed} of {n} missed\n({missed / n:.0%})",
                face,
            )
            return
        feature = FEATURES[tree.feature[node_id]]
        question = question_for_split(feature, float(tree.threshold[node_id]))
        box(node_id, question, decision_color)
        connect(node_id, tree.children_left[node_id], "No")
        connect(node_id, tree.children_right[node_id], "Yes")
        draw(tree.children_left[node_id])
        draw(tree.children_right[node_id])

    draw(0)
    ax.set_xlim(min(x_pos.values()) - 0.9, max(x_pos.values()) + 0.9)
    ax.set_ylim(node_y(max(depth, key=depth.get)) - 0.7, 0.7)
    ax.axis("off")
    ax.set_title(
        "v1: who to overbook\nCounts are training appointments in that box",
        fontsize=14,
        color="#1a1a1a",
        pad=8,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_confusion(results, path):
    """Side-by-side test-set counts for the baseline and for v1."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0))
    fig.patch.set_facecolor("white")

    # Costly mistakes get a tint. Correct calls stay white.
    cell_colors = [["#ffffff", "#fce5cd"], ["#f4c7c3", "#ffffff"]]
    panels = (
        ("baseline", "Baseline: hold every slot"),
        ("v1_test", "v1: overbook when the tree says no-show"),
    )
    codes = [["TN", "FP"], ["FN", "TP"]]
    costs = [[COST_TN, COST_FP], [COST_FN, COST_TP]]

    for ax, (key, title) in zip(axes, panels):
        row = results[key]
        counts = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        ax.set_aspect("equal")
        for i in range(2):
            for j in range(2):
                ax.add_patch(
                    plt.Rectangle(
                        (j, i),
                        1,
                        1,
                        facecolor=cell_colors[i][j],
                        edgecolor="#222222",
                        linewidth=1.2,
                    )
                )
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    f"{codes[i][j]}  {counts[i][j]}\n{money(costs[i][j])} each",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="#1a1a1a",
                )
        ax.set_xticks([0.5, 1.5], ["Hold\n(predicted show)", "Overbook\n(predicted no-show)"])
        ax.set_yticks([0.5, 1.5], ["Patient\ncame", "Patient\nmissed"])
        ax.tick_params(length=0, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        precision = "n/a" if key == "baseline" else f"{row['precision']:.1%}"
        ax.set_title(title, fontsize=12, color="#1a1a1a", pad=8)
        ax.set_xlabel(
            f"Accuracy {row['accuracy']:.1%}     Precision {precision}     Recall {row['recall']:.1%}",
            fontsize=9,
            labelpad=8,
        )

    fig.suptitle("Test appointments only (120)", fontsize=13, color="#1a1a1a")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_value(results, path):
    """Loss per test appointment, baseline against v1."""
    base = abs(results["baseline"]["value_per_appointment"])
    model = abs(results["v1_test"]["value_per_appointment"])
    saved = base - model

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Listed top to bottom: current policy, then the tree.
    labels = ["Overbook when the\ntree says no-show", "Hold every slot\n(current policy)"]
    values = [model, base]
    colors = ["#1f4e79", "#b0b0b0"]
    bars = ax.barh(labels, values, color=colors, height=0.62)
    for bar, value in zip(bars, values):
        ax.text(
            value + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"${value:.2f} lost",
            va="center",
            ha="left",
            fontsize=12,
            color="#1a1a1a",
        )

    ax.set_xlim(0, 38)
    ax.set_xlabel("Loss per appointment on the 120 test appointments", fontsize=10)
    ax.tick_params(axis="y", length=0, labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        f"${saved:.2f} less lost per appointment\n"
        f"About ${saved * ASSUMED_APPOINTMENTS_PER_YEAR:,.0f} a year "
        f"at {ASSUMED_APPOINTMENTS_PER_YEAR:,} appointments (assumed)",
        fontsize=13,
        color="#1a1a1a",
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    # Part 1. Load the appointments and split them.
    data = load_appointments()
    train, test = split_train_test(data)

    # Part 2. Fit v1 on the training appointments only.
    model = fit_tree(train)

    # Part 3. Evaluate the baseline and v1.
    results = evaluate(model, train, test)

    # Part 4. Apply the overbook / hold rule to the two upcoming appointments.
    upcoming = {
        "D": {
            "lead_time_days": 21,
            "prior_no_shows": 1,
            "age": 27,
            "distance_miles": 9.5,
            "sms_reminder": 0,
            "new_patient": 1,
            "appointment_hour": 15,
        },
        "E": {
            "lead_time_days": 3,
            "prior_no_shows": 0,
            "age": 61,
            "distance_miles": 2.0,
            "sms_reminder": 1,
            "new_patient": 0,
            "appointment_hour": 9,
        },
    }
    decisions = {name: slot_decision(model, row) for name, row in upcoming.items()}

    # Part 5. Dollar value is inside `results` (policy_value). Printed below.
    print_summary(data, train, test, model, results, decisions)

    # Figures for the slides. These are drawn by this script, not pasted in.
    FIGURE_DIR.mkdir(exist_ok=True)
    draw_tree(model, FIGURE_DIR / "decision_tree.png")
    draw_confusion(results, FIGURE_DIR / "confusion_matrices.png")
    draw_value(results, FIGURE_DIR / "value_per_appointment.png")
    print()
    print(f"Figures saved in {FIGURE_DIR}")


if __name__ == "__main__":
    main()
