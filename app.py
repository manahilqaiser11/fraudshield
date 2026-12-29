import os
from datetime import datetime

import pandas as pd
import streamlit as st

import analysis as an

st.set_page_config(page_title="FraudShield", layout="wide")
HISTORY = "history.csv"

st.markdown("""
<style>
.block-container {max-width: 1240px; padding-top: 3.2rem;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #D5DFDC; border-radius: 10px; padding: 14px 18px;}
.result {padding: 20px 24px; border-radius: 10px;}
.result h3 {margin: 0; padding: 0; font-size: 1.5rem; color: inherit;}
.result p {margin: 4px 0 0;}
.fraud {background: #FDECEA; color: #A61B12;}
.normal {background: #E0F1EE; color: #0B5C55;}
.track {position: relative; height: 14px; background: #fff; border-radius: 7px; margin: 16px 0 6px;}
.fill {height: 100%; border-radius: 7px; background: currentColor;}
.mark {position: absolute; top: -5px; width: 3px; height: 24px; background: #14211F;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading transactions...")
def load_transactions(full):          # reloads when creditcard.csv is added
    return an.load_transactions()


@st.cache_data(show_spinner="Reading your file...")
def read_file(file):
    return an.read_file(file)


@st.cache_data(show_spinner="Looking for unusual rows...")
def find_unusual(numbers, share):
    return an.find_unusual(numbers, share)


def load_history():
    return pd.read_csv(HISTORY) if os.path.exists(HISTORY) else pd.DataFrame()


def save_history(action, item, result):
    row = pd.DataFrame([{"When": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                         "Action": action, "Item": item, "Result": result}])
    pd.concat([row, load_history()]).to_csv(HISTORY, index=False)


percent_bar = st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)

# ---------- Sidebar ----------
with st.sidebar:
    st.title("FraudShield")
    page = st.radio("Page", ["Review queue", "Analyse a file", "Model results", "History", "About"],
                    label_visibility="collapsed")
    st.divider()
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05)
    st.write("Lower it to catch more fraud. Raise it to get fewer false alarms.")


# ---------- Page 1: review queue ----------
if page == "Review queue":
    data = load_transactions(os.path.exists("creditcard.csv"))
    flagged = data["Probability"] >= threshold
    fraud = data["Class"] == 1

    st.header("Review queue")
    st.write(f"{len(data):,} transactions from the test set. The model did not see them during training.")
    a, b, c, d = st.columns(4)
    a.metric("Transactions", f"{len(data):,}")
    b.metric("Flagged", f"{flagged.sum():,}")
    c.metric("Fraud caught", f"{(flagged & fraud).sum()} of {fraud.sum()}")
    d.metric("False alarms", f"{(flagged & ~fraud).sum():,}")

    show = st.segmented_control("Show", ["All", "Flagged", "Missed fraud", "False alarms"], default="All") or "All"
    rows = {"All": data, "Flagged": data[flagged], "Missed fraud": data[~flagged & fraud],
            "False alarms": data[flagged & ~fraud]}[show].sort_values("Probability", ascending=False)

    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        st.write("Click the box at the start of a row to open it.")
        table = rows[["Probability", "Amount"]].rename_axis("Transaction").reset_index()
        pick = st.dataframe(table, hide_index=True, height=460, on_select="rerun",
                            selection_mode="single-row", key=f"queue-{show}-{threshold}",
                            column_config={"Probability": percent_bar,
                                           "Amount": st.column_config.NumberColumn(format="%.2f")})
    with right:
        if rows.empty:
            st.info("There are no transactions in this list.")
        else:
            chosen = pick.selection.rows
            number = int(table["Transaction"].iloc[chosen[0] if chosen else 0])
            row = data.loc[number]
            p, is_flagged = row["Probability"], row["Probability"] >= threshold
            actual = "Fraud" if row["Class"] == 1 else "Normal"
            st.markdown(f"""
            <div class="result {'fraud' if is_flagged else 'normal'}">
              <h3>{'Flagged as fraud' if is_flagged else 'Looks normal'}</h3>
              <p>Transaction #{number}, fraud probability {p:.0%}</p>
              <div class="track"><div class="fill" style="width:{p:.0%}"></div>
              <div class="mark" style="left:{threshold:.0%}"></div></div>
              <p>The black line is the threshold ({threshold:.0%}).</p>
            </div>""", unsafe_allow_html=True)
            st.write("")
            x, y = st.columns(2)
            x.metric("Amount", f"{row['Amount']:,.2f}")
            y.metric("Actual label", actual)

            st.write("**Analyst decision**")
            x, y = st.columns(2)
            if x.button("Confirm fraud", width="stretch"):
                save_history("Reviewed", f"Transaction #{number}", "Confirmed fraud")
                st.toast("Saved to history")
            if y.button("Mark as normal", width="stretch"):
                save_history("Reviewed", f"Transaction #{number}", "Marked as normal")
                st.toast("Saved to history")
            with st.expander("Show all 30 feature values"):
                st.dataframe(row[an.FEATURES].astype(float).rename("Value"))


# ---------- Page 2: analyse any file ----------
elif page == "Analyse a file":
    st.header("Analyse a file")
    st.write("Upload any CSV or Excel file of transactions. The app checks its columns and picks the right method.")
    file = st.file_uploader("Your file", type=["csv", "xlsx"], label_visibility="collapsed")
    raw = None
    if file is None:
        with st.container(border=True):
            st.write("**File has Time, V1 to V28 and Amount:** our trained Random Forest predicts fraud.")
            st.write("**Any other file:** the app finds the most unusual rows, using columns such as amount, "
                     "time, city or type.")
    else:
        try:
            raw = read_file(file)
        except Exception:
            st.error("This file could not be read. Save it as CSV or .xlsx and try again.")
        if raw is not None and len(raw) < 1:
            st.error("This file has no rows.")
            raw = None

    if raw is not None:
        known = an.match_format(raw)
        result = None

        if known is not None and len(known):
            method = "Random Forest"
            st.success("This file matches our dataset format, so the trained Random Forest is used.")
            if len(known) < len(raw):
                st.warning(f"{len(raw) - len(known)} rows with missing values were skipped.")
            result = known.copy()
            result.insert(0, "Fraud probability", an.predict(known))
            is_flagged = result["Fraud probability"] >= threshold
            columns = [c for c in ["Fraud probability", "Amount", "Time", "Class"] if c in result]
            score, label = "Fraud probability", "Class" if "Class" in result else None
        else:
            method = "Unusual rows"
            numbers = an.to_numbers(raw)
            if len(raw) < 20 or numbers.empty:
                st.error("This file needs at least 20 rows and one useful column, such as an amount, "
                         "a time or a category.")
            else:
                st.info("This file does not have V1 to V28, so the trained model cannot be used. The app looks for "
                        "unusual rows instead. Unusual does not always mean fraud, so a person should check them.")
                x, y = st.columns([2, 1])
                use = x.multiselect("Columns to use", list(numbers.columns), default=list(numbers.columns))
                share = y.slider("Rows to flag (%)", 1, 20, 5) / 100
                if use:
                    points, is_flagged, reason = find_unusual(numbers[use], share)
                    result = raw.copy()
                    score, label = "Unusual score", an.find_label(raw)
                    result.insert(0, score, points)
                    result.insert(1, "Stands out in", reason)
                    columns = list(result.columns)

        if result is not None:
            flags = result[is_flagged].sort_values(score, ascending=False)
            cols = st.columns(4)
            cols[0].metric("Rows checked", f"{len(result):,}")
            cols[1].metric("Flagged", f"{len(flags):,}")
            if label:
                cols[2].metric("Real fraud flagged", f"{(flags[label] == 1).sum()} of {(result[label] == 1).sum()}")
                cols[3].metric("Normal rows flagged", f"{(flags[label] == 0).sum():,}")

            st.subheader("Flagged rows")
            st.dataframe(flags[columns].head(1000).rename_axis("Row"), column_config={score: percent_bar})
            if len(flags) > 1000:
                st.caption("The first 1,000 are shown. The download has all of them.")
            st.download_button("Download flagged rows", flags.to_csv(index=False), "flagged_rows.csv")

            if st.session_state.get("last_file") != file.file_id:     # save each upload once
                st.session_state["last_file"] = file.file_id
                save_history("File analysed", file.name, f"{method}: {len(flags):,} of {len(result):,} rows flagged")


# ---------- Page 3: model results ----------
elif page == "Model results":
    st.header("Model results")
    st.write("Tested on 56,962 transactions, of which 98 are fraud, at a threshold of 0.50.")
    st.dataframe(pd.read_csv("model_comparison.csv").style.format(precision=3), hide_index=True)
    st.write("**Random Forest is the better model.** It caught 72 of 98 frauds with only 3 false alarms. "
             "Logistic Regression caught 90, but raised 1,386 false alarms.")
    st.image("assets/confusion_matrices.png", caption="Confusion matrices")
    x, y = st.columns(2)
    x.image("assets/pr_curves.png", caption="Precision-recall curves")
    y.image("assets/feature_importance.png", caption="Most important features (Random Forest)")
    y.image("assets/class_distribution.png", caption="Class distribution")


# ---------- Page 4: history ----------
elif page == "History":
    st.header("History")
    st.write("Every analysed file and every analyst decision is saved here, newest first.")
    history = load_history()
    if history.empty:
        st.info("Nothing here yet. Analyse a file, or make a decision in the review queue.")
    else:
        st.dataframe(history, hide_index=True)
        if st.button("Clear history"):
            os.remove(HISTORY)
            st.rerun()


# ---------- Page 5: about ----------
else:
    st.header("About")
    x, y = st.columns(2, gap="medium")
    with x.container(border=True):
        st.subheader("How the model was built")
        st.markdown("""
1. **Data:** ULB Credit Card Fraud dataset, 284,807 transactions, 492 fraud (0.17%).
2. **Split:** stratified 80/20, so both sets keep the same fraud ratio.
3. **Scaling:** Time and Amount, fitted on the training data only.
4. **Class imbalance:** balanced class weights.
5. **Models:** Logistic Regression (baseline) and Random Forest.
6. **Evaluation:** precision, recall, F1-score, PR-AUC, confusion matrix.
""")
    with y.container(border=True):
        st.subheader("Limitations")
        st.markdown("""
- V1 to V28 are anonymised, so their real meaning is not known.
- The data covers two days in 2013 from European cardholders.
- The Random Forest only works on files with the same columns as this dataset.
- For other files, the app finds unusual rows (Isolation Forest). It has not learned fraud from those files.
""")
    st.write("**Team:** Manahil Qaiser, Zainab Aamir and Laiba Imran. **Supervisor:** Dr. Aamer Nadeem. "
             "Capital University of Science and Technology.")
