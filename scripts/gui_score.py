import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
from pathlib import Path
from joblib import load
from credit_risk.model import CreditRiskModel
from credit_risk.scorecard import ProbabilityToScore

# ---------------- Configuration ----------------
MODEL_PATH = Path("models/logreg.pkl")
WOE_PATH = Path("models/logreg.woe.pkl")

# Expected columns (from your training data)
FEATURE_COLUMNS = [
    "age",
    "income",
    "loan_amount",
    "term_months",
    "dti",
    "employment_length",
    "region",
]

EMP_LENGTH_CHOICES = ["<1y", "1-3y", "3-5y", "5-10y", "10y+"]
REGION_CHOICES = ["N", "S", "E", "W"]

# Score parameters
PDO = 20.0
BASE_SCORE = 600.0
BASE_ODDS = 50.0


# ---------------- Load model + WOE ----------------
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
    if not WOE_PATH.exists():
        raise FileNotFoundError(f"WOE transformer not found at: {WOE_PATH}")
    model = CreditRiskModel.load(str(MODEL_PATH))
    woe = load(str(WOE_PATH))
    return model, woe


# ---------------- Prediction ----------------
def predict_pd_and_score(inputs: dict, model: CreditRiskModel, woe) -> tuple:
    """inputs: dict of field -> value; returns (pd, score)"""
    row = {c: None for c in FEATURE_COLUMNS}
    row.update(inputs)
    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    # Auto-compute DTI if blank
    if pd.isna(df.loc[0, "dti"]) or df.loc[0, "dti"] == "":
        try:
            inc = float(df.loc[0, "income"])
            loan = float(df.loc[0, "loan_amount"])
            dti = loan / (inc / 12.0) if inc > 0 else 0.0
            df.loc[0, "dti"] = max(0.0, min(dti, 5.0))
        except Exception:
            df.loc[0, "dti"] = 0.0

    X = woe.transform(df).fillna(0.0)
    pd_hat = float(model.predict_proba(X)[0])

    scorer = ProbabilityToScore(pdo=PDO, base_odds=BASE_ODDS, base_score=BASE_SCORE)
    score = float(scorer(pd.Series([pd_hat]))[0])

    return pd_hat, score


# ---------------- GUI ----------------
class CreditScoringApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Credit Score Prediction")
        self.root.geometry("380x400")

        try:
            self.model, self.woe = load_artifacts()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model artifacts:\n{e}")
            self.root.destroy()
            return

        frm = ttk.Frame(root, padding=16)
        frm.grid(row=0, column=0, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        # Input fields
        self.age_var = tk.StringVar()
        self.income_var = tk.StringVar()
        self.loan_var = tk.StringVar()
        self.term_var = tk.StringVar()
        self.dti_var = tk.StringVar()
        self.emp_len_var = tk.StringVar(value=EMP_LENGTH_CHOICES[2])
        self.region_var = tk.StringVar(value=REGION_CHOICES[0])

        row = 0
        self._add_labeled_entry(frm, "Age (years):", self.age_var, row); row += 1
        self._add_labeled_entry(frm, "Annual Income (£):", self.income_var, row); row += 1
        self._add_labeled_entry(frm, "Loan Amount (£):", self.loan_var, row); row += 1
        self._add_labeled_entry(frm, "Term (months):", self.term_var, row); row += 1
        self._add_labeled_entry(frm, "DTI (optional):", self.dti_var, row, placeholder="auto-calc if blank"); row += 1

        ttk.Label(frm, text="Employment Length:").grid(row=row, column=0, sticky="w", pady=4)
        emp_combo = ttk.Combobox(frm, textvariable=self.emp_len_var, values=EMP_LENGTH_CHOICES, state="readonly", width=18)
        emp_combo.grid(row=row, column=1, sticky="ew", pady=4); row += 1

        ttk.Label(frm, text="Region:").grid(row=row, column=0, sticky="w", pady=4)
        reg_combo = ttk.Combobox(frm, textvariable=self.region_var, values=REGION_CHOICES, state="readonly", width=18)
        reg_combo.grid(row=row, column=1, sticky="ew", pady=4); row += 1

        ttk.Button(frm, text="Predict", command=self.on_predict).grid(row=row, column=0, columnspan=2, sticky="ew", pady=(12, 4)); row += 1

        # Output label only (no popup)
        self.result_lbl = ttk.Label(frm, text="", font=("Segoe UI", 10, "bold"), foreground="#004080")
        self.result_lbl.grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 0)); row += 1

        frm.columnconfigure(1, weight=1)

    def _add_labeled_entry(self, parent, label, var, row, placeholder=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        entry = ttk.Entry(parent, textvariable=var)
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        if placeholder:
            entry.insert(0, "")
            entry.configure(foreground="#606060")
            def on_focus_in(e, ent=entry):
                ent.configure(foreground="#000000")
            entry.bind("<FocusIn>", on_focus_in)

    def on_predict(self):
        try:
            inputs = {
                "age": int(self.age_var.get()),
                "income": float(self.income_var.get()),
                "loan_amount": float(self.loan_var.get()),
                "term_months": int(self.term_var.get()),
                "dti": float(self.dti_var.get()) if self.dti_var.get().strip() != "" else None,
                "employment_length": self.emp_len_var.get(),
                "region": self.region_var.get(),
            }
            pd_hat, score = predict_pd_and_score(inputs, self.model, self.woe)
            self.result_lbl.config(
                text=f"Predicted PD: {pd_hat:.4f}     |     Credit Score: {score:.1f}"
            )
        except ValueError as ve:
            messagebox.showerror("Input error", f"Please check your inputs:\n{ve}")
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{e}")


def main():
    root = tk.Tk()
    CreditScoringApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
