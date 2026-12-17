"""Evidence pack (2026-12-17): RescuerID-grouped CV + care-days sensitivity
+ photo-signal gap stats for Furever Fund Match.

Grouped CV: same chosen ensemble/features as train_urgency_v2.py
(50/50 L2 logistic IRLS + pure-numpy GBM 150 depth-2 trees; breed/colour
target encoding fitted on training fold only), but folds are grouped by
RescuerID so no rescuer appears in both train and validation. This estimates
generalisation to unseen rescuers — the demo reality (test RescuerIDs are
100% unseen in train). Compare against random-split stratified CV AUC 0.6992
(results-v2-2026-12-16.json). A drop, if any, is reported plainly.

Care-days: official data has NO donation/care-cost fields. RM2/3/5 per day
are illustrative assumptions only; the table is arithmetic, not evidence.

Photo gap: we have PhotoAmt (count) only. Photo content / Pawpularity
cannot be joined (different PetIDs — overlap checked below).
"""
import json
import time

import numpy as np
import pandas as pd

from train_urgency_v2 import (GBM, features_v1, fit_logistic_irls,
                              interactions, lexicon, metrics,
                              predict_logistic, target_encode)

BASE = "/home/hatch/workspace/goals/kaggle-ai-fur-good-competition/hidden_files/data"
OUT = ("/home/hatch/workspace/goals/kaggle-ai-fur-good-competition/"
       "hidden_files/model/evidence-pack-2026-12-17.json")
SEED = 42


def grouped_folds(groups, y, n_splits=5, seed=SEED):
    """Deterministic greedy GroupKFold: largest groups first (seeded shuffle
    for ties), each group to the fold with fewest rows so far, tie-broken by
    positive count. No group spans folds."""
    rng = np.random.default_rng(seed)
    g = pd.Series(groups)
    sizes = g.value_counts()
    order = list(sizes.index)
    rng.shuffle(order)
    order.sort(key=lambda k: -sizes[k])  # stable: shuffle breaks size ties
    fold_rows = [0] * n_splits
    fold_pos = [0.0] * n_splits
    pos_by_group = pd.Series(y).groupby(g.to_numpy()).sum()
    assign = {}
    for k in order:
        f = min(range(n_splits), key=lambda i: (fold_rows[i], fold_pos[i]))
        assign[k] = f
        fold_rows[f] += int(sizes[k])
        fold_pos[f] += float(pos_by_group[k])
    fold_id = g.map(assign).to_numpy()
    return [np.where(fold_id == i)[0] for i in range(n_splits)]


def main():
    t0 = time.time()
    train = pd.read_csv(f"{BASE}/adoption/train.csv")
    test = pd.read_csv(f"{BASE}/adoption/test.csv")
    y = (train["AdoptionSpeed"] >= 3).astype(float).to_numpy()

    X1 = features_v1(train).to_numpy(float)
    XI = interactions(train).to_numpy(float)
    XL = lexicon(train).to_numpy(float)

    def combo(tri, evi):
        b1, b1c = target_encode(train["Breed1"].to_numpy()[tri], y[tri],
                                train["Breed1"].to_numpy()[evi], 50)
        b2, _ = target_encode(train["Breed2"].to_numpy()[tri], y[tri],
                              train["Breed2"].to_numpy()[evi], 50)
        c1, _ = target_encode(train["Color1"].to_numpy()[tri], y[tri],
                              train["Color1"].to_numpy()[evi], 20)
        return np.hstack([X1[evi], np.column_stack([b1, b2, b1c]),
                          XI[evi], XL[evi], c1.reshape(-1, 1)])

    # ---- 1. RescuerID-grouped CV, chosen ensemble
    folds = grouped_folds(train["RescuerID"].to_numpy(), y)
    # sanity: no rescuer in two folds
    seen = set()
    for f in folds:
        ids = set(train["RescuerID"].to_numpy()[f])
        assert not (seen & ids), "rescuer leakage across folds"
        seen |= ids
    oof_logi, oof_gbm = np.zeros(len(y)), np.zeros(len(y))
    fold_info = []
    for i, f in enumerate(folds):
        mask = np.ones(len(y), bool)
        mask[f] = False
        tri = np.where(mask)[0]
        Xtr, Xev = combo(tri, tri), combo(tri, f)
        oof_logi[f] = predict_logistic(
            fit_logistic_irls(Xtr, y[tri], l2=10.0), Xev)
        oof_gbm[f] = GBM(n_rounds=150, lr=0.07, lam=5.0, depth=2
                         ).fit(Xtr, y[tri]).predict(Xev)
        fold_info.append({
            "fold": i + 1, "n_val": int(len(f)),
            "n_rescuers_val": int(train["RescuerID"].to_numpy()[f].__len__()
                                  and len(set(train["RescuerID"].to_numpy()[f]))),
            "val_slow_rate": round(float(y[f].mean()), 4),
        })
        print("fold", i + 1, fold_info[-1], flush=True)
    oof = 0.5 * (oof_logi + oof_gbm)
    grouped = {
        "protocol": ("5-fold GroupKFold by RescuerID (greedy balanced, "
                     f"seed {SEED}); no rescuer in both train and validation; "
                     "same ensemble/features/TE as chosen v2 model"),
        "folds": fold_info,
        "ensemble": metrics(y, oof),
        "logistic_part": metrics(y, oof_logi),
        "gbm_part": metrics(y, oof_gbm),
        "random_split_reference": {
            "source": "results-v2-2026-12-16.json chosen_cv_oof",
            "auc": 0.6992, "pr_auc": 0.6934, "brier": 0.2197,
            "logloss": 0.6295, "top10pct_slow_rate": 0.8159,
            "top10pct_lift_vs_base": 1.641,
        },
    }
    grouped["delta_ensemble_minus_random"] = {
        k: round(grouped["ensemble"][k] - grouped["random_split_reference"][k], 4)
        for k in ("auc", "pr_auc", "brier", "logloss",
                  "top10pct_slow_rate", "top10pct_lift_vs_base")}
    dec = pd.qcut(oof, 10, labels=False)
    grouped["calibration_deciles"] = [
        {"decile": int(i + 1),
         "pred_mean": round(float(oof[dec == i].mean()), 3),
         "actual_slow_rate": round(float(y[dec == i].mean()), 3),
         "n": int((dec == i).sum())} for i in range(10)]
    print("grouped ensemble", grouped["ensemble"],
          "delta", grouped["delta_ensemble_minus_random"], flush=True)

    # ---- 2. Care-days sensitivity (illustrative assumption arithmetic)
    budgets = [30, 60, 150, 300]
    costs = [2, 3, 5]
    sensitivity = {
        "assumption": ("Illustrative only: official competition data has no "
                       "donation or care-cost fields. Care-days = budget / "
                       "assumed RM per day. Not a conversion rate, not ROI."),
        "care_days_per_month": {
            f"RM{b}": {f"RM{c}/day": round(b / c, 1) for c in costs}
            for b in budgets},
        "demo_portfolio_size_rule": ("n = clamp(round(budget/12), 3, 10) "
                                     "animals; per-animal cap 40% of budget "
                                     "(demo/index.html CAP_SHARE=0.40)"),
        "cap_effect": {
            f"RM{b}": {
                "animals_in_portfolio": int(max(3, min(10, round(b / 12)))),
                "max_per_animal_rm": round(0.40 * b, 2),
                "min_animals_forced_by_cap": 3,
                "care_days_for_capped_animal_at_rm3": round(0.40 * b / 3, 1),
            } for b in budgets},
        "per_rm100": {
            "animals_in_portfolio": int(max(3, min(10, round(100 / 12)))),
            "care_days_at_rm2": 50.0, "care_days_at_rm3": round(100 / 3, 1),
            "care_days_at_rm5": 20.0,
        },
    }

    # ---- 3. Photo-signal gap stats
    ph = train["PhotoAmt"].fillna(0)
    bands = [("0", ph == 0), ("1", ph == 1), ("2", ph == 2),
             ("3-5", ph.between(3, 5)), ("6+", ph >= 6)]
    photo_bands = []
    for label, m in bands:
        m = m.to_numpy()
        photo_bands.append({
            "photo_amt": label, "n": int(m.sum()),
            "share_of_listings": round(float(m.mean()), 4),
            "slow_rate_speed_ge3": round(float(y[m].mean()), 4),
            "never_adopted_rate_speed4": round(
                float((train["AdoptionSpeed"].to_numpy()[m] == 4).mean()), 4),
        })
    paw = pd.read_csv(f"{BASE}/pawpularity/train.csv")
    overlap_train = len(set(train["PetID"]) & set(paw["Id"]))
    overlap_test = len(set(test["PetID"]) & set(paw["Id"]))
    photo_gap = {
        "have": ("PhotoAmt count only (plus VideoAmt); photo_amt is the "
                 "2nd-largest standardised logistic coefficient (-0.381) "
                 "and no_photo +0.206 (results-v2-2026-12-16.json)"),
        "photo_amt_bands_train": photo_bands,
        "corr_photo_amt_vs_slow": round(
            float(np.corrcoef(ph.clip(0, 10), y)[0, 1]), 4),
        "missing": ("Photo content: no image pixels downloaded, no "
                    "Pawpularity score per adoption listing"),
        "pawpularity_rows": int(len(paw)),
        "petid_overlap_adoption_train_vs_pawpularity": int(overlap_train),
        "petid_overlap_adoption_test_vs_pawpularity": int(overlap_test),
        "note": ("Zero PetID overlap confirms the two starter datasets "
                 "cannot be joined row-wise; a photo-content signal would "
                 "need a separately trained lightweight image scorer "
                 "applied at listing time. No gain is claimed for it here."),
    }

    result = {
        "date": "2026-12-17",
        "n_train": int(len(y)),
        "base_rate_slow": round(float(y.mean()), 4),
        "rescuer_grouped_cv": grouped,
        "care_days_sensitivity": sensitivity,
        "photo_signal_gap": photo_gap,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: result[k] for k in
                      ("base_rate_slow", "runtime_seconds")}, indent=2))
    print("photo bands", photo_bands)
    print("overlap", overlap_train, overlap_test)


if __name__ == "__main__":
    main()
