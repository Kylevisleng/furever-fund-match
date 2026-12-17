"""Furever Fund Match urgency model v2 — strengthening pass (2026-12-16).

Target: P(AdoptionSpeed >= 3), PetFinder.my adoption train (n=14,993).
Same 5-fold stratified CV protocol and seed (42) as v1 for comparability.
Pure numpy/pandas (no sklearn/lightgbm in this environment).

v2 additions over v1, each ablated:
  - Breed1/Breed2 out-of-fold smoothed target encoding (m=50) + log breed count
  - Colour1 target encoding (m=20)
  - Interactions / age bins / nonlinearities
  - Description lexicon features (interpretable keyword groups + style cues)
  - Hashed n-gram text and top-k vocab text (ablations; leaky tokens excluded)
  - RescuerID target encoding (ablation ONLY: test RescuerIDs are 100% unseen
    and penalising animals by rescuer history is product-inappropriate)
  - Pure-numpy histogram gradient boosting (stumps / depth-2) comparison
Logistic solver: IRLS (Newton) — verified to reproduce v1 GD metrics.
Donation/care-cost side has NO official data: RM3/day is illustrative only.
Pawpularity cannot be joined (different PetIDs); not used.
"""
import collections
import hashlib
import json
import re
import time

import numpy as np
import pandas as pd

BASE = "/home/hatch/workspace/goals/kaggle-ai-fur-good-competition/hidden_files/data/adoption"
OUT = "/home/hatch/workspace/goals/kaggle-ai-fur-good-competition/hidden_files/model/results-v2-2026-12-16.json"
LEAKY_TOKENS = {"adopted", "rehomed", "reserved", "sold", "taken"}


# ---------------------------------------------------------------- features
def features_v1(df: pd.DataFrame) -> pd.DataFrame:
    """Identical to v1 train_urgency.py features()."""
    d = pd.DataFrame(index=df.index)
    d["is_dog"] = (df["Type"] == 1).astype(float)
    d["log_age"] = np.log1p(df["Age"].astype(float))
    d["age_12_36"] = df["Age"].between(12, 36).astype(float)
    d["age_senior_96p"] = (df["Age"] >= 96).astype(float)
    d["photo_amt"] = df["PhotoAmt"].fillna(0).clip(0, 10).astype(float)
    d["no_photo"] = (d["photo_amt"] == 0).astype(float)
    d["video_amt"] = df["VideoAmt"].fillna(0).astype(float)
    d["log_fee"] = np.log1p(df["Fee"].astype(float))
    d["free"] = (df["Fee"] == 0).astype(float)
    d["log_quantity"] = np.log1p(df["Quantity"].clip(1, 20).astype(float))
    d["mixed_breed"] = (df["Breed2"].fillna(0) != 0).astype(float)
    d["color_count"] = ((df[["Color1", "Color2", "Color3"]] != 0).sum(axis=1)).astype(float)
    desc = df["Description"].fillna("")
    d["desc_words"] = np.log1p(desc.str.split().str.len().fillna(0).clip(0, 500).astype(float))
    d["has_name"] = (~df["Name"].fillna("").isin(["", "No Name Yet"])).astype(float)
    for col in ["Gender", "MaturitySize", "FurLength", "Vaccinated",
                "Dewormed", "Sterilized", "Health"]:
        for v in sorted(df[col].dropna().unique()):
            if v == 0:
                continue
            d[f"{col}={int(v)}"] = (df[col] == v).astype(float)
    top_states = df["State"].value_counts().head(6).index
    for s in top_states:
        d[f"State={int(s)}"] = (df["State"] == s).astype(float)
    return d


def interactions(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=df.index)
    la = np.log1p(df["Age"].astype(float))
    dog = (df["Type"] == 1).astype(float)
    ph = df["PhotoAmt"].fillna(0).clip(0, 10).astype(float)
    d["la_x_dog"] = la * dog
    d["la2"] = la ** 2
    for lo, hi in [(0, 2), (3, 5), (6, 11), (12, 23), (24, 59), (60, 10 ** 9)]:
        b = df["Age"].between(lo, hi).astype(float)
        d[f"agebin{lo}_{hi}"] = b
        d[f"agebin{lo}_{hi}_x_dog"] = b * dog
    d["photo_x_la"] = ph * la
    d["nophoto_x_dog"] = (ph == 0).astype(float) * dog
    d["nophoto_x_la"] = (ph == 0).astype(float) * la
    d["logfee_x_dog"] = np.log1p(df["Fee"].astype(float)) * dog
    d["qty_gt1"] = (df["Quantity"] > 1).astype(float)
    d["qty_x_dog"] = np.log1p(df["Quantity"].clip(1, 20).astype(float)) * dog
    d["maturity_x_dog"] = df["MaturitySize"].astype(float) * dog
    d["fur_x_dog"] = df["FurLength"].astype(float) * dog
    d["unhealthy"] = (df["Health"] != 1).astype(float)
    d["unhealthy_x_la"] = d["unhealthy"] * la
    d["steril_x_la"] = (df["Sterilized"] == 1).astype(float) * la
    desc = df["Description"].fillna("")
    d["descwords_x_photo"] = np.log1p(
        desc.str.split().str.len().fillna(0).clip(0, 500).astype(float)) * ph
    d["photo_sq"] = ph ** 2
    d["has_video"] = (df["VideoAmt"].fillna(0) > 0).astype(float)
    return d


LEXICON = {
    "urgent_need": r"urgent|asap|immediately|desperate|please help|need.{0,15}home|foster",
    "rescue_stray": r"rescue|stray|abandon|dumped|found (?:on|at|near)|street|drain|roadside",
    "senior_old": r"senior|elderly|\bold\b|aged",
    "shy_timid": r"shy|timid|scared|fearful|nervous|quiet",
    "friendly_social": r"friendly|playful|affectionate|lovable|cuddly|sweet|gentle|active|energetic",
    "medical_care": r"vaccinat|deworm|neuter|spayed|castrat|vet\b|healthy|checked",
    "special_needs": r"disab|blind|deaf|injur|sick|ill\b|wound|paralys|amput|special needs|fiv|felv|parvo|distemper",
    "litter_young": r"kitten|puppy|puppies|litter|newborn|baby|babies",
    "free_adoption": r"\bfree\b|percuma|no fee|free adoption",
    "contact_cta": r"whatsapp|contact|call|pm\b|message|adopt (?:me|us|now)|interested",
    "malay_cues": r"kucing|anjing|untuk|comel|sayang|jantan|betina|bulan|tahun",
    "trained_home": r"litter trained|toilet trained|potty|house trained|indoor|outdoor",
    "bonded_pair": r"bonded|pair|together|sibling|brother|sister|mother and",
    "purebred": r"purebred|pure breed|pedigree|imported|champion",
}


def lexicon(df: pd.DataFrame) -> pd.DataFrame:
    desc = df["Description"].fillna("")
    low = desc.str.lower()
    d = pd.DataFrame(index=df.index)
    for k, pat in LEXICON.items():
        d["lex_" + k] = low.str.contains(pat, regex=True).astype(float)
    words = desc.str.split().str.len().fillna(0).clip(1, None).astype(float)
    d["excl_per100w"] = desc.str.count("!") / words * 100
    d["caps_ratio"] = desc.str.count(r"[A-Z]") / desc.str.len().clip(1, None)
    d["has_digit"] = desc.str.contains(r"\d", regex=True).astype(float)
    d["has_cjk"] = desc.str.contains(r"[一-鿿]", regex=True).astype(float)
    d["desc_chars_log"] = np.log1p(desc.str.len())
    d["name_len"] = df["Name"].fillna("").str.len().clip(0, 20).astype(float)
    return d


def hashed_text(df: pd.DataFrame, dim=256) -> np.ndarray:
    """Signed hashing of uni+bigrams; leaky outcome tokens excluded."""
    X = np.zeros((len(df), dim))
    for i, text in enumerate(df["Description"].fillna("")):
        toks = [t for t in re.findall(r"[a-z]{2,}", text.lower())
                if t not in LEAKY_TOKENS]
        for g in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
            h = int(hashlib.md5(g.encode()).hexdigest()[:8], 16)
            X[i, h % dim] += 1.0 if (h >> 31) == 0 else -1.0
    return np.sign(X) * np.log1p(np.abs(X))


def target_encode(train_vals, y_train, eval_vals, m_smooth):
    """Smoothed target encoding fitted on train part only; unseen -> prior."""
    s = pd.Series(y_train).groupby(np.asarray(train_vals)).agg(["sum", "count"])
    prior = float(np.mean(y_train))
    enc = (s["sum"] + m_smooth * prior) / (s["count"] + m_smooth)
    ev = pd.Series(np.asarray(eval_vals))
    return (ev.map(enc).fillna(prior).to_numpy(float),
            np.log1p(ev.map(s["count"]).fillna(0).to_numpy(float)))


# ---------------------------------------------------------------- models
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic_irls(X, y, l2=10.0, iters=50):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Xa = np.hstack([(X - mu) / sd, np.ones((len(y), 1))])
    w = np.zeros(Xa.shape[1])
    n = len(y)
    pen = np.full(Xa.shape[1], l2 / n)
    pen[-1] = 0.0
    grad_norm = None
    for _ in range(iters):
        p = sigmoid(Xa @ w)
        g = Xa.T @ (p - y) / n + pen * w
        grad_norm = float(np.max(np.abs(g)))
        W = np.maximum(p * (1 - p), 1e-9)
        H = (Xa.T * W) @ Xa / n + np.diag(pen + 1e-10)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    return {"w": w[:-1], "b": w[-1], "mu": mu, "sd": sd, "grad_norm": grad_norm}


def fit_logistic_gd(X, y, l2=100.0, iters=400, lr=0.5):
    """For high-dim text blocks where IRLS Hessian is too large."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(iters):
        g = sigmoid(Xs @ w + b) - y
        w -= lr * (Xs.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return {"w": w, "b": b, "mu": mu, "sd": sd, "grad_norm": None}


def predict_logistic(model, X):
    return sigmoid(((X - model["mu"]) / model["sd"]) @ model["w"] + model["b"])


def _best_stump(BT, g, h, idx, lam, min_leaf=40):
    """BT is the transposed binned matrix (features x rows) for fast access."""
    best = (0.0, -1, -1, 0.0, 0.0)
    gi, hi = g[idx], h[idx]
    G, H = gi.sum(), hi.sum()
    base = G * G / (H + lam)
    for j in range(BT.shape[0]):
        bj = BT[j][idx]
        nb = int(bj.max()) + 1
        if nb < 2:
            continue
        gs = np.bincount(bj, weights=gi, minlength=nb)
        hs = np.bincount(bj, weights=hi, minlength=nb)
        cs = np.bincount(bj, minlength=nb).astype(float)
        GL, HL, CL = np.cumsum(gs)[:-1], np.cumsum(hs)[:-1], np.cumsum(cs)[:-1]
        GR, HR, CR = G - GL, H - HL, len(idx) - CL
        ok = (CL >= min_leaf) & (CR >= min_leaf)
        if not ok.any():
            continue
        gain = np.where(ok, GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - base, -np.inf)
        t = int(np.argmax(gain))
        if gain[t] > best[0]:
            best = (float(gain[t]), j, t,
                    float(-GL[t] / (HL[t] + lam)), float(-GR[t] / (HR[t] + lam)))
    return best


class GBM:
    """Pure-numpy histogram gradient boosting, depth 1 (stumps) or 2."""

    def __init__(self, n_rounds=400, lr=0.05, lam=5.0, depth=1, min_leaf=40):
        self.n_rounds, self.lr, self.lam = n_rounds, lr, lam
        self.depth, self.min_leaf = depth, min_leaf

    def _bin(self, X):
        B = np.zeros(X.shape, dtype=np.int16)
        for j, qs in enumerate(self.edges_):
            if len(qs):
                B[:, j] = np.searchsorted(qs, X[:, j])
        return B

    def fit(self, X, y):
        self.edges_ = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, 33)[1:-1]))
                       for j in range(X.shape[1])]
        B = self._bin(X)
        p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        self.init_ = float(np.log(p0 / (1 - p0)))
        F = np.full(len(y), self.init_)
        self.trees_ = []
        for _ in range(self.n_rounds):
            p = sigmoid(F)
            g, h = p - y, np.maximum(p * (1 - p), 1e-6)
            tree = self._grow(B, B.T.copy(), g, h, np.arange(len(y)), self.depth)
            if tree is None:
                break
            self.trees_.append(tree)
            F += self.lr * self._apply(B, tree)
        return self

    def _grow(self, B, BT, g, h, idx, depth):
        gain, j, t, lv, rv = _best_stump(BT, g, h, idx, self.lam, self.min_leaf)
        if j < 0:
            return None
        node = {"feat": j, "thr": t, "lv": lv, "rv": rv, "gain": gain}
        if depth > 1:
            node["left"] = self._grow(B, BT, g, h, idx[BT[j][idx] <= t], depth - 1)
            node["right"] = self._grow(B, BT, g, h, idx[BT[j][idx] > t], depth - 1)
        return node

    def _apply(self, B, node):
        lm = B[:, node["feat"]] <= node["thr"]
        out = np.where(lm, node["lv"], node["rv"]).astype(float)
        if "left" in node:
            if node["left"] is not None:
                out[lm] = self._apply(B[lm], node["left"])
            if node["right"] is not None:
                out[~lm] = self._apply(B[~lm], node["right"])
        return out

    def predict(self, X):
        B = self._bin(X)
        F = np.full(len(X), self.init_)
        for tree in self.trees_:
            F += self.lr * self._apply(B, tree)
        return sigmoid(F)


# ---------------------------------------------------------------- metrics
def auc(y, s):
    order = np.argsort(s)
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    s_sorted, r = s[order], ranks[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            r[i:j + 1] = r[i:j + 1].mean()
        i = j + 1
    ranks[order] = r
    pos, neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def pr_auc(y, s):
    order = np.argsort(-s)
    yy = y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    return float(np.trapz(tp / (tp + fp), tp / yy.sum()))


def metrics(y, p):
    top = np.argsort(-p)[: int(0.10 * len(y))]
    return {
        "auc": round(auc(y, p), 4),
        "pr_auc": round(pr_auc(y, p), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "logloss": round(float(-np.mean(
            y * np.log(np.clip(p, 1e-9, 1)) +
            (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))), 4),
        "top10pct_slow_rate": round(float(y[top].mean()), 4),
        "top10pct_lift_vs_base": round(float(y[top].mean() / y.mean()), 3),
    }


# ---------------------------------------------------------------- main
def main():
    t_start = time.time()
    train = pd.read_csv(f"{BASE}/train.csv")
    test = pd.read_csv(f"{BASE}/test.csv")
    y = (train["AdoptionSpeed"] >= 3).astype(float).to_numpy()
    rng = np.random.default_rng(42)  # same protocol/seed as v1
    ip = rng.permutation(np.where(y == 1)[0])
    ineg = rng.permutation(np.where(y == 0)[0])
    folds = [np.sort(np.concatenate([ip[i::5], ineg[i::5]])) for i in range(5)]

    X1df = features_v1(train)
    cols_v1 = list(X1df.columns)
    X1 = X1df.to_numpy(float)
    XIdf, XLdf = interactions(train), lexicon(train)
    XI, XL = XIdf.to_numpy(float), XLdf.to_numpy(float)
    XH = hashed_text(train, dim=256)

    def breed_block(tri, evi):
        a, ac = target_encode(train["Breed1"].to_numpy()[tri], y[tri],
                              train["Breed1"].to_numpy()[evi], 50)
        b, _ = target_encode(train["Breed2"].to_numpy()[tri], y[tri],
                             train["Breed2"].to_numpy()[evi], 50)
        return np.column_stack([a, b, ac])

    def color_block(tri, evi):
        a, _ = target_encode(train["Color1"].to_numpy()[tri], y[tri],
                             train["Color1"].to_numpy()[evi], 20)
        return a.reshape(-1, 1)

    def rescuer_block(tri, evi):
        a, c = target_encode(train["RescuerID"].to_numpy()[tri], y[tri],
                             train["RescuerID"].to_numpy()[evi], 20)
        return np.column_stack([a, c])

    def combo(tri, evi, blocks=("breed", "inter", "lex", "color")):
        ptr, pev = [X1[tri]], [X1[evi]]
        if "breed" in blocks:
            ptr.append(breed_block(tri, tri)); pev.append(breed_block(tri, evi))
        if "inter" in blocks:
            ptr.append(XI[tri]); pev.append(XI[evi])
        if "lex" in blocks:
            ptr.append(XL[tri]); pev.append(XL[evi])
        if "color" in blocks:
            ptr.append(color_block(tri, tri)); pev.append(color_block(tri, evi))
        return np.hstack(ptr), np.hstack(pev)

    def run_cv(build, fit_predict, label):
        t0 = time.time()
        oof = np.zeros(len(y))
        for f in folds:
            mask = np.ones(len(y), bool); mask[f] = False
            tri = np.where(mask)[0]
            Xtr, Xev = build(tri, f)
            oof[f] = fit_predict(Xtr, y[tri], Xev)
        print(label, metrics(y, oof), f"{time.time()-t0:.0f}s", flush=True)
        return oof

    def logi(l2):
        return lambda Xtr, ytr, Xev: predict_logistic(fit_logistic_irls(Xtr, ytr, l2=l2), Xev)

    ablations, oofs = {}, {}

    def record(key, build, fit_predict):
        oofs[key] = run_cv(build, fit_predict, key)
        ablations[key] = metrics(y, oofs[key])

    record("v1_baseline_reproduced", lambda tri, evi: (X1[tri], X1[evi]), logi(1.0))
    record("v1_plus_breed_te", lambda tri, evi: combo(tri, evi, ("breed",)), logi(10.0))
    record("v1_plus_interactions", lambda tri, evi: combo(tri, evi, ("inter",)), logi(10.0))
    record("v1_plus_lexicon", lambda tri, evi: combo(tri, evi, ("lex",)), logi(10.0))
    record("v1_plus_color_te", lambda tri, evi: combo(tri, evi, ("color",)), logi(10.0))
    record("combo_breed_inter", lambda tri, evi: combo(tri, evi, ("breed", "inter")), logi(10.0))
    record("combo_breed_inter_lex", lambda tri, evi: combo(tri, evi, ("breed", "inter", "lex")), logi(10.0))
    record("combo_all_logistic_l2_10", lambda tri, evi: combo(tri, evi), logi(10.0))
    for l2 in (0.1, 100.0):
        record(f"combo_all_logistic_l2_{l2}", lambda tri, evi: combo(tri, evi), logi(l2))
    record("ablation_rescuer_te_excluded",
           lambda tri, evi: (np.hstack([X1[tri], rescuer_block(tri, tri)]),
                             np.hstack([X1[evi], rescuer_block(tri, evi)])), logi(10.0))
    def combo_hashed(tri, evi):
        a, b = combo(tri, evi)
        return np.hstack([a, XH[tri]]), np.hstack([b, XH[evi]])
    record("ablation_combo_plus_hashed256_text", combo_hashed,
           lambda Xtr, ytr, Xev: predict_logistic(fit_logistic_gd(Xtr, ytr, l2=100.0), Xev))

    # top-k vocab text, vocab from training fold only
    toks = [[t for t in re.findall(r"[a-z]{3,}", str(s).lower())
             if t not in LEAKY_TOKENS] for s in train["Description"].fillna("")]

    def vocab_build(tri, evi, k=200, min_df=30):
        dfc = collections.Counter()
        for i in tri:
            dfc.update(set(toks[i]))
        vocab = [w for w, c in dfc.most_common(k * 3) if c >= min_df][:k]
        pos = {w: j for j, w in enumerate(vocab)}

        def mat(idxs):
            M = np.zeros((len(idxs), len(vocab)))
            for r, i in enumerate(idxs):
                for t in set(toks[i]):
                    if t in pos:
                        M[r, pos[t]] = 1.0
            return M
        a, b = combo(tri, evi)
        return np.hstack([a, mat(tri)]), np.hstack([b, mat(evi)])

    record("ablation_combo_plus_vocab200_text", vocab_build,
           lambda Xtr, ytr, Xev: predict_logistic(fit_logistic_gd(Xtr, ytr, l2=100.0), Xev))

    record("gbm_stumps_combo",
           lambda tri, evi: combo(tri, evi),
           lambda Xtr, ytr, Xev: GBM(n_rounds=200, lr=0.06, lam=5.0, depth=1).fit(Xtr, ytr).predict(Xev))
    record("gbm_depth2_combo",
           lambda tri, evi: combo(tri, evi),
           lambda Xtr, ytr, Xev: GBM(n_rounds=150, lr=0.07, lam=5.0, depth=2).fit(Xtr, ytr).predict(Xev))

    # ensemble of the two strongest honest candidates (both OOF, so CV-honest)
    oofs["ensemble_logistic_gbm_depth2"] = 0.5 * (
        oofs["combo_all_logistic_l2_10"] + oofs["gbm_depth2_combo"])
    ablations["ensemble_logistic_gbm_depth2"] = metrics(
        y, oofs["ensemble_logistic_gbm_depth2"])
    print("ensemble_logistic_gbm_depth2",
          ablations["ensemble_logistic_gbm_depth2"], flush=True)
    np.savez(OUT.replace("results-v2-2026-12-16.json", "oof-v2-2026-12-16.npz"),
             y=y, **{k: v for k, v in oofs.items()})

    # ---- chosen model: combo logistic unless a candidate beats it clearly
    # qualify against the combo logistic, then take the best-AUC qualifier
    base_key = "combo_all_logistic_l2_10"
    chosen_key = base_key
    for cand in ("ensemble_logistic_gbm_depth2", "gbm_stumps_combo",
                 "gbm_depth2_combo", "ablation_combo_plus_vocab200_text",
                 "ablation_combo_plus_hashed256_text"):
        if (ablations[cand]["auc"] >= ablations[base_key]["auc"] + 0.004
                and ablations[cand]["brier"] <= ablations[base_key]["brier"] + 0.001
                and ablations[cand]["auc"] > ablations[chosen_key]["auc"]):
            chosen_key = cand
    oof = oofs[chosen_key]
    print("CHOSEN", chosen_key, ablations[chosen_key], flush=True)

    def _auc_fast(yy, ss):
        o = np.argsort(ss); r = np.empty(len(ss)); r[o] = np.arange(1, len(ss) + 1)
        p = yy.sum(); n = len(yy) - p
        return (r[yy == 1].sum() - p * (p + 1) / 2) / (p * n)
    _rng = np.random.default_rng(7)
    _pairs = [("combo_all_logistic_l2_10", "v1_baseline_reproduced"),
              ("ensemble_logistic_gbm_depth2", "v1_baseline_reproduced"),
              ("ensemble_logistic_gbm_depth2", "combo_all_logistic_l2_10")]
    _diffs = {f"{a}_minus_{b}": [] for a, b in _pairs}
    for _ in range(500):
        _idx = _rng.integers(0, len(y), len(y)); _yb = y[_idx]
        if _yb.sum() in (0, len(y)):
            continue
        for a, b in _pairs:
            _diffs[f"{a}_minus_{b}"].append(
                _auc_fast(_yb, oofs[a][_idx]) - _auc_fast(_yb, oofs[b][_idx]))
    bootstrap_auc_diffs = {
        k: {"mean": round(float(np.mean(v)), 4),
            "ci95": [round(float(q), 4) for q in np.quantile(v, [0.025, 0.975])],
            "reps": len(v)} for k, v in _diffs.items()}
    print("bootstrap", bootstrap_auc_diffs, flush=True)

    # ---- leakage / generalisation checks
    desc_low = train["Description"].fillna("").str.lower()
    leak_check = {}
    for tok in sorted(LEAKY_TOKENS):
        m = desc_low.str.contains(rf"\b{tok}\b", regex=True)
        leak_check[tok] = {"n": int(m.sum()),
                           "slow_rate": round(float(y[m.to_numpy()].mean()), 3) if m.sum() else None}
    rescuer_counts = train["RescuerID"].value_counts()
    generalisation = {
        "rescuer_unique_train": int(train["RescuerID"].nunique()),
        "rescuer_singleton_row_share": round(float(
            (rescuer_counts[train["RescuerID"]].to_numpy() == 1).mean()), 3),
        "rescuer_test_unseen_share": round(float(
            (~test["RescuerID"].isin(set(train["RescuerID"]))).mean()), 3),
        "breed1_test_unseen_share": round(float(
            (~test["Breed1"].isin(set(train["Breed1"]))).mean()), 4),
        "leaky_token_check_excluded_from_text_features": leak_check,
    }

    # ---- calibration + tail for chosen model (OOF)
    dec = pd.qcut(oof, 10, labels=False)
    calibration = [{"decile": int(i + 1),
                    "pred_mean": round(float(oof[dec == i].mean()), 3),
                    "actual_slow_rate": round(float(y[dec == i].mean()), 3),
                    "n": int((dec == i).sum())} for i in range(10)]
    tail = {
        "oof_share_gt_0.9": round(float((oof > 0.9).mean()), 4),
        "oof_actual_slow_rate_gt_0.9": round(float(y[oof > 0.9].mean()), 3) if (oof > 0.9).any() else None,
        "oof_max_score": round(float(oof.max()), 3),
    }

    # ---- final fit on full train, score test profiles
    all_idx = np.arange(len(y))
    X_full, _ = combo(all_idx, all_idx)
    combo_cols = (cols_v1 + ["breed1_te", "breed2_te", "log_breed1_count"]
                  + list(XIdf.columns) + list(XLdf.columns) + ["color1_te"])
    Xt_v1 = features_v1(test).reindex(columns=cols_v1, fill_value=0).to_numpy(float)
    b1, b1c = target_encode(train["Breed1"], y, test["Breed1"], 50)
    b2, _ = target_encode(train["Breed2"], y, test["Breed2"], 50)
    c1, _ = target_encode(train["Color1"], y, test["Color1"], 20)
    X_test = np.hstack([Xt_v1, np.column_stack([b1, b2, b1c]),
                        interactions(test).reindex(columns=list(XIdf.columns), fill_value=0).to_numpy(float),
                        lexicon(test).reindex(columns=list(XLdf.columns), fill_value=0).to_numpy(float),
                        c1.reshape(-1, 1)])
    top_coefs = None
    if chosen_key.startswith("combo_all_logistic"):
        l2 = 10.0
        model = fit_logistic_irls(X_full, y, l2=l2)
        test_urgency = predict_logistic(model, X_test)
        coef = sorted(zip(combo_cols, model["w"]), key=lambda t: -abs(t[1]))
        top_coefs = [{"feature": c, "coef_standardised": round(float(v), 3)}
                     for c, v in coef[:15]]
        final_grad_norm = model["grad_norm"]
    elif chosen_key.startswith("ensemble"):
        logi_model = fit_logistic_irls(X_full, y, l2=10.0)
        gbm_model = GBM(n_rounds=150, lr=0.07, lam=5.0, depth=2).fit(X_full, y)
        test_urgency = 0.5 * (predict_logistic(logi_model, X_test)
                              + gbm_model.predict(X_test))
        coef = sorted(zip(combo_cols, logi_model["w"]), key=lambda t: -abs(t[1]))
        top_coefs = [{"feature": c, "coef_standardised_logistic_part": round(float(v), 3)}
                     for c, v in coef[:15]]
        final_grad_norm = logi_model["grad_norm"]
    elif chosen_key.startswith("gbm"):
        kw = (dict(n_rounds=200, lr=0.06, lam=5.0, depth=1) if "stumps" in chosen_key
              else dict(n_rounds=150, lr=0.07, lam=5.0, depth=2))
        gbm_model = GBM(**kw).fit(X_full, y)
        test_urgency = gbm_model.predict(X_test)
        final_grad_norm = None
    else:  # text ablation won: refit with its text block
        if "hashed" in chosen_key:
            Xf = np.hstack([X_full, XH])
            Xt = np.hstack([X_test, hashed_text(test, dim=256)])
        else:
            Xf, _ = vocab_build(all_idx, all_idx)
            # vocab for test: rebuild with full-train vocab
            dfc = collections.Counter()
            for i in all_idx:
                dfc.update(set(toks[i]))
            vocab = [w for w, c in dfc.most_common(600) if c >= 30][:200]
            pos = {w: j for j, w in enumerate(vocab)}
            Mt = np.zeros((len(test), len(vocab)))
            for r, s in enumerate(test["Description"].fillna("")):
                for t in set(re.findall(r"[a-z]{3,}", str(s).lower())):
                    if t in pos and t not in LEAKY_TOKENS:
                        Mt[r, pos[t]] = 1.0
            Xt = np.hstack([X_test, Mt])
        test_urgency = predict_logistic(fit_logistic_gd(Xf, y, l2=100.0), Xt)
        final_grad_norm = None

    gbm_importance = None
    _gm = locals().get("gbm_model")
    if _gm is not None:
        imp = collections.Counter()
        def _walk(node):
            if node is None:
                return
            imp[combo_cols[node["feat"]]] += node.get("gain", 0.0)
            _walk(node.get("left")); _walk(node.get("right"))
        for _t in _gm.trees_:
            _walk(_t)
        total = sum(imp.values()) or 1.0
        gbm_importance = [{"feature": k, "gain_share": round(v / total, 4)}
                          for k, v in imp.most_common(15)]
    test = test.copy()
    test["urgency"] = test_urgency
    pool = test[test["Quantity"] == 1].sort_values("urgency", ascending=False)
    chosen, per_species = [], {1: 0, 2: 0}
    for _, r in pool.iterrows():
        if per_species.get(r["Type"], 0) >= 3:
            continue
        chosen.append(r)
        per_species[r["Type"]] = per_species.get(r["Type"], 0) + 1
        if len(chosen) == 5:
            break
    budget, cap = 60.0, 24.0
    weights = np.array([r["urgency"] + 0.05 for r in chosen])
    amounts = np.minimum(budget * weights / weights.sum(), cap)
    amounts = amounts * budget / amounts.sum()
    amounts = np.minimum(amounts, cap)
    breed = pd.read_csv(f"{BASE}/breed_labels.csv")
    breed_map = dict(zip(breed["BreedID"], breed["BreedName"]))
    state = pd.read_csv(f"{BASE}/state_labels.csv")
    state_map = dict(zip(state["StateID"], state["StateName"]))
    portfolio = [{
        "name": (str(r["Name"]) if pd.notna(r["Name"]) and str(r["Name"]).strip()
                 else "No name yet"),
        "quantity": int(r["Quantity"]),
        "species": "dog" if r["Type"] == 1 else "cat",
        "breed": breed_map.get(r["Breed1"], "unknown"),
        "age_months": int(r["Age"]),
        "state": state_map.get(r["State"], "unknown"),
        "photo_amt": float(r["PhotoAmt"]) if pd.notna(r["PhotoAmt"]) else 0,
        "urgency": round(float(r["urgency"]), 3),
        "amount_rm": round(float(a), 2),
        "care_days_at_rm3_assumption": round(float(a) / 3.0, 1),
    } for r, a in zip(chosen, amounts)]

    result = {
        "n_train": int(len(y)),
        "base_rate_slow": round(float(y.mean()), 4),
        "cv_protocol": "5-fold stratified, seed 42, identical folds to v1",
        "ablations_cv_oof": ablations,
        "chosen_model": chosen_key,
        "chosen_cv_oof": ablations[chosen_key],
        "paired_bootstrap_auc_diffs_oof": bootstrap_auc_diffs,
        "v1_cv_oof_reference": {"auc": 0.6594, "pr_auc": 0.6432, "brier": 0.2309,
                                "logloss": 0.6541, "top10pct_slow_rate": 0.7378,
                                "top10pct_lift_vs_base": 1.484},
        "calibration_deciles_chosen": calibration,
        "tail_chosen_oof": tail,
        "generalisation_and_leakage_checks": generalisation,
        "top_coefficients_standardised": top_coefs,
        "gbm_feature_importance_gain_share": gbm_importance,
        "final_fit_grad_norm": final_grad_norm,
        "test_scored": {
            "n": int(len(test)),
            "urgency_mean": round(float(test["urgency"].mean()), 3),
            "urgency_p90": round(float(test["urgency"].quantile(0.9)), 3),
            "share_ge_0.7": round(float((test["urgency"] >= 0.7).mean()), 3),
            "share_gt_0.9": round(float((test["urgency"] > 0.9).mean()), 4),
        },
        "portfolio_example_rm60": portfolio,
        "assumptions": [
            "Care cost RM3/day is an illustrative assumption; official data has no donation/care-cost fields.",
            "Pawpularity cannot be joined to adoption rows (different PetIDs); not used as a feature.",
            "RescuerID excluded from chosen model: test IDs 100% unseen, 25% singleton rescuers, and penalising animals by rescuer history is product-inappropriate.",
            "Breed/colour target encodings are out-of-fold for CV; full-train encoding only for final test scoring; unseen categories fall back to the prior.",
            "Leaky outcome tokens (adopted/rehomed/reserved/sold/taken) excluded from text features.",
        ],
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: result[k] for k in
                      ("chosen_model", "chosen_cv_oof", "tail_chosen_oof",
                       "test_scored", "runtime_seconds")}, indent=2))


if __name__ == "__main__":
    main()
