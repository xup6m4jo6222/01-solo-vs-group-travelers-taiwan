"""羅吉斯迴歸：結果變數是 0／1 的時候用這一支。

**為什麼需要它**（2026-08-10 改版）：分析改成兩個命題之後，「獨自旅行」從解釋變數
變成結果變數。結果是 0／1，線性迴歸會預測出小於 0 或大於 1 的機率，所以換成羅吉斯。

三十秒解釋：**它預測的是「這個人是獨自旅行的機率」**，用 S 形曲線把預測值壓在
0 到 1 之間，所以永遠不會跑出「機率 −0.3」這種答案。

**係數一律報平均邊際效果，不報勝算比（使用者 2026-08-10 定案）。**

勝算比是這一類模型的標準輸出，但「勝算變成 1.6 倍」不等於「機率變成 1.6 倍」，
要繞一層才講得清楚。平均邊際效果直接是**百分點**——

> 其他條件相同的情況下，住東南亞會讓「獨自旅行」的機率高 12.8 個百分點。

跟描述統計那張對照表同一個單位，讀者不用換算，也不用學新名詞。

**怎麼算的**：把全部 5,842 個人各複製兩份，一份強制設成參照組、一份強制設成目標
組別，其他欄位原封不動，各自算一次預測機率，然後相減取平均。連續變數則是比較
「原值」與「原值 +1」。這叫平均**離散**變化，比微分版好懂，數值上也幾乎一樣。

**區間一樣用拔靴法，理由跟 `bootstrap.py` 同一條**：配額抽樣不做母體推論，
所以不報一般信賴區間。這裡問的是「這個百分點對樣本組成有多敏感」。

用法：

    from src.logit import fit_logit, bootstrap_ame
    out = bootstrap_ame(df, "alone", PRE_TRIP)
    out["表"]        # 每個變數的邊際效果與 2.5%／97.5% 百分位數（單位：百分點）
    out["auc"]       # 模型整體分得多開
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.bootstrap import CI, SEED, design_frame       # noqa: E402
from src.dataset import reference_groups               # noqa: E402

N_BOOT = 1000


def _sigmoid(z):
    # 先夾住指數的輸入，避免 exp(1000) 溢位變成 inf（結果一樣，但不會噴警告）
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _fit(X, y, tol=1e-9, maxiter=100):
    """回傳係數向量。收斂不了就報錯，不回傳一組沒收斂的數字。

    **為什麼不直接用 statsmodels**：要跑 1,000 次拔靴，而 statsmodels 每次都會建
    完整的結果物件（含共變異矩陣、各種統計量），這裡一個都用不到。實測 0.76 秒
    對 0.09 秒，1,000 次差 11 分鐘。

    **但正確性仍以 statsmodels 為準**——`self_check()` 拿真實資料比對兩者的係數，
    差距必須小於 1e-6。自己寫的數值程式沒有對照組就是在賭。

    演算法是 Newton-Raphson（迭代加權最小平方）：每一輪用目前的係數算出每個人的
    預測機率，機率越接近 0 或 1 的人資訊越少、權重越低，然後解一次加權最小平方。
    """
    X = np.asarray(X, dtype=float)
    beta = np.zeros(X.shape[1])
    for _ in range(maxiter):
        p = _sigmoid(X @ beta)
        w = p * (1 - p)
        if w.max() < 1e-10:                  # 全部被推到 0／1，等於完全可分
            raise RuntimeError("羅吉斯迴歸沒有收斂：權重全部塌陷（可能完全可分）")
        # 直接解 (X'WX) step = X'(y−p)。
        # **不用 sqrt(w) 加權那種寫法**——預測機率貼近 0 或 1 的人 w 會是 0，
        # 除以 sqrt(w) 就產生 NaN，而 NaN 會安靜地讓整條迴歸失效。
        # 順帶：要分解的矩陣從 5,842×63 變成 63×63，快一個數量級。
        step, *_ = np.linalg.lstsq(X.T @ (w[:, None] * X), X.T @ (y - p), rcond=None)
        beta = beta + step
        if not np.isfinite(beta).all():
            raise RuntimeError("羅吉斯迴歸沒有收斂：係數變成無限大")
        if np.abs(step).max() < tol:
            return beta
    raise RuntimeError("羅吉斯迴歸沒有收斂：迭代 %d 次仍未穩定" % maxiter)


def _fit_statsmodels(X, y):
    """statsmodels 版本，只給 `self_check()` 當標準答案用，不進拔靴迴圈。"""
    res = sm.Logit(y, np.asarray(X, dtype=float)).fit(disp=0, maxiter=200)
    if not res.mle_retvals["converged"]:
        raise RuntimeError("羅吉斯迴歸沒有收斂")
    return np.asarray(res.params, dtype=float)


def _counterfactual_designs(df, cols, reference):
    """替每一個「要解讀的變數」做一組反事實設計矩陣。

    回傳 {顯示名稱: (X0, X1)}。X0 是「全部設成參照狀態」、X1 是「全部設成目標狀態」，
    兩者只差那一欄。**只建一次**——拔靴重抽的是列不是欄，所以可以重複用，
    不然 1,000 次 × 60 個反事實會慢到沒人想跑。
    """
    out = {}
    for c in cols:
        if str(df[c].dtype) == "category":
            cats, ref = df[c].cat.categories, reference[c]
            for lvl in [x for x in cats if x != ref]:
                d0, d1 = df.copy(), df.copy()
                for d, v in ((d0, ref), (d1, lvl)):
                    d[c] = pd.Categorical([v] * len(df), categories=cats,
                                          ordered=df[c].cat.ordered)
                out[f"{c}＝{lvl}（對照 {ref}）"] = (
                    design_frame(d0, cols, reference).to_numpy(dtype=float),
                    design_frame(d1, cols, reference).to_numpy(dtype=float))
        else:
            d1 = df.copy()
            d1[c] = df[c].astype(float) + 1
            out[f"{c}（每 +1）"] = (
                design_frame(df, cols, reference).to_numpy(dtype=float),
                design_frame(d1, cols, reference).to_numpy(dtype=float))
    return out


def _ame(beta, designs, idx=None):
    """平均邊際效果，單位是百分點。idx 是拔靴抽到的列。"""
    return {k: float((_sigmoid(X1[idx] @ beta) - _sigmoid(X0[idx] @ beta)).mean() * 100)
            for k, (X0, X1) in designs.items()}


def auc(y, p):
    """模型分得多開。0.5 等於瞎猜，1.0 等於完美分開。

    白話：**隨機抓一個獨自旅行的人和一個多人同遊的人，模型把獨自那個排在前面的機率。**
    用秩來算（等同 Mann-Whitney U），不需要另外的套件。
    """
    r = pd.Series(p).rank().to_numpy()
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logit(df, y_col, cols, reference=None):
    """跑一條羅吉斯迴歸，回傳邊際效果表與整體指標（不重抽，毫秒級）。"""
    d = df[list(dict.fromkeys([y_col, *cols]))].dropna()
    reference = reference or reference_groups(d, cols)
    X = design_frame(d, list(cols), reference).to_numpy(dtype=float)
    y = d[y_col].astype(float).to_numpy()

    beta = _fit(X, y)
    designs = _counterfactual_designs(d, list(cols), reference)
    idx = np.arange(len(d))
    return {"邊際效果": pd.Series(_ame(beta, designs, idx)),
            "auc": auc(y, _sigmoid(X @ beta)), "n": len(d),
            "beta": beta, "designs": designs, "X": X, "y": y}


def bootstrap_ame(df, y_col, cols, reference=None, n_boot=N_BOOT, seed=SEED):
    """邊際效果 ＋ 拔靴區間。重抽整列觀測，每次重跑一遍迴歸。

    沒收斂的重抽會被跳過（小類別可能整批沒被抽到），跳過幾次會回報，
    **不會安靜地當作沒發生**。
    """
    base = fit_logit(df, y_col, cols, reference)
    designs, X, y, n = base["designs"], base["X"], base["y"], base["n"]

    rng = np.random.default_rng(seed)
    draws, skipped = [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            draws.append(_ame(_fit(X[idx], y[idx]), designs, idx))
        except Exception:
            skipped += 1

    d = pd.DataFrame(draws)
    表 = pd.DataFrame({"邊際效果": base["邊際效果"],
                       "下界": d.quantile(CI[0] / 100),
                       "上界": d.quantile(CI[1] / 100)}).sort_values(
        "邊際效果", key=lambda s: s.abs(), ascending=False)
    return {"表": 表, "auc": base["auc"], "n": n,
            "n_boot": len(draws), "跳過": skipped}


def self_check():
    """五項：邊際效果方向、AUC 端點、種子可重現、與 statsmodels 一致、沒收斂會報錯。"""
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=n)
    g = pd.Categorical(rng.choice(["甲", "乙", "丙"], n), categories=["甲", "乙", "丙"])
    z = -0.5 + 1.2 * x + np.where(g == "乙", 0.8, 0.0)
    df = pd.DataFrame({"y": (rng.uniform(size=n) < _sigmoid(z)).astype(float),
                       "x": x, "g": g})

    out = fit_logit(df, "y", ["x", "g"], {"g": "甲"})

    # 一、邊際效果的方向與大小要對：真值是 x 正、乙 正、丙 約 0
    e = out["邊際效果"]
    assert e["x（每 +1）"] > 15, e
    assert e["g＝乙（對照 甲）"] > 8, e
    assert abs(e["g＝丙（對照 甲）"]) < 5, e

    # 二、AUC 在合理範圍，而且完美預測時等於 1、反向預測時等於 0
    assert 0.65 < out["auc"] < 0.9, out["auc"]
    y2 = np.array([0, 0, 1, 1])
    assert auc(y2, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y2, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0

    # 三、同一顆種子跑兩次要一模一樣；換種子要不一樣（否則種子根本沒生效）
    a = bootstrap_ame(df, "y", ["x", "g"], {"g": "甲"}, n_boot=40)
    b = bootstrap_ame(df, "y", ["x", "g"], {"g": "甲"}, n_boot=40)
    c = bootstrap_ame(df, "y", ["x", "g"], {"g": "甲"}, n_boot=40, seed=SEED + 1)
    assert a["表"].equals(b["表"]), "同種子不可重現"
    assert not a["表"].equals(c["表"]), "換種子結果沒變，種子沒生效"

    # 四、**自己寫的 Newton-Raphson 必須跟 statsmodels 對得上**（差 < 1e-6）。
    #     拿真實資料的完整模型比，不是拿玩具資料——玩具資料太乖，藏不住問題。
    from src.dataset import load_analysis_data, add_model_columns, PRE_TRIP
    real = add_model_columns(load_analysis_data(quiet=True))
    d = real[["alone", *PRE_TRIP]].dropna()
    Xr = design_frame(d, list(PRE_TRIP), reference_groups(d, PRE_TRIP)).to_numpy(float)
    yr = d["alone"].astype(float).to_numpy()
    diff = np.abs(_fit(Xr, yr) - _fit_statsmodels(Xr, yr)).max()
    assert diff < 1e-6, f"自寫的迭代與 statsmodels 差 {diff:.2e}，超過容許值"

    # 五、完全可分的資料（y 完全由 x 決定）必須報錯，不能回傳沒收斂的數字
    perfect = pd.DataFrame({"y": (np.arange(200) >= 100).astype(float),
                            "x": np.arange(200, dtype=float)})
    with warnings.catch_warnings():          # 這一項就是要製造警告，靜音免得洗版
        warnings.simplefilter("ignore")
        try:
            fit_logit(perfect, "y", ["x"])
        except Exception:
            pass
        else:
            raise AssertionError("完全可分的資料應該要報錯")

    print(f"logit 自我檢查通過：邊際效果方向與量級正確、AUC 端點是 0／1、"
          f"同種子可重現且換種子會變、與 statsmodels 的係數差 {diff:.1e}、"
          f"完全可分會報錯不會安靜收斂")


if __name__ == "__main__":
    self_check()
