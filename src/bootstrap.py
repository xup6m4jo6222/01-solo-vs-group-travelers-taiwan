"""拔靴法（bootstrap）：把手上這 5,842 個人重抽一千次，看統計量跳多少。

為什麼是這支而不是一般的信賴區間（`DECISIONS.md` 2026-08-08 D1）：

一般信賴區間回答的是「如果重複抽樣很多次，區間會有多少次涵蓋母體真值」，
而那句話預設了機率抽樣。本專案是配額抽樣、239 欄裡零個權重欄，
已經因此決定不跑卡方——不跑卡方卻報信賴區間，
會被問「為什麼這個可以那個不行」，而那個問題沒有好答案。

拔靴法不需要那個假設。它問的是**「這個數字對樣本組成有多敏感」**：
把這五千多人重新抽一千次（抽完放回，所以同一個人可能被抽到好幾次），
每次都重算一遍，看結果落在什麼範圍。

三個實作要求，每一條都有理由：

1. **重抽整列觀測，不是重抽殘差。** 重抽殘差會把「每個人的誤差一樣大」
   （同質變異）這個假設偷渡回來。重抽整列不需要那個假設——
   這也是為什麼選了拔靴法之後，殘差圖出現喇叭形不必再套 HC3 穩健標準誤。
2. **必須設亂數種子。** 沒有種子的話每次跑出來的區間都不一樣，notebook 不可重現。
3. **base 與 full 模型必須用同一組樣本。** 兩個模型的 R² 要能相減，
   分母（總變異）就得一樣；先 dropna 再建模，不能各自 dropna。

**ΔR² 的區間怎麼讀——這裡有一個很容易誤判的地方。**

ΔR² 恆 ≥ 0：多加一個變數，R² 只會上升或持平，不可能下降。
所以它的拔靴區間**永遠落在 0 以上**，連放一欄純亂數進去也一樣
（`self_check()` 第一項實測：純雜訊的 ΔR² 區間是 0.00006% ~ 0.1%）。

**因此「區間不含 0」對 ΔR² 完全沒有判讀意義**，不能拿來當「這個變數有效」的證據。
正確的兩種讀法：

1. **跟純雜訊比**——把一欄亂數當第五個候選丟進去，它的 ΔR² 就是「什麼都沒解釋」的基準線
2. **看候選之間的區間重不重疊**——重疊就代表排名是雜訊決定的，不該報名次

用法：

    from src.bootstrap import bootstrap_delta_r2
    out = bootstrap_delta_r2(df, "n_spots", base_cols, "alone")
    out["point"], out["lo"], out["hi"]     # ΔR² 的點估計與 2.5%／97.5% 百分位數
"""

import numpy as np
import pandas as pd

N_BOOT = 1000
SEED = 20260808          # 固定種子：換了它下面每一個數字都會變
CI = (2.5, 97.5)


def add_noise_baselines(df):
    """加兩欄純亂數當「什麼都沒解釋」的基準線。**06 與核對腳本必須共用這一支。**

    為什麼需要基準線：ΔR² 恆 ≥ 0，連純亂數也會有正的 ΔR² 和不含 0 的區間。
    所以要判斷一個候選變數有沒有解釋力，得跟亂數比，不能看區間含不含 0。

    為什麼是兩欄：自由度不同的變數不能比。四類的變數進模型會多 3 個參數，
    本來就能多擠出一點解釋力，就算那三個參數毫無意義。
    連續的基準線比二元／連續候選，四類的基準線比四類候選。

    **產生順序不能改。** 同一顆種子下，先抽連續再抽四類，跟反過來抽，
    得到的是不同的數字——notebook 與核對腳本會安靜地對不起來。
    """
    out = df.copy()
    rng = np.random.default_rng(SEED)
    out["雜訊_連續"] = rng.normal(size=len(out))
    out["雜訊_四類"] = pd.Categorical(rng.integers(1, 5, size=len(out)))
    return out


def design_frame(df, cols, reference=None):
    """把欄位清單做成設計矩陣，**保留欄名**（係數要對得上變數）。

    dummy 在**全樣本**上做一次，之後重抽的是列不是欄——
    否則某次重抽剛好漏掉一個小類別，欄數就變了，兩次的 R² 不可比。

    `reference` 指定每個類別變數要拿哪一類當參照組（`{欄名: 類別值}`）。
    **參照組不影響模型好壞，但影響每一個係數怎麼讀**——所有係數都是
    「相對於參照組」。沒指定的話用 pandas 預設（排序後的第一類），
    那通常不是你想要的那一類。
    """
    sub = df[cols]
    cat_cols = [c for c in cols if str(sub[c].dtype) == "category"]
    X = pd.get_dummies(sub, columns=cat_cols, drop_first=False, dtype=float)

    # 每個類別變數丟掉一欄當參照組。不丟的話會跟常數項完全共線。
    for c in cat_cols:
        levels = [x for x in X.columns if x.startswith(f"{c}_")]
        base = (f"{c}_{(reference or {}).get(c, sub[c].cat.categories[0])}")
        if base not in levels:
            raise ValueError(f"{c} 的參照組 {base!r} 不在資料裡：{levels}")
        X = X.drop(columns=[base])

    X.insert(0, "const", 1.0)
    return X


def build_design(df, cols, reference=None):
    """同 design_frame，但回傳純 numpy——算 R² 用不到欄名。"""
    return design_frame(df, cols, reference).to_numpy(dtype=float)


def r2(X, y):
    """R²。用 lstsq 而不是解正規方程式——它走 SVD，對共線性穩健。"""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(resid @ resid) / ss_tot


def _prepare(df, y_col, base_cols, extra_col, log_y):
    """共用的前置：取同一組樣本、（必要時）取對數、建兩個設計矩陣。"""
    need = list(dict.fromkeys([y_col, *base_cols, extra_col]))
    d = df[need].dropna()                    # base 與 full 共用同一組樣本

    y = d[y_col].to_numpy(dtype=float)
    if log_y:
        if (y <= 0).any():
            raise ValueError(f"{y_col} 有 {(y <= 0).sum()} 筆非正值，取不了對數")
        y = np.log(y)

    return y, build_design(d, list(base_cols)), build_design(d, [*base_cols, extra_col])


def delta_r2_point(df, y_col, base_cols, extra_col, log_y=False):
    """只算 ΔR² 的點估計，不重抽。

    分出來是為了讓 `核對敘述數字.py` 守得起 06 的數字——
    重抽 1,000 次要跑好幾分鐘，慢到沒人想跑的守門工具等於沒有。
    點估計是確定性計算，毫秒級。
    """
    y, X_base, X_full = _prepare(df, y_col, base_cols, extra_col, log_y)
    return r2(X_full, y) - r2(X_base, y)


def bootstrap_delta_r2(df, y_col, base_cols, extra_col,
                       log_y=False, n_boot=N_BOOT, seed=SEED):
    """把 extra_col 加進 base_cols 的模型，ΔR² 是多少、重抽之後跳多少。

    log_y=True 時對結果變數取自然對數（值必須全為正，否則直接報錯而不是安靜產生 NaN）。
    """
    y, X_base, X_full = _prepare(df, y_col, base_cols, extra_col, log_y)
    n = len(y)
    point = r2(X_full, y) - r2(X_base, y)

    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)          # 抽完放回
        yb = y[idx]
        draws[b] = r2(X_full[idx], yb) - r2(X_base[idx], yb)

    lo, hi = np.percentile(draws, CI)
    return {"point": point, "lo": float(lo), "hi": float(hi),
            "n": n, "n_boot": n_boot, "draws": draws}


def _y_and_design(df, y_col, cols, log_y, reference):
    need = list(dict.fromkeys([y_col, *cols]))
    d = df[need].dropna()
    y = d[y_col].to_numpy(dtype=float)
    if log_y:
        if (y <= 0).any():
            raise ValueError(f"{y_col} 有 {(y <= 0).sum()} 筆非正值，取不了對數")
        y = np.log(y)
    return y, design_frame(d, list(cols), reference), len(d)


def fit_ols(df, y_col, cols, log_y=False, reference=None):
    """跑一條迴歸，回傳（係數 Series、R²、樣本數）。係數的索引是欄名。"""
    y, X, n = _y_and_design(df, y_col, cols, log_y, reference)
    Xv = X.to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(Xv, y, rcond=None)
    resid = y - Xv @ beta
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return (pd.Series(beta, index=X.columns),
            1.0 - float(resid @ resid) / ss_tot, n)


def bootstrap_coef(df, y_col, cols, log_y=False, reference=None,
                   n_boot=N_BOOT, seed=SEED):
    """每個係數的點估計 ＋ 拔靴區間。

    重抽的是整列觀測，所以區間不依賴「每個人的誤差一樣大」（同質變異）這個假設——
    這正是選了拔靴法之後不必再套 HC3 穩健標準誤的原因。
    """
    y, X, n = _y_and_design(df, y_col, cols, log_y, reference)
    Xv = X.to_numpy(dtype=float)
    point, *_ = np.linalg.lstsq(Xv, y, rcond=None)

    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, Xv.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b], *_ = np.linalg.lstsq(Xv[idx], y[idx], rcond=None)

    lo, hi = np.percentile(draws, CI, axis=0)
    return pd.DataFrame({"係數": point, "下界": lo, "上界": hi}, index=X.columns), n


def self_check():
    rng = np.random.default_rng(0)
    n = 800
    x1 = rng.normal(size=n)
    grp = pd.Categorical(rng.choice(list("abc"), n))
    noise = rng.normal(size=n)

    # 一、造一個「extra 完全沒用」的情境：y 只由 x1 決定，extra 是純雜訊。
    #     ΔR² 與整個區間都要貼近 0。
    #
    #     注意這裡**不能**寫「區間要蓋住 0」——ΔR² 恆 ≥ 0（多一個變數，
    #     R² 只會上升或持平），所以它的拔靴區間永遠落在 0 以上，
    #     連純雜訊也一樣。「區間不含 0」對 ΔR² 沒有任何判讀意義，
    #     要判斷一個變數有沒有解釋力，得跟純雜訊的 ΔR² 比（見 06 的雜訊基準線）。
    junk = rng.normal(size=n)
    d = pd.DataFrame({"y": 3 * x1 + noise, "x1": x1, "g": grp, "junk": junk})
    out = bootstrap_delta_r2(d, "y", ["x1", "g"], "junk", n_boot=200)
    assert out["point"] < 0.01, out["point"]
    assert out["hi"] < 0.01, out["hi"]
    assert out["lo"] >= 0, out["lo"]

    # 二、造一個「extra 就是答案」的情境：ΔR² 要明顯大於 0，而且區間不含 0。
    strong = rng.normal(size=n)
    d2 = pd.DataFrame({"y": 3 * x1 + 5 * strong + noise,
                       "x1": x1, "g": grp, "strong": strong})
    out2 = bootstrap_delta_r2(d2, "y", ["x1", "g"], "strong", n_boot=200)
    assert out2["point"] > 0.5, out2["point"]
    assert out2["lo"] > 0, out2["lo"]

    # 三、ΔR² 不可能是負的——多加一個變數，R² 只會上升或持平
    assert out["point"] >= -1e-9, out["point"]

    # 四、同一顆種子要給出一模一樣的結果，否則 notebook 不可重現
    a = bootstrap_delta_r2(d2, "y", ["x1", "g"], "strong", n_boot=50, seed=7)
    b = bootstrap_delta_r2(d2, "y", ["x1", "g"], "strong", n_boot=50, seed=7)
    assert a["lo"] == b["lo"] and a["hi"] == b["hi"], "同種子結果不一致"

    # 五、不同種子要給出不同的區間（否則代表根本沒在重抽）
    c = bootstrap_delta_r2(d2, "y", ["x1", "g"], "strong", n_boot=50, seed=8)
    assert (a["lo"], a["hi"]) != (c["lo"], c["hi"]), "換種子結果沒變，重抽沒生效"

    # 六、base 與 full 用同一組樣本：extra 有缺失時，兩邊的 n 都要跟著縮
    d3 = d2.copy()
    d3.loc[:99, "strong"] = np.nan
    out3 = bootstrap_delta_r2(d3, "y", ["x1", "g"], "strong", n_boot=50)
    assert out3["n"] == n - 100, out3["n"]

    # 七、只算點估計的捷徑，結果必須跟完整版的 point 一模一樣——
    #     否則 `核對敘述數字.py` 守的就是另一個數字
    fast = delta_r2_point(d2, "y", ["x1", "g"], "strong")
    assert fast == out2["point"], (fast, out2["point"])

    # 八、參照組：指定哪一類當基準，那一類的 dummy 欄就不該出現在設計矩陣裡；
    #     而且換參照組只換係數的讀法，不換模型的解釋力（R² 必須一模一樣）
    cols8 = ["x1", "g"]
    X_default = design_frame(d2, cols8)
    X_ref_b = design_frame(d2, cols8, reference={"g": "b"})
    assert "g_a" not in X_default.columns and "g_b" in X_default.columns
    assert "g_b" not in X_ref_b.columns and "g_a" in X_ref_b.columns
    _, r2_default, _ = fit_ols(d2, "y", cols8)
    _, r2_ref_b, _ = fit_ols(d2, "y", cols8, reference={"g": "b"})
    assert abs(r2_default - r2_ref_b) < 1e-10, (r2_default, r2_ref_b)
    try:
        design_frame(d2, cols8, reference={"g": "zzz"})
    except ValueError:
        pass
    else:
        raise AssertionError("參照組指定了不存在的類別卻沒報錯")

    # 九、係數的拔靴區間：造一個 y = 3*x1 的資料，x1 的係數要抓得回來
    coefs, n_used = bootstrap_coef(d2, "y", cols8, n_boot=200)
    assert n_used == n, n_used
    assert abs(coefs.loc["x1", "係數"] - 3) < 0.3, coefs.loc["x1", "係數"]
    assert coefs.loc["x1", "下界"] < 3 < coefs.loc["x1", "上界"], coefs.loc["x1"]

    # 十、取對數遇到非正值要當場報錯，不是安靜產生 NaN
    d4 = pd.DataFrame({"y": [1.0, 2.0, 0.0, 4.0] * 50,
                       "x1": rng.normal(size=200), "e": rng.normal(size=200)})
    try:
        bootstrap_delta_r2(d4, "y", ["x1"], "e", log_y=True, n_boot=10)
    except ValueError:
        pass
    else:
        raise AssertionError("y 含 0 卻取得了對數")

    print("  自我檢查通過：純雜訊的 ΔR² 與區間都貼近 0、真訊號的 ΔR² 明顯大、"
          "同種子可重現、換種子會變、缺失時兩模型同樣本、非正值取對數會報錯")


if __name__ == "__main__":
    self_check()
