"""標記極端值。**只標記，不刪除、不修改任何一格。**

**骨架步驟 3（異常值偵測與處理）**的對照實作。對照關係見 `DECISIONS.md` 的「骨架對照」。

輸出是一張標記表；原資料一個位元組都不動。骨架步驟 3 要求的產出物就是這張表。

**這支產出的是「對照版」，不是正本。** 同一套標記規則有兩份獨立實作：
`notebooks/04_異常值.ipynb` 一份、這裡一份，結果必須逐格相同。
正本是 notebook 產出的 `data/interim/異常值標記.csv`，這支寫到
`對照_異常值標記.csv`，由 `src/兩條管線一致.py` 比對。
輸入也讀對照版的分析資料，兩條管線才是從頭到尾各走各的。

## 為什麼是「標記」而不是「處置」

大學部迴歸課教三種不同的「異常」，而且反覆強調只有第三種需要處理：

| 名稱 | 意思 | 判準 |
|---|---|---|
| 離群值 outlier | Y 方向偏離，殘差大 | 標準化殘差 \\|r\\| > 3 |
| 高槓桿點 leverage | X 方向偏離，自變數極端 | hat 值 > 2p/n |
| **有影響力的點** influential | **真的把迴歸線拉歪了** | Cook's distance > 4/n |

**只有第三種需要處理，而它需要有模型才算得出來。本專案命題未定。**
所以這一步能做的只有標記，處置必須等模型出來。`佐證_三種異常不是同一件事()`
用一個示範模型量化了這個差距。

## 標記規則，以及為什麼不照課本直接套

| 變數群 | 規則 | 理由 |
|---|---|---|
| 21 個金額欄 | **只取有花的人 → 取自然對數 → 箱型圖 1.5 倍規則** | 見下 |
| `stay`、`plan` | 原尺度，箱型圖 1.5 倍規則 | 不是金額，取對數反而更歪 |
| 計數類（`n_*`、`p1`–`p6`） | **不標記** | 值域窄（0–33），「去了 33 個景點的人」是真實的人 |
| 類別變數 | 不標記 | 骨架步驟 3(4)：類別型可跳過 |

**為什麼金額要先取對數**：偏度 5.52 → −0.13，21 個金額欄取對數後偏度全落在
−0.79 ~ +0.55。原尺度看到的幾百筆「異常值」在對數尺度上根本不異常。

**為什麼要「只取有花的人」**：6 個變數的 Q1 = Q3 = 0（`pm2`–`pm6` 五個金額欄，
加上計數類的 `n_lodging`；81~99% 的人是 0），
四分位距為 0，箱型圖上下界重疊在中位數上，**任何非零值都被判成異常**。
`pm3_usd` 因此被標 1,109 筆——那不是異常值，那是「所有有預付交通費的人」。
課本教箱型圖時沒有假設會有八成的人都是 0。

**為什麼兩個參數都用預設值**：自然對數是預設、箱型圖 1.5 是預設。
換成 k=3 就要回答「為什麼不用課本的 1.5」，多一個要辯護的東西。

輸入：data/interim/對照_分析用資料.csv、data/interim/分析變數字典.csv
輸出：data/interim/對照_異常值標記.csv

跑法：python src/異常值標記.py（要先跑過 建立分析資料.py）
"""

import csv
import math
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "interim" / "對照_分析用資料.csv"
VAR_DICT_PATH = ROOT / "data" / "interim" / "分析變數字典.csv"
OUT = ROOT / "data" / "interim" / "對照_異常值標記.csv"

K = 1.5                      # 箱型圖的課本預設值
RAW_SCALE_COLS = {"stay", "plan"}  # 不是金額，取對數反而更歪（實測見 docstring）

# 處置一律是這個。骨架：「任何處置都需辯護，不能因為看起來怪就刪。」
ACTION = "保留"


def boxplot_fences(v):
    # 用線性內插法算四分位數（numpy / pandas / R 的預設）。
    # 標準函式庫的 statistics.quantiles 預設用排除法，兩者會差幾筆——
    # 這裡跟 notebooks/04_異常值.ipynb 對齊，避免兩邊數字對不上。
    q1, q3 = np.percentile(v, [25, 75])
    iqr = q3 - q1
    return q1 - K * iqr, q3 + K * iqr, iqr


def flag_column(col, values, use_log):
    """回傳 (被標記的索引與方向, 下界, 上界, 用來算界線的 n)。

    取對數時只納入正值——那既是「先問有沒有花，再問花多少」的兩段式做法，
    也順便解掉 IQR = 0 的問題。
    """
    used = [x for x in values if x > 0] if use_log else values
    if len(set(used)) < 3:
        return [], None, None, len(used)
    scaled = [math.log(x) for x in used] if use_log else used
    low, high, _ = boxplot_fences(scaled)
    out = []
    for i, x in enumerate(values):
        if use_log and x <= 0:
            continue
        y = math.log(x) if use_log else x
        if y < low:
            out.append((i, "低"))
        elif y > high:
            out.append((i, "高"))
    return out, low, high, len(used)


def main():
    rows = list(csv.DictReader(open(IN, encoding="utf-8-sig")))
    var_dict = {r["變數名"]: r for r in csv.DictReader(open(VAR_DICT_PATH, encoding="utf-8-sig"))}
    amount_cols = [k for k in var_dict if k.endswith("_usd")]
    cols_to_check = amount_cols + sorted(RAW_SCALE_COLS)
    print(f"分析資料 {len(rows)} 列 × {len(var_dict)} 欄；要查極端值的 {len(cols_to_check)} 欄\n")

    out_rows, summary = [], []
    for col in cols_to_check:
        values = [float(r[col]) for r in rows]
        use_log = col not in RAW_SCALE_COLS
        flagged, low, high, n_used = flag_column(col, values, use_log)
        n_zero = sum(1 for x in values if x == 0)
        for i, direction in flagged:
            out_rows.append({
                "ID": rows[i]["ID"], "變數": col, "語意": var_dict[col]["語意"],
                "值": f"{values[i]:.2f}", "方向": direction,
                "尺度": "log" if use_log else "原尺度",
                "界線": f"{math.exp(low) if use_log else low:.2f} ~ "
                        f"{math.exp(high) if use_log else high:.2f}",
                "處置": ACTION,
            })
        summary.append((col, var_dict[col]["語意"], len(values), n_zero, n_used, len(flagged),
                     math.exp(low) if use_log and low else low,
                     math.exp(high) if use_log and high else high))

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"寫出 {OUT.relative_to(ROOT)}：{len(out_rows)} 筆標記"
          f"（涉及 {len({x['ID'] for x in out_rows})} 人）\n")

    print(f"{'變數':<20}{'零的比例':>8}{'納入判定':>9}{'標記':>7}   合理區間（原單位）")
    for col, meaning, n, n_zero, n_used, n_flagged, low, high in summary:
        print(f"{col:<20}{n_zero / n:>7.1%}{n_used:>9}{n_flagged:>7}   {low:,.0f} ~ {high:,.0f}   {meaning[:14]}")
    return rows, out_rows


def evidence_raw_scale_breaks(rows):
    """為什麼不照課本直接在原尺度套箱型圖：7 個變數的四分位距是 0。

    IQR = 0 時上下界重疊在中位數上，任何非零值都被判成異常——
    那不是異常值，那是「所有有花這筆錢的人」。
    """
    broken_cols = []
    for col in [k for k in rows[0] if k.endswith("_usd")]:
        v = [float(r[col]) for r in rows]
        low, high, iqr = boxplot_fences(v)
        if iqr == 0:
            broken_cols.append((col, sum(1 for x in v if x == 0) / len(v),
                       sum(1 for x in v if x < low or x > high),
                       sum(1 for x in v if x > 0)))
    print("\n【佐證一】原尺度套箱型圖會崩掉的欄（四分位距 = 0）")
    for col, n_zero, flagged, n_positive in broken_cols:
        print(f"  {col:<12}{n_zero:>6.1%} 是 0 → 原尺度標 {flagged:>5} 筆"
              f"，而有花的人正好也是 {n_positive:>5} 人　{'一模一樣' if flagged == n_positive else '不同'}")
    return broken_cols


def evidence_large_n_rejects_normality(rows):
    """為什麼不跑常態性檢定：n = 5,842 時不管資料長怎樣都會被拒絕。

    用同一份資料取對數後（偏度 −0.13、峰度 0.30，形狀已接近常態）重複抽樣。
    """
    import numpy as np
    from scipy import stats
    lv = np.log([float(r["money_usd"]) for r in rows])
    rng = np.random.default_rng(0)
    print(f"\n【佐證二】money_usd 取對數後偏度 {stats.skew(lv):+.2f}、"
          f"峰度 {stats.kurtosis(lv):+.2f}（常態是 0、0），但常態性檢定：")
    result = []
    for n in (30, 100, 500, 2000, len(lv)):
        p = [stats.shapiro(rng.choice(lv, n, replace=False)).pvalue for _ in range(200)]
        reject_rate = float(np.mean(np.array(p) < 0.05))
        result.append((n, reject_rate))
        print(f"  抽 {n:<5} 人，200 次裡被判定「不是常態」的比例：{reject_rate:>6.1%}")
    print("  → 同一份資料，人數越多越會被拒絕。這個檢定在本樣本上沒有資訊量，不跑。")
    return result


def evidence_three_kinds_differ(rows):
    """箱型圖標的和真正影響係數的，重疊很少——而後者需要模型才算得出來。"""
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    df = pd.DataFrame(rows)
    d = df[["money_usd", "stay", "n_spots"]].apply(pd.to_numeric, errors="coerce").dropna()
    y = np.log(d["money_usd"])
    X = sm.add_constant(d[["stay", "n_spots"]])
    m = sm.OLS(y, X).fit()
    inf = m.get_influence()
    n, p = len(d), X.shape[1]
    cook = inf.cooks_distance[0]
    v = d["money_usd"]
    low, high, _ = boxplot_fences(list(v))
    boxplot_flag = ((v < low) | (v > high)).to_numpy()
    influential = cook > 4 / n
    print(f"\n【佐證三】示範模型 log(在臺消費) ~ 停留夜數 + 景點數（n={n}，非本專案分析）")
    print(f"  離群值 |標準化殘差|>3　　　{(np.abs(inf.resid_studentized_internal) > 3).sum():>5} 筆")
    print(f"  高槓桿 hat > 2p/n　　　　  {(inf.hat_matrix_diag > 2 * p / n).sum():>5} 筆")
    print(f"  有影響 Cook D > 4/n　　　  {influential.sum():>5} 筆　（Cook D > 1 的有 {(cook > 1).sum()} 筆）")
    print(f"  原尺度箱型圖標記　　　　　 {boxplot_flag.sum():>5} 筆")
    print(f"  兩者交集　　　　　　　　　 {(boxplot_flag & influential).sum():>5} 筆"
          f"　→ 箱型圖標的有 {boxplot_flag.sum() - (boxplot_flag & influential).sum()} 筆其實沒影響，"
          f"真正有影響的有 {influential.sum() - (boxplot_flag & influential).sum()} 筆箱型圖沒抓到")
    return int(boxplot_flag.sum()), int(influential.sum()), int((boxplot_flag & influential).sum())


def self_check(rows, out_rows, broken_cols, normality, three_kinds):
    n = len(rows)

    # 一、只標記不刪除：原檔案的列數與這一步無關，且標記表不含任何處置以外的動作
    assert n == 5842, f"分析資料應為 5,842 列，實際 {n}"
    assert all(x["處置"] == "保留" for x in out_rows), "這一步不刪不改，處置一律是保留"

    # 二、原尺度規則會崩掉的欄，標記數正好等於「有花的人數」——證明它標的不是異常值
    # pm2–pm6 五個。另有 n_lodging 也是 IQR=0，但它是計數類、不在標記範圍內。
    assert len(broken_cols) == 5, f"四分位距為 0 的金額欄應有 5 個，實際 {len(broken_cols)}"
    for col, _, flagged, n_positive in broken_cols:
        assert flagged == n_positive, f"{col} 原尺度標 {flagged} 筆、有花的人 {n_positive} 人，兩者應相同"

    # 三、改用 log(有花的人) 之後，同樣那 7 欄的標記數大幅下降
    by_col = {}
    for x in out_rows:
        by_col[x["變數"]] = by_col.get(x["變數"], 0) + 1
    for col, _, flagged, _ in broken_cols:
        assert by_col.get(col, 0) < flagged * 0.2, \
            f"{col} 換到 log 尺度後標記數應大幅下降，實際 {by_col.get(col, 0)} vs {flagged}"

    # 四、常態性檢定的大樣本問題：小樣本不太拒絕，大樣本必然拒絕
    small_n_rate = dict(normality)[30]
    large_n_rate = dict(normality)[n]
    assert small_n_rate < 0.2 and large_n_rate == 1.0, \
        f"抽 30 人拒絕率應偏低（實際 {small_n_rate:.1%}）、全樣本應 100%（實際 {large_n_rate:.1%}）"

    # 五、箱型圖標的與真正有影響的，重疊不到一半——這是「不能只看單變量」的證據
    boxplot_flag, n_influential, n_overlap = three_kinds
    assert n_overlap < boxplot_flag * 0.5 and n_overlap < n_influential * 0.5, \
        f"箱型圖 {boxplot_flag} 筆、有影響 {n_influential} 筆、交集 {n_overlap} 筆，重疊不該過半"
    print(f"\n  自我檢查通過。只標記未刪除；5 個零膨脹金額欄在原尺度標的正是"
          f"「所有有花的人」；箱型圖與 Cook's D 的交集僅 {n_overlap}/{boxplot_flag}")


if __name__ == "__main__":
    rows, out_rows = main()
    broken_cols = evidence_raw_scale_breaks(rows)
    normality = evidence_large_n_rejects_normality(rows)
    three_kinds = evidence_three_kinds_differ(rows)
    self_check(rows, out_rows, broken_cols, normality, three_kinds)
