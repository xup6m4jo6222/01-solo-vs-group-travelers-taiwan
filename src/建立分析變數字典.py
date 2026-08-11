"""產出最終分析變數字典與值字典。

**骨架步驟 0（原始資料結構檢視）**的收尾。對照關係見 `DECISIONS.md` 的「骨架對照」。

跟「原始欄字典」是兩份不同的東西：

| | 原始欄字典 | 分析變數字典 |
|---|---|---|
| 對象 | 239 個原始欄 | 進模型的變數 |
| 用途 | 看懂原始資料 | 知道進模型的東西長什麼樣 |
| `sp1`–`sp35` | 35 列，名目尺度 | 1 列 `n_spots`，**比率尺度** |

衍生變數的尺度跟原料無關——複選題的原料是名目，收成計數之後是比率。

輸入：資料字典、組字典、缺失碼判定、代碼對照表
輸出：data/interim/分析變數字典.csv、data/interim/值字典.csv

跑法：python src/建立分析變數字典.py（前面四支都要先跑過）
"""

import re
import csv
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "interim"
RAW = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
OUT1 = D / "分析變數字典.csv"
OUT2 = D / "值字典.csv"

DROPPED_COLS = {
    "purp2", "ad_impact2", "ad_impact3", "money1_1", "p1_1",
    *[f"m6{i:02d}" for i in range(1, 11)],
    "hsat", "bsat", "gs", "btimes", "bprice",
    # 換匯完成後，幣別欄就沒有分析用途了：它記的是「用什麼幣別報帳」，
    # 是填答方式不是旅客特徵（83.6% 的人用新臺幣，含 76% 的日本人）。
    # 留在分析資料集裡遲早會被誰拿去跑迴歸。原幣要查就回 data/raw/。
    "dollar", "pdollar",
    *[f"gus{i}" for i in range(1, 9)],
    *[f"pit{i}" for i in range(1, 7)],
}

# 衍生變數。計數來自組字典，人均來自「金額 ÷ 該項消費人數」。
# 人均只做得出在臺六分項——預付沒有消費人數欄，見 DECISIONS.md。
PER_PERSON_ITEMS = [(f"money{i}", f"p{i}", f"money{i}_pp_usd") for i in range(1, 7)]

# 要依官方表 4-4-1 換算成美元的原始欄。換算後欄名加 _usd。
# `income` 是美元級距碼、`bprice` 是 1–9 觀感碼、`btimes` 是次數、`p1`–`p6` 是人數，
# 名字像金額但都不是，不在此列。
AMOUNT_COLS = {"money", *[f"money{i}" for i in range(1, 7)],
          "pmoney", *[f"pm{i}" for i in range(1, 7)]}


def load_csv(f):
    return list(csv.DictReader(open(D / f, encoding="utf-8-sig")))


def main():
    all_rows = list(csv.DictReader(open(RAW, encoding="utf-8-sig")))
    rows = [r for r in all_rows if r["purp1"].strip() == "1" or r["purp2"].strip() == "1"]
    dict_by_col = {r["欄名"]: r for r in load_csv("資料字典.csv")}
    group_rows = load_csv("組字典.csv")
    judgements = load_csv("缺失碼判定.csv")

    group_members = set()
    for g in group_rows:
        group_members |= {c for c in all_rows[0] if re.fullmatch(rf"{g['組名']}\d+", c)}

    actions = collections.defaultdict(list)
    for x in judgements:
        actions[x["變數"]].append(f"{x['來源']}→{x['處置']}")

    out_rows = []

    # 一、留下來的原始欄
    for c in all_rows[0]:
        if c in DROPPED_COLS or c in group_members:
            continue
        r = dict_by_col[c]
        amount_col = c in AMOUNT_COLS
        out_rows.append({
            # 金額欄換成美元之後改名。欄名帶單位是防呆——看到 money_usd 不會
            # 弄錯，看到 money 會。「原始欄名」欄留著給後續腳本回查原始資料用。
            "變數名": f"{c}_usd" if amount_col else c,
            "原始欄名": c,
            "來源": "原始欄", "語意": r["語意"],
            "尺度": r["尺度"], "目標型態": r["目標型態"],
            "單位": "美元(USD)" if amount_col else r["單位"],
            "值域": "" if amount_col else r["實際值域"],
            "缺失處置": "；".join(actions.get(c, [])) or "無缺失",
            "備註": (f"原幣別記在 {'pdollar' if c.startswith('p') else 'dollar'} 欄，"
                     "依官方表 4-4-1 換算" if amount_col else r["待確認"]),
        })

    # 二、複選題收成的計數。原料是名目，計數是比率——尺度變了。
    for g in group_rows:
        if not g["產出變數"]:
            continue
        new_name = g["產出變數"]
        source = "pm1–pm6 金額 > 0" if g["組名"] == "pit" else g["成員欄"]
        out_rows.append({
            "變數名": new_name, "原始欄名": "", "來源": f"衍生：{source} 計數",
            "語意": f"{g['題目']}的種類數",
            "尺度": "ratio", "目標型態": "數值", "單位": "項",
            "值域": f"0 ~ {g['計數最大']}",
            "缺失處置": "由成員欄計數而來，無獨立缺失",
            "備註": ("排除 999 不確定/無法回憶/拒答" if g["組名"] == "sp"
                     else ("改由 pm1–pm6 金額計數，pit1–pit6 已刪（冗餘）"
                           if g["組名"] == "pit" else "")),
        })

    # 三、人均金額。給穩健性檢查用，主模型仍用同行合計 + 控制同行人數。
    for amount_col, count_col, new_name in PER_PERSON_ITEMS:
        out_rows.append({
            "變數名": new_name, "原始欄名": "", "來源": f"衍生：{amount_col}_usd ÷ {count_col}",
            "語意": f"{dict_by_col[amount_col]['語意']}（每人）",
            "尺度": "ratio", "目標型態": "數值", "單位": "美元(USD)／人",
            "值域": "", "缺失處置": f"{amount_col} 空白＝該項花 0 元，人均亦為 0",
            "備註": "穩健性檢查用。主模型用同行合計並控制同行人數",
        })
    out_rows.append({
        "變數名": "spend_pp_usd", "原始欄名": "",
        "來源": "衍生：money1_pp_usd + … + money6_pp_usd",
        "語意": "在臺期間個人消費合計", "尺度": "ratio", "目標型態": "數值",
        "單位": "美元(USD)／人", "值域": "",
        "缺失處置": "六分項皆有對應人數欄，無缺口",
        "備註": "穩健性檢查的結果變數。預付部分無人數欄，不納入",
    })

    # 四、同行人數。問卷沒問「這趟幾個人同行」，只問了各分項由幾人共同支付，
    # 所以要建構。定義與理由見 DECISIONS.md「步驟二」。這是本專案的曝露變數。
    out_rows.append({
        "變數名": "party_size", "原始欄名": "",
        "來源": "衍生：p1–p6 中該項有花錢者的最大值",
        "語意": "同行人數（以共同消費人數推估）", "尺度": "ratio",
        "目標型態": "數值", "單位": "人", "值域": "1 ~ 9",
        "缺失處置": "六分項必有至少一項有花錢，無缺口",
        "備註": "曝露變數。取最大值而非最小值：最小值會把「兩人同行但某項各付各的」誤判為獨自",
    })
    out_rows.append({
        "變數名": "alone", "原始欄名": "",
        "來源": "衍生：同行人數 == 1",
        "語意": "是否獨自旅行（每一筆花費都只有自己付）", "尺度": "nominal",
        "目標型態": "無序 category", "單位": "", "值域": "0 ~ 1",
        "缺失處置": "同上", "備註": "曝露變數的二分版。含一個人自由行與一個人跟團兩種",
    })
    out_rows.append({
        "變數名": "party_size_median", "原始欄名": "",
        "來源": "衍生：p1–p6 中該項有花錢者的中位數（無條件進位）",
        "語意": "同行人數（中位數算法）", "尺度": "ratio",
        "目標型態": "數值", "單位": "人", "值域": "1 ~ 9",
        "缺失處置": "同上", "備註": "敏感度檢查用，不進主模型",
    })

    with open(OUT1, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    # 值字典：只留存活變數，且把判定為缺失的代碼排除掉。
    #
    # 起點是「疑似缺失碼」而不是「判定結果」，因為 判定缺失碼.py 只對**資料裡真的
    # 出現過**的代碼產生判定列。`s11`、`s32`、`s34` 的代碼 0＝沒有經驗在觀光樣本裡
    # 是 0 格，沒有判定列——若從判定結果起算，這三欄的 0 會被當成有效值留下來。
    # 一個代碼是不是缺失，取決於它的意思，不取決於這批樣本裡有沒有人選它。
    missing_codes = collections.defaultdict(set)
    for r in load_csv("資料字典.csv"):
        for x in r["疑似缺失碼"].split("｜"):
            if x:
                missing_codes[r["欄名"]].add(x.split("=", 1)[0])
    for x in judgements:                      # 判定為「其實有效」的再放回來（如 lc 的代碼 3）
        if x["來源"].startswith("代碼 ") and x["處置"] == "保留":
            missing_codes[x["變數"]].discard(x["來源"][3:])
    surviving = {r["變數名"] for r in out_rows}
    value_rows = []
    # 景點代碼在代碼對照表裡是一張共用表，缺失判定卻掛在 sp1、sp2… 各欄下，
    # 所以要把 sp 欄的缺失碼併過來（999 不確定/無法回憶/拒答就是這樣被排除的）。
    missing_codes["景點代碼"] = set().union(*(missing_codes[c] for c in missing_codes if re.fullmatch(r"sp\d+", c)))
    for r in load_csv("代碼對照表.csv"):
        v, code = r["變數名"], r["代碼"]
        if (v not in surviving and v != "景點代碼") or code in missing_codes.get(v, set()):
            continue
        value_rows.append({"變數名": v, "代碼": code, "標籤": r["標籤"],
                     "所屬縣市": r["所屬縣市"]})
    with open(OUT2, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["變數名", "代碼", "標籤", "所屬縣市"])
        w.writeheader()
        w.writerows(value_rows)

    source_counts = collections.Counter(r["來源"].split("：")[0] for r in out_rows)
    print(f"樣本：{len(all_rows)} → {len(rows)} 人（限縮為觀光目的）")
    print(f"寫出 {OUT1.relative_to(ROOT)}：{len(out_rows)} 個分析變數　{dict(source_counts)}")
    print(f"寫出 {OUT2.relative_to(ROOT)}：{len(value_rows)} 筆有效值對照")
    scale_counts = collections.Counter(r["尺度"] or "（未標）" for r in out_rows)
    print(f"  尺度分布：{dict(scale_counts)}")
    return out_rows, value_rows


def self_check(result):
    out_rows, value_rows = result
    by_var = {r["變數名"]: r for r in out_rows}
    assert "purp2" not in by_var and "gs" not in by_var and "pit1" not in by_var, "已刪的變數不該出現"
    assert "sp1" not in by_var and "att01" not in by_var, "複選題成員欄不該獨立出現"
    # 衍生計數的尺度是比率，跟原料的名目無關——這是兩份字典要分開的理由
    assert by_var["n_spots"]["尺度"] == "ratio", by_var["n_spots"]["尺度"]
    assert by_var["n_prepaid_items"]["來源"].startswith("衍生：pm1–pm6")
    assert by_var["spend_pp_usd"]["尺度"] == "ratio"
    assert "money6_usd" in by_var and "p6" in by_var, "購物費總額與其消費人數要留著"
    # 金額欄一律帶 _usd 後綴，且單位標成美元——欄名帶單位是換匯之後的防呆
    for c in AMOUNT_COLS:
        assert c not in by_var, f"{c} 換匯後應改名為 {c}_usd"
        assert by_var[f"{c}_usd"]["單位"] == "美元(USD)"
        assert by_var[f"{c}_usd"]["原始欄名"] == c
    # 名字像金額但不是的，不該被誤換
    for c in ("income", "p1"):
        assert c in by_var and f"{c}_usd" not in by_var, f"{c} 不是金額，不該換匯"
    # C2.2 購物服務觀感：與已刪的 gs 同一題組、同一群 820 人，86.0% 沒被問
    assert "btimes" not in by_var and "bprice" not in by_var, "C2.2 的兩欄應已刪除"
    # s11–s34 的代碼 0「沒有經驗」判為結構性無定義，不該留在有效值裡
    for c in ("s11", "s33", "ts"):
        assert not [v for v in value_rows if v["變數名"] == c and v["代碼"] == "0"], \
            f"{c} 的代碼 0 是「沒有經驗/沒有搭乘」，不該留在有效值裡"
    # 值字典裡不該出現已判定為缺失的代碼
    has_999 = [v for v in value_rows if v["變數名"] == "景點代碼" and v["代碼"] == "999"]
    assert not has_999, "999 已判定為缺失，不該留在有效值裡"
    print("  自我檢查通過")


if __name__ == "__main__":
    self_check(main())
