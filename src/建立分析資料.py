"""把處置實際套上去，產出分析用的資料集。

**骨架步驟 0 到 2 的對照實作**——把前面幾支的判定實際套上去。對照關係見 `DECISIONS.md` 的「骨架對照」。

前面幾支都只是「認出這格是什麼」，一格資料都沒有改動過。
這支是**第一支真的動資料的腳本**——填 0、設 NaN、刪列、收成衍生變數。

原始檔 `data/raw/` 永遠唯讀，改動只發生在 `data/processed/`，隨時可以整包重跑。

處置的來源分兩層，分開寫是因為它們的性質不同：

| 層 | 誰決定 | 例 |
|---|---|---|
| `缺失碼判定.csv` 的「處置」欄 | 資料本身（零例外的對應驗證） | `utax` 空白＝沒買東西＝填 0 |
| 本檔的 `二C處置` | 使用者在步驟 2C 拍板 | 人口變數拒答者整列刪 |

## 這支產出的是「對照版」，不是正本

同一套前處理有兩份獨立實作：`notebooks/01`–`03` 一份，這一條 src 管線一份。
兩份走不同的路（notebook 分三步、留下中間檔；這裡從 raw 一次做完），
**結果必須逐格相同**——那是這個專案最強的一項驗證，比任何單獨的 assert 都硬。

所以正本是 notebook 產出的 `data/processed/分析用資料.csv`，
這支寫到 `data/interim/對照_分析用資料.csv`。兩邊不搶同一個檔名，
由 `src/兩條管線一致.py` 比對。

**先前兩邊寫同一個檔名，誰後跑誰覆蓋，而且沒有任何提示。**

輸入：data/raw/…_原始資料.csv、data/interim/{缺失碼判定,分析變數字典,組字典}.csv
輸出：data/interim/對照_分析用資料.csv

跑法：python src/建立分析資料.py（前面六支都要先跑過）
"""

import re
import csv
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
D = ROOT / "data" / "interim"
OUT = ROOT / "data" / "interim" / "對照_分析用資料.csv"

SP = [f"sp{i}" for i in range(1, 36)]
UNKNOWN_SPOT = "999"

# 步驟 2C 由使用者拍板的三個處置。判定表說「這格沒有有效值」，這裡說「所以怎麼辦」。
USER_DECISIONS = {
    # 其他 18 個活動欄都填了 0/1，只有「其他」留白。勾選題留白就是沒勾，
    # 這其實是結構性零不是缺失。影響 1 人，他的活動數是 6 而不是未知。
    ("act19", "空白"): "0",
    # 景點填了「不確定/無法回憶」的人，景點數是未知，不是 0 也不是 1。
    ("sp1", "代碼 999"): "NaN",
    ("spfav", "代碼 999"): "NaN",
}

# 人口變數拒答者整列刪。缺的是控制變數不是結果變數，而且只有 8 人（0.14%），
# 完整個案分析的迴歸係數不會偏。理由見 DECISIONS.md。
DROP_ROW_COLS = {"educ", "income", "occup"}

# ── 幣別換算 ──────────────────────────────────────────────────────────
# 官方表 4-4-1（113 年中央銀行年平均匯率），逐字轉錄自 611 頁報告 p.155。
#
# **這張表的方向不一致，是整個前處理最容易安靜出錯的地方。**
# 看括號裡的標記：
#   XXX/USD → 1 美元 = X 單位該幣別 → 換美元用「除」（12 種）
#   USD/XXX → 1 單位該幣別 = X 美元 → 換美元用「乘」（英鎊、澳幣、歐元）
# 三個反向的若也用除法，1,000 歐元會算成 924 美元（正確是 1,082），差 17%，
# 而且不會報錯、不會有警訊。
# 鍵一律用**官方表的原文寫法**，不用資料的寫法。這樣這張表可以逐字拿去跟
# 報告 p.155 核對——先前說過，方向標記的唯一保障就是對照原文，
# 若把鍵改成資料的寫法，核對時要一邊比對一邊心算換名，那條保障就鬆了。
# 資料的寫法靠下面的 幣別同義詞 對上來。
RATES = {
    "新臺幣": (32.108, "除"),      # NTD/USD
    "日圓": (151.37, "除"),        # JPY/USD
    "英鎊": (1.2781, "乘"),        # USD/GBP  ← 反向
    "港幣": (7.8038, "除"),        # HKD/USD
    "韓元": (1363.4, "除"),        # KRW/USD
    "加拿大幣": (1.3694, "除"),     # CAD/USD
    "新加坡元": (1.3362, "除"),     # SGD/USD
    "人民幣": (7.1975, "除"),       # CNY/USD
    "澳幣": (0.6599, "乘"),        # USD/AUD  ← 反向
    "印尼盾": (15855.4, "除"),      # IDR/USD
    "泰銖": (35.294, "除"),        # THB/USD
    "馬來西亞幣": (4.5764, "除"),    # MYR/USD
    "菲律賓披索": (57.291, "除"),    # PHP/USD
    "歐元": (1.0824, "乘"),        # USD/EUR  ← 反向
    "越南盾": (24164.9, "除"),      # VND/USD
    "美元": (1.0, "除"),           # 本幣，官方表未列
}

# 步驟 H 文字正規化：資料的寫法 → 官方表的寫法。三組都是真的在用（見 self_check）。
# 不列出來的話，比對會靜默失敗——查無此幣別，金額就變成 NaN，不會報錯。
CURRENCY_ALIASES = {
    "新台幣": "新臺幣",       # 資料用「台」，官方表用「臺」。6,669 筆
    "馬幣": "馬來西亞幣",      # 資料用簡稱，官方表用全稱。61 筆
    "澳元": "澳幣",          # `dollar` 欄寫「澳幣」、`pdollar` 欄寫「澳元」，同一種幣別
}

# 官方表 4-4-1 沒有收錄的幣別。列出來是為了讓「查無匯率」跟「漏了正規化」分得開——
# 沒有這張清單的話，兩者都只會表現成金額變 NaN，看不出是哪一種。
NO_OFFICIAL_RATE = {"瑞士法郎", "澳門葡幣", "印度盧比", "捷克克朗", "荷屬安地列斯盾",
              "波蘭茲羅提", "紐西蘭元"}

COLS_TO_CONVERT = {"money", *[f"money{i}" for i in range(1, 7)],
            "pmoney", *[f"pm{i}" for i in range(1, 7)]}


def verify_normalization(rows):
    """步驟 H 的驗收：每一種幣別寫法都要有歸屬，而且三組同義詞都要真的在用。

    沒有這一條的話，「漏了一組同義詞」跟「官方表沒收錄這個幣別」會表現成同一件事
    ——金額變 NaN，不報錯。前者是 bug，後者是已知限制，混在一起就查不出來。
    """
    seen = collections.Counter(r[c].strip() for r in rows
                               for c in ("dollar", "pdollar") if r[c].strip())
    unmapped = [k for k in seen
              if CURRENCY_ALIASES.get(k, k) not in RATES and k not in NO_OFFICIAL_RATE]
    assert not unmapped, (f"這些幣別寫法既查不到匯率、也不在已知的未收錄清單裡，"
                        f"可能是漏了一組正規化：{unmapped}")

    alias_hits = {old: seen[old] for old in CURRENCY_ALIASES}
    unused_aliases = [k for k, v in alias_hits.items() if not v]
    assert not unused_aliases, (f"這些同義詞從未被觸發，是死碼不是正規化：{unused_aliases}。"
                        "匯率表的鍵要用官方表的原文寫法，資料的寫法才會走到這裡")
    print("  文字正規化驗證：" + "、".join(f"{k}→{v}（{alias_hits[k]} 筆）"
                                          for k, v in CURRENCY_ALIASES.items()))


def to_usd(amount, currency):
    """依官方表 4-4-1 換成美元。查無匯率回 None。

    0 元不必查匯率——任何幣別的 0 都是 0 美元。這讓沒預付的 2,814 人
    （pdollar 為空）不會因為查不到幣別而變成 NaN。
    """
    if amount is None:
        return None
    if amount == 0:
        return 0.0
    entry = RATES.get(CURRENCY_ALIASES.get(currency, currency))
    if entry is None:
        return None
    rate, direction = entry
    return amount * rate if direction == "乘" else amount / rate


def to_float(v):
    """金額欄被存成含千分位的文字，直接算會出錯。"""
    v = v.strip().replace(",", "")
    return float(v) if v else None


def load_tourism_rows():
    all_rows = list(csv.DictReader(open(RAW, encoding="utf-8-sig")))
    return [r for r in all_rows if r["purp1"].strip() == "1" or r["purp2"].strip() == "1"]


def load_judgements():
    return {(r["變數"], r["來源"]): r
            for r in csv.DictReader(open(D / "缺失碼判定.csv", encoding="utf-8-sig"))}


def apply_cell_action(row, col, judgements):
    """一格原始值 → 處置後的值。None 代表 NaN（寫進 CSV 是空字串）。"""
    v = row[col].strip()
    judge_key = (col, "空白" if not v else f"代碼 {v}")
    action = USER_DECISIONS.get(judge_key) or (judgements[judge_key]["處置"] if judge_key in judgements else "保留")
    return {"0": "0", "NaN": None, "保留": v, "不逐欄處理": v}[action]


def drop_reason(row, judgements):
    """整列刪的兩種理由。回傳刪除理由，沒有就回 None。"""
    missing_cols = [c for c in DROP_ROW_COLS
          if judgements.get((c, f"代碼 {row[c].strip()}"), {}).get("類型") == "真缺失"]
    if missing_cols:
        return f"人口變數拒答：{'、'.join(sorted(missing_cols))}"
    # 官方表 4-4-1 沒收錄的幣別 → 金額換不出來。使用者裁定整列刪，
    # 讓資料集有一條乾淨的性質：每一列的金額都是完整可換算的。見 DECISIONS.md
    bad_currency = [f"{c}={row[c].strip()}" for c in ("dollar", "pdollar")
            if row[c].strip() and CURRENCY_ALIASES.get(row[c].strip(),
                                                row[c].strip()) not in RATES]
    return f"幣別無官方匯率：{'、'.join(bad_currency)}" if bad_currency else None


def count_spots(row):
    """去重、排除 999。填過 999 的人景點數未知，回 None。"""
    values = [row[c].strip() for c in SP if row[c].strip()]
    if UNKNOWN_SPOT in values:
        return None
    return len(set(values))          # ID 2373 把景點 874 填了兩次，去重後 26 種


def count_checked(row, prefix, cols):
    """複選題的 0/1 旗標收成計數。任一格是 NaN 就算不出來。"""
    values = [apply_cell_action(row, c, judgements) for c in cols]
    return None if any(v is None for v in values) else sum(1 for v in values if v == "1")


def build_row(row, analysis_vars, group_cols, judgements):
    out = {}
    for v in analysis_vars:
        name, source, raw_col = v["變數名"], v["來源"], v["原始欄名"]
        if source == "原始欄":
            values = apply_cell_action(row, raw_col, judgements)
            if raw_col in COLS_TO_CONVERT:
                currency_name = row["pdollar" if raw_col.startswith("p") else "dollar"].strip()
                out[name] = to_usd(to_float(values) if values is not None else None, currency_name)
            else:
                out[name] = values
        elif name == "n_spots":
            out[name] = count_spots(row)
        elif name == "n_prepaid_items":
            out[name] = sum(1 for i in range(1, 7) if (to_float(row[f"pm{i}"]) or 0) > 0)
        elif name.startswith("n_"):
            out[name] = count_checked(row, name, group_cols[name])
        elif re.fullmatch(r"money[1-6]_pp_usd", name):
            # 換匯與除法可交換，先換後除跟先除後換結果相同
            i = name[5]
            amount_usd, n_payers = out[f"money{i}_usd"], to_float(row[f"p{i}"]) or 0.0
            out[name] = None if amount_usd is None else (0.0 if amount_usd == 0 else (amount_usd / n_payers if n_payers else None))
        elif name == "spend_pp_usd":
            per_item = [out[f"money{i}_pp_usd"] for i in range(1, 7)]
            out[name] = None if any(x is None for x in per_item) else sum(per_item)
        elif name in ("party_size", "alone", "party_size_median"):
            counts = payer_counts_where_spent(out, row)
            if name == "party_size":
                out[name] = max(counts) if counts else None
            elif name == "alone":
                out[name] = None if not counts else int(max(counts) == 1)
            else:
                out[name] = median_ceil(counts) if counts else None
    return out


def payer_counts_where_spent(out, row):
    """六個在臺分項裡，該項真的有花錢的，回傳它的共同消費人數。

    沒花錢的項目人數為 0，那個 0 是「這項沒發生」不是「零個人付」，
    納進來會把 min 拉成 0、把中位數壓低。所以只取有花錢的。
    """
    counts = []
    for i in range(1, 7):
        amount_usd = out.get(f"money{i}_usd")
        n_payers = to_float(row[f"p{i}"])
        if amount_usd is not None and amount_usd > 0 and n_payers and n_payers > 0:
            counts.append(int(n_payers))
    return counts


def median_ceil(counts):
    """中位數遇到偶數個項目會出現 1.5 這種值。人數是整數，無條件進位。

    往上進而不是往下：1.5 進成 2 的意思是「至少有一項是兩個人付的」，
    往下捨會把那個人歸進獨自旅行，與最大值版的語意衝突。
    """
    s = sorted(counts)
    n = len(s)
    mid = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    return int(mid) if float(mid).is_integer() else int(mid) + 1


def main():
    global judgements
    rows = load_tourism_rows()
    judgements = load_judgements()
    analysis_vars = list(csv.DictReader(open(D / "分析變數字典.csv", encoding="utf-8-sig")))
    group_rows = list(csv.DictReader(open(D / "組字典.csv", encoding="utf-8-sig")))
    group_cols = {g["產出變數"]: [c for c in rows[0] if re.fullmatch(rf"{g['組名']}\d+", c)]
              for g in group_rows if g["產出變數"]}

    kept, dropped = [], []
    for r in rows:
        reason = drop_reason(r, judgements)
        (dropped if reason else kept).append((r["ID"], reason))
        if not reason:
            kept[-1] = build_row(r, analysis_vars, group_cols, judgements)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_fieldnames = [v["變數名"] for v in analysis_vars]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fieldnames)
        w.writeheader()
        for x in kept:
            w.writerow({k: ("" if v is None else v) for k, v in x.items()})

    print(f"觀光目的樣本 {len(rows)} 人")
    print(f"整列刪 {len(dropped)} 人：")
    for ID, reason in dropped:
        print(f"    ID {ID:<6} {reason}")
    print(f"\n寫出 {OUT.relative_to(ROOT)}：{len(kept)} 列 × {len(out_fieldnames)} 欄")

    n_none = collections.Counter(k for x in kept for k, v in x.items() if v is None)
    print("\n處置後仍為 NaN 的欄（這是刻意留的，不是漏處理）：")
    for k, n in n_none.most_common():
        print(f"    {k:<16}{n:>6} 格　{n / len(kept):.1%}")

    # 換匯的逐幣別檢查。方向若弄反，該幣別的中位數會跟其他幣別差一大截。
    print("\n各幣別換算後的在臺消費中位數（美元）——差一個數量級就是方向弄反了：")
    by_currency = collections.defaultdict(list)
    for x, r in zip(kept, [r for r in rows if r["ID"] in {y["ID"] for y in kept}]):
        if x["money_usd"] is not None:
            by_currency[r["dollar"].strip()].append(x["money_usd"])
    for currency_name, vals in sorted(by_currency.items(), key=lambda kv: -len(kv[1])):
        s = sorted(vals)
        direction = RATES.get(CURRENCY_ALIASES.get(currency_name, currency_name), ("", ""))[1]
        print(f"    {currency_name:<8}n={len(s):<5} 中位數 {s[len(s) // 2]:>10,.0f}　（{direction}）")
    return rows, kept, dropped


def self_check(rows, kept, dropped):
    n = len(kept)
    verify_normalization(rows)

    # 一、重複值：2D 查過零重複，這裡鎖住，之後資料若被換掉會立刻紅
    ids = [x["ID"] for x in kept]
    assert len(set(ids)) == len(ids), "ID 有重複"
    without_id = [tuple(sorted((k, str(v)) for k, v in x.items() if k != "ID")) for x in kept]
    assert len(set(without_id)) == len(without_id), "除 ID 外有完全相同的列"

    # 二、整列刪兩批：8 個人口變數拒答者（與原檔案決策 2C-1 一致）
    #     ＋ 6 個幣別無官方匯率者。兩批無重疊。
    refusals = [x for x in dropped if x[1].startswith("人口變數拒答")]
    no_rate = [x for x in dropped if x[1].startswith("幣別無官方匯率")]
    assert (len(refusals), len(no_rate)) == (8, 6), \
        f"該刪 8 拒答 + 6 無匯率，實際 {len(refusals)} + {len(no_rate)}"
    assert n == 5842, f"處置後該剩 5,842 人，實際 {n} 人"

    # 三、景點數去重（ID 2373 把景點 874 填了兩次，27 格 → 26 種）
    r2373 = next(r for r in rows if r["ID"] == "2373")
    assert len([r2373[c] for c in SP if r2373[c].strip()]) == 27
    assert next(x for x in kept if x["ID"] == "2373")["n_spots"] == 26, \
        "ID 2373 的景點數沒去重"

    # 四、跳答填 0 真的填進去了，不是留空
    assert all(x["utax"] is not None for x in kept), "utax 不該還有 NaN"
    assert all(x["agwhy"] is not None for x in kept), "agwhy 不該還有 NaN"
    # 鎖住的是「限縮樣本裡有 174 格」這個不會變的事實；留下來幾格由資料推導，
    # 因為被整列刪的人裡有幾個剛好是 utax 空白者，會隨刪除規則改變。
    assert sum(1 for r in rows if not r["utax"].strip()) == 174, \
        "限縮樣本的 utax 空白應為 174 格"
    kept_ids = {x["ID"] for x in kept}
    original_rows = [r for r in rows if r["ID"] in kept_ids]
    expected = sum(1 for r in original_rows if r["utax"].strip() in ("0", ""))
    assert sum(1 for x in kept if x["utax"] == "0") == expected, \
        f"utax 的 0 應為原本的 0 加上跳答補的空白共 {expected} 人"

    # 五、刻意留的 NaN 只剩兩種來源：結構性無定義（taxc、s 系列代碼 0）、
    #     景點填 999 的 1 人。金額欄不該再有 NaN——換不了的 6 人已整列刪。
    S = [f"s{i}" for i in (11, 12, 13, 14, 21, 22, 23, 31, 32, 33, 34)]
    expected_na_cols = {"taxc", "n_spots", "spfav", *S}
    na_cols = {k for x in kept for k, v in x.items() if v is None}
    assert na_cols <= expected_na_cols, f"NaN 出現在預期外的欄位：{sorted(na_cols - expected_na_cols)}"
    amount_cols = [k for k in kept[0] if k.endswith("_usd")]
    assert not [x for x in kept for k in amount_cols if x[k] is None], \
        "金額欄不該有 NaN——換不了的人已整列刪，每一列的金額都該是完整可換算的"

    # 滿意度量表是 1–5，代碼 0「沒有經驗」不是 0 分。混進去算平均會把沒經驗的人
    # 算成比「非常不滿意」還糟。設 NaN 之後，這 11 欄不該再出現任何 0。
    assert not [x for x in kept for k in S if x[k] == "0"], "s 系列還有代碼 0 沒轉成 NaN"
    # 同上：鎖住限縮樣本的 264 格 / 220 人，留下來幾格由資料推導。
    assert (sum(1 for r in rows for k in S if r[k].strip() == "0"),
            sum(1 for r in rows if any(r[k].strip() == "0" for k in S))) == (264, 220), \
        "限縮樣本的 s 系列代碼 0 應為 264 格 / 220 人"
    s_na_cells = sum(1 for x in kept for k in S if x[k] is None)
    s_na_people = sum(1 for x in kept if any(x[k] is None for k in S))
    expected_na = sum(1 for r in original_rows for k in S if r[k].strip() == "0")
    assert (s_na_cells, expected_na) == (expected_na, s_na_cells), "s 系列的 NaN 格數與原始的代碼 0 格數對不上"
    print(f"  s 系列「沒有經驗」設 NaN：限縮樣本 264 格 / 220 人，"
          f"整列刪之後留下 {s_na_cells} 格 / {s_na_people} 人")
    assert sum(1 for x in kept if x["n_spots"] is None) == 1, \
        "填過 999 的 2 人中，1 人已因拒答被刪，該剩 1 人景點數未知"
    # 換不了的 6 人已整列刪，留下來的不該還有任何一個
    assert not [x for x in kept if x["money_usd"] is None or x["pmoney_usd"] is None], \
        "換不了幣別的人應已整列刪，留下來的不該還有算不出的金額"

    # 六、六分項人均加總 ＝ 在臺消費_人均（浮點誤差容忍 0.01）
    comparable = [x for x in kept if x["spend_pp_usd"] is not None]
    n_bad = sum(1 for x in comparable
             if abs(sum(x[f"money{i}_pp_usd"] for i in range(1, 7))
                    - x["spend_pp_usd"]) > 0.01)
    assert n_bad == 0, f"{n_bad} 筆人均加總對不上"

    # 七、換匯的方向沒弄反——用官方公布值當外部錨點。
    #     官方：113 年來臺旅客平均每人每日消費 182.83 美元（含預付、除以共同消費
    #     人數與停留夜數）。本專案不重現官方的截尾平均法，只檢查量級對不對得上。
    per_person_per_night = sorted(x["spend_pp_usd"] / float(x["stay"])
                      for x in comparable if float(x["stay"]) > 0)
    median_value = per_person_per_night[len(per_person_per_night) // 2]
    assert 30 < median_value < 400, \
        f"每人每日消費中位數 {median_value:.1f} 美元，離官方的 182.83 太遠，換匯方向可能弄反"
    print(f"\n  外部錨點：每人每日在臺消費中位數 {median_value:.1f} 美元"
          f"（官方公布 182.83，算法不同故不會相等，只看量級）")

    # 八、同行人數是曝露變數，錯了整篇都錯，檢查寫得比別的欄嚴。
    assert not [x for x in kept if x["party_size"] is None], \
        "同行人數不該有缺失：每個人至少有一個在臺分項有花錢"
    assert all(1 <= x["party_size"] <= 9 for x in kept), "同行人數超出 1~9"
    assert all(x["alone"] == int(x["party_size"] == 1) for x in kept), \
        "獨自 與 同行人數==1 不一致"
    # 中位數版必定介於 min 與 max 之間，而 max 就是主版本
    assert all(x["party_size_median"] <= x["party_size"] for x in kept), \
        "中位數版不該大於最大值版"
    # 有花錢的分項，人均金額必定算得出來——反過來說，人數為 0 卻有金額是矛盾
    contradictions = [x for x in kept for i in range(1, 7)
            if x[f"money{i}_usd"] and x[f"money{i}_usd"] > 0
            and x[f"money{i}_pp_usd"] is None]
    assert not contradictions, f"{len(contradictions)} 筆有金額卻算不出人均，人數欄有問題"
    n_alone = sum(x["alone"] for x in kept)
    n_agree = sum(1 for x in kept if x["alone"] == int(x["party_size_median"] == 1))
    print(f"  同行人數：獨自 {n_alone} 人（{n_alone/len(kept):.1%}）、"
          f"結伴 {len(kept)-n_alone} 人；與中位數版的分組一致率 {n_agree/len(kept):.1%}")

    print("  自我檢查通過。零重複、刪 8 拒答 + 6 無匯率、景點數已去重、"
          "跳答已填 0、金額欄零 NaN、人均加總一致、同行人數三欄互洽")


if __name__ == "__main__":
    self_check(*main())
