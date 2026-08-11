"""把「這格沒有有效值」盤成兩張表：一張逐人，一張逐變數。

**骨架步驟 2A（缺失值標記與量化）**——骨架明文要求的「缺失診斷表」。對照關係見 `DECISIONS.md` 的「骨架對照」。

`判定缺失碼.py` 回答的是「這格算不算有效值」，一列一個代碼。
這支回答的是**分析要用的那 79 個變數各自剩多少人可用、缺的那幾個人是誰**。

兩張表分開，因為它們回答不同的問題：

| 表 | 回答 | 檔案 |
|---|---|---|
| 真缺失清單 | 被問了卻沒有答案的，是哪幾個人、缺哪一欄 | `真缺失清單.csv` |
| 缺失盤點 | 每個分析變數還剩多少人可用，少掉的是哪一種少 | `缺失盤點.csv` |

**三種「沒有值」要分開數**，混在一起算成一個缺失率會同時嚇人又講不清楚：

- **真缺失**：他被問了但不答／答不出來。這才是統計意義上的缺失
- **結構性無定義**：他沒被問，而且 0 不是合理答案（沒用過退稅的人沒有「手續簡不簡便」）
- **跳答填 0**：他沒被問，因為答案必然是「沒有」（沒買東西就沒使用退稅）

輸入：data/raw/…_原始資料.csv、data/interim/缺失碼判定.csv、data/interim/分析變數字典.csv
輸出：data/interim/真缺失清單.csv、data/interim/缺失盤點.csv

跑法：python src/缺失盤點.py（需先跑過 判定缺失碼.py 與 建立分析變數字典.py）
"""

import csv
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
JUDGE_PATH = ROOT / "data" / "interim" / "缺失碼判定.csv"
VAR_DICT_PATH = ROOT / "data" / "interim" / "分析變數字典.csv"
OUT_PERSON = ROOT / "data" / "interim" / "真缺失清單.csv"
OUT_COLUMN = ROOT / "data" / "interim" / "缺失盤點.csv"

SP = [f"sp{i}" for i in range(1, 36)]


def load_tourism_rows():
    """樣本限縮為觀光目的旅客。理由見 DECISIONS.md。"""
    all_rows = list(csv.DictReader(open(RAW, encoding="utf-8-sig")))
    return [r for r in all_rows if r["purp1"].strip() == "1" or r["purp2"].strip() == "1"]


def load_judgements():
    """(變數, 來源) → 判定。來源是「空白」或「代碼 N」。"""
    return {(r["變數"], r["來源"]): r
            for r in csv.DictReader(open(JUDGE_PATH, encoding="utf-8-sig"))}


def cell_status(row, col, judgements):
    """一格值 → 有效 / 真缺失 / 結構性無定義 / 跳答填0 / 沒有更多。"""
    v = row[col].strip()
    judgement = judgements.get((col, "空白" if not v else f"代碼 {v}"))
    if judgement is None:
        return "有效"
    return {
        "真缺失": "真缺失",
        "跳答－無沒意義": "結構性無定義",
        "跳答－無有意義": "跳答填0",
        "沒有更多": "沒有更多",
        "其實有效": "有效",
    }[judgement["類型"]]


def build_true_missing_list(rows, judgements):
    """一列一格：誰、哪一欄、為什麼沒有值。

    衍生變數不另外列——它們的缺失完全繼承自成員欄，列兩次會重複計數。
    但要標出「這格會讓哪個衍生變數也算不出來」，那是 2C 真正要決定的事。
    """
    derived_affected = {"act19": "n_activities"} | {c: "n_spots" for c in SP}
    out = []
    for r in rows:
        for col in r:
            if cell_status(r, col, judgements) != "真缺失":
                continue
            judgement = judgements[(col, "空白" if not r[col].strip() else f"代碼 {r[col].strip()}")]
            out.append({
                "ID": r["ID"], "變數": col, "語意": judgement["語意"],
                "來源": judgement["來源"], "標籤": judgement["標籤"],
                "連帶影響的衍生變數": derived_affected.get(col, ""),
            })
    return out


def build_missing_inventory(rows, judgements, analysis_vars):
    """一列一個分析變數：還剩多少人可用，少掉的是哪一種少。"""
    n = len(rows)
    out = []
    for v in analysis_vars:
        # 金額欄換算成美元後改了名（money → money_usd），回查原始資料要用原始欄名
        col = v["原始欄名"] or v["變數名"]
        if v["來源"] != "原始欄":
            # 衍生變數的可用人數 ＝ 其成員欄全部有值的人數。
            members = {"n_spots": SP, "n_activities": [f"act{i}" for i in range(1, 20)]}.get(v["變數名"])
            if members is None:
                out.append({"變數": v["變數名"], "語意": v["語意"], "來源": v["來源"],
                           "可用人數": n, "可用率": "100.0%", "真缺失": 0,
                           "結構性無定義": 0, "跳答填0": 0,
                           "備註": "成員欄無真缺失，計數必然算得出來"})
                continue
            n_bad = sum(1 for r in rows
                     if any(cell_status(r, c, judgements) == "真缺失" for c in members))
            out.append({"變數": v["變數名"], "語意": v["語意"], "來源": v["來源"],
                       "可用人數": n - n_bad, "可用率": f"{(n - n_bad) / n:.1%}",
                       "真缺失": n_bad, "結構性無定義": 0, "跳答填0": 0,
                       "備註": "成員欄有真缺失，計數就算不準"})
            continue

        c = collections.Counter(cell_status(r, col, judgements) for r in rows)
        usable = n - c["真缺失"] - c["結構性無定義"]
        out.append({
            "變數": v["變數名"], "語意": v["語意"], "來源": "原始欄",
            "可用人數": usable, "可用率": f"{usable / n:.1%}",
            "真缺失": c["真缺失"], "結構性無定義": c["結構性無定義"],
            "跳答填0": c["跳答填0"],
            "備註": v["缺失處置"],
        })
    return out


def main():
    rows = load_tourism_rows()
    judgements = load_judgements()
    analysis_vars = list(csv.DictReader(open(VAR_DICT_PATH, encoding="utf-8-sig")))
    n = len(rows)
    print(f"觀光目的樣本 {n} 人 × 分析變數 {len(analysis_vars)} 個\n")

    person_rows = build_true_missing_list(rows, judgements)
    col = build_missing_inventory(rows, judgements, analysis_vars)

    for path, data in [(OUT_PERSON, person_rows), (OUT_COLUMN, col)]:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print(f"寫出 {path.relative_to(ROOT)}：{len(data)} 列")

    print(f"\n【2A】真缺失 {len(person_rows)} 格，散在 {len({x['ID'] for x in person_rows})} 個人身上")
    for var, n_cells in collections.Counter(x["變數"] for x in person_rows).most_common():
        meaning = next(x["語意"] for x in person_rows if x["變數"] == var)
        print(f"  {var:<8}{meaning:<12}{n_cells:>3} 格")

    print(f"\n【2B】結構性無定義（沒被問，而且 0 不是合理答案）")
    for x in sorted(col, key=lambda x: -x["結構性無定義"]):
        if x["結構性無定義"]:
            print(f"  {x['變數']:<8}{x['語意']:<14}"
                  f"少 {x['結構性無定義']:>5} 人，剩 {x['可用人數']:>5} 人可用"
                  f"（{x['可用率']}）")

    low_usable = [x for x in col if x["可用人數"] < n and not x["結構性無定義"]]
    print(f"\n【2B】只受真缺失影響、不滿 {n} 人的變數")
    for x in sorted(low_usable, key=lambda x: x["可用人數"]):
        print(f"  {x['變數']:<8}{x['語意']:<14}剩 {x['可用人數']:>5} 人（{x['可用率']}）")
    return rows, judgements, person_rows, col


def describe_mechanism(rows, judgements, person_rows):
    """2B：缺失是隨機的，還是某一種人特別容易缺？

    真缺失只剩 15 格，任何檢定都沒有檢定力，所以不跑檢定，直接把人列出來看。
    真正值得看的是結構性無定義——那不是隨機不隨機的問題，是「留下來的是誰」。
    """
    n = len(rows)
    missing_ids = {x["ID"] for x in person_rows}
    print(f"\n【2B】真缺失的機制：{len(missing_ids)} 人 / {n} 人 = {len(missing_ids) / n:.2%}")
    print("  人數太少，MCAR 檢定與任何交叉表都算不出可信的東西，改為逐人列出：")
    for ID in sorted(missing_ids, key=int):
        cols = [x["變數"] for x in person_rows if x["ID"] == ID]
        r = next(x for x in rows if x["ID"] == ID)
        print(f"    ID {ID:<6} 缺 {'、'.join(cols):<28} "
              f"居住地碼 {r['resid']:<3} 年齡碼 {r['age']:<3} 性別碼 {r['gender']}")

    def median(vals):
        s = sorted(vals)
        return s[len(s) // 2] if s else 0

    def amount(r, c):
        v = r[c].strip().replace(",", "")
        return float(v) if v else 0.0

    print("\n【2B】結構性無定義的機制：留下來的是誰")
    with_refund = [r for r in rows if r["utax"].strip() == "1"]
    print(f"  taxc（退稅手續簡不簡便）只有用過退稅的 {len(with_refund)} 人有定義。")
    without_refund = [r for r in rows if r["utax"].strip() != "1"]
    print(f"    購物費中位數：用過退稅者 {median([amount(r, 'money6') for r in with_refund]):,.0f}"
          f"　沒用過的 {len(without_refund)} 人 {median([amount(r, 'money6') for r in without_refund]):,.0f}")
    print("    → 有定義的那群人購物金額明顯較高，不是全體的縮影。"
          "用 taxc 做任何分析，結論只適用於會買到需要退稅的旅客。")
    with_prepay = [r for r in rows if r["pmoney"].strip()]
    print(f"  pdollar（預付幣別）只有預付過的 {len(with_prepay)} 人有定義"
          f"（{len(with_prepay) / n:.1%}）。")
    print("    → 幣別欄本來就只是換匯用的輔助欄，不當分析變數，這個缺口不影響結論。")


def cell_category_stats(rows, judgements, analysis_vars):
    """對外要講的那組數字：空格佔 27.8%，但真缺失只有 15 格。

    範圍是「分析要用到的 118 個原始欄位」——64 個直接用的，
    加上衍生變數的成員欄。依設計理由刪掉的欄位不算在內。
    """
    col_set = ({v["原始欄名"] for v in analysis_vars if v["來源"] == "原始欄"}
            | set(SP) | {f"act{i}" for i in range(1, 20)})
    n_total_cells = len(rows) * len(col_set)
    c = collections.Counter(cell_status(r, col, judgements) for r in rows for col in col_set)
    n_blank_cells = sum(1 for r in rows for col in col_set if not r[col].strip())
    n_complete_rows = sum(1 for r in rows if all(r[col].strip() for col in col_set))

    print(f"\n【對外講法】{len(rows)} 人 × {len(col_set)} 欄 = {n_total_cells:,} 格")
    print(f"  空格 {n_blank_cells:,} 格（{n_blank_cells / n_total_cells:.1%}）；"
          f"一格都不空的人：{n_complete_rows} 人")
    for category, n_cells in c.most_common():
        print(f"    {category:<10}{n_cells:>10,}")
    return c, n_blank_cells, n_complete_rows, n_total_cells


def self_check(rows, judgements, person_rows, col, stats):
    n = len(rows)
    inventory = {x["變數"]: x for x in col}
    c, n_blank_cells, n_complete_rows, n_total_cells = stats

    # 〇、對外講法的三個數字。寫進 DECISIONS.md 的就是這三個，改了要一起改
    assert n_complete_rows == 0, \
        f"「每個人都至少有一格是空的」不成立，有 {n_complete_rows} 人一格不空"
    assert abs(n_blank_cells / n_total_cells - 0.284) < 0.001, f"空格比例應為 28.4%，實際 {n_blank_cells / n_total_cells:.1%}"
    assert c["真缺失"] == 15, f"真缺失應為 15 格，實際 {c['真缺失']} 格"
    assert c["結構性無定義"] == 4738, f"結構性無定義應為 4,738 格，實際 {c['結構性無定義']:,}"

    # 一、兩張表要對得起來：逐人清單的格數 ＝ 判定表裡真缺失的格數總和
    n_judged_cells = sum(int(r["影響格數"]) for r in judgements.values() if r["類型"] == "真缺失")
    assert len(person_rows) == n_judged_cells, f"逐人清單 {len(person_rows)} 格 ≠ 判定表 {n_judged_cells} 格"

    # 二、真缺失只剩人口變數拒答、sp 的 999、act19 一格。其餘都已判為跳答或合法類別
    assert {x["變數"] for x in person_rows} == {"educ", "income", "occup", "sp1", "spfav", "act19"}, \
        f"真缺失的欄位跟預期不同：{sorted({x['變數'] for x in person_rows})}"

    # 三、lc 與 utax 已不再是缺失（2A 的兩個判定，錯了整個盤點就錯）
    assert inventory["lc"]["可用人數"] == n, "lc 的代碼 3 是合法類別，不該少人"
    assert inventory["utax"]["可用人數"] == n, "utax 空白是跳答填 0，不該少人"
    assert inventory["utax"]["跳答填0"] == 174, "utax 的跳答格數應為 174"

    # 四、結構性無定義的分析變數：taxc，加上 s 系列代碼 0「沒有經驗」。
    #     s11、s32、s34 在觀光樣本裡沒有人選 0，所以不在名單內。
    #     pdollar 已於換匯後刪除（幣別欄是填答方式不是旅客特徵）。
    S = {"s12", "s13", "s14", "s21", "s22", "s23", "s31", "s33"}
    assert {x["變數"] for x in col if x["結構性無定義"]} == {"taxc"} | S, \
        "結構性無定義的分析變數跟預期不同"

    # 五、排除有結構性無定義的欄之後，完整個案分析（任一欄缺就整列刪）掉的人
    #     ＝ 真缺失清單裡的人。單一變數最少也有 5,851 人，不會低於完整個案。
    n_dropped = len({x["ID"] for x in person_rows})
    min_usable = min(x["可用人數"] for x in col if x["變數"] not in {"taxc"} | S)
    assert min_usable >= n - n_dropped, "單欄可用人數不該低於完整個案人數"
    assert n_dropped == 10, f"完整個案該掉 10 人，實際 {n_dropped} 人"
    print(f"\n  自我檢查通過。排除結構性無定義的欄後，完整個案分析 {n} → {n - n_dropped} 人"
          f"（掉 {n_dropped} 人，{n_dropped / n:.2%}；單一變數最少也有 {min_usable} 人）")


if __name__ == "__main__":
    rows, judgements, person_rows, col = main()
    describe_mechanism(rows, judgements, person_rows)
    analysis_vars = list(csv.DictReader(open(VAR_DICT_PATH, encoding="utf-8-sig")))
    stats = cell_category_stats(rows, judgements, analysis_vars)
    self_check(rows, judgements, person_rows, col, stats)
