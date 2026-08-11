"""把複選題挑出來，判定每一組的轉法。

**骨架步驟 0（原始資料結構檢視）**——整齊資料三原則的「一欄是否等於一個變數」。對照關係見 `DECISIONS.md` 的「骨架對照」。

為什麼需要這一步：資料字典是「一欄一列」，但這份問卷有 12 組是「多欄一題」
（att01~att16 是同一題的 16 個選項）。那些組不能一欄一欄處理，要整組決定。

四個情況與轉法：

| 情況 | 判準 | 轉法 |
|---|---|---|
| 一、幾乎無變異 | 計數的眾數佔比 ≥ 90% | 砍。只放進敘述統計的排名表 |
| 二、與別組重疊 | 與另一組相關 ≥ 0.80 | 二選一，落選的砍 |
| 三、有變異且不重複 | 上面兩條都不中 | 收成計數（勾了幾項） |
| 四、事前指定的單項 | 人工指定，不由資料決定 | 拉出來做 0/1 二元變數 |

情況四留空由人填。事後看到哪一項顯著才拉出來是挖資料，只能事前指定。

輸入：data/raw/…_原始資料.csv、data/interim/資料字典.csv
輸出：data/interim/組字典.csv

跑法：python src/建立組字典.py（要先跑過 建立資料字典.py）
"""

import re
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
DATA_DICT_PATH = ROOT / "data" / "interim" / "資料字典.csv"
OUT = ROOT / "data" / "interim" / "組字典.csv"

# 題目取自 PDF 的題組標題列（那些列橫跨整個表格，抽表格時會被略過，故寫死在這裡）
QUESTIONS = {
    "att": ("B3", "吸引您來臺灣觀光的因素", "n_attractors"),
    "ad": ("B2.2", "來臺前看過臺灣觀光廣告的管道", "n_ad_channels"),
    "info": ("B2.3", "影響來臺決策的資訊內容", "n_資訊內容"),
    "slp": ("C2", "在臺住宿地點", "n_lodging"),
    "t": ("D3", "在臺使用過的境內交通工具", "n_transport"),
    "tus": ("D4", "境內交通工具不滿意項目", "n_交通不滿意"),
    "local": ("D6", "參加本地旅行社行程", "n_本地行程"),
    "gus": ("D8", "旅行社導遊不滿意項目", "n_導遊不滿意"),
    "act": ("D9", "在臺參加過的活動", "n_activities"),
    "i": ("E4", "對臺灣印象深刻的事物", "n_impressions"),
    "pit": ("C6", "預付費用的項目", "n_prepaid_items"),
    "sp": ("D1", "在臺遊覽過的景點", "n_spots"),
}

# 使用者已裁定：廣告管道與資訊內容 r = 0.85，留廣告管道
OVERLAP_RULING = {"info": "ad"}

NO_VARIANCE_CUTOFF = 0.90   # 計數的眾數佔比超過這個，代表這個變數分不出人
OVERLAP_CUTOFF = 0.80


def pearson(a, b):
    ma, mb = st.mean(a), st.mean(b)
    numerator = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    denominator = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return numerator / denominator if denominator else 0.0


def find_multi_groups(rows):
    """成員 ≥2 欄、欄名是「前綴＋數字」、值只落在 0/1/9/空 的，就是一組複選題。

    金額欄（money1~money6、pm1~pm6）值不是 0/1，自動排除。
    滿意度欄（s11~s1x）值是 1~5，同樣排除。
    """
    groups = {}
    for c in rows[0]:
        m = re.fullmatch(r"([a-zA-Z_]+)\d+", c)
        if m:
            groups.setdefault(m.group(1), []).append(c)
    out = {}
    for g, cs in groups.items():
        if len(cs) < 2:
            continue
        values = {r[c].strip() for c in cs for r in rows}
        if values <= {"0", "1", "9", ""} and "1" in values:
            out[g] = cs
    return out


def main():
    rows = list(csv.DictReader(open(RAW, encoding="utf-8-sig")))
    dict_by_col = {r["欄名"]: r for r in csv.DictReader(open(DATA_DICT_PATH, encoding="utf-8-sig"))}
    n = len(rows)

    groups = find_multi_groups(rows)
    # 景點是代碼型複選（存的是景點代碼不是 0/1），計數要去重並排除
    # 999「不確定/無法回憶/拒答」——那不是一個去過的景點。
    sp_cols = [c for c in rows[0] if re.fullmatch(r"sp\d+", c)]

    counts = {}
    for g, cs in groups.items():
        counts[g] = [sum(1 for c in cs if r[c].strip() == "1") for r in rows]
    counts["sp"] = [
        len({r[c].strip() for c in sp_cols if r[c].strip().isdigit() and r[c].strip() != "999"})
        for r in rows
    ]
    groups["sp"] = sp_cols

    out_rows = []
    for g in sorted(groups, key=lambda x: -len(groups[x])):
        cs, nums = groups[g], counts[g]
        mode_share = max(nums.count(v) for v in set(nums)) / n

        if g == "sp":
            top_option, top_rate = "（代碼型，無單一選項）", ""
        else:
            per_option = [(dict_by_col[c]["語意"], sum(1 for r in rows if r[c].strip() == "1")) for c in cs]
            name, k = max(per_option, key=lambda x: x[1])
            top_option, top_rate = name, f"{k / n:.1%}"

        closest = max(
            ((o, pearson(nums, counts[o])) for o in counts if o != g),
            key=lambda x: abs(x[1]),
        )

        if mode_share >= NO_VARIANCE_CUTOFF:
            case_label = "一、幾乎無變異"
            decision = f"砍。{mode_share:.0%} 的人是同一個值，分不出人。細項放敘述統計的排名表"
            output_var = ""
        elif g in OVERLAP_RULING:
            case_label = "二、與別組重疊"
            decision = f"砍。與 {QUESTIONS[OVERLAP_RULING[g]][1]} 相關 {abs(closest[1]):.2f}，使用者裁定留對方"
            output_var = ""
        else:
            case_label = "三、有變異且不重複"
            note = ""
            if 0.4 <= abs(closest[1]) < OVERLAP_CUTOFF:
                note = f"（與 {QUESTIONS[closest[0]][1]} 中度相關 {closest[1]:.2f}，兩者同時進模型時擇一為主線）"
            decision = f"收成計數 → {QUESTIONS[g][2]}{note}"
            output_var = QUESTIONS[g][2]

        out_rows.append({
            "組名": g,
            "題號": QUESTIONS[g][0],
            "題目": QUESTIONS[g][1],
            "成員欄數": len(cs),
            "成員欄": f"{cs[0]}–{cs[-1]}",
            "最多人選的選項": top_option,
            "該選項勾選率": top_rate,
            "計數中位數": f"{st.median(nums):g}",
            "計數最大": max(nums),
            "計數眾數佔比": f"{mode_share:.1%}",
            "最相關的其他組": QUESTIONS[closest[0]][1],
            "相關係數": f"{closest[1]:+.3f}",
            "情況": case_label,
            "轉法": decision,
            "產出變數": output_var,
            "情況四：事前指定要單獨拉出來的選項": "",
        })

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    for case in ["一、幾乎無變異", "二、與別組重疊", "三、有變異且不重複"]:
        in_case = [r for r in out_rows if r["情況"] == case]
        print(f"  {case}：{len(in_case)} 組　{'、'.join(r['題目'] for r in in_case)}")
    print(f"\n寫出 {OUT.relative_to(ROOT)}：{len(out_rows)} 組")
    kept = [r for r in out_rows if r["產出變數"]]
    print(f"  {sum(int(r['成員欄數']) for r in out_rows)} 欄 → {len(kept)} 個計數變數："
          f"{'、'.join(r['產出變數'] for r in kept)}")
    return out_rows


def self_check(group_rows):
    by_group = {r["組名"]: r for r in group_rows}
    assert len(group_rows) == 12, f"應該有 12 組，抓到 {len(group_rows)}"
    # 交通不滿意最高只有 0.3%、導遊不滿意最高 1 人，必須落在情況一
    assert by_group["tus"]["情況"].startswith("一")
    assert by_group["gus"]["情況"].startswith("一")
    assert by_group["local"]["情況"].startswith("一")
    # 使用者裁定：廣告管道留、資訊內容砍
    assert by_group["info"]["情況"].startswith("二")
    assert by_group["ad"]["產出變數"] == "n_ad_channels"
    # 景點數要排除 999，原檔案把它算成一個景點，害 75 人被記成「去了 1 個」
    assert by_group["sp"]["產出變數"] == "n_spots"
    assert by_group["sp"]["計數中位數"] == "10", by_group["sp"]["計數中位數"]
    assert sum(1 for r in group_rows if r["產出變數"]) == 8, "應該留 8 個計數變數"
    print("  自我檢查通過")


if __name__ == "__main__":
    self_check(main())
