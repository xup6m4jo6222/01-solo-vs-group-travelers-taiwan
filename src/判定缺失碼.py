"""判定每一個特殊碼與空白該怎麼處置。

**骨架步驟 2A（缺失值標記與量化）**——骨架明文的「哨兵值偵測」：999、9、空白偽裝成的缺失。對照關係見 `DECISIONS.md` 的「骨架對照」。

缺失不是只有一種。同樣是「這格沒有有效值」，來源不同、處置就不同，
而且報告的 Methods 要分開交代——把 17 萬格結構性不適用和 11 格真漏答
混成一個「缺失率」，數字會嚇人又講不清楚。

六種類型：

| 類型 | 意思 | 處置 |
|---|---|---|
| 真缺失 | 他被問了但不答／不知道 | NaN |
| 跳答－無有意義 | 他沒被問，因為答案必然是「沒有」 | 0 |
| 跳答－無沒意義 | 他沒被問，而 0 不是一個合理的答案 | NaN |
| 其實有效 | 看起來像特殊碼，其實是一個合法類別 | 保留 |
| 沒有更多 | 空白代表「填完了」，不是漏答 | 不逐欄處理，收成計數時處理 |
| 待決 | 同一個代碼混了兩種人，要先定樣本範圍 | 人工 |

**類型二和類型三的分界**：「沒住民宿的人，民宿滿意度是 0 分嗎？」不是，
那是不存在，填 0 會憑空造出一批極度不滿意的旅客。
但「沒預付的人，預付金額是 0 元嗎？」是，那是事實。

輸入：data/interim/資料字典.csv、data/raw/…_原始資料.csv
輸出：data/interim/缺失碼判定.csv

跑法：python src/判定缺失碼.py
"""

import re
import csv
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
DATA_DICT_PATH = ROOT / "data" / "interim" / "資料字典.csv"
OUT = ROOT / "data" / "interim" / "缺失碼判定.csv"

# 依設計理由刪掉的，不必判定缺失碼。理由見 DECISIONS.md
DROPPED_COLS = {
    "purp2",                     # 次要目的沒有使用價值
    "ad_impact2", "ad_impact3",  # 排名題只留第一名
    "money1_1", "p1_1",          # 住宿費是旅館內支出的細項，主分析用不到
    *[f"m6{i:02d}" for i in range(1, 11)],   # 購物費十細項，只留 money6 與 p6
    "hsat", "bsat",              # 旅館／民宿整體滿意度，不需要那麼密
    "gs",                        # 導遊滿意度：沒有導遊的人填任何數字都不對
    # C2.2 購物服務觀感：與 gs 同一題組、同一群 820 人（type=1 參加旅行團），
    # 86.0% 的人根本沒被問。刪 gs 卻留這兩欄不一致。見 DECISIONS.md
    "btimes", "bprice",
    *[f"gus{i}" for i in range(1, 9)],       # 導遊不滿意項目，6,620 人只有 2 人次勾選
    *[f"pit{i}" for i in range(1, 7)],       # 冗餘：pit_i=1 與 pm_i>0 完全等價
}

# 特殊碼的處置，依標籤措辭。官方只用了 10 種措辭，逐一列出比寫規則清楚。
LABEL_RULES = [
    # 例外要排在通則前面：lc 的「不知道/不清楚」措辭跟拒答一樣，性質完全不同。
    # 問卷 D9 把它印成第三個作答選項（□(1)願意 □(2)不願意 □(3)不知道/不清楚），
    # 受訪者自己勾的；官方報告表 4-10-1 也把它當一個類別列進分布（15.89%）。
    (r"^不知道/不清楚$",
     "其實有效", "保留", "問卷 D9 印出來的第三個作答選項，官方報告當一個類別呈現"),
    (r"拒答|不知道|不清楚|無法回憶|不確定",
     "真缺失", "NaN", "他被問了但不答或答不出來"),
    # 這個代碼在全樣本裡混了「沒看過廣告」和「非觀光目的」兩種人，分不開。
    # 樣本限縮為觀光目的之後只剩前者，才能安心設 0。
    (r"未曾看過.*非觀光|非觀光.*未曾看過",
     "跳答－無有意義", "0", "限縮為觀光目的後，此代碼只剩「沒看過廣告」一種意思"),
    (r"^未曾看過",
     "跳答－無有意義", "0", "沒看過廣告的人，從任何管道看到廣告的次數就是 0"),
    (r"非觀光目的旅客",
     "跳答－無有意義", "0", "限縮為觀光目的後，這些人已不在樣本內"),
    (r"C1非回答|無住宿民宿|無使用經驗|沒有經驗|沒有搭乘",
     "跳答－無沒意義", "NaN", "沒用過就沒有評價。滿意度填 0 會憑空造出一批極不滿意的人"),
    (r"無第[二三]名",
     "其實有效", "保留", "「沒有第二名」是一個合法的答案"),
]

# 空白的處置，依欄位。空白沒有標籤可循，只能逐組指定。
BLANK_RULES = [
    (r"^sp\d+$|^spfav$", "沒有更多", "不逐欄處理",
     "去過 10 個景點的人，第 11~35 格自然是空的，那不是漏答"),
    (r"^money[1-6]$|^m6\d\d$|^pm[1-6]$|^p[1-6]$|^pmoney$|^pit[1-6]$", "跳答－無有意義", "0",
     "已驗證：六分項加總 6,620 筆全部等於總額，且有填值的分項無一筆為 0，"
     "故空白＝該項花 0 元"),
    (r"^pdollar$", "跳答－無沒意義", "NaN", "沒預付就沒有預付幣別，0 不是一種幣別"),
    (r"^airf$", "其實有效", "保留", "「沒預付」是預付型態的一個合法類別，不是缺失"),
    (r"^taxc$", "跳答－無沒意義", "NaN", "沒用過退稅就沒有「手續簡不簡便」的評價"),
    (r"^utax$", "跳答－無有意義", "0",
     "已驗證：utax 空白與 money6 空白（購物費 0 元）零例外重合。"
     "沒買東西的人，問卷 C9「是否使用購物退稅服務」的答案必然是否"),
    (r"^agwhy$", "跳答－無有意義", "0",
     "已驗證：agwhy 空白與 again=0（不會再度來臺）零例外重合。"
     "代碼表本身就有 0＝不考慮再度來臺灣，資料只是留白沒填那個碼"),
]


def judge_label(label):
    for pat, kind, action, basis in LABEL_RULES:
        if re.search(pat, label):
            return kind, action, basis
    return "待決", "人工", "措辭不在已知的 10 種裡，要人工看"


def judge_blank(col):
    for pat, kind, action, basis in BLANK_RULES:
        if re.fullmatch(pat, col):
            return kind, action, basis
    # 零星空白（utax 420 格、agwhy 13 格、act19 1 格）。概覽階段只認出
    # 「這裡沒有有效值」，不推斷該補什麼——那是缺失值處理步驟的工作。
    return "真缺失", "NaN", "零星空白，概覽階段不推斷，直接 null，留給缺失值處理"


def load_tourism_rows():
    """樣本限縮為觀光目的旅客（主要或次要目的為觀光）。理由見 DECISIONS.md。

    限縮之後，「非觀光目的」那類特殊碼在資料裡就不再出現，
    混合代碼（未曾看過廣告「或」非觀光目的）也只剩單一意思。
    """
    all_rows = list(csv.DictReader(open(RAW, encoding="utf-8-sig")))
    return [r for r in all_rows if r["purp1"].strip() == "1" or r["purp2"].strip() == "1"], len(all_rows)


def main():
    rows, n_original = load_tourism_rows()
    dict_rows = [r for r in csv.DictReader(open(DATA_DICT_PATH, encoding="utf-8-sig"))
          if r["欄名"] not in DROPPED_COLS]
    n = len(rows)
    print(f"樣本限縮為觀光目的旅客：{n_original} → {n} 人\n")

    out_rows = []
    for r in dict_rows:
        c = r["欄名"]

        for x in r["疑似缺失碼"].split("｜"):
            if not x:
                continue
            code, label = x.split("=", 1)
            n_cells_of_code = sum(1 for row in rows if row[c].strip() == code)
            if not n_cells_of_code:
                continue
            kind, action, basis = judge_label(label)
            out_rows.append({
                "變數": c, "語意": r["語意"], "尺度": r["尺度"],
                "來源": f"代碼 {code}", "標籤": label,
                "影響格數": n_cells_of_code, "佔全欄": f"{n_cells_of_code / n:.1%}",
                "類型": kind, "處置": action, "依據": basis,
            })

        n_blank = sum(1 for row in rows if not row[c].strip())
        if n_blank:
            kind, action, basis = judge_blank(c)
            out_rows.append({
                "變數": c, "語意": r["語意"], "尺度": r["尺度"],
                "來源": "空白", "標籤": "",
                "影響格數": n_blank, "佔全欄": f"{n_blank / n:.1%}",
                "類型": kind, "處置": action, "依據": basis,
            })

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print(f"寫出 {OUT.relative_to(ROOT)}：{len(out_rows)} 筆判定\n")
    stats = collections.defaultdict(lambda: [0, 0])
    for x in out_rows:
        stats[x["類型"]][0] += 1
        stats[x["類型"]][1] += x["影響格數"]
    print(f"{'類型':<16}{'筆數':>5}{'影響格數':>12}")
    for kind, (n_entries, n_cells) in sorted(stats.items(), key=lambda x: -x[1][1]):
        print(f"{kind:<16}{n_entries:>5}{n_cells:>12,}")
    return out_rows


def verify_component_sum(rows):
    """類型二對金額欄的判定靠這兩項驗證撐著，所以每次都重跑。"""
    def f(v):
        v = v.strip().replace(",", "")
        return float(v) if v else None
    components = [f"money{i}" for i in range(1, 7)]
    comparable = matched = 0
    for r in rows:
        tot, parts = f(r["money"]), [f(r[c]) for c in components]
        if tot is None or all(p is None for p in parts):
            continue
        comparable += 1
        if abs(sum(p or 0 for p in parts) - tot) < 0.01:
            matched += 1
    n_zero = sum(1 for c in components for r in rows if r[c].strip() and f(r[c]) == 0)
    assert matched == comparable, f"分項加總只有 {matched}/{comparable} 相符，空白＝0 元的判定不成立"
    assert n_zero == 0, f"有 {n_zero} 筆分項填了 0，那空白就不一定是 0"
    print(f"  分項加總驗證：{comparable} 筆全部相符，有值的分項無一筆為 0")


def verify_skip_logic(rows):
    """三個「看起來是缺失、其實是跳答」的判定，各自靠一組零例外的對應撐著。

    每一項都是「如果這個對應有一筆例外，判定就不成立」，所以每次都重跑。
    """
    def is_blank(r, c):
        return not r[c].strip()

    # utax 空白 ⇔ money6 空白（＝購物費 0 元）。沒買東西就沒有退稅可談。
    a = sum(1 for r in rows if is_blank(r, "utax") != is_blank(r, "money6"))
    assert a == 0, f"utax 空白與 money6 空白有 {a} 筆對不上，跳答判定不成立"
    n_utax = sum(1 for r in rows if is_blank(r, "utax"))

    # taxc 有填 ⇔ utax=1。沒用退稅就沒有「手續簡不簡便」可評。
    b = sum(1 for r in rows if (not is_blank(r, "taxc")) != (r["utax"].strip() == "1"))
    assert b == 0, f"taxc 有填與 utax=1 有 {b} 筆對不上"

    # agwhy 空白 ⇔ again=0（不會再度來臺）。代碼表本身就有 0＝不考慮再度來臺灣。
    c = sum(1 for r in rows if is_blank(r, "agwhy") != (r["again"].strip() == "0"))
    assert c == 0, f"agwhy 空白與 again=0 有 {c} 筆對不上"
    n_agwhy = sum(1 for r in rows if is_blank(r, "agwhy"))

    print(f"  跳答對應驗證：utax↔money6 {n_utax} 筆、taxc↔utax、"
          f"agwhy↔again {n_agwhy} 筆，皆零例外")


def self_check(out_rows):
    rows, _ = load_tourism_rows()
    verify_component_sum(rows)
    verify_skip_logic(rows)
    by_key = {(x["變數"], x["來源"]): x for x in out_rows}

    # lc 代碼 3「不知道/不清楚」是問卷 D9 印出來的第三個選項，受訪者自己勾的，
    # 官方報告表 4-10-1 也把它當一個類別列進分布（15.89%）。不是缺失。
    assert by_key[("lc", "代碼 3")]["處置"] == "保留", "lc 的不知道/不清楚是合法作答選項"
    # 下面三項的依據見 驗證跳答對應()
    assert by_key[("utax", "空白")]["處置"] == "0", "沒買東西的人，使用退稅服務的答案必然是否"
    assert by_key[("agwhy", "空白")]["處置"] == "0", "不會再來的人，代碼表已有 0＝不考慮再度來臺"
    assert by_key[("taxc", "空白")]["處置"] == "NaN", "沒用過退稅就沒有手續簡不簡便的評價"
    assert by_key[("pm1", "空白")]["處置"] == "0", "沒預付的預付金額就是 0 元"
    assert by_key[("sp1", "代碼 999")]["處置"] == "NaN"
    assert by_key[("sp2", "空白")]["類型"] == "沒有更多"
    assert by_key[("airf", "空白")]["處置"] == "保留"
    # 限縮之後「非觀光目的」那類代碼在資料裡完全不再出現，這就是限縮的目的
    assert ("ad", "代碼 9") not in by_key, "限縮後 ad 不該還有代碼 9"
    assert by_key[("ad_impact1", "代碼 88")]["處置"] == "0", \
        "限縮後 88 只剩「沒看過廣告」一種意思，設 0"
    pending = {x["變數"] for x in out_rows if x["類型"] == "待決"}
    assert not pending, f"限縮之後不該還有待決：{sorted(pending)}"
    print("  自我檢查通過。無待決項目")


if __name__ == "__main__":
    self_check(main())
