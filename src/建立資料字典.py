"""產生資料字典（步驟 0）並標出型態轉換目標（步驟 1）。

**骨架步驟 0（原始資料結構檢視）**——骨架明文要求「清理前備妥資料字典」。對照關係見 `DECISIONS.md` 的「骨架對照」。

字典只記事實，不做處理決定。「這欄要不要砍」「缺失怎麼補」屬於後面的步驟。

欄位清單以**資料本身**為準（239 欄，順序即資料順序），
語意與尺度以**官方問卷欄位說明**為準（`變數清單.csv`，由 建立代碼對照表.py 從 PDF 抽出）。

輸入：
    data/raw/…_原始資料.csv      實際出現的值，也是欄位清單的來源
    data/interim/變數清單.csv    官方說明與原始值字串（單位寫在這裡）
    data/interim/代碼對照表.csv  代碼 → 標籤

輸出：data/interim/資料字典.csv

跑法：python src/建立資料字典.py（要先跑過 建立代碼對照表.py）
"""

import re
import csv
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
VAR_SPECS_PATH = ROOT / "data" / "interim" / "變數清單.csv"
CODE_MAP_PATH = ROOT / "data" / "interim" / "代碼對照表.csv"
OUT = ROOT / "data" / "interim" / "資料字典.csv"

# 尺度 → 步驟 1 的目標型態
DTYPE_BY_SCALE = {
    "nominal": "無序 category",
    "ordinal": "有序 category（需順序清單）",
    "ratio": "數值",
    "interval": "數值",
}

# 判定某個代碼「不是一個有效觀測值」，兩道訊號，中一道就標記。
# 只標記不做決定——要當缺失還是當 0，屬於後面的步驟。
#
# 訊號一：標籤措辭。但官方每個變數的措辭都不一樣（bsat 是「無住宿民宿」、
#         gs 是「C1非回答(1)之旅客」），光靠文字抓不全，所以需要訊號二。
# 訊號二：代碼值脫離主序列。問卷慣例用 9／88／99／999 當特殊碼，
#         如果其他代碼剛好形成一段不含它的連續序列，那它就是脫隊的。
MISSING_PATTERN = re.compile(
    r"不適用|拒答|無法回憶|不確定|未曾看過|非觀光|無使用經驗|無此|無第[二三]名"
    r"|無住宿|非回答|未使用|不知道"
    # 「沒有經驗」（s11–s34 的代碼 0、bprice 的代碼 9）與「沒有搭乘」（ts 的代碼 0）
    # 原本漏了——只列了「無使用經驗」，措辭差兩個字就無聲放行 264 格。
    # 補這兩個只治這一次，真正的防線是下面的 攔截未列舉的否定措辭()。
    r"|沒有經驗|沒有搭乘"
)
SENTINEL_CODES = {"9", "88", "99", "999", "98"}


def stray_codes(codes, scale):
    """回傳脫離主連續序列、且值落在問卷特殊碼慣例上的代碼。

    只對順序型成立——滿意度該是 1~5 連續，冒出 9 就是特殊碼。名目變數的代碼
    本來就可以跳號（景點 88=林口、98=龍洞南口海洋公園是真景點，不是缺失），
    名目變數只靠標籤措辭那條判斷。
    """
    if scale != "ordinal":
        return set()
    nums = sorted({int(c) for c, _ in codes if c.lstrip("-").isdigit()})
    if len(nums) < 3:
        return set()
    main_run, prev = [nums[0]], nums[0]
    for v in nums[1:]:
        if v == prev + 1:
            main_run.append(v)
            prev = v
    strays = {str(v) for v in nums if v not in set(main_run)}
    return {c for c in strays if c in SENTINEL_CODES}


def split_meaning_and_scale(t):
    """「樣本編號(nominal)」拆成語意和尺度。「(6)遊覽車」的編號是問卷選項序號，去掉。"""
    t = t.strip()
    m = re.search(r"\(([a-zA-Z]+)\)\s*$", t)
    meaning = (t[: m.start()] if m else t).strip()
    return re.sub(r"^\(\d+\)", "", meaning).strip(), (m.group(1).lower() if m else "")


def scan_values(col_values):
    """資料裡這一欄實際出現什麼。用來對照官方宣稱的值域。"""
    non_empty = [v for v in col_values if v.strip()]
    distinct = set(non_empty)
    all_numeric = all(re.fullmatch(r"-?\d+(\.\d+)?", v.strip()) for v in non_empty) if non_empty else False
    value_range = ""
    if all_numeric and non_empty:
        nums = [float(v) for v in non_empty]
        value_range = f"{min(nums):g} ~ {max(nums):g}"
    elif distinct:
        value_range = "、".join(sorted(distinct)[:4]) + ("…" if len(distinct) > 4 else "")
    return len(distinct), value_range, 1 - len(non_empty) / len(col_values)


def main():
    data = list(csv.DictReader(open(RAW, encoding="utf-8-sig")))
    specs = {r["變數名"]: r for r in csv.DictReader(open(VAR_SPECS_PATH, encoding="utf-8-sig"))}
    # 官方 PDF 把樣本編號寫成 id，資料的欄名是 ID，只差大小寫
    specs = {("ID" if k == "id" else k): v for k, v in specs.items()}

    columns = []
    for c in data[0]:
        meaning, scale = split_meaning_and_scale(specs.get(c, {}).get("官方說明", ""))
        columns.append({"欄名": c, "語意": meaning, "尺度": scale})

    codes_by_var = collections.defaultdict(list)
    for r in csv.DictReader(open(CODE_MAP_PATH, encoding="utf-8-sig")):
        codes_by_var[r["變數名"]].append((r["代碼"], r["標籤"]))

    rows = []
    for e in columns:
        name = e["欄名"]
        raw_spec = specs.get(name, {}).get("原始值字串", "")
        unit = (re.search(r"以(.+?)為單位", raw_spec) or [None, ""])[1] if raw_spec else ""

        # sp1~sp35 與 spfav 存的是景點代碼，官方說明只寫「開放式,參見附件二」，
        # 代碼表在附件二裡，抽出來後掛在「景點代碼」名下而不是各欄名下。
        codes = codes_by_var.get("景點代碼" if re.fullmatch(r"sp\d+|spfav", name) else name, [])
        strays = stray_codes(codes, e["尺度"])
        sentinels = {c for c, l in codes if MISSING_PATTERN.search(l) or c in strays}
        valid_codes = [f"{c}={l}" for c, l in codes if c not in sentinels]
        pending_codes = [f"{c}={l}" for c, l in codes if c in sentinels]

        n_distinct, value_range, blank_rate = scan_values([r[name] for r in data])

        flags = []
        if not e["尺度"]:
            flags.append("官方未標尺度")
        if not codes and e["尺度"] == "nominal":
            flags.append("名目變數但無代碼表")
        # 順序型的有效值扣掉特殊碼之後還是跳號，才需要人工定順序
        seq = sorted(int(c) for c, _ in codes if c not in sentinels and c.isdigit())
        if e["尺度"] == "ordinal" and seq and seq != list(range(seq[0], seq[-1] + 1)):
            flags.append("順序型但有效值跳號，順序清單要人工定")
        if codes and n_distinct > len(codes):
            flags.append(f"實際出現 {n_distinct} 種值，多於代碼表的 {len(codes)} 種")
        if blank_rate > 0.3:
            flags.append(f"空白率 {blank_rate:.0%}")

        rows.append({
            "欄名": name,
            "語意": e["語意"],
            "尺度": e["尺度"],
            "目標型態": DTYPE_BY_SCALE.get(e["尺度"], "待定"),
            "單位": unit,
            "所屬組": (re.match(r"^([a-zA-Z_]+)", name) or [name])[0],
            "有效值": "｜".join(valid_codes[:12]) + ("…" if len(valid_codes) > 12 else ""),
            "疑似缺失碼": "｜".join(pending_codes),
            "實際相異值數": n_distinct,
            "實際值域": value_range,
            "空白率": f"{blank_rate:.1%}",
            "備註": raw_spec if not codes else "",
            "待確認": "；".join(flags),
        })

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    scale_counts = collections.Counter(r["尺度"] or "（未標）" for r in rows)
    print(f"寫出 {OUT.relative_to(ROOT)}：{len(rows)} 欄")
    print(f"  尺度分布：{dict(scale_counts)}")
    print(f"  有疑似缺失碼的欄位：{sum(1 for r in rows if r['疑似缺失碼'])}")
    print(f"  需要你確認的欄位：{sum(1 for r in rows if r['待確認'])}")
    return rows


def self_check(rows):
    by_col = {r["欄名"]: r for r in rows}
    assert len(rows) == 239, len(rows)
    # 欄位清單與順序都以資料本身為準
    assert [r["欄名"] for r in rows] == list(
        csv.DictReader(open(RAW, encoding="utf-8-sig")).fieldnames)
    assert by_col["stay"]["目標型態"] == "數值" and by_col["stay"]["單位"] == "夜(night)"
    assert by_col["ID"]["目標型態"] == "無序 category", "ID 是數字但尺度為 nominal"
    assert by_col["mon"]["尺度"] == "nominal", "配置月是代碼不是日期"
    # 措辭抓不到（官方寫「無住宿民宿」不是「不適用」），要靠脫隊代碼那條抓
    assert by_col["bsat"]["疑似缺失碼"].startswith("9="), by_col["bsat"]["疑似缺失碼"]
    assert "1=非常不滿意" in by_col["bsat"]["有效值"]
    # nation 的 1,2,3,50,51… 本來就跳號，不可以被誤判成脫隊
    assert not by_col["nation"]["疑似缺失碼"], by_col["nation"]["疑似缺失碼"]
    assert by_col["sp1"]["所屬組"] == "sp"
    # 語意來自官方問卷欄位說明。獨立驗證：t6 本資料 3,344 人（50.5%），
    # 官方報告正文公布搭乘計程車者 50.51%，對得上。
    assert by_col["t6"]["語意"] == "計程車", by_col["t6"]["語意"]
    assert by_col["t1"]["尺度"] == "nominal", "t1~t12 是 0/1 勾選旗標，不是順序尺度"
    # sp 的 88=林口、98=龍洞南口海洋公園、99=石門海岸都是真景點，
    # 只是號碼撞上問卷慣例的特殊碼。名目變數不套「脫隊代碼」那條。
    assert by_col["sp1"]["疑似缺失碼"] == "999=不確定/無法回憶/拒答", by_col["sp1"]["疑似缺失碼"]
    assert "88=林口" in by_col["sp1"]["有效值"] or by_col["sp1"]["有效值"].endswith("…")
    assert all(r["目標型態"] != "待定" or r["待確認"] for r in rows), "型態待定卻沒標旗標"
    catch_unlisted_negatives(rows)
    print("  自我檢查通過")


# 標籤裡帶否定意味、卻沒被列進疑似缺失碼的，一律攔下來人工看。
# 這裡故意寫得比 `疑似缺失` 那條寬——那條是「認得的壞人清單」，這條是
# 「看到陌生人就叫人來看一眼」。合法的否定類別要明確放行，強迫每次放行留紀錄。
NEGATIVE_PATTERN = re.compile(r"沒有|無法|不適用|未曾|未回答|拒答|不確定|不知道|無使用|無此|無第")

# 明確放行的例外。格式是 (欄名, 代碼)，每加一條都要在旁邊寫依據，
# 例如 ("lc", "3") 配「問卷 D9 印出來的作答選項，官方報告當一個類別呈現」。
VALID_NEGATIVES: set[tuple[str, str]] = {
    # type=5「未請旅行社代訂住宿地點及機票,抵達後【未曾】參加本地旅行社及線上
    # 旅行社(OTA)安排的旅遊行程」——「未曾」是選項內容的一部分，不是缺失。
    # 依據：官方報告表 7 把它當一個類別呈現，佔全體 75.16%；
    # 原始資料的 type=5 佔 75.15%，對得上。2026-08-07 標籤截斷修好後才浮現。
    ("type", "5"),
}


def catch_unlisted_negatives(rows):
    """第二道防線：措辭列舉法一定會漏，漏了要當場紅，不要等人肉發現。

    `s11`–`s34` 的代碼 0 標籤是「沒有經驗」，而 `疑似缺失` 只列了「無使用經驗」，
    差兩個字就無聲放行 264 格。這條就是為了那次而加的。
    """
    missing_entries = []
    for r in rows:
        listed = {x.split("=", 1)[0] for x in r["疑似缺失碼"].split("｜") if x}
        for x in r["有效值"].split("｜"):
            if not x:
                continue
            codes, label = x.split("=", 1)
            if (NEGATIVE_PATTERN.search(label) and codes not in listed
                    and (r["欄名"], codes) not in VALID_NEGATIVES):
                missing_entries.append(f"{r['欄名']} 代碼 {codes}＝{label}")
    assert not missing_entries, ("有效值裡出現否定措辭卻沒被判為疑似缺失碼，"
                    f"共 {len(missing_entries)} 處，要人工判定是缺失還是合法類別：\n    "
                    + "\n    ".join(missing_entries[:15]))


if __name__ == "__main__":
    self_check(main())
