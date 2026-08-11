"""從官方問卷欄位說明 PDF 抽出代碼對照表。

**骨架步驟 0（原始資料結構檢視）**——每一欄的允許值。對照關係見 `DECISIONS.md` 的「骨架對照」。

輸入：docs/113年_問卷欄位說明.pdf（31 頁。官方從 111 年起把「編碼表」改名叫這個）
輸出：data/interim/代碼對照表.csv　　變數名 → 代碼 → 標籤
　　　data/interim/變數清單.csv　　　變數名 → 官方說明 → 原始值字串（單位寫在這裡，
　　　　　　　　　　　　　　　　　　　例如「以夜(night)為單位」，不是代碼所以抽不進對照表）

PDF 裡有兩種表：
  變數表  變數名稱 / 變數說明 / 變數數值(中)，值欄長得像「1=觀光，2=業務」
  景點表  編號 / 中文名稱 / 英文名稱，中間夾著縣市分隔列

兩種表都會跨頁，續頁沒有表頭，所以要記住上一個表是什麼。

跑法：python src/建立代碼對照表.py
"""

import re
import csv
import collections
import unicodedata
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "docs" / "113年_問卷欄位說明.pdf"
RAW = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
OUT = ROOT / "data" / "interim" / "代碼對照表.csv"
OUT2 = ROOT / "data" / "interim" / "變數清單.csv"

# 「1=觀光，2=業務」這種寫法。標籤只切到下一個「數字=」為止，尾端的逗號再修掉。
#
# 曾經也把逗號當分隔，那是錯的：選項本身可以含逗號。`type` 五個選項的差別
# 全在第一個逗號後面（「參加旅行社規劃的行程,由旅行社包辦(參加旅行團)」），
# 切在逗號會讓代碼 2/3 和 4/5 各自變成一模一樣的標籤。self_check 有攔截。
#
# 儲存格的換行是排版折行，接回去之後「2=業務」和「3=國際會議或展覽」會黏在一起，
# 所以一定要有「下一個數字=」這個界線，不能只靠 $。
CODE = re.compile(r"(\d+)\s*=\s*(.*?)(?=\d+\s*=|$)")

# 景點表用縣市當分隔列，那些列的編號是縣市代碼不是景點代碼，兩者會撞號
# （縣市 19=新竹市，景點 19=光華商場）。用縣市全名比對最保險，這份名單不會變。
CITY_PREFIX = {
    "臺北市", "新北市", "桃園市", "臺中市", "臺南市", "高雄市",
    "基隆市", "新竹市", "嘉義市", "新竹縣", "苗栗縣", "彰化縣",
    "南投縣", "雲林縣", "嘉義縣", "屏東縣", "宜蘭縣", "花蓮縣",
    "臺東縣", "澎湖縣", "金門縣", "連江縣",
}


def clean_cell(cell):
    """儲存格裡的換行是排版造成的，接回去；順便把相容字正規化。

    這份 PDF 有些字用的是 Unicode 相容表意文字（「臺北」的「北」是 U+F963
    不是 U+5317），看起來一模一樣但比對會失敗，縣市名單也對不上。
    NFKC 會把它們映射回正常字碼。
    """
    return unicodedata.normalize("NFKC", (cell or "").replace("\n", "")).strip()


def main():
    results = []
    var_specs = []
    last_kind = None
    last_var = ""
    last_value = ""
    value_owner = ""   # 合併儲存格的值屬於誰。跨頁續表要掛回它，不是掛給最後一個變數
    current_city = ""

    with pdfplumber.open(PDF) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                if not table or not table[0]:
                    continue
                header = "".join(clean_cell(c) for c in table[0])

                if "變數名稱" in header:
                    kind, table_rows = "變數", table[1:]
                # 景點表頭是「編號 / 中 文 名 稱 / 英 文 名 稱」，字之間有空格，
                # 所以只認「編號」。變數表頭用的是「題號」，不會誤判。
                elif "編號" in header:
                    kind, table_rows = "景點", table[1:]
                else:
                    kind, table_rows = last_kind, table  # 沒表頭 = 上一個表的續頁
                if kind is None:
                    continue
                last_kind = kind

                for row in table_rows:
                    a, b, c = clean_cell(row[0]), clean_cell(row[1]), clean_cell(row[2])

                    if kind == "景點":
                        if b in CITY_PREFIX:
                            current_city = b       # 分隔列，記下來就好
                        elif a.isdigit() and b:
                            # 999「不確定/無法回憶/拒答」是全域代碼，只是排在最後一個
                            # 縣市後面，不屬於任何縣市。701-722、813-875 那些
                            #「某縣市內其他景點／夜市」則是真的有縣市歸屬。
                            results.append(
                                ("景點代碼", a, b, "" if a == "999" else current_city, page_no, "")
                            )
                        continue

                    # 變數表。ad1~ad10 共用一個合併儲存格，只有第一列有值，
                    # 其餘沿用並標記，讓人看得出哪些是推的。
                    if a:
                        last_var = a
                    if not last_var:
                        continue
                    # 跨頁續表：沒欄名也沒說明，只有值。那些代碼屬於合併儲存格的
                    # 擁有者（ad_impact1），不屬於最後掃到的變數（ad_impact3）。
                    is_continuation = not a and not b and bool(c)
                    if c:
                        last_value, inherited, value = c, False, c
                        if not is_continuation:
                            value_owner = last_var
                    elif "ratio" in b or "interval" in b:
                        # 金額、夜數這類連續變數本來就沒有代碼表，空白就是空白。
                        # 若照 ad1~ad10 那樣沿用，money 會長出「0=無、1=有」。
                        inherited, value = False, ""
                    else:
                        inherited, value = True, last_value
                    if a and b:  # 真正有欄名和說明的那一列才算一個變數
                        var_specs.append((a, b, c, page_no))
                    target_var = value_owner if (is_continuation and value_owner) else last_var
                    for code, label in CODE.findall(value):
                        # 尾端的逗號是「下一個代碼」的分隔符，不是標籤的一部分
                        results.append(
                            (target_var, code, label.strip().rstrip("，,").strip(),
                             "", page_no, "是" if inherited else "")
                        )

    # 同一個變數同一個代碼可能重複出現，保留先出現的。
    seen, deduped = set(), []
    for row in results:
        key = (row[0], row[1])
        if key not in seen:
            seen.add(key)
            deduped.append(row)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["變數名", "代碼", "標籤", "所屬縣市", "來源頁", "是否繼承"])
        w.writerows(deduped)

    seen_vars, deduped_vars = set(), []
    for row in var_specs:
        if row[0] not in seen_vars:
            seen_vars.add(row[0])
            deduped_vars.append(row)
    with open(OUT2, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["變數名", "官方說明", "原始值字串", "來源頁"])
        w.writerows(deduped_vars)
    print(f"寫出 {OUT2.relative_to(ROOT)}：{len(deduped_vars)} 個變數")

    n_inherited = sum(1 for r in deduped if r[5])
    print(f"寫出 {OUT.relative_to(ROOT)}")
    print(f"  {len(deduped)} 筆對照，涵蓋 {len({r[0] for r in deduped})} 個變數")
    print(f"  其中 {n_inherited} 筆沿用自合併儲存格（欄位「是否繼承」標記為「是」）")
    return deduped


def self_check(rows):
    """對照 PDF 上肉眼可見的數字，以及實際資料的涵蓋率。"""
    code_map = collections.defaultdict(dict)
    for var_name, code, label, _, _, _ in rows:
        code_map[var_name][code] = label

    assert code_map["purp1"]["1"] == "觀光" and len(code_map["purp1"]) == 7
    assert code_map["nation"]["1"] == "日本" and code_map["nation"]["60"] == "美國"
    # PDF 標題寫「16 個國籍」是官方筆誤：它自己列的、和實際資料都是 15 種
    # （沒有 4=香港.澳門，港澳居民的國籍被歸進 2=中國大陸）。
    assert len(code_map["nation"]) == 15, f"國籍抽到 {len(code_map['nation'])}"
    assert len(code_map["resid"]) == 16, f"居住地抽到 {len(code_map['resid'])}"
    assert len(code_map["nation_o"]) == 43, f"國籍_原始抽到 {len(code_map['nation_o'])}"
    assert code_map["景點代碼"]["1"] == "臺北101", code_map["景點代碼"].get("1")
    assert code_map["景點代碼"]["103"] == "關渡", code_map["景點代碼"].get("103")
    # 999 不是景點。原檔案曾推測它是「其他」，實際是拒答，算進景點數會多算一個。
    assert code_map["景點代碼"]["999"] == "不確定/無法回憶/拒答"
    # 金額是連續變數，不該有代碼表。曾因沿用合併儲存格而長出「0=無、1=有」。
    for v in ("money", "pmoney", "pm1", "stay"):
        assert v not in code_map, f"{v} 不該有代碼表，卻抽到 {code_map.get(v)}"
    # ad_impact1 的代碼跨頁：88/99/1/2 在第 1 頁，3~10 在第 2 頁的無表頭續表。
    # 續表要掛回合併儲存格的擁有者，不能掛給最後掃到的 ad_impact3。
    # 12 ＝ 1~10 十個管道 ＋ 88 未曾看過 ＋ 99 無第二三名（99 是三個名次共用同一格
    # 才被抄進來的，ad_impact1 的資料裡不會出現，實際只用到 11 種）。
    assert len(code_map["ad_impact1"]) == 12, f"ad_impact1 應有 12 個代碼，抽到 {len(code_map['ad_impact1'])}"
    assert code_map["ad_impact1"]["3"] == "電商平台", code_map["ad_impact1"].get("3")
    assert code_map["ad_impact1"]["10"] == "旅行社宣傳行程、摺頁", code_map["ad_impact1"].get("10")

    # 標籤被截斷的簽名：同一個變數的兩個代碼共用同一個標籤。
    # 起因是切標籤的規則遇到逗號就停，而 type 的選項本身含逗號
    # （「參加旅行社規劃的行程,由旅行社包辦(參加旅行團)」），逗號後面整段被丟掉。
    # 景點代碼排除在外：不同縣市可能有同名景點。
    for v, mapping in code_map.items():
        if v == "景點代碼":
            continue
        duplicates = [t for t, n in collections.Counter(mapping.values()).items() if n > 1]
        assert not duplicates, f"{v} 的 {len(mapping)} 個代碼裡標籤重複，可能被截斷：{duplicates}"
    # type 是控制變數，五個選項的差別全在逗號後面，特別釘死。
    assert "曾參加" in code_map["type"]["4"] and "未曾參加" in code_map["type"]["5"], code_map["type"]
    assert code_map["type"]["2"] != code_map["type"]["3"], code_map["type"]

    # 真正重要的檢查：資料裡出現過的景點代碼，對照表查不查得到。
    rows = list(csv.DictReader(open(RAW, encoding="utf-8-sig")))
    sp_cols = [c for c in rows[0] if re.fullmatch(r"sp\d+", c)]
    codes_in_data = {r[c].strip() for r in rows for c in sp_cols if r[c].strip().isdigit()}
    not_found = sorted(codes_in_data - set(code_map["景點代碼"]), key=int)
    coverage = 1 - len(not_found) / len(codes_in_data)
    print(f"  自我檢查通過：景點 {len(code_map['景點代碼'])} 個")
    print(f"  資料出現 {len(codes_in_data)} 種景點代碼，對照表涵蓋 {coverage:.1%}")
    if not_found:
        print(f"  查不到的代碼：{not_found}")
    assert coverage > 0.95, f"涵蓋率只有 {coverage:.1%}，抽取有漏"


if __name__ == "__main__":
    self_check(main())
