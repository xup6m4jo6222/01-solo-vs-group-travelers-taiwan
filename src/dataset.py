"""分析用的讀檔器：照字典把型別標對，並印出每一欄真正可用的 n。

**骨架的「終點：進入分析前的資料狀態確認」**——型別標對、可用 n 印出來。對照關係見 `DECISIONS.md` 的「骨架對照」。

為什麼要這支：

1. **型別標對，錯用會當場報錯而不是安靜給出錯答案。**
   `nation` 的代碼 1~15 是國籍不是數字，用 pandas 預設讀進來會變 int64，
   `df["nation"].mean()` 會算出 7.3 這種毫無意義的值而且不報錯。
   標成 category 之後同一行會直接 TypeError。

2. **空值的排除是靜默的。**
   `taxc` 只有 1,380 個人作答（23.6%），但把它丟進迴歸不會有任何警告，
   pandas 會安靜地把另外 4,462 人整列丟掉。看不到 n 就看不到這件事。

用法：

    from src.dataset import 讀分析資料
    df = 讀分析資料()            # 印出可用 n 的摘要
    df = 讀分析資料(安靜=True)    # 不印

檔名為什麼是英文：這支是唯一會被 `import` 的模組。macOS 與 Windows 對中文檔名的
Unicode 正規化方式不同（NFD vs NFC），同一個 repo 換一台機器 checkout 出來，
`from src.讀檔 import ...` 可能直接找不到模組。函式名留中文——它只活在 Python
的命名空間裡，不碰檔案系統，沒有這個風險。

順序變數用 pandas 的 ordered category：比大小可以（`df["sall"] > 3`），
算平均會報錯——這正是順序尺度該有的行為。
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DATA_PATH = ROOT / "data" / "processed" / "分析用資料.csv"
VARIABLE_DICT_PATH = ROOT / "data" / "interim" / "分析變數字典.csv"
CODE_MAP_PATH = ROOT / "data" / "interim" / "代碼對照表.csv"
VALUE_DICT_PATH = ROOT / "data" / "interim" / "值字典.csv"

# ─────────────────────────────────────────────────────────────────
# 2026-08-10：小類別合併。**判準是「該格少於 50 人就併」**（使用者定案）。
#
# 為什麼要併：`purp1` 的「求學」只有 4 個人，模型給它的係數其實是在配合那 4 個人；
# 而且拔靴重抽時這 4 個人很容易整批倒向同一邊，模型就算不出來（實測 30 次跳過 1 次）。
# 這跟 `spfav` 282 類併成 22 縣市、`freq` 併成 4 級是同一條理由。
#
# 為什麼是 50 不是別的：它剛好切在資料的斷層上——50 人以下有 6 格（4、11、17、
# 26、35、42 人），往上一格就跳到 55 人。不是挑一個好看的整數，是資料自己分開的。
#
# **併完仍然偏小的格子要記得**：purp5 的「其他」41 人、occup12 的「其他」77 人。
# 它們的區間會很寬，那是誠實的呈現，不是要再併下去的理由。
# ─────────────────────────────────────────────────────────────────
SMALL_CELL_MIN = 50

MERGE_PURP = {5: 7, 6: 7}                            # 求學 4／醫療 11 → 併進「其他」26，共 41
MERGE_AGE = {8: 7}                                   # 70 歲及以上 17 → 併進 65-69 歲
MERGE_OCCUP = {9: 13}                                # 基層技術工 42 → 併進其他 35

# ID 是識別碼不是類別，標成 category 只會佔記憶體又不能拿來合併
SKIP_DTYPE = {"ID"}


def load_analysis_data(quiet=False):
    """讀 processed/分析用資料.csv，依字典的「目標型態」欄設定 dtype。"""
    var_dict = pd.read_csv(VARIABLE_DICT_PATH, encoding="utf-8-sig")
    df = pd.read_csv(ANALYSIS_DATA_PATH, encoding="utf-8-sig")

    untyped_cols = []
    for _, row in var_dict.iterrows():
        col, target_dtype = row["變數名"], str(row["目標型態"])
        if col not in df.columns or col in SKIP_DTYPE:
            continue
        if target_dtype.startswith("無序"):
            df[col] = df[col].astype("category")
        elif target_dtype.startswith("有序"):
            # 順序清單就是代碼由小到大。代碼的數字大小本來就代表順序
            # （1=非常不滿意 … 5=非常滿意），不需要另外給清單。
            ordered_codes = sorted(x for x in df[col].dropna().unique())
            df[col] = pd.Categorical(df[col], categories=ordered_codes, ordered=True)
        elif target_dtype == "數值":
            df[col] = pd.to_numeric(df[col], errors="raise")
        else:
            untyped_cols.append(col)

    if not quiet:
        print_report(df, var_dict, untyped_cols)
    return df


def print_report(df, var_dict, untyped_cols):
    meanings = dict(zip(var_dict["變數名"], var_dict["語意"]))
    n_total = len(df)
    print(f"分析用資料　{n_total} 列 × {df.shape[1]} 欄")

    dtype_counts = df.dtypes.astype(str).value_counts()
    print("  型別：" + "、".join(f"{dtype} {n_cols} 欄" for dtype, n_cols in dtype_counts.items()))

    n_missing = df.isna().sum()
    n_missing = n_missing[n_missing > 0].sort_values(ascending=False)
    if len(n_missing) == 0:
        print("  每一欄都是 5,842 人可用，沒有任何空值")
    else:
        print(f"\n  有空值的欄共 {len(n_missing)} 個——"
              "把它們放進模型，pandas 會安靜地整列丟掉：")
        print(f"    {'變數':<20}{'可用 n':>8}{'佔比':>9}   語意")
        for col, n_na in n_missing.items():
            usable = n_total - n_na
            flag = "  ⚠ 不到七成" if usable / n_total < 0.7 else ""
            print(f"    {col:<20}{usable:>8}{usable/n_total:>9.1%}   "
                  f"{str(meanings.get(col, ''))[:22]}{flag}")

    if untyped_cols:
        print(f"\n  ⚠ 目標型態未標，維持 pandas 預設："
              f"{'、'.join(untyped_cols)}")


# 居住地：模型用六組，描述用原始 16 類（`DECISIONS.md` 步驟二）。
# 東南亞內部裂得很開（越南 87.0% 獨自 vs 馬來西亞 33.0%），合併會把第一幕最強的
# 對比吃掉，所以只有進模型時才併。
RESID_6 = {1: "日本", 3: "韓國", 4: "港澳", 2: "中國大陸",
           50: "東南亞", 51: "東南亞", 52: "東南亞", 53: "東南亞",
           54: "東南亞", 55: "東南亞", 59: "東南亞"}


def spfav_city_map():
    """景點代碼 → 22 個縣市。來源是 `代碼對照表.csv` 的「景點代碼」那 476 列。

    對照表本來就抽好了（`建立代碼對照表.py` 有處理縣市分隔列），這裡只是查表。
    """
    m = pd.read_csv(CODE_MAP_PATH, encoding="utf-8-sig", dtype=str)
    m = m[(m["變數名"] == "景點代碼") & m["所屬縣市"].notna()]
    return {int(c): city for c, city in zip(m["代碼"], m["所屬縣市"]) if city}


def value_labels(var):
    """`值字典.csv` 裡某個變數的 {代碼: 中文標籤}。

    **只給畫圖與列表用，不進模型欄位。** 原始資料是代碼，模型欄位就維持代碼，
    中文標籤只活在呈現層——把中文寫進資料欄，等於在資料裡混進顯示格式。
    從檔案讀而不是寫死在程式裡：寫死的清單會在官方改代碼的時候安靜地錯。
    """
    v = pd.read_csv(VALUE_DICT_PATH, encoding="utf-8-sig")
    v = v[v["變數名"] == var]
    return {int(c): str(s) for c, s in zip(v["代碼"], v["標籤"])}


def _merged_category(df, col, merge):
    """把 `merge` 指定的代碼併進別的代碼，回傳仍然是代碼的 Categorical。"""
    code = df[col].astype(float).astype(int).map(lambda c: merge.get(c, c))
    return pd.Categorical(code, categories=sorted(code.unique()), ordered=False)


def add_model_columns(df):
    """加上模型專用的衍生欄。**06 與 07 必須共用這一支，不能各建各的。**

    這三欄不寫回 CSV——它們是分析階段的編碼，不是資料本身。
    但兩份 notebook 只要有一邊自己重寫一次，數字就會安靜地對不起來，
    而這個專案已經有過同樣的前科（同一份資料兩個產生者，改一邊沒改另一邊）。

    - `resid6`：16 類併成 6 組
    - `freq4`：來臺次數編成 1／2／3／4 次以上。6 次以上只有 76 人散在 6–20 次，
      不合併會有空格子
    - `spfav_county`：最喜歡的景點 282 類 → 22 個縣市（D15）。282 類裡有 73 類
      只有 1 個人，一人一類等於給那個人專屬參數，模型會把他背下來而不是找規律
    - `plan3`：提前計畫天數切三組（2026-08-10）。**不能當連續數值放**——
      38.6% 的人回答「剛好 30 天」，而這一組的獨自比例 36.8%，比不到 30 天的
      50.9% 與超過 30 天的 51.8% 都低十幾個百分點，是 V 字形不是單調。
      整欄的值堆在 7／10／14／15／20／30／45／60／90 這些整數上，是回想估計，
      本來就沒有到「天」的精度
    """
    out = df.copy()
    plan = out["plan"].astype(float)
    out["plan3"] = pd.Categorical(
        np.select([plan < 30, plan == 30], ["不到30天", "剛好30天"], "超過30天"),
        categories=["不到30天", "剛好30天", "超過30天"], ordered=True)
    out["purp5"] = _merged_category(out, "purp1", MERGE_PURP)
    out["age7"] = _merged_category(out, "age", MERGE_AGE)
    out["occup12"] = _merged_category(out, "occup", MERGE_OCCUP)
    out["resid6"] = pd.Categorical(
        out["resid"].astype(float).map(lambda x: RESID_6.get(int(x), "歐美紐澳其他")))
    out["freq4"] = pd.Categorical(
        out["freq"].astype(float).clip(upper=4).astype(int),
        categories=[1, 2, 3, 4], ordered=True)
    city = spfav_city_map()
    out["spfav_county"] = pd.Categorical(
        out["spfav"].astype(float).map(lambda x: city.get(int(x)) if pd.notna(x) else None))
    return out


# ─────────────────────────────────────────────────────────────────
# D13（2026-08-08 定案）：控制變數的四個版本
#
# **主結果報 ①，README 對照表放 ①②④。** 判準是「旅行前就固定，還是旅行中才發生」
# ——控制變數要擋的是共同原因，不是中間過程。控制中間過程等於把要量的東西扣掉。
#
# **06、07 與 `核對敘述數字.py` 共用這一份清單**，任何一邊自己重寫，
# 數字就會安靜地對不起來。
# ─────────────────────────────────────────────────────────────────

# ① 你是誰——出發前就固定的十件事。比原本的八個多了 occup 與 mon：
# 職業在「誰會一個人來」的落差排第三大（36.9 個百分點），卻是唯一從頭到尾
# 沒進過模型的，而性別（3.4）一直都在。
CONTROLS_1 = ["mon", "stay", "age", "gender", "educ", "income",
              "occup", "purp1", "type", "resid6"]

# ② ＋ 三個候選對手。回答「會不會其實是別的原因」。
CONTROLS_2 = CONTROLS_1 + ["freq4", "plan", "ad"]

# ③ ＋「這趟做了什麼」。**當初跑出 −0.789 時沒留下變數清單**，這裡重新明確定義
# 為「七個計數 ＋ prepay」，所以重跑的數字不保證等於 −0.789。
#
# 這一版在 README 只留一句話。它的效果掉四成不是發現，是重複計算：
# act1–act19 十九項活動裡，逛夜市、參觀古蹟、泡溫泉、遊樂園、觀光工廠、
# 休閒農場、部落觀光**本身就是地點**，`n_activities` 與 `n_spots` 相關 +0.522。
CONTROLS_3 = CONTROLS_2 + ["n_activities", "n_impressions", "n_attractors", "n_transport",
                           "n_ad_channels", "n_lodging", "n_prepaid_items", "prepay"]

# ④ 全放——連明知道有問題的都放。**它進 README 的理由不是它是好模型，
# 是它是爛模型而結論還是負的。**
SATISFACTION = ["s11", "s12", "s13", "s14", "s21", "s22", "s23",
                "s31", "s32", "s33", "s34", "sall", "ts", "again", "recom"]

# 金額。**D14：解釋消費那條時一律拿掉**——「spend_pp_usd」就是六項人均加總，
# 放進去是拿答案解釋答案（R² 81.08% vs 61.23%，主係數差三倍）。
AMOUNTS = ["money_usd", "pmoney_usd"] + [f"money{i}_pp_usd" for i in range(1, 7)]

CONTROLS_4 = CONTROLS_3 + SATISFACTION + AMOUNTS + ["utax", "spfav_county"]

# **兩組永遠不准進任何一版**，寫在這裡免得日後有人「全放」時手滑放進去：
#   p1–p6　　主角變數就是從這六欄的共同消費人數算出來的，放進去等於放主角自己
#   taxc　　 只有 1,380 人作答（23.6%），放進去 n 直接掉到四分之一
NEVER_CONTROL = ["p1", "p2", "p3", "p4", "p5", "p6", "taxc",
                 "party_size", "party_size_median", "alone", "n_spots", "spend_pp_usd"]

CONTROL_SETS = {"①": CONTROLS_1, "②": CONTROLS_2,
                "③": CONTROLS_3, "④": CONTROLS_4}

# ─────────────────────────────────────────────────────────────────
# 2026-08-10：分析改成兩個命題，「獨自」從解釋變數改成結果變數。
#
#   命題一（05）　這兩群人**是什麼樣的人**——來臺前就固定的特徵
#   命題二（06–08）這兩群人**來臺後做了什麼**——行為／態度／消費
#
# 下面這 13 欄是命題一的預測變數：出發前就決定好，不可能被「這趟一個人來」倒過來
# 影響。判準跟 CONTROLS_1 同一條，只是身分從控制變數變成預測變數。
#
# **刻意不放的**：
#   prepay／pmoney_usd／n_prepaid_items／airf　雖然發生在來臺前，但比較像是
#     「因為一個人來所以這樣安排」，方向可能是反的。改放進 08 的消費分析
#   n_ad_channels　與 ad 講同一件事（看過廣告沒有），放兩個是重複計算
#   n_attractors　　　「吸引你來臺灣的因素」是回想式的動機題，不是客觀特徵
#
# `stay` 維持原尺度（使用者 2026-08-10 定案）。它偏度 6.38、最長 87 晚，
# 少數長住者的槓桿會偏大，這一條要寫進 README 的邊界。
# `plan` 一定要用切好的 `plan3`，理由見 add_model_columns。
# ─────────────────────────────────────────────────────────────────
PRE_TRIP = ["mon", "stay", "age7", "gender", "educ", "income", "occup12",
            "purp5", "type", "resid6", "freq4", "plan3", "ad"]

# 命題二之一（06）：來臺後的**行為**——去了哪、做了什麼。
#
# 判準是「這是做出來的動作，不是感受」。所以：
#   n_impressions（對臺灣印象深刻的事）→ 07，那是感受
#   spfav（最喜歡的景點）　　　　→ 07，那是偏好
#   六項消費金額　　　　　　　　→ 08，自成一支
#
# **五個都維持原尺度。** 四個計數的偏度都在 0.2～2.2 之間，沒有極端拖尾
#（最歪的 n_lodging 值域只有 0–3，偏度大是因為大家都住同一種，不是有離群值）。
#
# **n_spots 與 n_activities 相關 0.522，這是已知的重疊**——十九項活動裡逛夜市、參觀
# 古蹟、泡溫泉、遊樂園本身就是地點。兩個都留，因為它們在這裡是**各自的結果**，
# 不是互為控制變數。互為控制變數才會出事（舊 07 的四版對照就是踩到那個）。
POST_BEHAVIOR = ["n_spots", "n_activities", "n_transport", "n_lodging", "utax"]

# 命題二之二（07）：來臺後的**態度**——感受、評價、偏好。
#
# **刪掉三個，判準是「最大格佔比 ≥ 99%」**（使用者 2026-08-10 定案）：
#   recom 會不會推薦親友　99.9%　　again 會不會再來　99.8%　　taxc 退稅簡便　99.5%
# 這三個等於常數，放進模型問不出東西。**taxc 另外還缺 76.4%。**
#
# **十一項分項滿意度全部留下。** 一度以為它們該刪（因為代碼 0 代表「沒用過所以
# 不能評分」），但實測 0 最多的一項只有 88 人（1.5%），而且**它們的變異是全部
# 態度變數裡最好的**——路標易懂與語言溝通的最大格只佔 45.4%，比整體滿意度
#（60.0%，而且只有 3 級）還分散。
POST_ATTITUDE = ["s11", "s12", "s13", "s14", "s21", "s22", "s23",
                 "s31", "s32", "s33", "s34",          # 十一項分項滿意度
                 "sall", "ts",                        # 整體、交通工具
                 "lc", "agwhy",                       # 低碳意願、再來的目的
                 "n_impressions", "spfav_county"]     # 印象種類數、最喜歡景點的縣市


def merge_small_cells(s, min_n=SMALL_CELL_MIN):
    """把少於 `min_n` 人的類別併掉。**有序的往上併，無序的併成一袋。**

    為什麼要分兩種併法：有序變數（滿意度 1–5）的相鄰類別本來就相似，
    「非常不滿意」併進「不滿意」講得通；無序變數（最喜歡哪個縣市）沒有相鄰
    可言，連江縣併進金門縣毫無道理，只能一起丟進「其他」。

    這條規則跟 05 的 purp5／age7／occup12 是同一條（`SMALL_CELL_MIN`）——
    一格只有 1 個人，模型給它的參數其實是在配合那一個人。
    """
    vc = s.value_counts()
    if str(s.dtype) != "category":
        return s
    if s.cat.ordered:
        # 由小往大掃，不足就併進下一級。最高級不足就往下併。
        levels = list(s.cat.categories)
        mapping, bucket = {}, []
        for lv in levels:
            bucket.append(lv)
            if sum(vc.get(x, 0) for x in bucket) >= min_n:
                for x in bucket:
                    mapping[x] = lv
                bucket = []
        for x in bucket:                       # 尾巴不足的併進前一個已成立的組
            mapping[x] = mapping.get(levels[levels.index(x) - 1], levels[-1])
        new = s.map(mapping)
        cats = list(dict.fromkeys(mapping[lv] for lv in levels))
        return pd.Categorical(new, categories=cats, ordered=True)
    小 = set(vc[vc < min_n].index)
    if not 小:
        return s
    new = s.astype(object).map(lambda x: "其他（各不足 50 人）" if x in 小 else x)
    return pd.Categorical(new)


# 命題二之三（08）：來臺後的**消費**。
#
# **納入預付總額（不除）與六項在臺人均，不納入合計**（使用者 2026-08-10 定案）。
#
# 預付為什麼不除：資料裡**沒有預付的分攤人數欄**，除不下去。用在臺的分攤人數去
# 推估已經在 2026-08-06 否決過——一家四口跟團，團費四人一起付、在臺買東西各付
# 各的，推估會在最關鍵的那群人身上錯得最離譜，而且沒有任何欄位能驗證。
#
# **所以預付這一列的解讀要附但書**：多人同遊的預付金額本來就可能含好幾個人的份，
# 看到「多人同遊預付比較多」不能直接讀成「每個人花比較多」。
#
# 為什麼不納入合計：合計 = 六項人均加總，跟六個分項是同一批資訊的兩種切法，
# 兩個都放等於同一件事講兩次。分項比合計多告訴我們「差在哪一項」。
SPEND_ITEMS = ["pmoney_usd"] + [f"money{i}_pp_usd" for i in range(1, 7)]


def add_spend_columns(df):
    """把七個金額各拆成兩欄：**有沒有花**、以及**花了的話花多少（取對數）**。

    為什麼要拆：零太多了——雜費 58.3% 的人是 0、預付 48.2%、旅館內 46.2%。
    把「沒花」和「花很少」壓成同一個數字，看到的差異分不出是哪一種：
    是「獨自旅行的人比較不會花這筆錢」，還是「花的人裡面獨自的花比較少」。

    **三十秒解釋**：每一項問兩個問題——有沒有花、花了的話花多少。

    做法：`{欄}_有` 是 0／1；`{欄}_log` 是**有花的人的對數金額減掉「有花的人的
    平均對數金額」**，沒花的人填 0。

    **中心化那一步不是裝飾，是必要的。** 第一版沒有減平均，`_log` 在沒花的人身上
    是 0、在有花的人身上是 4～6，結果它跟 `_有` 的相關高到 **0.75～0.985**，
    兩個係數就變成一個超大的正、一個超大的負互相抵消——實測「有預付」跑出
    +54 個百分點，而原始描述的差距只有 17.8。**那不是發現，是共線性。**

    減掉平均之後，`_有` 讀作「在平均金額上，花不花的那一跳」，
    `_log` 讀作「有花的人裡面，金額每差一個對數單位的差異」，兩者幾乎不相關。

    **不用 log(x+1) 的理由**：加 1 是在美元尺度上加一個沒有意義的常數，
    而且它把「沒花」和「花 1 美元」當成幾乎一樣。拆成兩欄才分得開。
    """
    out = df.copy()
    for c in SPEND_ITEMS:
        x = out[c].astype(float)
        有 = (x > 0)
        lg = np.log(x.where(有, 1.0))
        out[f"{c}_有"] = 有.astype(int)
        out[f"{c}_log"] = np.where(有, lg - lg[有].mean(), 0.0)
    return out


POST_SPEND = [f"{c}{s}" for c in SPEND_ITEMS for s in ("_有", "_log")]


def add_attitude_columns(df):
    """把 07 要用的態度變數就地合併小類別，回傳新的 DataFrame。

    **刻意做成獨立的一支、由 notebook 明確呼叫**，不塞進 `add_model_columns`——
    後者是 05／06／07 共用的，如果它偷偷改了 s11–s34 的類別，
    別的地方拿到的就不是原始尺度，而且沒有人會發現。

    `lc`（低碳旅行意願）另外處理：官方**沒有標尺度**，所以不能當連續數值放
    ——那等於假設 1、2、3 的間隔一樣大，而我們不知道。改成三類的名目變數，
    多花 1 個參數，但不假設任何東西。
    """
    out = df.copy()
    out["lc"] = pd.Categorical(out["lc"].astype(float).astype("Int64"))
    for c in POST_ATTITUDE:
        out[c] = merge_small_cells(out[c])
    return out

# D4：參照組取人數最多那一類，居住地例外取日本（人數最多的也是日本，寫死是為了
# 讓「為什麼是日本」有紀錄可查，而不是碰巧）。
REFERENCE_OVERRIDE = {"resid6": "日本"}


def reference_groups(df, cols):
    """每個類別變數的參照組（D4：取人數最多那一類）。

    **所有係數都是「相對於參照組」**，所以這個選擇不影響模型好壞，
    但影響讀者看到的每一個數字怎麼解讀。

    用規則算而不是手寫清單：手寫的清單會在加變數的時候漏掉新變數，
    然後 pandas 安靜地拿「排序後的第一類」當基準——那通常不是你想要的那一類。
    """
    out = {}
    for c in cols:
        if str(df[c].dtype) != "category":
            continue
        out[c] = REFERENCE_OVERRIDE.get(c, df[c].value_counts().index[0])
    return out


def self_check():
    df = load_analysis_data(quiet=True)
    assert len(df) == 5842, len(df)

    # 名目變數算平均要報錯，不是安靜給出無意義的數字
    assert str(df["nation"].dtype) == "category", df["nation"].dtype
    try:
        df["nation"].mean()
    except TypeError:
        pass
    else:
        raise AssertionError("nation 算得出平均，型別沒標對")

    # 順序變數要比得出大小，但一樣不能算平均
    assert df["sall"].cat.ordered, "sall 應為 ordered category"
    assert (df["sall"] > 3).sum() > 0, "sall 應比得出大小"

    # 數值變數要算得出平均
    assert 400 < df["money_usd"].mean() < 2000, df["money_usd"].mean()

    # 曝露變數：獨自是二分，同行人數是數值
    assert set(df["alone"].dropna().unique()) == {0, 1}, df["alone"].unique()
    assert df["party_size"].max() == 9

    # 空值最多的那一欄，可用 n 要跟直接數的一致
    raw = pd.read_csv(ANALYSIS_DATA_PATH, encoding="utf-8-sig")
    assert raw["taxc"].notna().sum() == df["taxc"].notna().sum()

    # 模型衍生欄：六組不重不漏、freq4 的四類人數與原始 freq 對得上
    m = add_model_columns(df)
    assert m["resid6"].isna().sum() == 0, "resid6 有沒對映到的代碼"
    assert set(m["resid6"].cat.categories) == {
        "日本", "韓國", "港澳", "中國大陸", "東南亞", "歐美紐澳其他"}, \
        sorted(m["resid6"].cat.categories)
    assert len(m) == m.groupby("resid6", observed=True).size().sum()
    assert m["freq4"].isna().sum() == 0, "freq4 有缺失"
    assert m["freq4"].max() == 4 and m["freq4"].min() == 1
    # 第 4 類必須等於原始 freq >= 4 的人數，否則 clip 的邊界寫錯了
    assert (m["freq4"] == 4).sum() == (df["freq"].astype(float) >= 4).sum()
    assert (m["freq4"] == 1).sum() == (df["freq"].astype(float) == 1).sum()

    # spfav_county（D15）：282 類併成 22 個縣市，只有 spfav 本身沒填的人才是空的。
    # 有任何一個景點代碼查不到縣市，這裡就會多出空值。
    assert len(m["spfav_county"].cat.categories) == 22, \
        sorted(m["spfav_county"].cat.categories)
    assert m["spfav_county"].isna().sum() == df["spfav"].isna().sum(), \
        (m["spfav_county"].isna().sum(), df["spfav"].isna().sum())

    # 控制變數清單：四版必須層層包含，欄位必須都存在，而且不准碰 NEVER_CONTROL。
    # p1–p6 尤其危險——主角變數就是從那六欄算出來的，放進去等於放主角自己。
    for name, cols in CONTROL_SETS.items():
        missing = [c for c in cols if c not in m.columns]
        assert not missing, f"控制變數 {name} 有欄位不存在：{missing}"
        assert len(cols) == len(set(cols)), f"控制變數 {name} 有重複欄位"
        banned = [c for c in cols if c in NEVER_CONTROL]
        assert not banned, f"控制變數 {name} 放進了不准放的欄位：{banned}"
    assert set(CONTROLS_1) < set(CONTROLS_2) < set(CONTROLS_3) < set(CONTROLS_4)
    assert len(CONTROLS_1) == 10, len(CONTROLS_1)

    # 參照組：規則算出來的，要跟 07 原本手挑的八個一模一樣。
    # 對不上就代表「取人數最多那一類」這條規則沒有忠實描述原本的做法。
    手挑 = {"age": 2, "gender": 2, "type": 5, "educ": 2, "income": 3,
            "purp1": 1, "resid6": "日本"}
    算出來 = reference_groups(m, CONTROLS_4)
    for c, want in 手挑.items():
        assert 算出來[c] == want, f"{c} 的參照組：規則算出 {算出來[c]}，07 原本用 {want}"

    print("  自我檢查通過：名目算平均會報錯、順序比得出大小、可用 n 與原檔一致、"
          "模型衍生欄（resid6／freq4／spfav_county）不重不漏、"
          "四版控制變數層層包含且沒碰 p1–p6、參照組規則與 07 手挑的一致")


if __name__ == "__main__":
    load_analysis_data()
    print()
    self_check()
