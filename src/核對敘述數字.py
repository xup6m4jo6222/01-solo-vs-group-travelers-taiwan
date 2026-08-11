"""核對 notebook 的 markdown 裡手打的每一個數字，跟資料重算的值是否相符。

**骨架的「可追溯性」**，貫穿全程。對照關係見 `DECISIONS.md` 的「骨架對照」。

## 為什麼需要這支

notebook 的 markdown cell 裡有大量寫死的統計數字——「87.6% 沒被問」、
「2,240 筆標記」、「偏度 6.4」。**這些數字是人抄上去的，程式一格都沒算過。**

它們出現在敘述裡，讀者（包括未來的自己）會以為那是跑出來的。
但資料換一版、規則改一條，那些數字不會跟著變，也不會報錯。
**一個看起來像結論、實際上是手抄的數字，是這份 notebook 唯一真的會害到人的地方。**

## 這支怎麼守

**它不存一份自己的抄本**——存了就只是把同一個問題換個地方犯。
它用正規表達式**直接從 .ipynb 的 markdown 把數字挖出來**，跟重算值比對。
所以 markdown 改了，這支自動讀到新的值；改錯了，它就紅。

## 守的不只 notebook

`README.md` 的結論段一樣是手打的數字，而且它是給陌生人看的那一份，錯了最傷。
所以最後一區守 README，寫法跟 notebook 完全一樣，只是檔名換成 `README.md`。

## 怎麼加一條

在 `核對項目()` 裡加：`(檔名, 敘述, 樣式, 重算值)`。
樣式是一個正規表達式，每個括號群組對應一個要核對的數字，
順序要跟重算值的順序一致。同一個樣式在檔案裡出現幾次都會被抓出來一起比。

## 核對不到的東西

`02` 說「進來的時候有 1,117 格被標成真缺失」——那是偵測規則的中間產物，
沒有存成檔案，從最終產物重算不出來。這種只能列出來說「守不到」，
**不要假裝有在守**。

跑法：python src/核對敘述數字.py
"""

import re
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.bootstrap import (add_noise_baselines, build_design,  # noqa: E402
                          delta_r2_point, fit_ols, r2)
from src.dataset import (CONTROL_SETS, CONTROLS_1, load_analysis_data,  # noqa: E402
                         add_model_columns, load_analysis_data,
                         reference_groups)

RAW_DATA = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
INTERIM_DIR = ROOT / "data" / "interim"
ANALYSIS_DATA = ROOT / "data" / "processed" / "分析用資料.csv"
NOTEBOOK_DIR = ROOT / "notebooks"

SEA_CODES = {50, 51, 52, 53, 54, 55, 59}
VIETNAM_CODE = 55
# 05 第 10 節的「跟團」＝ 旅行社介入行程安排的兩類：
#   1 = 參加旅行社規劃的行程、2 = 自行規劃但由旅行社包辦
# 這裡跟 notebook 第 10 節的程式碼同一個定義。第 5 節的表格把兩類分開列，
# 那是描述；第 10 節問的是「團體旅遊會不會解釋掉居住地的差異」，兩類都算。
GROUP_TOUR_CODES = {1, 2}

CANNOT_GUARD = [
    ("02", "進來的時候有 1,117 格被標成真缺失",
     "偵測規則的中間產物，沒存成檔案，從最終產物重算不出來"),
    # 舊 05–08 的兩條「守不到」隨 notebook 一起封存（2026-08-10）。
    ("05", "拔靴區間的上下界，以及「30 個方向確定 / 28 個跨過 0」這兩個計數",
     "區間要重跑 1,000 次羅吉斯迴歸、五分鐘起跳，慢到沒人想跑的守門工具等於沒有。"
     "而「方向確定幾個」是從區間算出來的，所以一起守不到。"
     "邊際效果的點估計全部有守；區間的可重現性由 src/logit.py 的固定種子檢查守住"),
    ("06", "「控制之後只剩 2 個站得住」這個計數",
     "同上：要判斷一個變數站不站得住，得看它的拔靴區間有沒有跨過 0，"
     "而區間要重跑 1,000 次迴歸。五個行為變數的邊際效果點估計全部有守，"
     "但『幾個存活』這個數字守不到——**寧可列出來說守不到，不要寫一個永遠回傳 2 的假守門**"),
    ("07", "「未控制 20 個 → 控制 14 個方向確定」與「滿意度正 4 個、負 3 個」",
     "同上，這四個計數都是從拔靴區間算出來的。態度的邊際效果點估計有守"),
    ("README", "結論段引用的「30 個」「只剩 2 個」「7 個裡 4 正 3 負」，以及所有拔靴區間的上下界",
     "跟 05／06／07 是同一批數字，同一個理由：都要重跑 1,000 次迴歸才算得出來。"
     "README 裡的邊際效果點估計、AUC、比例、人數全部有守"),
]


def read_markdown(name):
    """把一份文件的 markdown 串成一段文字。`.md` 直接讀，`.ipynb` 只取 markdown cell。

    連續空白（含 cell 內的換行）壓成單一空格——markdown 在哪裡斷行是排版決定，
    不該影響一句話比不比對得到。
    """
    if name.endswith(".md"):
        text = (ROOT / name).read_text(encoding="utf-8")
    else:
        nb = json.loads((NOTEBOOK_DIR / name).read_text(encoding="utf-8"))
        text = "\n".join("".join(c["source"]) for c in nb["cells"]
                         if c["cell_type"] == "markdown")
    return re.sub(r"\s+", " ", text)


def load_data():
    raw = pd.read_csv(RAW_DATA, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    after_restructure = pd.read_csv(INTERIM_DIR / "01_結構整理.csv", encoding="utf-8-sig")
    analysis = pd.read_csv(ANALYSIS_DATA, encoding="utf-8-sig")
    outlier_flags = pd.read_csv(INTERIM_DIR / "異常值標記.csv", encoding="utf-8-sig")
    true_missing = pd.read_csv(INTERIM_DIR / "真缺失清單.csv", encoding="utf-8-sig", dtype=str)
    # 獨自比例要算平均，但不能加欄進 分析——04 有一條敘述核對的正是它的欄數，
    # 加一欄就會把那條核對弄成 79 欄。
    alone = analysis["alone"].astype(float)
    return raw, after_restructure, analysis, outlier_flags, true_missing, alone


def 支付人數矩陣(analysis):
    """六個分項中「該項有花錢」的共同支付人數。沒花錢的格子是 0，要排除。"""
    p = analysis[[f"p{i}" for i in range(1, 7)]].astype(float)
    return p.where(p > 0)


def 三種算法(analysis):
    """最大值／中位數／最小值三種收斂規則各自算出的獨自比例（%）。"""
    p = 支付人數矩陣(analysis)
    return [(f(axis=1) == 1).mean() * 100
            for f in (p.max, p.median, p.min)]


def 換算法會變的人數(analysis):
    """最大值規則與最小值規則分類不一致的人數。"""
    p = 支付人數矩陣(analysis)
    return int(((p.max(axis=1) == 1) != (p.min(axis=1) == 1)).sum())


def 六項不一致比例(analysis):
    """六項填的支付人數不完全相同的人佔多少（%）。"""
    p = 支付人數矩陣(analysis)
    return float((p.max(axis=1) != p.min(axis=1)).mean() * 100)


def alone_rate_by_education(analysis, alone, region_mask):
    education = analysis.loc[region_mask, "educ"].astype(float)
    return alone[region_mask].groupby(education, observed=True).mean()


def n_by_education(analysis, region_mask):
    education = analysis.loc[region_mask, "educ"].astype(float)
    return education.groupby(education, observed=True).size()


def education_gap(analysis, alone, region_mask, side):
    """左半邊 = 小學中學(1) − 大專(2)；右半邊 = 碩博(3) − 大專(2)，單位百分點。"""
    rates = alone_rate_by_education(analysis, alone, region_mask)
    return (rates[1 if side == "左" else 3] - rates[2]) * 100


def residence_to_six_regions(analysis):
    """把 16 類居住地併成 05 第 8.1 節用的六區。"""
    fixed = {1: "日本", 3: "韓國", 4: "港澳", 2: "中國大陸"}
    def classify(code):
        code = int(code)
        return "東南亞" if code in SEA_CODES else fixed.get(code, "歐美紐澳其他")
    return analysis["resid"].astype(float).map(classify)


def gap_in_points(analysis, alone, col, min_group_size):
    grouped = alone.groupby(analysis[col].astype(float), observed=True).agg(["mean", "size"])
    grouped = grouped[grouped["size"] >= min_group_size]
    return (grouped["mean"].max() - grouped["mean"].min()) * 100


def build_checks():
    raw, after_restructure, analysis, outlier_flags, true_missing, alone = load_data()
    raw_shape = raw.shape       # 08 那一區會把 raw 這個名字拿去裝別的東西
    checks = []
    add = lambda *a: checks.append(a)

    # ── 01 結構檢視與型態轉換 ────────────────────────────────────────
    n = "01_結構檢視與型態轉換.ipynb"
    add(n, "239 欄整理成幾個變數", r"239 欄整理成 (?:\*\*)?(\d+)(?:\*\*)? ?個變數",
       [f"{after_restructure.shape[1]}"])
    add(n, "t6 的勾選率", r"`t6` 欄的勾選率是 \*\*([\d.]+)%\*\*",
       [f"{(raw['t6'].str.strip() == '1').mean() * 100:.1f}"])
    guide_complaint_cols = [f"gus{i}" for i in range(1, 9)]
    add(n, "導遊不滿意 8 項的總勾選人次", r"總共只有 \*\*(\d+) 人次\*\*勾選",
       [f"{int((raw[guide_complaint_cols] == '1').sum().sum())}"])
    add(n, "purp2 無次要目的的比例", r"([\d.]+)% 的人是「無次要目的」",
       [f"{(raw['purp2'].str.strip() == '0').mean() * 100:.1f}"])
    add(n, "gs 代碼 9 的比例", r"([\d.]+)% 是代碼 9",
       [f"{(raw['gs'].str.strip() == '9').mean() * 100:.1f}"])
    joined_tour = raw["type"].str.strip() == "1"
    add(n, "問卷 C1 跳答規則涵蓋的人數", r"實測正好 (\d+) 人",
       [f"{int(joined_tour.sum())}"])
    add(n, "btimes／bprice 沒被問的比例", r"([\d.]+)% 沒被問",
       [f"{(~joined_tour).mean() * 100:.1f}"])

    # ── 02 重複值與缺失值 ──────────────────────────────────────────
    n = "02_重複值與缺失值處理.ipynb"
    add(n, "查證後真缺失的格數與人數", r"只剩 (\d+) 格、(\d+) 個人",
       [f"{len(true_missing)}", f"{true_missing['ID'].nunique()}"])

    # ── 03 文字正規化與幣別換算 ────────────────────────────────────
    n = "03_文字正規化與幣別換算.ipynb"
    add(n, "用新臺幣報帳的比例", r"([\d.]+)% 的人用新臺幣報帳",
       [f"{(raw['dollar'].str.strip() == '新台幣').mean() * 100:.1f}"])

    # ── 04 異常值 ─────────────────────────────────────────────────
    n = "04_異常值.ipynb"
    add(n, "分析用資料的欄數（開頭）", r"讀進 5,842 列 × (\d+) 欄",
       [f"{analysis.shape[1]}"])
    add(n, "分析用資料的欄數（版本鏈表格）", r"\*\*5,842 × (\d+)\*\*",
       [f"{analysis.shape[1]}"])
    add(n, "異常值標記的筆數（版本鏈表格）", r"異常值標記\.csv` \| ([\d,]+) 筆",
       [f"{len(outlier_flags):,}"])
    add(n, "異常值標記的筆數（結尾）", r"被標記的 ([\d,]+) 筆極端值",
       [f"{len(outlier_flags):,}"])

    # ── 05 來臺前結構（2026-08-10 新分析）──────────────────────────
    #
    # 舊的 05–08 守門條目已隨 notebook 一起封存（封存前 56 條全部相符）。
    # 這一區是新的，隨著 06–08 完成再往下加。
    #
    # **邊際效果的點估計要重跑一次羅吉斯迴歸（約 5 秒）**，比前處理那些條目慢，
    # 但仍在「跑得動所以有人會跑」的範圍內。拔靴區間不守，理由同舊版：
    # 重算要跑 1,000 次迴歸、五分鐘起跳，慢到沒人想跑的守門工具等於沒有。
    n = "05_來臺前結構.ipynb"
    from src.dataset import add_model_columns, PRE_TRIP     # noqa: E402
    from src.logit import fit_logit                         # noqa: E402
    model_df = add_model_columns(load_analysis_data(quiet=True))
    logit = fit_logit(model_df, "alone", PRE_TRIP)
    ame = logit["邊際效果"]

    add(n, "獨自旅行的人數與比例", r"（([\d,]+) 人，佔 ([\d.]+)%）",
       [f"{int(alone.sum()):,}", f"{alone.mean() * 100:.1f}"])
    add(n, "整體分辨能力 AUC", r"AUC = ([\d.]+)。", [f"{logit['auc']:.3f}"])
    add(n, "係數總數", r"([\d]+) 個係數裡", [f"{len(ame)}"])
    add(n, "業務目的的邊際效果", r"業務來臺 \+([\d.]+)（",
       [f"{ame['purp5＝2（對照 1）']:.1f}"])
    add(n, "探親訪友的邊際效果", r"探親訪友 \+([\d.]+)（",
       [f"{ame['purp5＝4（對照 1）']:.1f}"])
    add(n, "跟團的邊際效果", r"、跟團 \+([\d.]+)（",
       [f"{ame['type＝1（對照 5）']:.1f}"])
    add(n, "65 歲以上的邊際效果", r"65 歲以上 -([\d.]+)（",
       [f"{-ame['age7＝7（對照 2）']:.1f}"])
    add(n, "東南亞與港澳的邊際效果",
       r"東南亞比日本高 \+([\d.]+).*?港澳比日本低 -([\d.]+)",
       [f"{ame['resid6＝東南亞（對照 日本）']:.1f}",
        f"{-ame['resid6＝港澳（對照 日本）']:.1f}"])
    add(n, "剛好 30 天的邊際效果", r"的低 -([\d.]+) 個百分點",
       [f"{-ame['plan3＝剛好30天（對照 超過30天）']:.1f}"])

    plan = analysis["plan"].astype(float)
    add(n, "回答「剛好 30 天」的比例", r"([\d.]+)% 的人答「剛好 30 天」",
       [f"{(plan == 30).mean() * 100:.1f}"])
    add(n, "三種算法的獨自比例", r"從 ([\d.]+)% 變成 ([\d.]+)% 或 ([\d.]+)%",
       [f"{s:.1f}" for s in 三種算法(analysis)])
    add(n, "換算法會改變分類的人數", r"有 ([\d,]+) 人（([\d.]+)%）分類直接相反",
       [f"{換算法會變的人數(analysis):,}",
        f"{換算法會變的人數(analysis) / len(analysis) * 100:.1f}"])
    add(n, "六項填的數字不一樣的比例", r"([\d.]+)% 的人六項填的數字不一樣",
       [f"{六項不一致比例(analysis):.1f}"])
    add(n, "小類別的人數", r"「求學」只有 (\d+) 個人、`age` 的「70 歲以上」(\d+) 人、"
                          r"`occup` 的「基層技術工」(\d+) 人",
       [f"{int((analysis['purp1'].astype(float) == 5).sum())}",
        f"{int((analysis['age'].astype(float) == 8).sum())}",
        f"{int((analysis['occup'].astype(float) == 9).sum())}"])
    stay = analysis["stay"].astype(float)
    add(n, "停留夜數的偏度與極值", r"偏度是 ([\d.]+)（中位數 (\d+) 晚，最長 (\d+) 晚）",
       [f"{stats.skew(stay):.2f}", f"{stay.median():.0f}", f"{stay.max():.0f}"])

    # ── 06 來臺後行為 ─────────────────────────────────────────────
    n = "06_來臺後行為.ipynb"
    from src.dataset import POST_BEHAVIOR                    # noqa: E402
    無控制 = fit_logit(model_df, "alone", POST_BEHAVIOR)
    有控制 = fit_logit(model_df, "alone", POST_BEHAVIOR + PRE_TRIP)
    行為 = lambda m, c: m["邊際效果"][f"{c}（每 +1）" if c != "utax"
                                    else "utax＝1（對照 0）"]

    add(n, "三個模型的 AUC（第 3 節表格）",
       r"\| 只有來臺前 13 個（`05` 的模型） \| ([\d.]+) \|.*?"
       r"\| 只有 5 個行為 \| ([\d.]+) \|.*?\| 兩邊都有 \| ([\d.]+) \|",
       [f"{logit['auc']:.3f}", f"{無控制['auc']:.3f}", f"{有控制['auc']:.3f}"])
    add(n, "行為加進去之後 AUC 的增益",
       r"AUC 只從 ([\d.]+) 升到 ([\d.]+)——多 ([\d.]+)",
       [f"{logit['auc']:.3f}", f"{有控制['auc']:.3f}",
        f"{有控制['auc'] - logit['auc']:.3f}"])
    add(n, "這一支的樣本數", r"n 是 ([\d,]+)，不是 5,842",
       [f"{有控制['n']:,}"])
    add(n, "住宿型態的兩個邊際效果", r"\| 住過幾種地方 \| ([+-][\d.]+) .*? \| ([+-][\d.]+) ",
       [f"{行為(無控制, 'n_lodging'):+.2f}", f"{行為(有控制, 'n_lodging'):+.2f}"])
    add(n, "退稅的兩個邊際效果", r"\| 有沒有辦退稅 \| ([+-][\d.]+) .*? \| ([+-][\d.]+) ",
       [f"{行為(無控制, 'utax'):+.2f}", f"{行為(有控制, 'utax'):+.2f}"])
    add(n, "活動的兩個邊際效果", r"\| 參加幾種活動 \| ([+-][\d.]+) .*? \| ([+-][\d.]+) ",
       [f"{行為(無控制, 'n_activities'):+.2f}", f"{行為(有控制, 'n_activities'):+.2f}"])
    add(n, "交通工具的兩個邊際效果",
       r"未控制 ([+-][\d.]+)，控制後 ([+-][\d.]+)（\[[^\]]+\]）。 \*\*三、",
       [f"{行為(無控制, 'n_transport'):+.2f}", f"{行為(有控制, 'n_transport'):+.2f}"])
    add(n, "景點的兩個邊際效果",
       r"未控制 ([+-][\d.]+)，控制後 ([+-][\d.]+)（\[[^\]]+\]）。控制變數通常",
       [f"{行為(無控制, 'n_spots'):+.2f}", f"{行為(有控制, 'n_spots'):+.2f}"])
    add(n, "跟團符合定義的比例與兩群人的平均景點數",
       r"跟團旅客有 ([\d.]+)% 符合「?獨自」?的定義，而他們平均去 ([\d.]+) 個景點、"
       r"沒跟團的只有 ([\d.]+)",
       [f"{alone[model_df['type'].astype(float).isin(GROUP_TOUR_CODES)].mean() * 100:.1f}",
        f"{model_df.loc[model_df['type'].astype(float).isin(GROUP_TOUR_CODES), 'n_spots'].astype(float).mean():.2f}",
        f"{model_df.loc[~model_df['type'].astype(float).isin(GROUP_TOUR_CODES), 'n_spots'].astype(float).mean():.2f}"])
    add(n, "景點與活動的相關", r"相關 ([\d.]+)，但它們不是同一件事",
       [f"{model_df[['n_spots', 'n_activities']].astype(float).corr().iloc[0, 1]:.3f}"])
    # 邊界那一節新增的對照：活動單獨放 vs 五個一起放。
    # 單獨放要另外跑一條迴歸（只有該行為 ＋ 來臺前 13 個），約 3 秒。
    單獨 = fit_logit(model_df, "alone", ["n_activities"] + PRE_TRIP)
    add(n, "活動單獨放與一起放的對照",
       r"單獨放進模型是 ([+-−][\d.]+)，跟其他四個一起放是 ([+-−][\d.]+)",
       [f"−{abs(單獨['邊際效果']['n_activities（每 +1）']):.2f}",
        f"−{abs(行為(有控制, 'n_activities')):.2f}"])

    # ── 07 來臺後態度 ─────────────────────────────────────────────
    n = "07_來臺後態度.ipynb"
    from src.dataset import (POST_ATTITUDE, add_attitude_columns)  # noqa: E402
    att_df = add_attitude_columns(model_df)
    att_d = att_df[["alone", *POST_ATTITUDE, *PRE_TRIP]].dropna()
    前07 = fit_logit(att_d, "alone", PRE_TRIP)
    態07 = fit_logit(att_d, "alone", POST_ATTITUDE)
    全07 = fit_logit(att_d, "alone", POST_ATTITUDE + PRE_TRIP)
    態度 = lambda m, k: m["邊際效果"][k]

    add(n, "完整個案 n 與掉了幾人",
       r"n 是 ([\d,]+)，不是 5,842。.*?掉了 (\d+) 人（([\d.]+)%）",
       [f"{len(att_d):,}", f"{len(att_df) - len(att_d)}",
        f"{100 * (1 - len(att_d) / len(att_df)):.1f}"])
    add(n, "三個模型的 AUC（第 3 節表格）",
       r"\| 只有來臺前 13 個 \| ([\d.]+) \|.*?\| 只有態度 17 個 \| ([\d.]+) \|"
       r".*?\| 兩邊都有 \| ([\d.]+) \|",
       [f"{前07['auc']:.3f}", f"{態07['auc']:.3f}", f"{全07['auc']:.3f}"])
    add(n, "態度加進去之後 AUC 的增益",
       r"AUC 從 ([\d.]+) 升到 ([\d.]+)——多 ([\d.]+)",
       [f"{前07['auc']:.3f}", f"{全07['auc']:.3f}",
        f"{全07['auc'] - 前07['auc']:.3f}"])
    add(n, "態度的係數總數", r"([\d]+) 個係數裡有",
       [f"{sum(1 for k in 全07['邊際效果'].index if k.split('＝')[0].split('（')[0] in POST_ATTITUDE)}"])
    add(n, "入境通關（非常滿意對照滿意）", r"入境通關便捷：非常滿意（對照 滿意） \| ([+-][\d.]+)",
       [f"{態度(全07, 's11＝5（對照 4）'):+.2f}"])
    add(n, "路標易懂（非常滿意對照滿意）", r"路標易懂：非常滿意（對照 滿意） \| ([+-][\d.]+)",
       [f"{態度(全07, 's21＝5.0（對照 4.0）'):+.2f}"])
    add(n, "整體滿意度（滿意對照非常滿意）",
       r"整體滿意度：滿意（對照 非常滿意） \| ([+-][\d.]+)",
       [f"{態度(全07, 'sall＝4（對照 5）'):+.2f}"])
    add(n, "再來目的＝業務的控制前後",
       r"未控制 ([+-][\d.]+)（\[[^\]]+\]），控制之後 ([+-][\d.]+)",
       [f"{態度(態07, 'agwhy＝2（對照 1）'):+.2f}",
        f"{態度(全07, 'agwhy＝2（對照 1）'):+.2f}"])
    add(n, "高雄市（對照臺北市）", r"高雄市 ([+-][\d.]+)（",
       [f"{態度(全07, 'spfav_county＝高雄市（對照 臺北市）'):+.2f}"])
    add(n, "刪掉三個變數的最大格佔比",
       r"會不會推薦親友 \| ([\d.]+)% \|.*?會不會再度來臺 \| ([\d.]+)% \|"
       r".*?覺得退稅手續簡便 \| ([\d.]+)% \|",
       [f"{analysis[c].value_counts(dropna=True).iloc[0] / analysis[c].notna().sum() * 100:.1f}"
        for c in ("recom", "again", "taxc")])
    add(n, "退稅那一欄的缺失率", r"而且 ([\d.]+)% 沒答",
       [f"{analysis['taxc'].isna().mean() * 100:.1f}"])
    add(n, "住宿設施安全的缺失人數", r"住宿設施安全」（(\d+) 人",
       [f"{int(analysis['s33'].isna().sum())}"])

    # ── 08 來臺後消費 ─────────────────────────────────────────────
    n = "08_來臺後消費.ipynb"
    from src.dataset import (SPEND_ITEMS, POST_SPEND,          # noqa: E402
                             add_spend_columns)
    sp_df = add_spend_columns(model_df)
    sp_d = sp_df[["alone", *POST_SPEND, *PRE_TRIP]].dropna()
    有欄 = [f"{c}_有" for c in SPEND_ITEMS]
    金欄 = [f"{c}_log" for c in SPEND_ITEMS]
    auc = lambda cols: fit_logit(sp_d, "alone", cols)["auc"]
    前08, 有08, 金08 = auc(PRE_TRIP), auc(有欄), auc(金欄)
    有前08, 全08 = auc(有欄 + PRE_TRIP), auc(POST_SPEND + PRE_TRIP)

    add(n, "五個模型的 AUC（第 3 節表格）",
       r"\| 只有來臺前 13 個 \| ([\d.]+) \|.*?\| 只有「有沒有花」7 個 \| ([\d.]+) \|"
       r".*?\| 只有「花多少」7 個 \| ([\d.]+) \|"
       r".*?\| 「有沒有花」＋來臺前 \| ([\d.]+) \|.*?\| 全部＋來臺前 \| ([\d.]+) \|",
       [f"{x:.3f}" for x in (前08, 有08, 金08, 有前08, 全08)])
    add(n, "加上消費之後 AUC 的增益",
       r"AUC 從 ([\d.]+) 升到 ([\d.]+)——多 ([\d.]+)",
       [f"{前08:.3f}", f"{全08:.3f}", f"{全08 - 前08:.3f}"])
    add(n, "「有沒有花」那一半的增益", r"那一半就多了 ([\d.]+)",
       [f"{有前08 - 前08:.3f}"])

    # 綁法一：花的項目數與「獨自」的關係
    P08 = analysis[[f"p{i}" for i in range(1, 7)]].astype(float)
    項數 = (P08 > 0).sum(axis=1)
    比例 = alone.groupby(項數).mean() * 100
    add(n, "花 1 項與花 6 項的獨自比例", r"從 ([\d.]+)% 掉到 ([\d.]+)%，單調下降",
       [f"{比例[1]:.1f}", f"{比例[6]:.1f}"])
    add(n, "項目數與獨自的相關", r"相關 (-?[\d.]+)）；（2）",
       [f"{項數.corr(alone):.3f}"])

    # 綁法二：人均 vs 原始金額的 AUC 對照
    raw = {}
    for i in range(1, 7):
        x = analysis[f"money{i}_usd"].astype(float)
        raw[f"raw{i}_有"] = (x > 0).astype(int)
        lg_ = np.log(x.where(x > 0, 1.0))
        raw[f"raw{i}_log"] = np.where(x > 0, lg_ - lg_[x > 0].mean(), 0.0)
    raw_df = pd.concat([sp_d.reset_index(drop=True),
                        pd.DataFrame(raw).loc[sp_d.index].reset_index(drop=True)], axis=1)
    RAW08 = ["pmoney_usd_有", "pmoney_usd_log"] + \
        [f"raw{i}{s}" for i in range(1, 7) for s in ("_有", "_log")]
    add(n, "人均與原始金額的 AUC 對照",
       r"\| 人均（除過） \| ([\d.]+) \|.*?\| 原始金額（沒除） \| \*\*([\d.]+)\*\* \|",
       [f"{auc(POST_SPEND):.3f}",
        f"{fit_logit(raw_df, 'alone', RAW08)['auc']:.3f}"])

    # 第一版（沒有中心化）的係數也要守——它是 notebook 裡「這是共線性不是發現」
    # 那一段的證據。**重建當初那個壞掉的設定重算，不寫死數字。**
    壞掉的 = sp_d.copy()
    for c in SPEND_ITEMS:
        x = sp_df.loc[sp_d.index, c].astype(float)
        壞掉的[f"{c}_log"] = np.where(x > 0, np.log(x.where(x > 0, 1.0)), 0.0)
    add(n, "第一版共線性造成的係數（重建壞掉的設定算出來）",
       r"跑出 \*\*\+([\d.]+) 個百分點\*\*",
       [f"{fit_logit(壞掉的, 'alone', POST_SPEND + PRE_TRIP)['邊際效果']['pmoney_usd_有（每 +1）']:.1f}"])
    add(n, "修正後同一個係數", r"同一個係數變成 \*\*[-−]([\d.]+)\*\*",
       [f"{abs(fit_logit(sp_d, 'alone', POST_SPEND + PRE_TRIP)['邊際效果']['pmoney_usd_有（每 +1）']):.1f}"])
    有預付 = analysis["prepay"].astype(float)
    add(n, "原始描述的預付差距", r"差 ([\d.]+) 個百分點（正的）",
       [f"{(有預付[alone == 1].mean() - 有預付[alone == 0].mean()) * 100:.1f}"])

    # ── README ────────────────────────────────────────────────────
    #
    # 給陌生人看的那一份，數字錯了最傷。全部沿用上面已經配適好的模型，
    # 所以這一區不多花時間。
    n = "README.md"
    跟團 = model_df["type"].astype(float).isin(GROUP_TOUR_CODES)
    景點數 = model_df["n_spots"].astype(float)
    滿意度欄 = [c for c in POST_ATTITUDE
              if c not in ("spfav_county", "lc", "agwhy", "n_impressions")]
    最大格 = [att_df[c].dropna().value_counts(normalize=True).iloc[0] for c in 滿意度欄]
    給一分 = [x for x in ((analysis[c].astype(float) == 1).sum() for c in 滿意度欄) if x > 0]
    零比例 = [(analysis[c].astype(float) == 0).mean() for c in SPEND_ITEMS]

    add(n, "開頭那句有效樣本數", r"有效樣本數共 ([\d,]+) 筆",
       [f"{len(analysis):,}"])
    add(n, "定義那一節：獨自的人數與比例", r"符合者共 ([\d,]+) 人，佔 ([\d.]+)%",
       [f"{int(alone.sum()):,}", f"{alone.mean() * 100:.1f}"])
    add(n, "定義那一節：六項填的數字不一樣", r"有 ([\d.]+)% 的旅客六個分項填的人數並不一致",
       [f"{六項不一致比例(analysis):.1f}"])
    add(n, "定義那一節：換算法之後的比例與人數",
       r"比例分別變為 ([\d.]+)% 與 ([\d.]+)%，其中 ([\d,]+) 人（([\d.]+)%）的群體歸類將直接翻轉",
       [f"{三種算法(analysis)[1]:.1f}", f"{三種算法(analysis)[2]:.1f}",
        f"{換算法會變的人數(analysis):,}",
        f"{換算法會變的人數(analysis) / len(analysis) * 100:.1f}"])
    add(n, "定義那一節：跟團符合定義的比例", r"其中 ([\d.]+)% 符合上述定義",
       [f"{alone[跟團].mean() * 100:.1f}"])

    add(n, "結論一：AUC", r"得出 AUC = ([\d.]+)。", [f"{logit['auc']:.3f}"])
    add(n, "方法：AUC 的白話說法", r"排在前面的機率是 ([\d.]+)%",
       [f"{logit['auc'] * 100:.1f}"])
    add(n, "結論一：係數表六列",
       r"業務（對照 觀光） \| \*\*\+([\d.]+)\*\*.*?"
       r"跟團（對照 全部自理） \| \*\*\+([\d.]+)\*\*.*?"
       r"65 歲以上（對照 20–29 歲） \| \*\*−([\d.]+)\*\*.*?"
       r"探親訪友（對照 觀光） \| \+([\d.]+).*?"
       r"東南亞（對照 日本） \| \+([\d.]+).*?"
       r"港澳（對照 日本） \| −([\d.]+)",
       [f"{ame['purp5＝2（對照 1）']:.1f}", f"{ame['type＝1（對照 5）']:.1f}",
        f"{-ame['age7＝7（對照 2）']:.1f}", f"{ame['purp5＝4（對照 1）']:.1f}",
        f"{ame['resid6＝東南亞（對照 日本）']:.1f}",
        f"{-ame['resid6＝港澳（對照 日本）']:.1f}"])
    # 性別那一列 2026-08-11 從表格拿掉，改寫成「並沒有明顯差異」，沒有數字可守。
    # 點估計仍由 05 的守門條目守著。

    add(n, "結論二：行為的 AUC 增益",
       r"也加進上面那個模型，AUC 從 ([\d.]+) 升到 ([\d.]+)。 增加 ([\d.]+) 是個極小的變動",
       [f"{logit['auc']:.3f}", f"{有控制['auc']:.3f}",
        f"{有控制['auc'] - logit['auc']:.3f}"])
    add(n, "結論二：條件相同時活下來的兩個行為",
       r"搭幾種交通工具 −([\d.]+)、去幾個景點 −([\d.]+)",
       [f"{abs(行為(有控制, 'n_transport')):.2f}", f"{abs(行為(有控制, 'n_spots')):.2f}"])
    add(n, "結論二：景點的條件相同前後", r"直接比是 −([\d.]+)，其他條件相同時是 −([\d.]+)",
       [f"{abs(行為(無控制, 'n_spots')):.2f}", f"{abs(行為(有控制, 'n_spots')):.2f}"])
    # 跟團的 71.8%／12.73／10.22 已從 README 拿掉，守門移到 06 那一支的 markdown。

    add(n, "結論三：態度的 AUC 增益",
       r"滿意度變數加進來，AUC 從 ([\d.]+) 升到 ([\d.]+)——\*\*多 ([\d.]+)\*\*",
       [f"{前07['auc']:.3f}", f"{全07['auc']:.3f}",
        f"{全07['auc'] - 前07['auc']:.3f}"])
    add(n, "結論四：最喜歡的縣市（高雄對照臺北）", r"以高雄市為例是 \*\*−([\d.]+)\*\*",
       [f"{abs(態度(全07, 'spfav_county＝高雄市（對照 臺北市）')):.2f}"])

    金前08 = auc(金欄 + PRE_TRIP)
    add(n, "結論四：消費的 AUC 與兩半的增益",
       r"AUC 從 ([\d.]+) 升到 ([\d.]+)。消費變數分成兩半：「有無支出」與「支出金額」，"
       r"各自的增益是 ([\d.]+) 與 ([\d.]+)",
       [f"{前08:.3f}", f"{全08:.3f}", f"{有前08 - 前08:.3f}", f"{金前08 - 前08:.3f}"])
    金係數 = fit_logit(sp_d, "alone", POST_SPEND + PRE_TRIP)["邊際效果"]
    add(n, "結論四：七項支出金額的邊際效果",
       r"行前預付 \| \*\*−([\d.]+)\*\*.*?購物 \| \*\*\+([\d.]+)\*\*.*?"
       r"旅館內 \| \*\*\+([\d.]+)\*\*.*?交通 \| \*\*\+([\d.]+)\*\*.*?"
       r"娛樂 \| \*\*\+([\d.]+)\*\*.*?餐飲 \| \*\*\+([\d.]+)\*\*.*?雜費 \| −([\d.]+)",
       [f"{abs(金係數['pmoney_usd_log（每 +1）']):.1f}"] +
       [f"{abs(金係數[f'money{i}_pp_usd_log（每 +1）']):.1f}" for i in (6, 1, 3, 4, 2, 5)])
    add(n, "結論四：花 1 項與花 6 項的獨自比例與相關",
       r"只消費 1 個項目的旅客有 ([\d.]+)% 被判定為獨自旅行，"
       r"消費滿 6 個項目的只剩 ([\d.]+)%，相關 −([\d.]+)",
       [f"{比例[1]:.1f}", f"{比例[6]:.1f}", f"{abs(項數.corr(alone)):.3f}"])

    add(n, "資料來源表：原始規模", r"原始規模 \| ([\d,]+) 列 × (\d+) 欄",
       [f"{raw_shape[0]:,}", f"{raw_shape[1]}"])
    add(n, "資料來源表：分析用規模", r"分析用 \| ([\d,]+) 列 × (\d+) 欄",
       [f"{analysis.shape[0]:,}", f"{analysis.shape[1]}"])
    add(n, "所有數字只講這些人", r"僅為對資料中 ([\d,]+) 個人的觀察", [f"{len(analysis):,}"])
    add(n, "四支的樣本數",
       r"出發前之模型樣本數 ([\d,]+)、行為之模型樣本數 ([\d,]+)（去過幾個景點缺 1 人）、"
       r"態度之模型樣本數 ([\d,]+)（17 個態度變數的零星缺失湊起來掉了 (\d+) 人）、"
       r"消費之模型樣本數 ([\d,]+)",
       [f"{len(analysis):,}", f"{有控制['n']:,}", f"{len(att_d):,}",
        f"{len(att_df) - len(att_d)}", f"{len(sp_d):,}"])

    add(n, "方法：回答「剛好 30 天」的比例", r"([\d.]+)% 的人答「剛好 30 天」",
       [f"{(plan == 30).mean() * 100:.1f}"])
    add(n, "方法：零最多的那一項", r"零最多的一項佔 ([\d.]+)%",
       [f"{max(零比例) * 100:.1f}"])
    add(n, "怎麼重跑：最終資料的規模", r"得到 \*\*([\d,]+) 列 × (\d+) 欄\*\*",
       [f"{analysis.shape[0]:,}", f"{analysis.shape[1]}"])

    add(n, "邊界：只描述這些人", r"這份資料裡 ([\d,]+) 個人的描述", [f"{len(analysis):,}"])
    # 這一條守的是「這支腳本自己有幾條」——README 寫過一次 56，實際早就是 59。
    # 放最後一條，所以要把自己算進去。
    add(n, "守門條目的總數（含這一條）", r"守著 \*\*(\d+) 條\*\*", [f"{len(checks) + 1}"])

    return checks


def check_one(notebook, claim, pattern, recomputed, text):
    """回傳 (狀態, 說明)。狀態是 '相符'、'不符'、'找不到'。"""
    hits = re.findall(pattern, text)
    if not hits:
        return "找不到", f"樣式在 {notebook} 的 markdown 裡沒有命中，敘述可能被改寫過"
    # findall 在單群組時回傳字串、多群組時回傳 tuple，統一成 tuple
    hits = [(m,) if isinstance(m, str) else m for m in hits]
    for this_hit in hits:
        if list(this_hit) != recomputed:
            return "不符", (f"markdown 寫 {'、'.join(this_hit)}，"
                            f"重算是 {'、'.join(recomputed)}")
    n_note = f"（出現 {len(hits)} 處）" if len(hits) > 1 else ""
    return "相符", f"{'、'.join(recomputed)}{n_note}"


def main():
    # Windows 主控台是 cp950，而重算值裡有 U+2212（−）這種它編不出來的字元。
    # 不換成 replace 的話，整支會在最後印結果的時候炸掉。
    sys.stdout.reconfigure(errors="replace")
    checks = build_checks()
    text_cache = {}
    results = []
    for notebook, claim, pattern, recomputed in checks:
        if notebook not in text_cache:
            text_cache[notebook] = read_markdown(notebook)
        status, detail = check_one(notebook, claim, pattern, recomputed, text_cache[notebook])
        results.append(("README" if notebook.endswith(".md") else notebook[:2],
                        claim, status, detail))

    print(f"核對 {len(results)} 條 markdown 裡手打的數字"
          f"（直接從 .ipynb 挖出來比，不另存抄本）\n")
    for which, claim, status, detail in results:
        mark = "  " if status == "相符" else "<<"
        print(f"  {mark} {which}　{claim:<34}{detail}")

    print(f"\n  守不到的 {len(CANNOT_GUARD)} 項（沒有存成檔案，不假裝有在守）：")
    for which, claim, reason in CANNOT_GUARD:
        print(f"     {which}　{claim}\n        → {reason}")

    failures = [r for r in results if r[2] != "相符"]
    if failures:
        print(f"\n  {len(failures)} 條對不上：")
        for which, claim, status, detail in failures:
            print(f"     {which}　{claim}（{status}）：{detail}")
        sys.exit(1)

    print(f"\n  全部相符。markdown 裡的 {len(results)} 條敘述都跟資料一致")


if __name__ == "__main__":
    main()
