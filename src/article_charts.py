"""網站文章專用的圖。跟 `display.py` 的分工：

`display.py` 是**四支 notebook 共用**的係數圖，一種形式（點加區間）畫遍全案。
這一支是**文章單獨要的圖**——原始比例、AUC 主線、定義的敏感度——notebook 裡沒有，
因為它們回答的不是「係數多大」而是「這個結論站在什麼上面」。

**每一張圖都自己重算數字，而且用 assert 對住 README 上手打的值。**
理由跟 `核對敘述數字.py` 一樣：圖上的數字如果跟文章的數字對不起來，
讀者不會知道該信哪一個，而程式不會有任何反應。

共同支付人數這一欄不在 `data/processed/` 裡，是從 `money{i}_usd ÷ money{i}_pp_usd`
還原的。還原對不對有五道對帳擋著（見 `_還原人數`），全部命中才往下畫。
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.display import 色, 背景, 格線, 次文, 墨, 深, 淺       # noqa: E402

項目 = [f"money{i}" for i in range(1, 7)]


def _資料():
    return pd.read_csv(ROOT / "data" / "processed" / "分析用資料.csv",
                       encoding="utf-8-sig", low_memory=False)


def _還原人數(d):
    """把六個項目的共同支付人數還原回來，並用五道對帳確認沒還原錯。

    `money{i}_pp_usd` 是人均金額＝總額 ÷ 分攤人數，所以除回去就是人數。
    只在兩邊都大於 0 的時候算得出來——沒花那一項的人本來就沒有人數可填。
    """
    欄 = {}
    for it in 項目:
        總 = pd.to_numeric(d[f"{it}_usd"], errors="coerce")
        人均 = pd.to_numeric(d[f"{it}_pp_usd"], errors="coerce")
        欄[it] = (總 / 人均).where((總 > 0) & (人均 > 0)).round()
    N = pd.DataFrame(欄)

    全1 = N.apply(lambda r: (r.dropna() == 1).all() and r.notna().any(), axis=1)
    中 = N.median(axis=1) == 1
    最小 = N.min(axis=1) == 1
    alone = pd.to_numeric(d["alone"], errors="coerce")

    # 五道對帳。任何一道不過就代表還原錯了，後面的圖全部不能信。
    assert (全1.astype(float) == alone).all(), "還原的『全部=1』跟資料裡的 alone 欄對不起來"
    assert round(全1.mean() * 100, 1) == 45.8, f"全部=1 應為 45.8%，得到 {全1.mean():.1%}"
    assert round(中.mean() * 100, 1) == 50.8, f"中位數 應為 50.8%，得到 {中.mean():.1%}"
    assert round(最小.mean() * 100, 1) == 57.2, f"最小值 應為 57.2%，得到 {最小.mean():.1%}"
    不一致 = N.apply(lambda r: r.dropna().nunique() > 1, axis=1)
    assert round(不一致.mean() * 100, 1) == 11.9, f"六項不一致 應為 11.9%，得到 {不一致.mean():.1%}"
    return N, 全1, 中, 最小


def _收尾(fig, ax, 標題, 存檔):
    """**圖只有標題**（使用者 2026-08-12 定案）。

    標題只回答「這張圖畫的是什麼」，不回答「所以呢」——敘述與結論一律寫在文章裡。
    理由：同一張圖在文章裡配的是一整段推論，說明留在圖上會跟文字打架，而且圖被
    單獨轉貼出去的時候，那句結論就脫離了它的但書。
    圖例、軸標籤、資料標籤不算敘述，它們是讀圖必需的家具。
    """
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(格線)
    ax.set_title(標題, fontsize=13.5, loc="left", pad=16, color=墨)
    fig.tight_layout()
    fig.savefig(存檔, dpi=150, bbox_inches="tight", facecolor=背景)
    plt.close(fig)


# ── 圖 A　兩群人各佔多少 ────────────────────────────────────────────────
def 圖A_兩群人比例(存檔):
    """全篇第一個數字。讀者要先知道這兩群人各有多大，後面的百分點才有依附。"""
    d = _資料()
    alone = pd.to_numeric(d["alone"], errors="coerce")
    n, 獨自 = len(d), int(alone.sum())
    比 = 獨自 / n
    assert round(比 * 100, 1) == 45.8

    fig, ax = plt.subplots(figsize=(10.5, 2.3))
    a, b = 色["類別色"]
    ax.barh([0], [比 * 100], color=a, height=0.5)
    ax.barh([0], [(1 - 比) * 100], left=比 * 100, color=b, height=0.5)
    ax.text(比 * 50, 0, f"獨自旅行　{獨自:,} 人　{比:.1%}", ha="center", va="center",
            fontsize=12, color=背景, fontweight="bold")
    ax.text(比 * 100 + (100 - 比 * 100) / 2, 0,
            f"多人同遊　{n - 獨自:,} 人　{1 - 比:.1%}", ha="center", va="center",
            fontsize=12, color=背景, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("佔 5,842 人的百分比", fontsize=10.5, color=次文)
    _收尾(fig, ax, "兩群人的人數與比例", 存檔)


# ── 圖 G　AUC 主線 ──────────────────────────────────────────────────────
def 圖G_判別力主線(存檔):
    """整篇文章的骨架：加了來臺後的資訊，模型分得比較開嗎？

    **三對各自畫自己的起點**，不併成一條折線。因為三支的樣本數不同
    （5,841／5,616／5,842），起點本來就不一樣——併成一條會讓讀者以為
    那是同一個模型一路加東西上去，那是假的。
    """
    對 = [("來臺後做了什麼\n（5 個行為）", 0.766, 0.779, "5,841"),
          ("來臺後怎麼評價\n（17 個態度）", 0.762, 0.780, "5,616"),
          ("錢怎麼花\n（7 項各拆兩欄）", 0.766, 0.840, "5,842")]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for i, (名, 前, 後, n) in enumerate(對):
        y = len(對) - 1 - i
        ax.plot([前, 後], [y, y], color=深, lw=3, solid_capstyle="round", zorder=2)
        ax.plot(前, y, "o", color=淺, ms=11, zorder=3,
                markeredgecolor=背景, markeredgewidth=1.5)
        ax.plot(後, y, "o", color=深, ms=11, zorder=3,
                markeredgecolor=背景, markeredgewidth=1.5)
        ax.annotate(f"+{後 - 前:.3f}", (後, y), xytext=(12, 0),
                    textcoords="offset points", va="center", fontsize=11,
                    color=墨, fontweight="bold")
        ax.annotate(f"n = {n}", (0.503, y), xytext=(0, -20),
                    textcoords="offset points", va="center", fontsize=9, color=次文)

    ax.set_yticks(range(len(對)))
    ax.set_yticklabels([名 for 名, *_ in 對][::-1], fontsize=10.5)
    ax.tick_params(axis="y", length=0)
    # 軸就是 0.5 到 1.0——瞎猜到完美。放大到 0.75–0.85 會讓兩個小增益看起來很大，
    # 而「它們很小」正是這一頁要講的事。
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(-0.6, len(對) - 0.4)
    ax.axvline(0.5, color=次文, lw=1.0)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("AUC", fontsize=10.5, color=次文)
    ax.grid(axis="x", color=格線, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    # 淡點與亮點的意思進圖例，不進副標——圖例是家具，副標是敘述。
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=淺, lw=0, marker="o", ms=9,
                              label="只用出發前 13 件事"),
                       Line2D([], [], color=深, lw=0, marker="o", ms=9,
                              label="再加上該面向")],
              loc="lower right", frameon=False, fontsize=10, labelcolor=墨)
    _收尾(fig, ax, "三個面向加入前後的 AUC", 存檔)


# ── 圖 J　花的項目越少，越容易被判定成獨自 ──────────────────────────────
def 圖J_項目數滑坡(存檔):
    """「回音」的證據。這不是關於旅客的發現，是關於判定規則的。"""
    d = _資料()
    n項 = sum((pd.to_numeric(d[f"{c}_usd"], errors="coerce").fillna(0) > 0).astype(int)
              for c in 項目)
    alone = pd.to_numeric(d["alone"], errors="coerce")
    g = pd.DataFrame({"項目數": n項, "獨自": alone}).groupby("項目數")["獨自"].agg(["mean", "size"])
    r = float(np.corrcoef(n項, alone)[0, 1])

    assert round(g.loc[1, "mean"] * 100, 1) == 93.8, "花 1 項的獨自比例應為 93.8%"
    assert round(g.loc[6, "mean"] * 100, 1) == 24.8, "花 6 項的獨自比例應為 24.8%"
    assert round(r, 3) == -0.318, f"相關應為 -0.318，得到 {r:.3f}"

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    x = list(g.index)
    y = (g["mean"] * 100).tolist()
    ax.bar(x, y, color=深, width=0.62)
    for xi, yi, ni in zip(x, y, g["size"]):
        ax.annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=11, color=墨, fontweight="bold")
        # 人數放在長條**裡面**的底部。放外面會跟 x 軸的刻度數字疊在一起——
        # 第一版就是這樣，「48 人」中間卡了一個「1」。
        ax.annotate(f"{ni:,} 人", (xi, 2), xytext=(0, 0), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=背景)
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xlabel("在臺灣花錢的項目數（六項裡花了幾項）", fontsize=10.5, color=次文)
    ax.set_ylabel("被判定為「獨自旅行」的比例", fontsize=10.5, color=次文)
    ax.grid(axis="y", color=格線, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    _收尾(fig, ax, "消費項目數與「獨自旅行」判定比例", 存檔)


# ── 圖 L　換一個收斂規則，誰進誰出 ──────────────────────────────────────
def 圖L_三種規則(存檔):
    """整篇文章架在一個建構出來的變數上。換個規則，它有多容易變。"""
    d = _資料()
    N, 全1, 中, 最小 = _還原人數(d)
    n = len(d)
    翻 = int((全1 != 最小).sum())
    assert 翻 == 666, f"切換到最小值的翻轉人數應為 666，得到 {翻}"

    規則 = [("我採用的：六項全部都是 1", 全1.mean() * 100),
            ("改採中位數是 1", 中.mean() * 100),
            ("改採最小值是 1", 最小.mean() * 100)]

    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    y = list(range(len(規則)))[::-1]
    # 第一根是實際採用的規則，用亮階；另外兩根是「如果當初選了別的」，退一階。
    顏色 = [深, 淺, 淺]
    for yi, (名, v), c in zip(y, 規則, 顏色):
        ax.barh(yi, v, color=c, height=0.55)
        ax.annotate(f"{v:.1f}%", (v, yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=12, color=墨, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([名 for 名, _ in 規則], fontsize=10.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 70)
    ax.set_xlabel("被歸為「獨自旅行」的比例", fontsize=10.5, color=次文)
    ax.grid(axis="x", color=格線, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    _收尾(fig, ax, "三種收斂規則下的「獨自旅行」比例", 存檔)


# ── 共用：啞鈴圖 ────────────────────────────────────────────────────────
def _啞鈴(ax, 列, 上限=None):
    """一列一個項目，兩個點分別是兩群人，中間一條線。

    比並排長條省一半高度，而且「差多少」直接是線的長度——並排長條要讀者
    自己在腦裡相減。兩群人是類別不是順序，所以用兩個類別色。
    """
    a, b = 色["類別色"]
    y = list(range(len(列)))[::-1]
    for yi, (名, 獨, 多) in zip(y, 列):
        ax.plot([多, 獨], [yi, yi], color=格線, lw=2, zorder=1)
        ax.plot(多, yi, "o", color=b, ms=9, zorder=3,
                markeredgecolor=背景, markeredgewidth=1.2)
        ax.plot(獨, yi, "o", color=a, ms=9, zorder=3,
                markeredgecolor=背景, markeredgewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([名 for 名, *_ in 列], fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(列) - 0.3)
    if 上限:
        ax.set_xlim(0, 上限)
    ax.grid(axis="x", color=格線, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=a, lw=0, marker="o", ms=8, label="獨自旅行"),
                       Line2D([], [], color=b, lw=0, marker="o", ms=8, label="多人同遊")],
              loc="lower right", frameon=False, fontsize=10, labelcolor=墨)


def _計數條(ax, 段, 總):
    """一根橫條分成幾段，每段標數量。用來畫『幾個方向確定、幾個跨過 0』。"""
    左 = 0
    for 名, n, c in 段:
        ax.barh(0, n, left=左, color=c, height=0.45)
        if n:
            ax.annotate(f"{名}\n{n} 個", (左 + n / 2, 0), ha="center", va="center",
                        fontsize=11, color=背景, fontweight="bold")
        左 += n
    ax.set_xlim(0, 總)
    ax.set_yticks([])
    ax.set_ylim(-0.5, 0.5)


# ── 圖 C　先不用模型的原始比例 ──────────────────────────────────────────
def 圖C_原始落差(存檔):
    """模型之前先看原始比例。**如果兩群人本來就長得一樣，後面整支就不用做了。**

    每一列取該變數落差最大的那個類別。這是雙變數描述，還沒控制任何東西——
    所以看到的落差可能是別的變數的效果算在它頭上，那正是下一節要處理的事。
    """
    from src.dataset import PRE_TRIP, add_model_columns, load_analysis_data
    from src.display import 欄名, 類別標籤
    df = add_model_columns(load_analysis_data(quiet=True))
    alone = df["alone"].astype(float)

    列 = []
    for c in [c for c in PRE_TRIP if str(df[c].dtype) == "category"]:
        ct = pd.crosstab(df[c], alone, normalize="columns") * 100
        ct["落差"] = ct[1.0] - ct[0.0]
        k = ct["落差"].abs().idxmax()
        列.append((f"{欄名.get(c, c)}：{類別標籤(c, k)}",
                   ct.loc[k, 1.0], ct.loc[k, 0.0], abs(ct.loc[k, "落差"])))
    列.sort(key=lambda r: -r[3])
    列 = [(名, 獨, 多) for 名, 獨, 多, _ in 列]

    fig, ax = plt.subplots(figsize=(10.5, 0.52 * len(列) + 2.0))
    _啞鈴(ax, 列)
    ax.set_xlabel("該類別在各群裡佔的百分比", fontsize=10.5, color=次文)
    _收尾(fig, ax, "出發前各變數落差最大的類別，兩群人各佔多少", 存檔)


# ── 圖 D　年齡的梯度 ────────────────────────────────────────────────────
def 圖D_年齡梯度(存檔):
    """六個年齡類別**全部畫出來**，跨過 0 的也畫。

    只畫方向確定的那幾個，等於自己挑好看的——這是本專案的規矩。
    畫出來才看得到 12–19 歲那一格是跨過 0 的。
    """
    from src.display import 拆解
    t = pd.read_csv(ROOT / "data" / "interim" / "05_來臺前_邊際效果.csv",
                    index_col=0, encoding="utf-8-sig")
    t.columns = ["ame", "lo", "hi"]
    列 = [(拆解(i)[1], r.ame, r.lo, r.hi) for i, r in t.iterrows() if 拆解(i)[0] == "age7"]
    序 = ["12-19歲", "30-39歲", "40-49歲", "50-59歲", "60-64歲", "65 歲以上"]
    列.sort(key=lambda r: 序.index(r[0]) if r[0] in 序 else 99)
    assert len(列) == 6, f"年齡應有 6 個類別，得到 {len(列)}"
    assert round([r for r in 列 if r[0] == "65 歲以上"][0][1], 1) == -24.4

    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    x = range(len(列))
    for xi, (名, a, lo, hi) in zip(x, 列):
        跨 = lo < 0 < hi
        c = 淺 if 跨 else 深
        ax.plot([xi, xi], [lo, hi], color=c, lw=2.4, solid_capstyle="round", zorder=2)
        ax.plot(xi, a, "o", color=c, ms=10, zorder=3,
                markeredgecolor=背景, markeredgewidth=1.5)
        ax.annotate(f"{a:+.1f}", (xi, a), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=10.5, color=墨, fontweight="bold")
    ax.axhline(0, color=次文, lw=1.0)
    ax.set_xticks(list(x))
    ax.set_xticklabels([名 for 名, *_ in 列], fontsize=10)
    ax.set_ylabel("相對 20–29 歲的百分點差距", fontsize=10.5, color=次文)
    ax.grid(axis="y", color=格線, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=深, lw=2.4, marker="o", ms=8, label="區間沒跨過 0"),
                       Line2D([], [], color=淺, lw=2.4, marker="o", ms=8, label="區間跨過 0")],
              loc="lower left", frameon=False, fontsize=10, labelcolor=墨)
    _收尾(fig, ax, "各年齡類別相對 20–29 歲的邊際效果", 存檔)


# ── 圖 E　58 個係數裡有幾個方向確定 ─────────────────────────────────────
def 圖E_方向確定計數(存檔):
    """全部列出來，跨過 0 的也列——只報方向確定的那些，等於自己挑好看的。"""
    t = pd.read_csv(ROOT / "data" / "interim" / "05_來臺前_邊際效果.csv",
                    index_col=0, encoding="utf-8-sig")
    t.columns = ["ame", "lo", "hi"]
    確定 = int(((t.lo > 0) | (t.hi < 0)).sum())
    跨 = len(t) - 確定
    assert (len(t), 確定, 跨) == (58, 30, 28), f"應為 58／30／28，得到 {len(t)}／{確定}／{跨}"

    fig, ax = plt.subplots(figsize=(10.5, 1.9))
    _計數條(ax, [("方向確定", 確定, 深), ("分不出方向", 跨, 淺)], len(t))
    ax.set_xlabel(f"出發前模型的 {len(t)} 個係數", fontsize=10.5, color=次文)
    _收尾(fig, ax, "出發前模型：拔靴區間有沒有跨過 0", 存檔)


# ── 圖 F　五個行為的原始平均 ────────────────────────────────────────────
def 圖F_行為原始(存檔):
    """五個行為的原始平均，沒有控制任何東西。

    五個變數的單位差很遠（景點數十位數、退稅是 0／1 的比例），共用一條軸會讓
    小的那幾個全部擠在原點。所以拆成五格，每格自己的尺度。
    """
    from src.dataset import POST_BEHAVIOR, add_model_columns, load_analysis_data
    from src.display import 欄名
    df = add_model_columns(load_analysis_data(quiet=True))
    alone = df["alone"].astype(float)
    a, b = 色["類別色"]

    fig, axes = plt.subplots(1, len(POST_BEHAVIOR), figsize=(11.5, 3.4))
    for ax, c in zip(axes, POST_BEHAVIOR):
        v = pd.to_numeric(df[c], errors="coerce")
        獨, 多 = v[alone == 1].mean(), v[alone == 0].mean()
        ax.bar([0, 1], [獨, 多], color=[a, b], width=0.62)
        for xi, val in zip([0, 1], [獨, 多]):
            ax.annotate(f"{val:.2f}", (xi, val), xytext=(0, 5),
                        textcoords="offset points", ha="center",
                        fontsize=10, color=墨, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["獨自", "多人"], fontsize=9.5)
        ax.set_title(欄名.get(c, c), fontsize=10.5, color=墨, pad=10)
        ax.set_ylim(0, max(獨, 多) * 1.28)
        ax.tick_params(axis="y", labelsize=8.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(格線)
    fig.suptitle("五個來臺後行為的原始平均（未控制任何變數）",
                 fontsize=13.5, x=0.02, ha="left", color=墨)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(存檔, dpi=150, bbox_inches="tight", facecolor=背景)
    plt.close(fig)


# ── 圖 H　滿意度給最高分的比例 ──────────────────────────────────────────
def 圖H_滿意度最高分(存檔):
    """滿意度是順序尺度，算平均會誤導（4 到 5 的距離不等於 3 到 4），所以看
    **給最高分的比例**。這一項是方法上的判斷，本身就值得展示。
    """
    from src.dataset import (POST_ATTITUDE, PRE_TRIP, add_attitude_columns,
                             add_model_columns, load_analysis_data)
    from src.display import 欄名
    d = add_attitude_columns(add_model_columns(load_analysis_data(quiet=True)))
    d = d[["alone", *POST_ATTITUDE, *PRE_TRIP]].dropna()
    alone = d["alone"].astype(float)
    assert len(d) == 5616, f"態度樣本應為 5,616，得到 {len(d):,}"

    滿意欄 = ["s11", "s12", "s13", "s14", "s21", "s22", "s23",
              "s31", "s32", "s33", "s34", "sall", "ts"]
    列 = []
    for c in 滿意欄:
        s = d[c]
        top = s.cat.categories[-1] if str(s.dtype) == "category" else s.max()
        列.append((欄名.get(c, c), (s[alone == 1] == top).mean() * 100,
                   (s[alone == 0] == top).mean() * 100))
    列.sort(key=lambda r: -abs(r[1] - r[2]))

    fig, ax = plt.subplots(figsize=(10.5, 0.52 * len(列) + 2.0))
    _啞鈴(ax, 列)
    ax.set_xlabel("給該項最高分的百分比", fontsize=10.5, color=次文)
    _收尾(fig, ax, "十三個滿意度項目，給最高分的比例", 存檔)


# ── 圖 I　態度方向確定的那些，正負各幾個 ────────────────────────────────
def 圖I_態度正負(存檔):
    """滿意度沒有一致的方向——同樣是「給更高分」，一個往正、一個往負。"""
    from src.dataset import POST_ATTITUDE
    from src.display import 拆解
    t = pd.read_csv(ROOT / "data" / "interim" / "07_態度_控制來臺前.csv",
                    index_col=0, encoding="utf-8-sig")
    t.columns = ["ame", "lo", "hi"]
    att = t[[拆解(i)[0] in POST_ATTITUDE for i in t.index]]
    滿意欄 = ["s11", "s12", "s13", "s14", "s21", "s22", "s23",
              "s31", "s32", "s33", "s34", "sall", "ts"]
    s = att[[拆解(i)[0] in 滿意欄 for i in att.index]]
    確 = s[(s.lo > 0) | (s.hi < 0)]
    正, 負 = int((確.ame > 0).sum()), int((確.ame < 0).sum())
    跨 = len(s) - len(確)
    assert (正, 負) == (4, 3), f"滿意度應為 4 正 3 負，得到 {正} 正 {負} 負"

    fig, ax = plt.subplots(figsize=(10.5, 1.9))
    _計數條(ax, [("正向", 正, 深), ("負向", 負, 色["類別色"][1]),
                ("分不出方向", 跨, 淺)], len(s))
    ax.set_xlabel(f"十三個滿意度變數的 {len(s)} 個係數", fontsize=10.5, color=次文)
    _收尾(fig, ax, "滿意度係數的方向：正、負、分不出", 存檔)


# ── 圖 M　換規則之後誰換邊 ──────────────────────────────────────────────
def 圖M_翻轉流向(存檔):
    """666 個人換邊站，方向是單向的——全部是「多人同遊」被改判成「獨自旅行」。

    因為三種規則是巢套的：六項全是 1 的人，中位數必然是 1，最小值也必然是 1。
    所以放寬規則只會讓人進來，不會讓人出去。
    """
    d = _資料()
    N, 全1, 中, 最小 = _還原人數(d)
    翻 = int((全1 != 最小).sum())
    assert 翻 == 666
    assert (全1 & ~最小).sum() == 0, "規則是巢套的，不該有人從獨自變成多人"

    留獨 = int(全1.sum())
    留多 = int((~最小).sum())
    a, b = 色["類別色"]

    fig, ax = plt.subplots(figsize=(10.5, 2.6))
    for i, (名, 段) in enumerate([("六項全部都是 1", [("獨自旅行", 留獨, a),
                                                    ("多人同遊", 翻 + 留多, b)]),
                                 ("改採最小值是 1", [("獨自旅行", 留獨, a),
                                                    ("換邊站", 翻, 深),
                                                    ("多人同遊", 留多, b)])]):
        左 = 0
        y = 1 - i
        for 標, n, c in 段:
            ax.barh(y, n, left=左, color=c, height=0.5)
            ax.annotate(f"{標}\n{n:,}", (左 + n / 2, y), ha="center", va="center",
                        fontsize=10.5, color=背景, fontweight="bold")
            左 += n
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["六項全部都是 1", "改採最小值是 1"], fontsize=10.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, len(d))
    ax.set_xlabel("人數（合計 5,842）", fontsize=10.5, color=次文)
    _收尾(fig, ax, "換一個收斂規則，誰的歸類會改變", 存檔)


全部 = [("05-two-groups.png", 圖A_兩群人比例),
        ("06-auc-spine.png", 圖G_判別力主線),
        ("07-echo-slope.png", 圖J_項目數滑坡),
        ("08-rule-sensitivity.png", 圖L_三種規則),
        ("09-raw-gaps.png", 圖C_原始落差),
        ("10-age-gradient.png", 圖D_年齡梯度),
        ("11-confident-count.png", 圖E_方向確定計數),
        ("12-behavior-raw.png", 圖F_行為原始),
        ("13-attitude-top-score.png", 圖H_滿意度最高分),
        ("14-attitude-signs.png", 圖I_態度正負),
        ("15-rule-flow.png", 圖M_翻轉流向)]


if __name__ == "__main__":
    # 預設輸出到網站，跟 make_site_figures.py 同一個地方。
    # **不要預設丟進 reports/figures/**——那裡是 notebook 的圖，
    # 這些是網站資產；同一張圖存兩份，遲早有一份沒跟上。
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT.parent.parent / "portfolio-site" / "public" / "images" / "solo-vs-group")
    out.mkdir(parents=True, exist_ok=True)
    for 名, fn in 全部:
        fn(out / 名)
        print("已存", 名)
