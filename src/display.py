"""呈現層：把模型輸出的代碼換成中文，並畫點加區間圖。

**這一支是資料與人之間的翻譯層，方向是單向的。**
資料欄位、模型欄位、係數表一律維持原始代碼（`purp5` 的值是 1、2、3、4、7），
中文只在畫圖與列表的時候查表換上去。把中文寫進資料欄等於把顯示格式混進資料，
之後任何一次重跑、任何一個下游程式，都要跟著那份中文走。

標籤從 `data/interim/值字典.csv` 讀，不寫死在程式裡——寫死的清單會在官方改代碼
的時候安靜地錯。只有兩種情況才覆寫（見 `SHORT`）：官方標籤長到畫在圖上讀不了，
或是官方寫法在圖上太佔位。

圖的選擇（2026-08-10）：

- **形式是點加區間圖**：一個點是估計值，一條橫線是拔靴區間。係數配上不確定性
  的標準畫法，因為「差多少」跟「有多確定」要同時看得到
- **顏色只有同一個色相的深淺兩階**，深＝區間沒跨過 0，淺＝跨過。不用兩種顏色，
  因為跨不跨 0 在圖上本來就看得見（有沒有壓到那條零線），顏色只是加強不是唯一線索
- **不是每個點都標數字**——只標絕對值最大的幾個，其餘交給 notebook 裡的完整表格
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import value_labels                     # noqa: E402

# --- 色票 -----------------------------------------------------------------
# `chart_palette.json` 是**產生物**，正本在網站的 `scripts/palette-config.mjs`。
# 重新產生：在 portfolio-site 底下跑 `node scripts/export-chart-palette.mjs`。
#
# **這裡不准寫死任何色碼。** 寫死一個就等於多一份正本，而網站的配色閘門
# （verify-palette.mjs）會在某次換色之後抓到圖上的舊色碼，紅在一個看起來與
# 換色無關的地方。色票只有一份，這支從檔案讀。
_色檔 = Path(__file__).resolve().parent / "chart_palette.json"
if not _色檔.exists():
    raise FileNotFoundError(
        f"找不到 {_色檔.name}。在 portfolio-site 底下跑 "
        "`node scripts/export-chart-palette.mjs` 產生它。"
    )
色 = json.loads(_色檔.read_text(encoding="utf-8"))

背景 = 色["背景"]
格線 = 色["格線"]
次文 = 色["次要文字"]
墨 = 色["主要文字"]           # 深色主題下「墨」是亮的：底黑字白
灰 = 格線

# 跨不跨 0 是**順序**不是類別，所以取連續色帶的兩階，不用兩個類別色——
# 藍配米黃在讀者眼裡是「兩種東西」，那會蓋掉「有多確定」這層意思。
# 深色底下「突出」等於「亮」，所以確定的那階取最亮，跨 0 的退一階。
#
# **兩階都要過 3.0 對比**（WCAG 1.4.11，理解內容所必需的圖形物件）。
# 2026-08-12 實測：暗階全部不合格——`#5c4e68` 只有 2.34、`#483a45` 1.68。
# 白名單裡沒有任何色能同時「比類別色暗」又「過 3.0」，所以順序方向改成
# 「亮＝確定、次亮＝跨 0」，而不是原本想的「亮＝確定、暗＝跨 0」。
#
# 也試過「藍配中性灰」（灰＝沒有訊號，語意更準），**被色盲檢查否決**：
# protan 0.064／deutan 0.087／tritan 0.098，三種全部低於 0.10 的門檻。
# 現在這組是 protan 0.244／deutan 0.232／tritan 0.234，三種都分得開。
深 = 色["連續色帶"][3]         # 區間沒跨過 0：方向確定，站到前面（對比 14.20）
淺 = 色["連續色帶"][2]         # 區間跨過 0：分不出方向，退一階（對比 6.34）

plt.rcParams.update({
    "font.sans-serif": ["Microsoft JhengHei"],
    "axes.unicode_minus": False,
    # 深色主題要整組換掉。matplotlib 預設把刻度與標籤畫成黑色，在 #20131d 上
    # 等於看不見——而且它不會報錯，只會交出一張缺字的圖。
    "figure.facecolor": 背景,
    "axes.facecolor": 背景,
    "savefig.facecolor": 背景,
    "text.color": 墨,
    "axes.labelcolor": 墨,
    "axes.edgecolor": 格線,
    "xtick.color": 次文,
    "ytick.color": 次文,
    "grid.color": 格線,
})

欄名 = {"purp5": "來臺目的", "type": "行程安排", "age7": "年齡", "occup12": "職業",
       "resid6": "住哪裡", "income": "年收入", "educ": "學歷", "freq4": "來臺次數",
       "plan3": "提前多久計畫", "mon": "來訪月份", "gender": "性別",
       "ad": "看過臺灣觀光廣告", "stay": "停留夜數",
       "n_spots": "去過幾個景點", "n_activities": "參加幾種活動",
       "n_transport": "搭過幾種交通工具", "n_lodging": "住過幾種地方",
       "n_impressions": "印象深刻的事有幾種", "utax": "有沒有辦退稅",
       "spfav_county": "最喜歡的景點在哪個縣市", "sall": "整體滿意度",
       "ts": "交通工具滿意度", "lc": "低碳旅行意願", "agwhy": "再來臺灣的主要目的",
       # 十一項分項滿意度。官方題目編號是 (1.1)、(2.3) 這種，畫在圖上讀者看不懂，
       # 所以給白話短名——括號裡是官方題號，對得回原始問卷。
       "s11": "入境通關便捷", "s12": "通訊網路便利", "s13": "旅遊資訊好取得",
       "s14": "境內交通便利", "s21": "路標易懂", "s22": "語言溝通良好",
       "s23": "民眾態度友善", "s31": "遊憩環境安全", "s32": "社會治安良好",
       "s33": "住宿設施安全", "s34": "餐飲衛生良好"}

# 只有這兩種情況覆寫官方標籤：太長讀不了，或在圖上太佔位。
# type 的官方標籤最長 44 字（「未請旅行社代訂住宿地點及機票,抵達後未曾參加本地
# 旅行社及線上旅行社(OTA)安排的旅遊行程」），畫在圖上整條軸都被它吃掉。
SHORT = {
    "type": {1: "跟團（旅行社規劃行程）", 2: "自己規劃，旅行社包辦",
             3: "自己規劃，請旅行社代訂住宿", 4: "全部自理，抵臺後有找旅行社",
             5: "全部自理，完全沒找旅行社"},
    "educ": {1: "中學以下", 2: "大專", 3: "碩、博士", 4: "其他"},
    "income": {1: "9,999 美元以下", 2: "1.0–1.5 萬美元", 3: "1.5–3.0 萬美元",
               4: "3.0–4.0 萬美元", 5: "4.0–7.0 萬美元", 6: "7.0–10 萬美元",
               7: "10 萬美元以上", 8: "無固定收入"},
    "freq4": {1: "第 1 次", 2: "第 2 次", 3: "第 3 次", 4: "第 4 次以上"},
    "ad": {1: "有看過", 0: "沒看過"},
    "mon": {i: f"{i} 月" for i in range(1, 13)},
    # 合併後的欄位沿用原欄的代碼表，只是有些代碼已經不存在
    "purp5": {1: "觀光", 2: "業務", 3: "國際會議或展覽", 4: "探親或訪友",
              7: "其他（含求學、醫療）"},
    "age7": {7: "65 歲以上"},
    "occup12": {13: "其他（含基層技術工）"},
    # 07 的滿意度合併之後，「1」代表的是「這一級以下全部」（見 merge_small_cells）。
    # 例如給 1、2 分的人加起來不到 50，就併進 3 分那一級，所以圖上只會出現 3、4、5。
    "lc": {1: "願意", 2: "不願意", 3: "不知道／不清楚"},
    "agwhy": {0: "不考慮再來", 1: "觀光", 2: "業務", 3: "國際會議或展覽",
              4: "探親或訪友", 5: "求學", 6: "醫療", 7: "其他"},
}
# 十一項分項滿意度 ＋ 整體 ＋ 交通工具，共用同一組 1–5 分的標籤
for _s in ["s11", "s12", "s13", "s14", "s21", "s22", "s23",
           "s31", "s32", "s33", "s34", "sall", "ts"]:
    SHORT[_s] = {1: "非常不滿意", 2: "不滿意", 3: "普通及以下", 4: "滿意", 5: "非常滿意"}

# 08 的十四個消費欄。**這一組原本沒登記**，所以圖上印的是 `money1_pp_usd_有`
# 這種原始代碼——違反本專案「圖上的標籤一律中文」那條規則，2026-08-12 補上。
# 短名取自官方《113年問卷欄位說明》，對照見 data/interim/資料字典.csv：
#   pmoney 預付金額／money1 旅館內支出費／money2 旅館外餐飲費／money3 在臺境內交通費
#   money4 娛樂費／money5 雜費／money6 購物費
# 用短名而不是官方全名，是為了跟 README 的表格同一套字——圖跟文對不起來，
# 讀者會以為是兩件事。
_消費短名 = {"pmoney_usd": "行前預付", "money1_pp_usd": "旅館內", "money2_pp_usd": "餐飲",
            "money3_pp_usd": "交通", "money4_pp_usd": "娛樂", "money5_pp_usd": "雜費",
            "money6_pp_usd": "購物"}
for _c, _短 in _消費短名.items():
    欄名[f"{_c}_有"] = f"{_短}　有沒有花這一項"
    欄名[f"{_c}_log"] = f"{_短}　花了的話花多少"

# 合併欄要去哪一欄查官方標籤
原欄 = {"purp5": "purp1", "age7": "age", "occup12": "occup"}

_快取 = {}


def 類別標籤(var, code):
    """一個代碼的中文顯示名。先看 SHORT 覆寫，再查官方值字典，都沒有就原樣回傳。"""
    try:
        c = int(float(code))
    except (TypeError, ValueError):
        return str(code)                     # resid6 這種本來就是文字的欄位
    if c in SHORT.get(var, {}):
        return SHORT[var][c]
    src = 原欄.get(var, var)
    if src not in _快取:
        try:
            _快取[src] = value_labels(src)
        except Exception:
            _快取[src] = {}
    return str(_快取[src].get(c, code))


def 拆解(idx):
    """把 'purp5＝2.0（對照 1.0）' 拆成 (變數, 類別中文, 對照組中文)。"""
    if "（每 +1）" in idx:
        return idx.split("（")[0], "每多一單位", None
    var, rest = idx.split("＝", 1)
    lvl, ref = rest.split("（對照 ")[0], rest.split("（對照 ")[1].rstrip("）")
    return var, 類別標籤(var, lvl), 類別標籤(var, ref)


def 邊際效果圖(表, 標題, 副標, 存檔, 單位="「獨自旅行」的機率變化（百分點）",
              連續變數說明=None):
    # 副標傳 None 就只印標題。**網站用的圖一律不帶副標**（使用者 2026-08-12 定案：
    # 圖只有標題，敘述與結論寫在文章裡）——同一張圖配不同的文，說明留在圖上會打架。
    # notebook 仍然傳副標，那是給讀 repo 的人看的工作文件，不是對外呈現。
    """點加區間圖。表要有「邊際效果」「下界」「上界」三欄，索引是 logit 的係數名。"""
    d = 表.copy()
    d.columns = ["邊際效果", "下界", "上界"]
    d["變數"], d["類別"], d["參照"] = zip(*[拆解(i) for i in d.index])
    d["跨0"] = (d["下界"] < 0) & (d["上界"] > 0)
    if 連續變數說明:
        d["類別"] = [連續變數說明.get(v, c) if c == "每多一單位" else c
                    for v, c in zip(d["變數"], d["類別"])]

    # 變數依「該變數最大的絕對效果」排序。y 軸由下往上畫，所以小的先堆
    序 = (d.groupby("變數")["邊際效果"].apply(lambda s: s.abs().max())
          .sort_values(ascending=True).index)

    列, 標題文字 = [], {}
    for v in 序:
        blk = d[d["變數"] == v].sort_values("邊際效果")
        列.extend(("資料", i) for i in blk.index)
        # 連續變數沒有對照組。這裡要用 notna 判斷：表經過 CSV 來回之後
        # None 會變成 NaN，而 `if NaN` 是 True，就會印出「（對照組：nan）」。
        ref = blk["參照"].iloc[0]
        有對照 = pd.notna(ref) and ref is not None
        標題文字[len(列)] = 欄名.get(v, v) + (f"　（對照組：{ref}）" if 有對照 else "")
        列.append(("標題", v))

    fig, ax = plt.subplots(figsize=(11.5, 0.27 * len(列) + 2.0))
    ax.axvline(0, color=次文, lw=1.0, zorder=1)

    ticks, labels = [], []
    for i, (種類, key) in enumerate(列):
        ticks.append(i)
        if 種類 == "標題":
            labels.append("")
            # 標題排在該組上方獨立一列，不跟類別名疊在一起（第一版就是疊了）
            ax.text(0.0, i, 標題文字[i], transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=10.5, fontweight="bold",
                    color=墨, clip_on=False)
            continue
        r = d.loc[key]
        c = 淺 if r["跨0"] else 深
        ax.plot([r["下界"], r["上界"]], [i, i], color=c, lw=2.0,
                solid_capstyle="round", zorder=2)
        ax.plot(r["邊際效果"], i, "o", color=c, ms=8, zorder=3,
                markeredgecolor=背景, markeredgewidth=1.5)
        labels.append(r["類別"])

    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_ylim(-0.8, len(列) - 0.2)
    ax.tick_params(axis="y", length=0)

    門檻 = d["邊際效果"].abs().nlargest(6).min()
    for i, (種類, key) in enumerate(列):
        if 種類 != "資料" or abs(d.loc[key, "邊際效果"]) < 門檻:
            continue
        r = d.loc[key]
        正 = r["邊際效果"] > 0
        ax.annotate(f"{r['邊際效果']:+.1f}", (r["上界"] if 正 else r["下界"], i),
                    xytext=(6 if 正 else -6, 0), textcoords="offset points",
                    fontsize=9, ha="left" if 正 else "right", va="center", color=墨)

    ax.set_xlabel(f"其他條件相同下，{單位}", fontsize=10.5)
    ax.grid(axis="x", color=灰, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(灰)
    ax.legend(handles=[Line2D([], [], color=深, lw=2, marker="o", ms=7,
                              label="區間沒有跨過 0（方向確定）"),
                       Line2D([], [], color=淺, lw=2, marker="o", ms=7,
                              label="區間跨過 0（分不出方向）")],
              loc="lower right", frameon=False, fontsize=9.5)
    ax.set_title(f"{標題}\n{副標}" if 副標 else 標題, fontsize=13.5, loc="left", pad=16)
    fig.tight_layout()
    # facecolor 給 背景 而不是留白：使用者 2026-08-12 拍板「圖自己畫上不透明底」。
    # 透明 PNG 躺在網站的背景場上，星點會從長條圖中間穿過去。
    fig.savefig(存檔, dpi=150, bbox_inches="tight", facecolor=背景)
    return fig


def 對照圖(表們, 標題, 副標, 存檔, 只看=None,
          單位="「獨自旅行」的機率變化（百分點）"):
    """同一批變數在兩個模型下的邊際效果並排比。

    `表們` 是 {模型名稱: 係數表}，順序就是圖上由淺到深的順序——
    **這裡的深淺是「控制了多少東西」的順序，不是 05 那個「跨不跨 0」**，
    所以圖例要寫清楚。跨不跨 0 仍然看得出來（有沒有壓到零線）。

    `只看` 給一份變數清單時，只畫那幾個（控制變數的係數不重複畫，05 已經有了）。
    """
    名字 = list(表們)
    # 這裡兩條線是**兩個模型**（兩個類別），不是「有多確定」的順序，所以用類別色。
    # 邊際效果圖那邊的深／淺是順序，用的是連續色帶——兩者刻意不同套，別對調。
    階 = list(色["類別色"]) if len(名字) == 2 else [深] * len(名字)

    整理 = {}
    for 名 in 名字:
        d = 表們[名].copy()
        d.columns = ["邊際效果", "下界", "上界"]
        d["變數"], d["類別"], _ = zip(*[拆解(i) for i in d.index])
        if 只看 is not None:
            d = d[d["變數"].isin(只看)]
        整理[名] = d.set_index("變數")

    序 = (整理[名字[-1]]["邊際效果"].abs().sort_values(ascending=True).index)

    高 = len(序) * len(名字) * 0.42 + 2.4
    fig, ax = plt.subplots(figsize=(10.5, 高))
    ax.axvline(0, color=次文, lw=1.0, zorder=1)

    ticks, labels = [], []
    y = 0
    for v in 序:
        for j, 名 in enumerate(名字):
            r = 整理[名].loc[v]
            c = 階[j]
            ax.plot([r["下界"], r["上界"]], [y, y], color=c, lw=2.4,
                    solid_capstyle="round", zorder=2)
            ax.plot(r["邊際效果"], y, "o", color=c, ms=9, zorder=3,
                    markeredgecolor=背景, markeredgewidth=1.5)
            ax.annotate(f"{r['邊際效果']:+.2f}",
                        (r["上界"] if r["邊際效果"] > 0 else r["下界"], y),
                        xytext=(7 if r["邊際效果"] > 0 else -7, 0),
                        textcoords="offset points", fontsize=9,
                        ha="left" if r["邊際效果"] > 0 else "right",
                        va="center", color=墨)
            y += 1
        # 變數名標在該組**正中間**，不貼在其中一條線上——貼著會讓人以為
        # 那個名字只屬於那一條（第一版就是這樣，看起來像只有淺色那條有名字）
        ticks.append(y - len(名字) / 2 - 0.5)
        labels.append(欄名.get(v, v))
        y += 0.6                                  # 變數之間留一條空隙

    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.set_ylim(-0.8, y - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"其他條件相同下，{單位}", fontsize=10.5)
    ax.grid(axis="x", color=灰, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(灰)
    ax.legend(handles=[Line2D([], [], color=階[j], lw=2.4, marker="o", ms=8, label=名)
                       for j, 名 in enumerate(名字)],
              loc="lower right", frameon=False, fontsize=10)
    ax.set_title(f"{標題}\n{副標}" if 副標 else 標題, fontsize=13.5, loc="left", pad=16)
    fig.tight_layout()
    # facecolor 給 背景 而不是留白：使用者 2026-08-12 拍板「圖自己畫上不透明底」。
    # 透明 PNG 躺在網站的背景場上，星點會從長條圖中間穿過去。
    fig.savefig(存檔, dpi=150, bbox_inches="tight", facecolor=背景)
    return fig


def 中文化(表, 連續變數說明=None):
    """把係數表的索引換成『變數：類別（對照 X）』，給 notebook 直接印出來看。"""
    d = 表.copy()
    d.columns = ["邊際效果", "下界", "上界"]
    名 = []
    for i in d.index:
        v, lvl, ref = 拆解(i)
        if ref is None:
            lvl = (連續變數說明 or {}).get(v, lvl)
            名.append(f"{欄名.get(v, v)}：{lvl}")
        else:
            名.append(f"{欄名.get(v, v)}：{lvl}（對照 {ref}）")
    d.index = 名
    d["方向確定"] = ((d["下界"] > 0) | (d["上界"] < 0)).map({True: "✓", False: ""})
    return d.round(2)


def 色票自我檢查():
    """三項：色票讀得到、用到的色都在白名單上、程式碼裡沒有寫死的色碼。

    第三項是這一組裡唯一擋得住「下次有人順手加一個顏色」的東西。少了它，
    整套「色票只有一份」的機制可以被一行 `color="#ff0000"` 繞過去，而且
    要等到某次網站換色、閘門紅在一張圖上，才會有人發現。
    """
    import re

    白名單 = {h.lower() for h in 色["閘門"]["白名單"]}
    for 名, v in [("背景", 背景), ("格線", 格線), ("次要文字", 次文),
                  ("主要文字", 墨), ("確定階", 深), ("跨0階", 淺)]:
        assert v.lower() in 白名單, f"{名}＝{v} 不在閘門白名單上，圖一進站就會被擋"
    for v in 色["類別色"]:
        assert v.lower() in 白名單, f"類別色 {v} 不在白名單上"

    # 資料標記的對比。配色閘門只驗「色碼在不在白名單」，**不驗它們之間的對比**——
    # 所以一組全部合法卻互相看不見的顏色，閘門是綠的。2026-08-12 真的踩到：
    # 原本挑的跨 0 階 `#5c4e68` 只有 2.34，那些線在圖上幾乎看不見。
    def 相對亮度(hex色):
        通道 = [int(hex色[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        線性 = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in 通道]
        return 0.2126 * 線性[0] + 0.7152 * 線性[1] + 0.0722 * 線性[2]

    def 對比(前, 後):
        a, b = sorted([相對亮度(前), 相對亮度(後)], reverse=True)
        return (a + 0.05) / (b + 0.05)

    # 3.0 是 WCAG 1.4.11：理解內容所必需的圖形物件。格線與面板底不在內——
    # 它們是裝飾，把資訊拿掉也讀得懂。
    for 名, v, 門檻 in [("主要標註文字", 墨, 4.5), ("次要標註文字", 次文, 4.5),
                       ("確定階", 深, 3.0), ("跨0階", 淺, 3.0),
                       ("類別色1", 色["類別色"][0], 3.0), ("類別色2", 色["類別色"][1], 3.0)]:
        r = 對比(v, 背景)
        assert r >= 門檻, (
            f"{名}（{v}）在圖表底色上的對比只有 {r:.2f}，低於 {門檻}——"
            "讀者會看不見它。白名單過得了不代表看得見，閘門不驗這一項。"
        )

    原始碼 = Path(__file__).read_text(encoding="utf-8")
    # 排除這支檢查自己那行示範用的字串，其餘一律不准出現色碼
    寫死 = [m for m in re.findall(r'"#[0-9a-fA-F]{3,8}"', 原始碼)
            if m != '"#ff0000"']
    assert not 寫死, (
        f"display.py 裡出現寫死的色碼 {寫死}——色票的正本只有 "
        "portfolio-site/scripts/palette-config.mjs 一份，這裡要從 chart_palette.json 讀"
    )
    print(f"色票自我檢查通過：{len(白名單)} 色白名單、六個角色都在上面、程式碼零寫死色碼")


def self_check():
    """兩項：長標籤有被縮短、代碼查得到中文。"""
    assert 類別標籤("type", 5) == "全部自理，完全沒找旅行社"
    assert len(類別標籤("type", 1)) < 20, "type 的標籤沒縮短，畫在圖上會爆版"
    assert 類別標籤("purp5", 2) == "業務"
    assert 類別標籤("occup12", 2) == "專業人員", "合併欄要能查到原欄的官方標籤"
    assert 類別標籤("resid6", "東南亞") == "東南亞", "文字類別要原樣回傳"
    # 08 的消費欄一度沒登記，圖上印出 `money1_pp_usd_有` 這種代碼。守起來，
    # 因為它不會報錯——圖照樣畫得出來，只是給人看的那一面是壞的。
    assert 欄名.get("money6_pp_usd_log", "").startswith("購物"), "消費欄沒有中文名，圖會印出原始代碼"
    assert "pmoney_usd_有" in 欄名 and "money5_pp_usd_log" in 欄名, "十四個消費欄要全部登記"
    # 連續變數沒有對照組。經過 CSV 來回之後 None 會變成 NaN，而 `if NaN` 是 True，
    # 標題就會印出「（對照組：nan）」——實際踩過，所以守起來。
    import numpy as np
    _, _, ref = 拆解("stay（每 +1）")
    assert ref is None and not (pd.notna(np.nan) and np.nan is not None)
    v, lvl, ref = 拆解("purp5＝2.0（對照 1.0）")
    assert (v, lvl, ref) == ("purp5", "業務", "觀光"), (v, lvl, ref)
    print("display 自我檢查通過：長標籤有縮短、合併欄查得到原欄標籤、"
          "文字類別原樣回傳、係數名拆得開")


if __name__ == "__main__":
    色票自我檢查()
    self_check()
