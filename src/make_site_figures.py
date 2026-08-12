"""把網站內頁要用的圖畫出來，輸出到 portfolio-site 的圖片資料夾。

**跟 notebook 的分工**：notebook 畫的圖存在 `reports/figures/`，是給讀 repo 的人看的，
用的是同一批快取、同一套函式。這支只多做三件事——換成英文檔名、指定輸出到網站、
把過高的圖拆矮——所以兩邊的圖永遠是同一份數字。

**這支不重算拔靴。** 它只讀 `data/interim/` 的快取（各 1,000 次重抽，跑一輪 5–14 分鐘）。
快取不在就直接報錯並說要跑哪一支 notebook，不會安靜地畫出一張空圖。

顏色全部來自 `chart_palette.json`，而那是網站 `palette-config.mjs` 的產生物。
網站換色之後要重跑這一支，否則站上的 PNG 還是舊色，而**配色閘門會抓到**。

    python src/make_site_figures.py [輸出資料夾]

預設輸出到 `../../portfolio-site/public/images/solo-vs-group/`。
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import POST_ATTITUDE, POST_SPEND, POST_BEHAVIOR   # noqa: E402
from src.display import 邊際效果圖, 對照圖, 拆解, 色票自我檢查        # noqa: E402
from src import article_charts                                      # noqa: E402

預設輸出 = ROOT.parent.parent / "portfolio-site" / "public" / "images" / "solo-vs-group"
快取夾 = ROOT / "data" / "interim"


def 讀快取(名, 來源):
    f = 快取夾 / f"{名}.csv"
    if not f.exists():
        raise FileNotFoundError(
            f"找不到拔靴快取 {f.name}。先在 Jupyter 跑一次 notebooks/{來源}，"
            "它會把結果存進 data/interim/（interim 不進版控，所以 clone 下來要自己跑一次）。"
        )
    return pd.read_csv(f, index_col=0, encoding="utf-8-sig")


def main(輸出=預設輸出):
    輸出 = Path(輸出)
    輸出.mkdir(parents=True, exist_ok=True)
    色票自我檢查()

    做了 = []

    # ── 01　行前十三件事 ────────────────────────────────────────────────
    # 13 個變數 58 個係數，直著排會到 3,159 px 高——網站上那是一條長捲軸，
    # 讀者滑到一半就失去上下文。切成兩欄，每欄自己完整。
    表05 = 讀快取("05_來臺前_邊際效果", "05_來臺前結構.ipynb")
    變數序 = list(dict.fromkeys(拆解(i)[0] for i in 表05.index))
    半 = (len(變數序) + 1) // 2
    for 段, 群 in enumerate([變數序[:半], 變數序[半:]], start=1):
        子 = 表05[[拆解(i)[0] in 群 for i in 表05.index]]
        名 = f"01-before-arrival-{段}.png"
        # 標題只說「這張圖畫的是什麼」，不說「所以呢」。副標一律 None——
        # 使用者 2026-08-12 定案：圖只有標題，敘述與結論寫在文章裡。
        邊際效果圖(
            子,
            標題=f"出發前十三個變數的邊際效果（{段}／2）",
            副標=None,
            存檔=輸出 / 名,
            連續變數說明={"stay": "每多住一晚"})
        做了.append(名)

    # ── 02　來臺後行為：控制前後對照 ──────────────────────────────────
    對照圖(
        {"只看行為（沒控制任何東西）": 讀快取("06_行為_未控制", "06_來臺後行為.ipynb"),
         "把來臺前 13 個變數拉平之後": 讀快取("06_行為_控制來臺前", "06_來臺後行為.ipynb")},
        標題="五個來臺後行為的邊際效果，控制前後對照",
        副標=None,
        存檔=輸出 / "02-behavior-before-after.png",
        只看=POST_BEHAVIOR)
    做了.append("02-behavior-before-after.png")

    # ── 03　來臺後態度 ────────────────────────────────────────────────
    # 17 個態度變數同樣過高（2,713 px），一樣切兩欄。
    表07 = 讀快取("07_態度_控制來臺前", "07_來臺後態度.ipynb")
    態度 = 表07[[拆解(i)[0] in POST_ATTITUDE for i in 表07.index]]
    態度序 = list(dict.fromkeys(拆解(i)[0] for i in 態度.index))
    半7 = (len(態度序) + 1) // 2
    for 段, 群 in enumerate([態度序[:半7], 態度序[半7:]], start=1):
        名 = f"03-attitude-{段}.png"
        邊際效果圖(
            態度[[拆解(i)[0] in 群 for i in 態度.index]],
            標題=f"十七個態度變數的邊際效果（{段}／2）",
            副標=None,
            存檔=輸出 / 名,
            連續變數說明={"n_impressions": "每多一種印象深刻的事"})
        做了.append(名)

    # ── 04　消費 ──────────────────────────────────────────────────────
    表08 = 讀快取("08_消費_控制來臺前", "08_來臺後消費.ipynb")
    邊際效果圖(
        表08[[i.split("（")[0] in POST_SPEND for i in 表08.index]],
        標題="七項消費各拆兩欄的邊際效果",
        副標=None,
        存檔=輸出 / "04-spending.png")
    做了.append("04-spending.png")

    # ── 05–08　文章專用的四張 ─────────────────────────────────────────
    # 這四張 notebook 裡沒有：原始比例、AUC 主線、定義的敏感度。它們回答的不是
    # 「係數多大」而是「這個結論站在什麼上面」，所以住在 article_charts.py。
    # 每一張都自己重算並 assert 對住 README 的數字，跑得過就代表圖文一致。
    for 名, fn in article_charts.全部:
        fn(輸出 / 名)
        做了.append(名)

    print(f"\n共 {len(做了)} 張，已輸出到 {輸出}")
    for 名 in 做了:
        print("  ", 名)
    print("\n接著在 portfolio-site 底下跑 `npm run verify:palette` 確認顏色過得了閘門。")
    return 做了


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else 預設輸出)
