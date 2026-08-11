"""驗證兩條獨立管線跑出來的資料逐格相同。

**骨架的「可追溯性」**，貫穿全程。對照關係見 `DECISIONS.md` 的「骨架對照」。

## 為什麼有兩條管線

同一套前處理在這個專案裡寫了兩遍：

| 管線 | 路徑 | 特點 |
|---|---|---|
| **notebook** | `01` → `02` → `03` → `04` | 分步驟做，留下中間檔，每一步都有敘述 |
| **src** | 字典各支 → `建立分析資料.py` → `異常值標記.py` | 從 raw 一次做完，帶八大類 self_check |

**這不是重複勞動，是交叉驗證。** 兩份程式各自從原始檔出發、走不同的路，
最後逐格得到相同的數字——這比任何單獨的 assert 都硬，因為要騙過它，
得在兩份無關的程式碼裡犯下一模一樣的錯。

## 為什麼需要這支

先前兩條管線**寫到同一個檔名**，誰後跑誰覆蓋，而且沒有任何提示。
下游拿到哪一版取決於執行順序，「兩邊一致」這件事也沒有任何東西守著——
改了一邊沒改另一邊，它們會靜靜地分岔。

現在正本與對照版分開放，這支負責比對：

| | 正本（notebook 產） | 對照（src 產） |
|---|---|---|
| 分析資料 | `data/processed/分析用資料.csv` | `data/interim/對照_分析用資料.csv` |
| 異常值標記 | `data/interim/異常值標記.csv` | `data/interim/對照_異常值標記.csv` |

## 這支紅了怎麼辦

**先確認兩條管線都跑過了**（notebook 01–04 全跑、src 八支全跑），
不然比到的是舊檔。都跑過還是紅，那就是真的分岔了：
下面會印出是哪一欄、哪幾格、兩邊各是什麼值。

跑法：python src/兩條管線一致.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"

COMPARISONS = [
    ("分析用資料",
     ROOT / "data" / "processed" / "分析用資料.csv",
     INTERIM_DIR / "對照_分析用資料.csv",
     "ID"),
    ("異常值標記",
     INTERIM_DIR / "異常值標記.csv",
     INTERIM_DIR / "對照_異常值標記.csv",
     None),
]


# 數值欄的相對容差。兩條管線用不同的函式庫寫檔（pandas vs 標準庫 csv），
# 加總順序不同會在第 16 位有效數字上留下痕跡，例如
# 320.3567492759937 對 320.35674927599376。那是浮點數本身的性質，不是分岔。
# double 有 15~16 位有效數字，1e-12 遠比它寬鬆，卻仍嚴到任何實質差異都躲不掉。
TOLERANCE = 1e-12


def read_as_text(path):
    """一律用 str 讀，比對時才決定要不要當數字看。"""
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def compare_as_numbers(a, b):
    """兩欄都轉得成數字就用容差比，回傳 (比得成嗎, 不同的位置, 有微小差異的格數)。

    整數在兩邊的寫法不同——pandas 把含缺失的整數欄寫成 `3.0`，
    標準庫 csv 原樣寫 `3`。那是同一個數字，不該算分岔。

    空字串要先 mask 成缺失再轉。用 `.replace("", "nan")` 是不行的——
    `pd.to_numeric` 不吃 `"nan"` 這個字串，整欄會被誤判成文字欄。
    """
    try:
        x = pd.to_numeric(a.mask(a == ""))
        y = pd.to_numeric(b.mask(b == ""))
    except (ValueError, TypeError):
        return False, None, 0
    abs_diff = (x - y).abs()
    magnitude = pd.concat([x.abs(), y.abs()], axis=1).max(axis=1).replace(0, 1)
    rel_diff = (abs_diff / magnitude).fillna(0)
    both_na = x.isna() & y.isna()
    differing = a.index[(rel_diff > TOLERANCE) & ~both_na]
    n_tiny = int(((rel_diff > 0) & (rel_diff <= TOLERANCE)).sum())
    return True, differing, n_tiny


def diagnose(name, primary, mirror, key_col):
    """回傳 (問題清單, 微小差異的欄位)。問題清單空的就代表數值完全一致。"""
    problems = []
    if list(primary.columns) != list(mirror.columns):
        only_in_primary = [c for c in primary.columns if c not in mirror.columns]
        only_in_mirror = [c for c in mirror.columns if c not in primary.columns]
        if only_in_primary or only_in_mirror:
            problems.append(f"欄位集合不同　只在正本：{only_in_primary}　只在對照：{only_in_mirror}")
        else:
            problems.append(f"欄位順序不同\n      正本：{list(primary.columns)}\n"
                        f"      對照：{list(mirror.columns)}")
        return problems, []

    if len(primary) != len(mirror):
        problems.append(f"列數不同　正本 {len(primary):,}　對照 {len(mirror):,}")
        return problems, []

    if key_col and list(primary[key_col]) != list(mirror[key_col]):
        if set(primary[key_col]) != set(mirror[key_col]):
            problems.append(f"{key_col} 的集合不同")
            return problems, []
        problems.append(f"{key_col} 的順序不同（內容可能相同，但兩邊的排序邏輯已經分岔）")

    tiny_diff_cols = []
    for col in primary.columns:
        is_numeric, differing, n_tiny = compare_as_numbers(primary[col], mirror[col])
        if not is_numeric:
            differing = primary.index[primary[col] != mirror[col]]
        if n_tiny:
            tiny_diff_cols.append((col, n_tiny))
        if len(differing) == 0:
            continue
        lines = [f"「{col}」有 {len(differing):,} 格不同："]
        for i in differing[:3]:
            row_label = f"{key_col}={primary.at[i, key_col]}" if key_col else f"第 {i} 列"
            lines.append(f"        {row_label}　正本 {primary.at[i, col]!r}　"
                        f"對照 {mirror.at[i, col]!r}")
        problems.append("\n".join(lines))
    return problems, tiny_diff_cols


def main():
    missing_files = [(label, p) for label, a, b, _ in COMPARISONS for p in (a, b) if not p.exists()]
    if missing_files:
        print("有檔案還沒產生，比不了：")
        for label, p in missing_files:
            print(f"  {label}　缺 {p.relative_to(ROOT)}")
        print("\n  notebook 那條跑 01–04，src 那條跑 建立分析資料.py 與 異常值標記.py")
        sys.exit(1)

    all_passed = True
    for name, primary_path, mirror_path, key_col in COMPARISONS:
        primary, mirror = read_as_text(primary_path), read_as_text(mirror_path)
        problems, n_tiny = diagnose(name, primary, mirror, key_col)
        shape = f"{len(primary):,} 列 × {len(primary.columns)} 欄"
        if problems:
            all_passed = False
            print(f"  ✗ {name}　{shape}　兩條管線分岔了")
            for x in problems:
                print(f"      {x}")
            continue

        print(f"  ✔ {name}　{shape}　每一格的數值都相同")
        if n_tiny:
            n_total_tiny = sum(n for _, n in n_tiny)
            print(f"      其中 {len(n_tiny)} 欄共 {n_total_tiny:,} 格落在容差 {TOLERANCE:g} 之內"
                  f"（浮點加總順序不同，不是分岔）：")
            for col, n in n_tiny[:4]:
                print(f"        {col}　{n:,} 格")
        if primary_path.read_bytes() != mirror_path.read_bytes():
            print("      檔案位元不同——兩邊的寫檔函式庫不一樣"
                  "（pandas 把含缺失的整數欄寫成 3.0，標準庫 csv 寫 3）")

    if not all_passed:
        print("\n兩條管線的結果不一致。上面列出的就是分岔點。")
        sys.exit(1)
    print("\n  兩條獨立管線得到相同的結果。")


if __name__ == "__main__":
    main()
