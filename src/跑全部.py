"""從原始資料跑到最終分析資料，一個指令做完。

**骨架的「可追溯性」**——程式碼即文件，從原始資料一路重現。對照關係見 `DECISIONS.md` 的「骨架對照」。

## 為什麼需要這支

`notebooks/01` 的第一格就要讀三份字典（代碼對照表、資料字典、組字典），
而那三份字典是 `src/` 的腳本產生的。**沒有它們，01 直接 FileNotFoundError**，
而錯誤訊息只會說「找不到檔案」，不會說「你要先跑 src」。

拿到這個專案的人不可能猜到正確順序，所以這支把順序寫死。

## 順序

前置（產生字典與判定表，都是 `notebooks/01`、`02` 要讀的）：

1. `建立代碼對照表.py`　每個代碼的中文意思（從官方 PDF 抽）
2. `建立資料字典.py`　　每一欄的語意與測量尺度
3. `建立組字典.py`　　　哪些欄其實是同一道複選題
4. `判定缺失碼.py`　　　哪些特殊碼是偽裝的缺失（999、9、空白⋯⋯）
5. `建立分析變數字典.py`　前處理之後會有哪些變數
6. `缺失盤點.py`　　　　每個變數還剩多少人可用、缺的是誰

正本（notebook，會產出資料）：

7. `01_結構檢視與型態轉換`　→ `data/interim/01_結構整理.csv`
8. `02_重複值與缺失值處理`　→ `data/interim/02_缺失處理.csv`
9. `03_文字正規化與幣別換算` → `data/processed/分析用資料.csv` ← **最終要的那份**
10. `04_異常值`　　　　　　 → `data/interim/異常值標記.csv`

對照（另一條獨立實作的管線，用來交叉驗證）：

11. `建立分析資料.py`　→ `data/interim/對照_分析用資料.csv`
12. `異常值標記.py`　　→ `data/interim/對照_異常值標記.csv`

驗證：

13. `兩條管線一致.py`　兩條路跑出來的數字必須逐格相同
14. `核對敘述數字.py`　notebook 敘述裡手打的數字必須跟資料一致

## 第 1 步可以跳過

`建立代碼對照表.py` 需要 `docs/113年_問卷欄位說明.pdf`，而 PDF 太大不進版控。
它的產出（`代碼對照表.csv`、`變數清單.csv`）是進版控的例外，
所以**沒有 PDF 也跑得完**——這支會偵測並跳過第 1 步。

只有改了 `建立代碼對照表.py` 才需要下載 PDF，來源見 README。

跑法：python src/跑全部.py
        python src/跑全部.py --只跑前置    （不跑 notebook，適合沒裝 jupyter）
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA = ROOT / "data" / "raw" / "113年來臺旅客消費及動向調查_原始資料.csv"
FIELD_SPEC_PDF = ROOT / "docs" / "113年_問卷欄位說明.pdf"
INTERIM_DIR = ROOT / "data" / "interim"
FINAL_OUTPUT = ROOT / "data" / "processed" / "分析用資料.csv"

PREREQUISITES = [
    ("建立代碼對照表.py", "每個代碼的中文意思", ["代碼對照表.csv", "變數清單.csv"]),
    ("建立資料字典.py", "每一欄的語意與測量尺度", ["資料字典.csv"]),
    ("建立組字典.py", "哪些欄其實是同一道複選題", ["組字典.csv"]),
    ("判定缺失碼.py", "哪些特殊碼是偽裝的缺失", ["缺失碼判定.csv"]),
    ("建立分析變數字典.py", "前處理之後會有哪些變數", ["分析變數字典.csv", "值字典.csv"]),
    ("缺失盤點.py", "每個變數還剩多少人可用", ["真缺失清單.csv", "缺失盤點.csv"]),
]

NOTEBOOKS = [
    ("01_結構檢視與型態轉換.ipynb", "看懂結構、把型態轉對"),
    ("02_重複值與缺失值處理.ipynb", "查重複、處理缺失值"),
    ("03_文字正規化與幣別換算.ipynb", "文字正規化、換算成美元"),
    ("04_異常值.ipynb", "標記異常值、最終確認"),
]

MIRROR_PIPELINE = [
    ("建立分析資料.py", "另一條路徑重做一次前處理"),
    ("異常值標記.py", "另一條路徑重做一次異常值標記"),
]

VERIFICATIONS = [
    ("兩條管線一致.py", "兩條路的數字必須逐格相同"),
    ("核對敘述數字.py", "敘述裡的數字必須跟資料一致"),
]


def run_step(command, title, description):
    print(f"\n──── {title}　{description}")
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if done.returncode != 0:
        print(f"  ✗ 失敗（回傳碼 {done.returncode}）")
        for line in (done.stdout or "").splitlines()[-8:]:
            print(f"    {line}")
        for line in (done.stderr or "").splitlines()[-12:]:
            print(f"    {line}")
        return False
    tail = [line for line in (done.stdout or "").splitlines() if line.strip()][-2:]
    for line in tail:
        print(f"    {line.strip()[:100]}")
    return True


def has_jupyter():
    done = subprocess.run([sys.executable, "-c", "import nbconvert, ipykernel"],
                          capture_output=True)
    return done.returncode == 0


def main():
    prereq_only = "--只跑前置" in sys.argv

    if not RAW_DATA.exists():
        print(f"找不到原始資料：{RAW_DATA.relative_to(ROOT)}")
        print("  來源見 README。這是唯一一份不能重新產生的東西。")
        sys.exit(1)

    print("=" * 70)
    print("前置：產生字典與判定表")
    print("=" * 70)
    for i, (script, description, outputs) in enumerate(PREREQUISITES, 1):
        already_there = all((INTERIM_DIR / p).exists() for p in outputs)
        if script == "建立代碼對照表.py" and not FIELD_SPEC_PDF.exists():
            if already_there:
                print(f"\n──── {i}/6　{script}　{description}")
                print("    跳過：沒有 PDF，但產出已經在版控裡了（這是預期的）")
                continue
            print(f"\n──── {i}/6　{script}　{description}")
            print(f"    ✗ 需要 {FIELD_SPEC_PDF.relative_to(ROOT)}，而它不存在，")
            print("      版控裡也沒有 代碼對照表.csv／變數清單.csv。")
            print("      請照 README 的說明下載 PDF 放進 docs/。")
            sys.exit(1)
        if not run_step([sys.executable, f"src/{script}"], f"{i}/6　{script}", description):
            sys.exit(1)

    if prereq_only:
        print("\n" + "=" * 70)
        print("前置完成。接著依序跑這四支 notebook：")
        for n, (notebook, description) in enumerate(NOTEBOOKS, 7):
            print(f"  {n}. notebooks/{notebook}　{description}")
        return

    if not has_jupyter():
        print("\n" + "=" * 70)
        print("前置完成，但這台機器沒有 nbconvert／ipykernel，notebook 跑不了。")
        print("裝好之後再跑一次，或手動依序執行：")
        for n, (notebook, description) in enumerate(NOTEBOOKS, 7):
            print(f"  {n}. notebooks/{notebook}　{description}")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("正本：跑 notebook，產出資料")
    print("=" * 70)
    for i, (notebook, description) in enumerate(NOTEBOOKS, 7):
        command = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                "--execute", "--inplace", f"notebooks/{notebook}"]
        if not run_step(command, f"{i}/10　{notebook}", description):
            sys.exit(1)

    print("\n" + "=" * 70)
    print("對照：另一條獨立實作的管線")
    print("=" * 70)
    for i, (script, description) in enumerate(MIRROR_PIPELINE, 11):
        if not run_step([sys.executable, f"src/{script}"], f"{i}/12　{script}", description):
            sys.exit(1)

    print("\n" + "=" * 70)
    print("驗證")
    print("=" * 70)
    all_passed = True
    for i, (script, description) in enumerate(VERIFICATIONS, 13):
        all_passed = run_step([sys.executable, f"src/{script}"], f"{i}/14　{script}", description) and all_passed

    print("\n" + "=" * 70)
    if not all_passed:
        print("跑完了，但驗證沒過。上面印出的就是對不上的地方。")
        sys.exit(1)
    print("全部跑完，兩項驗證都通過。")
    print(f"\n統計分析要用的資料：{FINAL_OUTPUT.relative_to(ROOT)}")
    if FINAL_OUTPUT.exists():
        import csv
        with open(FINAL_OUTPUT, encoding="utf-8-sig") as f:
            csv_reader = csv.reader(f)
            n_cols = len(next(csv_reader))
            n_rows = sum(1 for _ in csv_reader)
        print(f"  {n_rows:,} 列 × {n_cols} 欄")


if __name__ == "__main__":
    main()
