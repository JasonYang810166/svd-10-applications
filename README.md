# 奇異值分解（SVD）的十種應用

報告「奇異值分解（SVD）的十種應用」的程式碼。每個應用都從 column space 與 row space 的角度說明 SVD 在做什麼，並附上可重現的數值例子。

## 檔案

| 檔案 | 內容 |
|---|---|
| `core_methods.py` | 三個自行構想應用的核心函式：考試診斷、吉他音色距離、問卷 iid 健檢 |
| `experiments.py` | 報告中所有數值實驗與圖，已固定亂數種子 |
| `results.txt` | `experiments.py` 的執行結果，可以直接對照報告中的數字 |
| `figures/` | `experiments.py` 產生的圖（報告的圖 2 到圖 5） |

## 執行方式

以 Python 3.13 測試過，需要 `requirements.txt` 裡的四個套件。

```bash
pip install -r requirements.txt
python core_methods.py    # 三個自創方法的簡短示範
python experiments.py     # 重跑全部實驗，約一到兩分鐘
```

圖中的中文會自動使用系統內建的字型（Windows 為微軟正黑體，Linux 為 Noto Sans CJK）。

## 報告章節與函式對照

| 報告 | 應用 | `experiments.py` 的函式 |
|---|---|---|
| 第 2 節 | 最大概似估計與 iid 抽樣 | `mle_and_iid` |
| 4.1 | 最小平方問題 | `app1_least_squares` |
| 4.2 | 主成分分析 | `app2_pca` |
| 4.3 | 電影推薦系統 | `app3_recommender` |
| 4.4 | 潛在語意檢索 | `app4_lsa` |
| 4.5 | PDE 模型降階 | `app5_pod` |
| 4.6 | 反問題與正則化 | `app6_tsvd` |
| 4.7 | 機械手臂控制 | `app7_robot` |
| 5.1 | 考試診斷（自行構想） | `own1_exam` |
| 5.2 | 吉他音色比較（自行構想） | `own2_guitar` |
| 5.3 | 問卷 iid 健檢（自行構想） | `own3_iid` |

## 資料來源

主成分分析使用 scikit-learn 內建的 [UCI Wine 資料](https://doi.org/10.24432/C5PC7J)，其餘例子都是自編或模擬的資料。
