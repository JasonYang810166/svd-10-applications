# -*- coding: utf-8 -*-
"""
奇異值分解（SVD）的十種應用：數值實驗
執行：python experiments.py（約一到兩分鐘，最後一個實驗最久）
輸出：螢幕上印出報告中的數值結果，並把圖存到 figures/
需要：numpy, scipy, matplotlib, scikit-learn（只用來讀 Wine 資料）
"""
import os
import numpy as np
from numpy.linalg import svd, pinv, norm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

os.makedirs("figures", exist_ok=True)
_have = {f.name for f in font_manager.fontManager.ttflist}
for _f in ["Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC"]:
    if _f in _have:
        plt.rcParams["font.sans-serif"] = [_f, "DejaVu Sans"]
        break
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 1.8})
np.set_printoptions(precision=3, suppress=True, linewidth=120)


def head(t):
    print("\n" + "=" * 8, t, "=" * 8)


def rank_svd(A, tol=1e-10):
    """回傳 U_r, s_r, V_r 以及 null space 基底 V_0。"""
    U, s, Vt = svd(A, full_matrices=True)
    r = int((s > tol * s[0]).sum())
    return U[:, :r], s[:r], Vt[:r].T, Vt[r:].T


# ------------------------------------------------------------------ MLE 與 iid
def mle_and_iid():
    head("MLE 與 iid")
    L = lambda p: p**7 * (1 - p)**3
    print("L(0.5)=%.6f  L(0.7)=%.6f  比值=%.2f" % (L(.5), L(.7), L(.7) / L(.5)))

    rng = np.random.default_rng(0)
    n, m, rho, reps = 50, 5, 0.6, 20000
    iid = rng.standard_normal((reps, n))
    g = np.repeat(rng.standard_normal((reps, n // m)), m, axis=1)
    clu = np.sqrt(rho) * g + np.sqrt(1 - rho) * rng.standard_normal((reps, n))
    for name, X in [("iid", iid), ("cluster", clu)]:
        mean, sd = X.mean(1), X.std(1, ddof=1)
        half = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
        print("%-8s 平均數的標準差=%.3f  95%%信賴區間實際涵蓋率=%.1f%%"
              % (name, mean.std(), 100 * np.mean(np.abs(mean) <= half)))
    print("理論值 iid %.3f, cluster %.3f, 有效樣本數 %.1f"
          % (1 / np.sqrt(n), np.sqrt((1 + (m - 1) * rho) / n), n / (1 + (m - 1) * rho)))

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.35))
    p = np.linspace(0, 1, 400)
    ax[0].plot(p, L(p) * 1e3, color=BLUE)
    ax[0].plot([.7], [L(.7) * 1e3], "o", color=BLUE, ms=7, mec="white", mew=1.5)
    ax[0].plot([.5], [L(.5) * 1e3], "o", color=MUTED, ms=7, mec="white", mew=1.5)
    ax[0].annotate("最高點 p = 0.7", (.7, L(.7) * 1e3), xytext=(.73, 2.28), fontsize=8.5)
    ax[0].annotate("p = 0.5", (.5, L(.5) * 1e3), xytext=(.30, .98), fontsize=8.5)
    ax[0].set(xlabel="猜測的正面機率 p", ylabel="概似 L(p)（×10⁻³）", ylim=(0, 2.55),
              title="(a) 丟 10 次得到 7 次正面")
    bins = np.linspace(-1, 1, 61)
    ax[1].hist(iid.mean(1), bins, density=True, histtype="step", color=BLUE, lw=1.8,
               label="iid 抽 50 人")
    ax[1].hist(clu.mean(1), bins, density=True, histtype="step", color=ORANGE, lw=1.8,
               label="抽 10 群、每群 5 個朋友")
    ax[1].set(xlabel="估計出的平均數（真值 = 0）", ylabel="密度", ylim=(0, 4.4),
              title="(b) 同樣 50 筆資料，估計的散布")
    ax[1].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.04, 1.02))
    fig.tight_layout()
    fig.savefig("figures/mle_iid.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 應用 1 最小平方
def app1_least_squares():
    head("應用 1 最小平方與偽逆")
    C = np.array([20., 24, 27, 30, 33, 35])
    y = np.array([41., 50, 60, 66, 75, 77])
    X = np.c_[np.ones(6), C, 1.8 * C + 32]
    Ur, s, Vr, V0 = rank_svd(X)
    b = pinv(X) @ y
    res = y - X @ b
    print("singular values", svd(X)[1], "rank", len(s))
    print("b+ =", b, " |b+| = %.4f" % norm(b))
    z = np.array([32, 1.8, -1])
    print("X z =", X @ z, "  b+·z = %.1e" % (b @ z))
    b2 = np.linalg.lstsq(X[:, :2], y, rcond=None)[0]
    print("只用攝氏的係數", b2, " |.| = %.3f" % norm(b2))
    print("兩者預測差", norm(X @ b - X[:, :2] @ b2), " X^T res", X.T @ res)
    print("殘差", res)


# ------------------------------------------------------------------ 應用 2 PCA
def app2_pca():
    head("應用 2 PCA（Wine 資料）")
    from sklearn.datasets import load_wine
    d = load_wine()
    Z = (d.data - d.data.mean(0)) / d.data.std(0)
    U, s, Vt = svd(Z, full_matrices=False)
    ev = s**2 / (s**2).sum()
    print("Z", Z.shape, " 解釋變異", ev[:3], " 前二合計 %.1f%%" % (100 * ev[:2].sum()))
    for k in range(2):
        o = np.argsort(-np.abs(Vt[k]))[:4]
        print("v%d 最大負荷:" % (k + 1), [(d.feature_names[i], round(Vt[k, i], 2)) for i in o])
    S = U[:, :2] * s[:2]
    cen = np.array([S[d.target == c].mean(0) for c in range(3)])
    pred = np.argmin(((S[:, None] - cen[None])**2).sum(2), 1)
    print("二維分數、最近群心的分類正確率 %.1f%% (重代入)" % (100 * (pred == d.target).mean()))
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for c, col, mk in [(0, BLUE, "o"), (1, ORANGE, "s"), (2, AQUA, "^")]:
        q = d.target == c
        ax.scatter(S[q, 0], S[q, 1], s=20, c=col, marker=mk, edgecolors="white",
                   linewidths=.5, label="品種 %d" % (c + 1))
    ax.set(xlabel="第一主成分分數 σ₁u₁", ylabel="第二主成分分數 σ₂u₂", ylim=(-4.3, 5.6))
    ax.legend(fontsize=8, ncol=3, loc="upper center", handletextpad=.1, columnspacing=.8)
    fig.tight_layout()
    fig.savefig("figures/pca_wine.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 應用 3 推薦系統
def app3_recommender():
    head("應用 3 推薦系統（模擬）")
    rng = np.random.default_rng(1)
    m, n, r = 200, 100, 3
    P, Q = rng.standard_normal((m, r)), rng.standard_normal((n, r))
    M = 3.2 + 0.45 * P @ Q.T
    R = M + 0.3 * rng.standard_normal((m, n))
    obs = rng.random((m, n)) < 0.3
    cm = np.array([R[obs[:, j], j].mean() for j in range(n)])
    F = np.where(obs, R, cm)
    for _ in range(300):                        # hard-impute：補值 → 截斷 SVD → 再補值
        U, s, Vt = svd(F, full_matrices=False)
        L = (U[:, :r] * s[:r]) @ Vt[:r]
        F = np.where(obs, R, L)
    rm = lambda E: np.sqrt((E[~obs]**2).mean())
    # 平均值也佔一個方向，因此另外試 rank 4
    F4 = np.where(obs, R, cm)
    for _ in range(300):
        U4, s4, Vt4 = svd(F4, full_matrices=False)
        L4 = (U4[:, :4] * s4[:4]) @ Vt4[:4]
        F4 = np.where(obs, R, L4)
    print("觀測比例 %.1f%%" % (100 * obs.mean()))
    print("未觀測格 RMSE：各品項平均 %.3f，rank3 %.3f，rank4 %.3f（雜訊 0.3）"
          % (rm(cm[None] - R), rm(L - R), rm(L4 - R)))
    # 新使用者：只給 10 個評分，用 row space 補完
    V = Vt4[:4].T
    err, base = [], []
    for _ in range(500):
        x = 3.2 + 0.45 * Q @ rng.standard_normal(r)
        y = x + 0.3 * rng.standard_normal(n)
        S = rng.choice(n, 10, replace=False)
        c = np.linalg.lstsq(V[S], y[S], rcond=None)[0]
        k = np.setdiff1d(np.arange(n), S)
        err.append((V[k] @ c - y[k])**2)
        base.append((cm[k] - y[k])**2)
    print("新使用者 10 個評分：row space 投影 RMSE %.3f，品項平均 %.3f"
          % (np.sqrt(np.mean(err)), np.sqrt(np.mean(base))))


# ------------------------------------------------------------------ 應用 4 潛在語意檢索
def app4_lsa():
    head("應用 4 潛在語意分析")
    terms = ["汽車", "轎車", "引擎", "貓", "狗", "飼料"]
    A = np.array([[1, 0, 1, 0, 0, 0],     # 汽車
                  [0, 1, 0, 0, 0, 0],     # 轎車
                  [1, 1, 1, 0, 0, 0],     # 引擎
                  [0, 0, 0, 1, 0, 1],     # 貓
                  [0, 0, 0, 0, 1, 1],     # 狗
                  [0, 0, 0, 1, 1, 1.]])   # 飼料
    U, s, Vt = svd(A)
    cos = lambda a, b: a @ b / (norm(a) * norm(b))
    T = U[:, :2] * s[:2]
    print("s =", s)
    print("U2 =\n", U[:, :2], "\nV2 =\n", Vt[:2].T)
    print("cos(汽車,轎車) 原始 %.2f → 二維 %.2f" % (cos(A[0], A[1]), cos(T[0], T[1])))
    q = np.array([1., 0, 0, 0, 0, 0])
    D = Vt[:2].T * s[:2]
    qh = U[:, :2].T @ q
    print("查詢『汽車』原始 cos:", [round(cos(q, A[:, j]), 2) for j in range(6)])
    print("查詢『汽車』二維 cos:", [round(cos(qh, D[j]), 2) for j in range(6)])


# ------------------------------------------------------------------ 應用 5 PDE 模型降階
# 一維熱傳導 u_t = u_xx，u(0)=u(1)=0，200 個內點
N = 200
_x = np.arange(1, N + 1) / (N + 1)
_A = (np.diag(-2 * np.ones(N)) + np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)) * (N + 1)**2
_lam, _W = np.linalg.eigh(_A)


def heat(t, u):
    """半離散熱方程的精確解 exp(tA) u。"""
    return _W @ (np.exp(_lam * t) * (_W.T @ u))


bump = lambda c, w: np.exp(-((_x - c) / w)**2)
u_init = bump(.3, .06) + 0.6 * bump(.7, .1)


def app5_pod():
    head("應用 5 PDE 模型降階（POD）")
    ts = np.linspace(0, .05, 101)
    S = np.stack([heat(t, u_init) for t in ts], 1)
    U, s, Vt = svd(S, full_matrices=False)
    print("S", S.shape, " s/s1 =", s[:7] / s[0])

    def rom(u0, k):
        Uk = U[:, :k]
        l, W = np.linalg.eigh(Uk.T @ _A @ Uk)
        C = np.stack([W @ (np.exp(l * t) * (W.T @ (Uk.T @ u0))) for t in ts], 1)
        F = np.stack([heat(t, u0) for t in ts], 1)
        return norm(F - Uk @ C) / norm(F)

    for k in (2, 3, 5, 8):
        print("k=%d 能量 %.5f%%  降階誤差 %.3f%%  Eckart-Young 下界 %.3f%%"
              % (k, 100 * (s[:k]**2).sum() / (s**2).sum(), 100 * rom(u_init, k),
                 100 * np.sqrt((s[k:]**2).sum()) / norm(S)))
    u2 = bump(.5, .06)
    print("換成 x=0.5 的熱源：初始溫度落在 column space 外 %.0f%%，降階誤差 %.0f%%"
          % (100 * norm(u2 - U[:, :5] @ (U[:, :5].T @ u2)) / norm(u2), 100 * rom(u2, 5)))


# ------------------------------------------------------------------ 應用 6 反問題
def app6_tsvd():
    head("應用 6 反問題與截斷 SVD（反熱傳導）")
    T, tau = .002, .01
    G = (_W * np.exp(_lam * T)) @ _W.T              # 初始溫度 -> T 時刻的溫度
    U, s, Vt = svd(G)
    rng = np.random.default_rng(0)
    b = G @ u_init + tau * rng.standard_normal(N)
    c = U.T @ b
    sol = lambda k: Vt[:k].T @ (c[:k] / s[:k])
    rel = lambda v: norm(v - u_init) / norm(u_init)
    ks = np.arange(1, 26)
    err = np.array([rel(sol(k)) for k in ks])
    beta = Vt @ u_init
    th = np.array([np.sqrt((beta[k:]**2).sum() + tau**2 * (1 / s[:k]**2).sum()) for k in ks]) / norm(u_init)
    kb = ks[err.argmin()]
    kd = next(k for k in ks if norm(G @ sol(k) - b) <= 1.05 * tau * np.sqrt(N))
    print("奇異值 σ1=%.2f σ12=%.3f σ25=%.1e，σ1/σ200（雙精度可算範圍）> %.0e" % (s[0], s[11], s[24], s[0] / s[-1]))
    print("直接反解（k=200）相對誤差 %.0e" % rel(sol(N)))
    print("最佳 k=%d 誤差 %.1f%%；理論最佳 k=%d 誤差 %.1f%%；k=4 誤差 %.0f%%；k=20 誤差 %.0f%%"
          % (kb, 100 * err.min(), ks[th.argmin()], 100 * th.min(), 100 * err[3], 100 * err[19]))
    print("不知道真解時用 ‖Ax_k-b‖ ≤ 1.05 τ√N 選到 k=%d，誤差 %.0f%%" % (kd, 100 * err[kd - 1]))

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.45))
    ax[0].plot(_x, b, ".", color="#b5b5b5", ms=3, label="量測 b（t = 0.002）")
    ax[0].plot(_x, u_init, color=INK, lw=1.4, label="真正的初始溫度")
    ax[0].plot(_x, sol(kb), color=BLUE, label="截斷 SVD，k = %d" % kb)
    ax[0].set(xlabel="位置 x", ylabel="溫度", ylim=(-.12, 1.5), title="(a) 由量測反推初始溫度")
    ax[0].legend(fontsize=7.5, loc="upper right", handlelength=1.4)
    ax[1].semilogy(ks, th, color=MUTED, lw=1.4, label="理論期望誤差")
    ax[1].semilogy(ks, err, "o", color=BLUE, ms=4.5, mec="white", mew=.6, label="實際誤差")
    ax[1].annotate("k = %d 最小" % kb, (kb, err.min()), xytext=(kb - 3.6, err.min() * .28), fontsize=8.5)
    ax[1].set(xlabel="保留的奇異值個數 k", ylabel="相對誤差", ylim=(.02, 3e3), title="(b) k 太小或太大都不好")
    ax[1].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig("figures/heat_tsvd.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 應用 7 機械手臂
def jac(q):
    c = np.cumsum(q)
    J = np.zeros((2, 3))
    for j in range(3):
        J[0, j] = -np.sin(c[j:]).sum()
        J[1, j] = np.cos(c[j:]).sum()
    return J


def app7_robot():
    head("應用 7 三軸平面手臂")
    q = np.deg2rad([30, 45, -60])
    J = jac(q)
    U, s, Vt = svd(J)
    print("J =\n", J, "\ns =", s, " 可操作度 √det(JJᵀ) = %.3f" % np.sqrt(np.linalg.det(J @ J.T)))
    n0 = Vt[2] / Vt[2][np.argmax(np.abs(Vt[2]))]
    print("null 方向", Vt[2], " J n =", J @ Vt[2])
    xd = np.array([0.1, 0.0])
    qd = pinv(J) @ xd
    print("最省關節速度", qd, " 範數 %.4f" % norm(qd))
    q2 = qd + 0.1 * Vt[2]
    print("加上自運動後 J q =", J @ q2, " 範數 %.4f" % norm(q2))
    J0 = jac(np.zeros(3))
    U0, s0, _ = svd(J0)
    print("手臂打直 J =\n", J0, "\ns =", s0, " column space 基底", U0[:, 0])
    print("想往 x 方向走的殘差 %.3f" % norm(xd - J0 @ pinv(J0) @ xd))


# ------------------------------------------------------------------ 應用 8（自創）考試診斷
def own1_exam():
    head("應用 8（自創）考試診斷：學生弱點與考卷盲點")
    # 列 = 題目，行 = 觀念（行空間、列空間、SVD 計算、最小平方、MLE），每題 10 分
    Q = np.array([[5, 5, 0, 0, 0], [3, 3, 4, 0, 0], [0, 0, 10, 0, 0], [0, 0, 4, 6, 0],
                  [2, 2, 0, 6, 0], [0, 0, 0, 4, 6], [0, 0, 0, 0, 10], [4, 4, 0, 0, 2.]])
    Ur, s, Vr, V0 = rank_svd(Q)
    print("Q 的奇異值", s, " rank", len(s), " null space", V0.ravel())
    bank = {"SVD 計算 6 + 最小平方 4": [0, 0, 6, 4, 0], "行空間 5 + 列空間 5": [5, 5, 0, 0, 0],
            "行空間 8 + MLE 2": [8, 0, 0, 0, 2]}
    for k, q in bank.items():
        print("  候選題 %s：‖P_N q‖ = %.2f" % (k, norm(V0.T @ np.array(q, float))))
    Q9 = np.vstack([Q, [8, 0, 0, 0, 2.]])
    G = np.array([[.15, .15, .70, .70, .15], [.15, .15, .15, .15, .75],
                  [.75, .15, .15, .15, .15], [.15, .75, .15, .15, .15]])
    g = np.repeat(np.arange(4), 15)

    def simulate(seed):
        rng = np.random.default_rng(seed)
        M = np.clip(G[g] + .06 * rng.standard_normal((60, 5)), 0, 1)
        eps = .5 * rng.standard_normal((60, 9))
        return M @ Q.T + eps[:, :8], M @ Q9.T + eps

    def nn_acc(E, k=3):
        U, s, _ = svd(E - E.mean(0), full_matrices=False)
        Z = U[:, :k] * s[:k]
        D = norm(Z[:, None] - Z[None], axis=2)
        np.fill_diagonal(D, np.inf)
        return (g[D.argmin(1)] == g).mean()

    E8, E9 = simulate(0)
    for nm, E, K in (("8 題", E8, Q), ("9 題", E9, Q9)):
        _, se, Vt = svd(E - E.mean(0), full_matrices=False)
        C = rank_svd(K)[0]
        print(nm, "失分矩陣奇異值", se[:5], " v1..v3 落在 C(Q) 的比例", [round(norm(C.T @ v)**2, 3) for v in Vt[:3]])
        for c in range(4):
            print("   %s群 平均失分換算成觀念：" % "甲乙丙丁"[c], (pinv(K) @ E[g == c].mean(0)).round(2))
        print("   最近鄰判斷群別正確率 %.0f%%" % (100 * nn_acc(E)))
    acc = np.array([[nn_acc(E) for E in simulate(s)] for s in range(200)])
    print("重複 200 次的平均正確率：8 題 %.0f%%，9 題 %.0f%%" % tuple(100 * acc.mean(0)))

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.75), sharex=True, sharey=True)
    for a, E, K, t in ((ax[0], E8, Q, "(a) 原考卷 8 題"), (ax[1], E9, Q9, "(b) 加入一題補題")):
        P = E @ pinv(K).T
        a.plot([-.12, 1], [-.12, 1], color="#cfcfcf", lw=1, zorder=1)
        for sel, col, mk, sz, lb in ((g < 2, "#a8a8a8", "^", 22, "其他學生"), (g == 2, BLUE, "o", 58, "只不熟行空間"),
                                     (g == 3, ORANGE, "s", 17, "只不熟列空間")):
            a.scatter(P[sel, 0], P[sel, 1], s=sz, c=col, marker=mk, edgecolors="white", linewidths=.5, label=lb, zorder=2)
        a.set(xlabel="估計的「行空間」不熟程度", title=t, xlim=(-.12, 1), ylim=(-.12, 1))
    ax[0].set_ylabel("估計的「列空間」不熟程度")
    ax[0].legend(fontsize=8, loc="upper left", handletextpad=.2)
    fig.tight_layout()
    fig.savefig("figures/exam.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 應用 9（自創）吉他音色
FS, NOTES = 8000, [82.41, 110.0, 146.83, 196.0]            # 取樣率；空弦 E2 A2 D3 G3
RHYTHM1 = [(0, .5), (1, .5), (2, .5), (3, .5)] * 2           # （第幾個音, 秒數）
RHYTHM2 = [(3, .35), (1, .65), (0, .8), (2, .45), (3, .6), (2, .35), (1, .45), (0, .35)]


def pluck(score):
    """加法合成的撥弦聲：各泛音依 sin(0.18 πh)/h 起振，越高頻衰減越快。"""
    y, t0 = np.zeros(int(round(sum(d for _, d in score) * FS))), 0.0
    for n, d in score:
        m, i = int(round(d * FS)), int(round(t0 * FS))
        t, h = np.arange(m) / FS, np.arange(1, int(3900 // NOTES[n]) + 1)
        s = ((np.sin(.18 * np.pi * h) / h)[:, None] * np.exp(-t * (1.5 + .12 * h)[:, None])
             * np.cos(2 * np.pi * NOTES[n] * h[:, None] * t)).sum(0)
        s *= np.clip(np.minimum(t / .004, (d - t) / .01), 0, 1)
        y[i:i + m] += s[:len(y) - i]
        t0 += d
    return y / 2.5


def record(score, gain, treble, seed, snr=40):
    """效果器：tanh 失真（gain）＋ 1 kHz 以上的高音增益（treble, dB），再加白雜訊，回傳 |STFT|。"""
    y = np.tanh(gain * pluck(score))
    F, f = np.fft.rfft(y), np.fft.rfftfreq(len(y), 1 / FS)
    y = np.fft.irfft(F * 10**(treble / 20 / (1 + np.exp(-(f - 1000) / 150))), len(y))
    y = y / np.sqrt((y**2).mean()) + 10**(-snr / 20) * np.random.default_rng(seed).standard_normal(len(y))
    W, hop = 1024, 256
    fr = np.stack([np.hanning(W) * y[i:i + W] for i in range(0, len(y) - W + 1, hop)])
    return np.abs(np.fft.rfft(fr, axis=1)).T


def tone(A, k=4):
    """回傳 column space 基底 U_k，以及正規化後的低秩時頻矩陣。"""
    U, s, Vt = svd(A, full_matrices=False)
    L = (U[:, :k] * s[:k]) @ Vt[:k]
    return U[:, :k], L / norm(L)


def D_col(Ua, Ub):
    return np.sqrt(max(0, 1 - norm(Ua.T @ Ub)**2 / Ua.shape[1]))


def own2_guitar():
    head("應用 9（自創）吉他音色")
    A = record(RHYTHM1, 1, 0, 1)
    print("A", A.shape, " s/s1 =", (lambda s: s[:6] / s[0])(svd(A, compute_uv=False)))
    ref = tone(A)
    for nm, (sc, gn, tr, sd) in {"同音色、同節奏（重錄）": (RHYTHM1, 1, 0, 3), "同音色、不同節奏": (RHYTHM2, 1, 0, 2),
                                 "不同音色、同節奏": (RHYTHM1, 6, 6, 1), "不同音色、不同節奏": (RHYTHM2, 6, 6, 2)}.items():
        o = tone(record(sc, gn, tr, sd))
        print("  %-12s D = %.2f   D_col = %.2f" % (nm, norm(ref[1] - o[1]), D_col(ref[0], o[0])))
    print("  k 取 5 時，同音色、不同節奏的 D_col = %.2f"
          % D_col(tone(A, 5)[0], tone(record(RHYTHM2, 1, 0, 2), 5)[0]))
    grid = [(gn, tr) for gn in (1, 2, 3, 4, 5, 6, 8, 10) for tr in range(-9, 13, 3)]
    cand = {q: tone(record(RHYTHM1, *q, 1)) for q in grid}
    targets = [(gn, tr) for gn in (2, 3, 4, 5, 6, 8) for tr in range(-6, 10, 3)]
    for nm, sc in (("節奏對齊", RHYTHM1), ("節奏不同", RHYTHM2)):
        hit = [0, 0]
        for q in targets:
            U, L = tone(record(sc, *q, 7))
            hit[0] += min(cand, key=lambda c: norm(cand[c][1] - L)) == q
            hit[1] += min(cand, key=lambda c: D_col(cand[c][0], U)) == q
        print("  %s：找回正確參數  D %d/%d，D_col %d/%d（候選 %d 組）"
              % (nm, hit[0], len(targets), hit[1], len(targets), len(grid)))


# ------------------------------------------------------------------ 應用 10（自創）問卷 iid 健檢
def perms(n, B, rng):
    """B 個隨機排列，形狀 (B, n)。"""
    return np.argsort(rng.random((B, n)), axis=1)


def iid_check(X, B=999, rng=None):
    """雙空間 iid 健檢：只做一次 SVD，之後只打亂 U 的列。
    回傳 p 值、各方向的一階自相關 r_k、權重 w_k、V。"""
    rng = rng or np.random.default_rng()
    Z = (X - X.mean(0)) / X.std(0)
    U, s, Vt = svd(Z, full_matrices=False)
    w = s**2 / (s**2).sum()
    lag1 = lambda W: (W[..., :-1, :] * W[..., 1:, :]).sum(-2)
    r = lag1(U)
    T0 = r**2 @ w
    T = lag1(U[perms(len(U), B, rng)])**2 @ w
    return (1 + (T >= T0 - 1e-15).sum()) / (B + 1), r, w, Vt.T


def percolumn_check(X, B=999, rng=None):
    """對照組：每一題各自檢查自相關，再做 Bonferroni 修正。"""
    Z = (X - X.mean(0)) / X.std(0) / np.sqrt(len(X))
    lag1 = lambda W: (W[..., :-1, :] * W[..., 1:, :]).sum(-2)
    t0 = lag1(Z)**2
    T = lag1(Z[perms(len(Z), B, rng)])**2
    p = (1 + (T >= t0 - 1e-15).sum(0)) / (B + 1)
    return min(1, p.min() * X.shape[1])


def survey(rng, n=200, clus=1, rho=0.0, drift=0.0, single=False):
    """6 題問卷，前 3 題共用一個潛在態度。clus=每群人數，rho=同群相似度，
    drift=態度隨時間漂移；single=True 時只有第 6 題有群聚效應。"""
    k = int(np.ceil(n / clus))
    g = np.repeat(rng.standard_normal(k), clus)[:n]
    f = np.sqrt(rho) * g + np.sqrt(1 - rho) * rng.standard_normal(n)
    f = f + drift * np.linspace(-1, 1, n)
    X = rng.standard_normal((n, 6))
    if single:
        X[:, 5] = 0.6 * f + 0.8 * X[:, 5]
        f = rng.standard_normal(n)
    X[:, :3] = 0.6 * f[:, None] + 0.8 * X[:, :3]
    return X


def own3_iid():
    head("應用 10（自創）問卷 iid 健檢")
    rng = np.random.default_rng(3)
    X = survey(rng, clus=5, rho=0.6)
    P = rng.permutation(len(X))
    Z = (X - X.mean(0)) / X.std(0)
    U, s, Vt = svd(Z, full_matrices=False)
    U2, s2, Vt2 = svd(Z[P], full_matrices=False)
    sg = np.sign((Vt * Vt2).sum(1))
    print("打亂列後：|Σ差| %.1e  |V差| %.1e  |U'-PU| %.1e"
          % (norm(s - s2), norm(Vt - sg[:, None] * Vt2), norm(U[P] - U2 * sg)))
    p, r, w, V = iid_check(X, rng=rng)
    print("示範問卷 p = %.3f  r_k =" % p, r, " w_k =", w)
    k = np.argmax(w * r**2)
    print("問題最大的方向 v_%d =" % (k + 1), V[:, k])
    runs, res = 1000, {}
    for name, kw in [("iid", {}), ("群聚抽樣（5 人一群，ρ=0.6）", dict(clus=5, rho=.6)),
                     ("態度漂移（±0.8）", dict(drift=.8)),
                     ("只有第 6 題群聚", dict(clus=5, rho=.6, single=True))]:
        a = b = 0
        for _ in range(runs):
            X = survey(rng, **kw)
            a += iid_check(X, 599, rng)[0] <= .05
            b += percolumn_check(X, 599, rng) <= .05 + 1e-12
        res[name] = (a / runs, b / runs)
        print("%-28s 拒絕率：SVD 版 %.1f%%，逐題+Bonferroni %.1f%%" % (name, 100 * a / runs, 100 * b / runs))
    return res


if __name__ == "__main__":
    mle_and_iid()
    app1_least_squares()
    app2_pca()
    app3_recommender()
    app4_lsa()
    app5_pod()
    app6_tsvd()
    app7_robot()
    own1_exam()
    own2_guitar()
    own3_iid()
