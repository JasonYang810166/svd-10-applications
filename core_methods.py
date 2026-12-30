# -*- coding: utf-8 -*-
"""
三個自行構想應用的核心函式（報告第 5 節）
執行：python core_methods.py，會用報告中的例子各示範一次。
"""
import numpy as np
from numpy.linalg import svd, pinv, norm


def diagnose(E, Q, bank, k=3, tol=1e-10):
    """考試診斷：學生知識弱點與考卷盲點。

    E：學生 × 題目的失分；Q：題目 × 觀念的配分；bank：候選補題（每列一題）。
    回傳 (學生特徵 Z, 各觀念不熟程度 M, 盲點方向, 各候選題補到盲點的長度)。
    """
    U, s, _ = svd(E - E.mean(0), full_matrices=False)
    Z = U[:, :k] * s[:k]                       # 學生特徵，用來分群
    M = E @ pinv(Q).T                          # 各觀念的不熟程度
    _, q, Wt = svd(Q)
    blind = Wt[(q > tol * q[0]).sum():].T      # 盲點：Q 的 null space
    return Z, M, blind, norm(bank @ blind, axis=1)


def tone_distance(A, B, k):
    """吉他音色距離：只比較 column space（A、B：頻率 × 時間的 STFT 振幅），介於 0 與 1 之間。"""
    Ua = svd(A, full_matrices=False)[0][:, :k]
    Ub = svd(B, full_matrices=False)[0][:, :k]
    return np.sqrt(max(0, 1 - norm(Ua.T @ Ub)**2 / k))


def iid_check(X, B=999, rng=None):
    """問卷 iid 健檢：X 依填答順序排列。只做一次 SVD，之後只打亂 U 的列。

    回傳 (p 值, 各方向相鄰兩人的相關 r, 權重 w, 右奇異向量 V)。
    """
    rng = rng or np.random.default_rng()
    Z = (X - X.mean(0)) / X.std(0)
    U, s, Vt = svd(Z, full_matrices=False)
    w = s**2 / (s**2).sum()
    lag1 = lambda W: (W[:-1] * W[1:]).sum(0)
    r = lag1(U)
    T0 = w @ r**2
    T = np.array([w @ lag1(rng.permutation(U))**2 for _ in range(B)])
    return (1 + (T >= T0).sum()) / (B + 1), r, w, Vt.T


if __name__ == "__main__":
    from experiments import record, survey, RHYTHM1, RHYTHM2
    np.set_printoptions(precision=2, suppress=True)

    print("== 考試診斷 ==")
    # 觀念依序為：行空間、列空間、SVD 計算、最小平方、MLE；每題 10 分
    Q = np.array([[5, 5, 0, 0, 0], [3, 3, 4, 0, 0], [0, 0, 10, 0, 0], [0, 0, 4, 6, 0],
                  [2, 2, 0, 6, 0], [0, 0, 0, 4, 6], [0, 0, 0, 0, 10], [4, 4, 0, 0, 2.]])
    bank = np.array([[0, 0, 6, 4, 0], [5, 5, 0, 0, 0], [8, 0, 0, 0, 2.]])
    M_true = np.array([[.75, .15, .15, .15, .15],      # 只不熟行空間
                       [.15, .75, .15, .15, .15]])     # 只不熟列空間
    _, M, blind, gain = diagnose(M_true @ Q.T, Q, bank, k=1)
    print("兩位學生的估計（前兩個觀念分不出來）：\n", M)
    print("盲點方向：", blind.ravel(), "  三個候選題補到的長度：", gain)

    print("== 吉他音色 ==")
    clean = record(RHYTHM1, gain=1, treble=0, seed=1)
    print("同音色、不同節奏：%.2f" % tone_distance(clean, record(RHYTHM2, 1, 0, 2), k=4))
    print("不同音色、同節奏：%.2f" % tone_distance(clean, record(RHYTHM1, 6, 6, 1), k=4))

    print("== 問卷 iid 健檢 ==")
    rng = np.random.default_rng(3)
    print("5 人一群朋友連續填答：p = %.3f" % iid_check(survey(rng, clus=5, rho=.6), rng=rng)[0])
    print("真正的 iid：         p = %.3f" % iid_check(survey(rng), rng=rng)[0])
