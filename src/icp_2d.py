"""
Functions for basic 2D ICP copied from icp-2d-tutorial.ipynb.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation, rc
from math import sin, cos, atan2, pi
from IPython.display import display, Math, Latex, Markdown, HTML

def plot_data(data_1, data_2, label_1, label_2, markersize_1=8, markersize_2=8):
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    ax.axis('equal')
    if data_1 is not None:
        x_p, y_p = data_1
        ax.plot(x_p, y_p, color='red', markersize=markersize_1, marker='o', linestyle=":", label=label_1)
    if data_2 is not None:
        x_q, y_q = data_2
        ax.plot(x_q, y_q, color='#336699', markersize=markersize_2, marker='o', linestyle=":", label=label_2)
    ax.legend()
    return ax

def plot_values(values, label):
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(111)
    ax.plot(values, label=label)
    ax.legend()
    ax.grid(True)
    plt.show()

def animate_results(correspondences, P_values, Q, corresp_values, xlim, ylim):
    """A function used to animate the iterative processes we use."""
    fig = plt.figure(figsize=(10, 6))
    anim_ax = fig.add_subplot(111)
    anim_ax.set(xlim=xlim, ylim=ylim)
    anim_ax.set_aspect('equal')
    plt.close()
    x_q, y_q = Q
    # draw initial correspondeces
    corresp_lines = []
    for i, j in correspondences:
        corresp_lines.append(anim_ax.plot([], [], 'grey')[0])
    # Prepare Q data.
    Q_line, = anim_ax.plot(x_q, y_q, 'o', color='#336699')
    # prepare empty line for moved data
    P_line, = anim_ax.plot([], [], 'o', color='red')

    def animate(i):
        P_inc = P_values[i]
        x_p, y_p = P_inc
        P_line.set_data(x_p, y_p)
        draw_inc_corresp(P_inc, Q, corresp_values[i])
        return (P_line,)

    def draw_inc_corresp(points_from, points_to, correspondences):
        for corr_idx, (i, j) in enumerate(correspondences):
            x = [points_from[0, i], points_to[0, j]]
            y = [points_from[1, i], points_to[1, j]]
            corresp_lines[corr_idx].set_data(x, y)

    anim = animation.FuncAnimation(fig, animate,
                                   frames=len(P_values),
                                   interval=500,
                                   blit=True)
    return HTML(anim.to_jshtml())

def get_correspondences(P, Q):
    """For each point in P find closest one in Q."""
    p_size = P.shape[1]
    q_size = Q.shape[1]
    ids = []
    dists = []
    for i in range(p_size):
        p_point = P[:, i]
        min_dist = sys.maxsize
        chosen_idx = -1
        for j in range(q_size):
            q_point = Q[:, j]
            dist = np.linalg.norm(q_point - p_point)
            if dist < min_dist:
                min_dist = dist
                chosen_idx = j
        ids.append(chosen_idx)
        dists.append(min_dist)

    return dists, ids

def draw_correspondeces(P, Q, correspondences, ax):
    label_added = False
    for i, j in correspondences:
        x = [P[0, i], Q[0, j]]
        y = [P[1, i], Q[1, j]]
        if not label_added:
            ax.plot(x, y, color='grey', label='correpondences')
            label_added = True
        else:
            ax.plot(x, y, color='grey')
    ax.legend()

def center_data(data, exclude_indices=[]):
    reduced_data = np.delete(data, exclude_indices, axis=1)
    center = np.array([reduced_data.mean(axis=1)]).T
    return center, data - center

# TODO: make this a function lol
# dists, ids = get_correspondences(P_centered, Q_centered)
# ax = plot_data(P_centered, Q_centered,
#                label_1='P centered', label_2='Q centered')
# correspondences = [(i, j) for i, j in zip(range(P.shape[1]), ids)]
# draw_correspondeces(P_centered, Q_centered, correspondences, ax)

def compute_cross_covariance(P, Q, correspondences):
    # H = sum_{(i,j) in C} p_i q_j^T  (P and Q are already centered)
    H = np.zeros((2, 2))
    for i, j in correspondences:
        H += np.outer(P[:, i], Q[:, j])
    return H

def get_transform_from_cov(H, center_of_P, center_of_Q):
    # NB: Numpy returns H = U * diag(s) * V', not U * diag(s) * V.
    U, S, Vt = np.linalg.svd(H)
    V = Vt.T
    R = V.dot(U.T)
    # guard against a reflection (det = -1): flip the last singular direction
    if np.linalg.det(R) < 0:
        V[:, -1] *= -1
        R = V.dot(U.T)
    t = center_of_Q - R.dot(center_of_P)
    return R, t

def icp(P, Q, iterations=10):
    """Perform ICP using SVD."""
    center_of_Q, Q_centered = center_data(Q)
    inl_errs = []
    P_values = [P.copy()]
    P_copy = P.copy()
    corresp_values = []

    for i in range(iterations):
        # 1. center P with its current mean
        center_of_P, P_centered = center_data(P_copy)

        # 2. closest point in Q for every point in P
        dists, ids = get_correspondences(P_centered, Q_centered)
        correspondences = [(i, j) for i, j in zip(range(P_centered.shape[1]), ids)]
        corresp_values.append(correspondences)
        inl_errs.append(np.mean(dists))

        # 3. cross-covariance of the corresponding points
        H = compute_cross_covariance(P_centered, Q_centered, correspondences)

        # 4. rotation + translation from SVD
        R, t = get_transform_from_cov(H, center_of_P, center_of_Q)

        # 5. apply to P
        P_copy = R.dot(P_copy) + t
        P_values.append(P_copy)

    corresp_values.append(corresp_values[-1])

    return P_values, inl_errs, corresp_values