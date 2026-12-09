"""Plot 2D puzzles before and after applying transforms."""

import matplotlib.pyplot as plt

from ..point_geometry.point_transformer import apply_transform


def plot_puzzle(fragments, transforms, title=None, after_label="Reduced (ground truth)"):
    """Draw the fractured fragments next to the fragments after the transforms.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    transforms : dict of str to numpy.ndarray
        Fragment id to transform applied for the right panel, shape
        ``(3, 3)``, e.g. the ground-truth plan or an ICP result.
    title : str, optional
        Figure title.
    after_label : str, optional
        Title of the right panel.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharex=True, sharey=True)
    for ax, label, moved in zip(axes, ["Fractured", after_label], [False, True]):
        for i, (k, outline) in enumerate(fragments.items()):
            points = apply_transform(transforms[k], outline) if moved else outline
            ax.fill(*points.T, color=f"C{i}", alpha=0.6, edgecolor="k", linewidth=0.8)
            ax.text(*points.mean(axis=0), k, ha="center", va="center", fontsize=12, weight="bold")
        ax.set_title(label)
        ax.set_aspect("equal")
        ax.set_xlabel("mm")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
