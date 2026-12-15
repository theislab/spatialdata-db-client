"""Plots of docs/intro/data-overview.md, from one pinned catalog release. Run: python docs/scripts/data_overview_plots.py"""

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sddb import Catalog

RELEASE = "2026-12-10"
OUT = Path(__file__).parents[1] / "_static" / "data-overview"
MM = 1 / 25.4
BLUE = "#0072B2"
KINDS = ["Images", "Labels", "Points", "Shapes", "Tables"]
THEMES = {"light": ("#333333", "#BBBBBB"), "dark": ("#DDDDDD", "#777777")}


def rows(s: pd.Series, n: int, other: str) -> pd.Series:
    """The ``n`` largest values and one row with the sum of the rest."""
    s = s.sort_values(ascending=False)
    return pd.concat([s.iloc[:n], pd.Series({other: s.iloc[n:].sum()})])


def bars(ax, s: pd.Series, title: str, fmt: str, grey: tuple[str, ...] = (), color: str = BLUE, muted: str = "#BBBBBB"):
    ax.barh(range(len(s)), s.to_numpy(), color=[muted if k in grey else color for k in s.index], height=0.7)
    ax.set_yticks(range(len(s)), s.index)
    ax.set_ylim(len(s) - 0.4, -0.6)
    ax.set_xlabel(title)
    for i, v in enumerate(s):
        ax.annotate(format(v, fmt), (v, i), xytext=(2, 0), textcoords="offset points", va="center", fontsize=6)
    ax.set_xlim(0, s.max() * 1.16)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.tick_params(axis="y", length=0)


def elements(m: pd.DataFrame, tech: pd.Series, names: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Share of datasets (%) per technology and element, and the number of datasets that list their elements."""
    has = m.sdata_repr.notna()
    group = tech.where(tech.isin(names), "10 others")[has]
    table = pd.DataFrame({k: m.sdata_repr[has].str.contains(f"── {k}\n", regex=False).astype(float) for k in KINDS})
    return (table.groupby(group).mean() * 100).loc[names], group.value_counts()


def main() -> None:
    m = Catalog(version=RELEASE).query(validation=None).members
    short = {
        "Visium Spatial Gene Expression": "Visium",
        "Vizgen MERSCOPE": "MERSCOPE",
        "10x Xenium": "Xenium",
        "spatial transcriptomics": "Spatial Transcriptomics",
        "Imaging Mass Cytometry": "Imaging mass cytometry",
    }
    short["PhenoCycler-Fusion"] = "PhenoCycler"
    tech = m.assay.astype(str).replace(short)
    n = rows(tech.value_counts(), 13, "10 others")
    tb = (m.groupby(tech).size_bytes.sum() / 1e12).astype(float)
    tb = pd.Series({k: tb[k] if k in tb else tb.drop([i for i in n.index if i in tb]).sum() for k in n.index})
    assert (
        n.sum() == len(m)
        and abs(tb.sum() - m.size_bytes.sum() / 1e12) < 1e-6
        and tech.nunique() == m.technology.nunique() == 23
    )
    organ = (
        m.tissue_organ.astype(object)
        .where(m.tissue_organ.notna(), "not in the catalog")
        .astype(str)
        .replace({"skin of body": "skin"})
        .value_counts()
    )
    known = rows(organ.drop("not in the catalog"), 11, "other organs")
    known["not in the catalog"] = organ["not in the catalog"]
    assert known.sum() == len(m)
    year = pd.to_datetime(m.publication_date, errors="coerce").dt.year
    group = year.map(lambda y: "unknown" if pd.isna(y) else "to 2021" if y <= 2021 else f"{y:.0f}")
    per = (m.groupby(group).size_bytes.sum() / 1e12).astype(float)
    per = per[["to 2021", "2022", "2023", "2024", "2025", "2026", "unknown"]].rename(
        {"2026": "2026, to Dec", "unknown": "no date"}
    )
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "svg.fonttype": "path",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "xtick.labelsize": 6,
            "xtick.major.size": 2.5,
            "savefig.transparent": True,
        }
    )
    for theme, (text, muted) in THEMES.items():
        plt.rcParams.update(
            dict.fromkeys(("text.color", "axes.labelcolor", "axes.edgecolor", "xtick.color", "ytick.color"), text)
        )
        blue = BLUE if theme == "light" else "#56B4E9"
        fig, (a, b) = plt.subplots(1, 2, figsize=(160 * MM, 68 * MM), sharey=True, layout="constrained")
        bars(a, n, "Number of datasets", ",.0f", ("10 others",), blue, muted)
        bars(b, tb, "Size (TB)", ".2f", ("10 others",), blue, muted)
        fig.savefig(OUT / f"technologies-{theme}.svg")
        fig, (a, b) = plt.subplots(1, 2, figsize=(160 * MM, 62 * MM), layout="constrained")
        bars(a, known, "Number of datasets", ",.0f", ("other organs", "not in the catalog"), blue, muted)
        b.bar(range(len(per)), per.to_numpy(), color=[muted if k == "no date" else blue for k in per.index], width=0.7)
        b.set_xticks(range(len(per)), [k.replace(", ", ",\n") for k in per.index])
        b.set_ylabel("Size (TB)")
        b.set_xlabel("Year in which the source made the data public")
        for i, v in enumerate(per):
            b.annotate(f"{v:.2f}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6)
        fig.savefig(OUT / f"organs-growth-{theme}.svg")
        share, total = elements(m, tech, list(n.index))
        fig, ax = plt.subplots(figsize=(120 * MM, 78 * MM), layout="constrained")
        ax.imshow(share, cmap="Blues", vmin=0, vmax=130, aspect="auto")
        for i, j in product(range(share.shape[0]), range(share.shape[1])):
            v = share.iloc[i, j]
            label = "<1" if 0 < v < 1 else ">99" if 99 < v < 100 else f"{v:.0f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=6, color="white" if v > 75 else "#333333")
        ax.set_xticks(range(5), KINDS)
        ax.set_yticks(range(len(share)), [f"{t} ({total[t]:,})" for t in share.index])
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Datasets that contain the element (%)")
        fig.savefig(OUT / f"elements-{theme}.svg")
        plt.close("all")
    print(n.to_dict(), tb.round(2).to_dict(), known.to_dict(), per.round(2).to_dict())


if __name__ == "__main__":
    main()
