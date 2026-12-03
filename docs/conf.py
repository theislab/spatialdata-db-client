import logging
import sys
from importlib.metadata import version as _version
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent / "_ext"))
from catalog_stats import SITE_URL, fill_code_examples, load_stats, warn_if_unavailable, with_defaults
from cli_docs import cli_markdown
from scverse_doc.config import DEFAULTS
from scverse_doc.registry import intersphinx


(Path(__file__).parent / "reference" / "_cli.md").write_text(cli_markdown())

project = "SpatialData-DB"
author = "Theis Lab"
copyright = "2026, Theis Lab"
release = _version("spatialdata-db")

extensions = ["scverse_doc"]
source_repository = "https://github.com/theislab/spatialdata-db-client"
exclude_patterns = [
    *DEFAULTS.exclude_patterns,
    "design",
    "superpowers",
    "**/.pixi",
    "reference/_catalog_dictionary.md",
    "reference/_cli.md",
    "primers/*/STORY_DRAFT.md",  # the page text and its sources, read by export_hero.py, not a docs page
]
smartquotes = False  # keep straight quotes, and `--flag` in the CLI reference instead of an en dash

copybutton_prompt_text = "$ "
suppress_warnings = ["sddb.catalog"]
myst_enable_extensions = [
    *DEFAULTS.myst_enable_extensions,
    "substitution",
    "attrs_inline",
]  # attrs_inline: [word]{.sddb-accent}
nb_execution_mode = "off"  # notebooks are executed on the HPC by docs/execute_notebooks.sh, never at build time
myst_substitutions = with_defaults(load_stats())


def _drop_scverse_links(app):
    """Remove the scverse Discourse icon that the scverse theme appends to ``icon_links``."""
    options = app.config.html_theme_options
    options["icon_links"] = [link for link in options.get("icon_links", []) if "scverse.org" not in link["url"]]


_UNREACHABLE: set[str] = set()  # intersphinx_mapping keys whose inventory couldn't be fetched in this build


class _InventoryUnreachableIsInfo(logging.Filter):
    """Log "failed to reach any of the inventories" as info, so a slow intersphinx host can't fail ``sphinx-build -W``.

    The warning has no type, so ``suppress_warnings`` can't select it. The packages it names go to ``_UNREACHABLE``.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno == logging.WARNING and str(record.msg).startswith("failed to reach any of the inventories"):
            record.levelno, record.levelname = logging.INFO, "INFO"
            text = record.getMessage()
            _UNREACHABLE.update(k for k, v in intersphinx_mapping.items() if v[0].rstrip("/") in text)
        return True


def _plain_if_unreachable(app, env, node, contnode):
    """Leave a link into a package whose inventory was unreachable as plain text, instead of a nitpick warning."""
    top = node.get("reftarget", "").split(".")[0]
    if top in _UNREACHABLE or ("python" in _UNREACHABLE and top in sys.stdlib_module_names):
        return contnode
    return None


def setup(app):
    """Emit the deferred catalog warning once ``suppress_warnings`` is active."""
    app.connect("config-inited", warn_if_unavailable)
    app.connect("source-read", fill_code_examples)
    app.connect("builder-inited", _drop_scverse_links, priority=900)  # after the theme appends it (500)
    logging.getLogger("sphinx.sphinx.ext.intersphinx").addFilter(_InventoryUnreachableIsInfo())
    app.connect("missing-reference", _plain_if_unreachable, priority=900)  # after intersphinx has tried


intersphinx_mapping = intersphinx()
ogp_social_cards = {"enable": False}  # needs matplotlib, and the pages have no card artwork
# Link previews (Slack, X): the site's PNG social card, since previews don't render the SVG logo, and descriptions
# sized for previews. twitter:card isn't emitted by sphinxext-opengraph, so it goes in as a custom tag.
ogp_site_url = "https://spatialdata-db.readthedocs.io/en/latest/"
ogp_image = f"{SITE_URL}/og.png"  # the site's card; on www once SITE_URL moves there
ogp_image_alt = "The SpatialData-DB logo and name"
ogp_description_length = 150
ogp_custom_meta_tags = ['<meta name="twitter:card" content="summary_large_image" />']
xref_overrides = {"pandas.core.series.Series": "pandas.Series"}
nitpick_ignore = [
    # Internal classes that appear in signatures but are not exported from `sddb`.
    ("py:class", "sddb.dataset.Source"),
    ("py:class", "sddb.manifest.ManifestEntry"),
    ("py:class", "sddb.objectmeta.ObjectMeta"),
    ("py:class", "sddb.genes.GeneIndex"),
    ("py:class", "sddb.features.FeatureIndex"),
    # The docstrings of `count` and `index`, inherited from `collections.abc.Sequence`, read as return types.
    ("py:class", "integer -- return number of occurrences of value"),
    ("py:class", "integer -- return first index of value."),
    ("py:class", "integer -- return first index of"),
    # Internal names in the signatures of the loader API (sddb.loader, sddb.contract).
    ("py:class", "sddb.loader._adapters._Adapter"),
    ("py:class", "sddb.loader._item._Source"),
    # xarray and zarr classes under their defining module path, as dataclass field types resolve them.
    ("py:class", "xarray.core.dataarray.DataArray"),
    ("py:class", "zarr.core.group.Group"),
    # squidpy's stain reference, a type hint only; squidpy's experimental API is not in its intersphinx inventory.
    ("py:class", "StainFit"),
    # pydantic field constraints in the contract models' signatures.
    ("py:class", "annotated_types.Ge"),
    ("py:class", "annotated_types.Gt"),
    ("py:class", "annotated_types.Le"),
    ("py:class", "pydantic.types.Strict"),
]
nitpick_ignore_regex = [
    # spatialbatch, the loader the collections are written for, publishes no API docs to link to.
    (r"py:.*", r"spatialbatch(\..*)?"),
]

html_logo = (
    "_static/logo.svg"  # the fallback for og:image (ogp_image above); the header uses _templates/sddb-brand.html
)
html_favicon = "_static/logo.svg"
html_static_path = ["_static"]
html_css_files = ["css/sddb.css"]
templates_path = ["_templates"]
# The docs wear the website's chrome: its header (brand, links, theme button), footer and dark-first colours.
html_context = {"default_mode": "dark", "site_url": SITE_URL}
html_sidebars = {"**": ["search-button-field", "scverse-sidebar-nav"]}  # the brand moves from the sidebar to the header
html_theme_options = {
    "accent": "#4fc3ea",  # replaced by the site's cyan token in sddb.css, which also has the light-mode shade
    "navbar_start": ["sddb-brand"],
    "navbar_end": ["sddb-site-links", "sddb-theme-toggle"],
    "navbar_persistent": [],
    "icon_links": [],
    # Not a scverse package (yet): no scverse menu, announcement or Discourse link.
    "article_header_end": ["toggle-secondary-sidebar"],
    "announcement": "",
    "footer_start": ["sddb-footer"],
}
