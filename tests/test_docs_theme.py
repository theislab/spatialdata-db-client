import ast
import re
from pathlib import Path

DOCS = Path(__file__).parent.parent / "docs"
CSS = DOCS / "_static" / "css" / "sddb.css"


def _conf() -> dict[str, object]:
    """The literal top-level assignments of docs/conf.py (without running it, which needs the catalog)."""
    values = {}
    for node in ast.parse((DOCS / "conf.py").read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:  # literals, plus names imported from docs/_ext (stubbed)
                expr = compile(ast.Expression(node.value), "conf.py", "eval")
                values[node.targets[0].id] = eval(expr, {"__builtins__": {}, "SITE_URL": "https://site"})
            except Exception:
                values[node.targets[0].id] = None
    return values


def _luminance(hex_color: str) -> float:
    rgb = [int(hex_color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_scverse_theme_with_site_accent():
    conf = _conf()
    assert conf["extensions"][0] == "scverse_doc"
    assert "html_theme" not in conf  # set, it would replace the scverse theme
    assert conf["html_theme_options"]["accent"] == "#4fc3ea"
    assert "scverse-ecosystem" not in conf["html_theme_options"]["article_header_end"]  # not a scverse package (yet)
    assert "scverse-footer" not in conf["html_theme_options"]["footer_start"]


def _tokens(selector: str) -> dict[str, str]:
    body = re.search(re.escape(selector) + r" \{(.*?)\}", CSS.read_text(), re.S).group(1)
    return dict(re.findall(r"--sddb-([\w-]+): (#[0-9a-f]{6});", body))


def test_site_tokens_in_both_modes():
    dark, light = _tokens("html"), {**_tokens("html"), **_tokens('html[data-theme="light"]')}
    assert dark["cyan"] == "#4fc3ea"  # the site's global.css
    assert light["cyan"] == "#1484c0"
    for mode in (dark, light):
        assert _contrast(mode["fg"], mode["bg"]) >= 7
        assert _contrast(mode["muted"], mode["bg"]) >= 4.5
        assert _contrast(mode["cyan"], mode["bg"]) >= 3  # link hover and accents


def test_site_header_and_footer():
    conf = _conf()
    options = conf["html_theme_options"]
    assert options["navbar_start"] == ["sddb-brand"]
    assert options["navbar_end"] == ["sddb-site-links", "sddb-theme-toggle"]
    assert options["footer_start"] == ["sddb-footer"]
    assert conf["html_context"]["default_mode"] == "dark"  # the site is dark unless the reader picks light
    for name in (*options["navbar_start"], *options["navbar_end"], *options["footer_start"]):
        assert (DOCS / "_templates" / f"{name}.html").exists(), name


def test_no_scverse_or_numfocus_links():
    conf = _conf()
    configured = repr({k: conf.get(k) for k in ("html_theme_options", "html_context", "source_repository")})
    for host in ("scverse.org", "numfocus"):
        assert host not in configured.lower(), host
    assert conf["html_theme_options"]["announcement"] == ""  # the theme's default is a scverse.org page


def test_hook_drops_the_theme_discourse_link():
    tree = ast.parse((DOCS / "conf.py").read_text())
    hook = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_drop_scverse_links")
    namespace: dict[str, object] = {}
    exec(compile(ast.Module([hook], []), "conf.py", "exec"), namespace)
    options = {"icon_links": [{"url": "https://site"}, {"url": "https://discourse.scverse.org/"}]}
    app = type("App", (), {"config": type("Config", (), {"html_theme_options": options})})
    namespace["_drop_scverse_links"](app)
    assert options["icon_links"] == [{"url": "https://site"}]
