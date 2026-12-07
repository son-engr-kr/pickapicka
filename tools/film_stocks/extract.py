"""Copy the datasheet tables the film stocks are baked from out of a checkout of
spectral_film_lut (MIT, Copyright (c) 2026 Jan Lohse; see NOTICE.md).

    uv run python tools/film_stocks/extract.py <path to spectral_film_lut checkout>

The repo's data files are Python modules. They are read as text and parsed with
`ast`, never imported or run: only literal values are taken. What is copied:
each stock's spectral sensitivities, characteristic curves and spectral
densities, and the Status A and Status M spectral products (ANSI/ISO 5-3,
which the repo reproduces to three decimals). The grain tables are not copied:
for the photo negatives they are motion-picture data, not the stocks' own.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"

# file in the checkout -> what the bake calls it
FILMS = {
    "negative_film/kodak_portra_160.py": "kodak_portra_160",
    "negative_film/kodak_portra_400.py": "kodak_portra_400",
    "negative_film/kodak_portra_800.py": "kodak_portra_800",
    "negative_film/kodak_gold_200.py": "kodak_gold_200",
    "negative_film/kodak_ektar_100.py": "kodak_ektar_100",
    "print_film/kodak_endura_premier.py": "kodak_endura_premier",
}
FIELDS = ("name", "density_measure", "iso", "exposure_base", "log_sensitivity",
          "sensiometric_curve", "spectral_density", "d_ref_sd", "d_min_sd")


def _film_call(tree: ast.Module) -> ast.Call:
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "FilmData"]
    assert len(calls) == 1, f"expected one FilmData(...), found {len(calls)}"
    return calls[0]


def _curves(value: object) -> object:
    """Dict keys become strings in JSON; keep them as [x, y] pairs instead."""
    if isinstance(value, dict):
        return [[float(k), float(v)] for k, v in value.items()]
    if isinstance(value, list):
        return [_curves(v) for v in value]
    return value


def _literal(node: ast.expr, tables: dict[str, ast.expr]) -> object:
    """A literal, or `table[key]` where `table` is a module-level literal (how
    Portra 800 keeps its box-speed and push-processed curves)."""
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id in tables):
        return ast.literal_eval(tables[node.value.id])[ast.literal_eval(node.slice)]
    return ast.literal_eval(node)


def extract_film(path: Path) -> dict:
    tree = ast.parse(path.read_text())
    tables = {n.targets[0].id: n.value for n in tree.body
              if isinstance(n, ast.Assign) and len(n.targets) == 1
              and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Dict)}
    call = _film_call(tree)
    out = {}
    for kw in call.keywords:
        if kw.arg in FIELDS:
            out[kw.arg] = _curves(_literal(kw.value, tables))
    assert "sensiometric_curve" in out and "log_sensitivity" in out, path
    return out


def extract_status(path: Path) -> dict:
    tree = ast.parse(path.read_text())
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", None) in ("STATUS_A", "STATUS_M")
                and isinstance(node.value, ast.List)):
            out[node.targets[0].id] = _curves(ast.literal_eval(node.value))
    assert set(out) == {"STATUS_A", "STATUS_M"}, sorted(out)
    return out


def main(checkout: Path) -> None:
    data = checkout / "src" / "spectral_film_lut" / "data"
    assert data.is_dir(), f"not a spectral_film_lut checkout: {checkout}"
    OUT.mkdir(exist_ok=True)
    for rel, name in FILMS.items():
        film = extract_film(data / rel)
        (OUT / f"{name}.json").write_text(json.dumps(film, indent=1) + "\n")
        print(name, sorted(film))
    status = extract_status(checkout / "src" / "spectral_film_lut" / "core" / "densiometry.py")
    (OUT / "status_density.json").write_text(json.dumps(status, indent=1) + "\n")
    print("status_density", sorted(status))


if __name__ == "__main__":
    assert len(sys.argv) == 2, __doc__
    main(Path(sys.argv[1]))
