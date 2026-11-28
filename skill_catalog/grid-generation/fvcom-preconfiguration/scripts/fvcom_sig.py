from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


SIGMA_TYPES = {"UNIFORM", "GEOMETRIC", "TANH", "GENERALIZED", "USER"}


def parse_float_list(value: str | None) -> list[float]:
    if value is None or value.strip() == "":
        return []
    return [float(item) for item in value.replace(",", " ").split()]


def native_real(value: float) -> str:
    """SCAN_FILE's GET_VALUE recognizes real data by a literal decimal point."""
    if not math.isfinite(value):
        raise ValueError("FVCOM sigma real values must be finite")
    mantissa, separator, exponent = repr(float(value)).partition("e")
    if "." not in mantissa:
        mantissa += ".0"
    return mantissa + separator + exponent


def sigma_text(
    levels: int,
    sigma_type: str,
    sigma_power: float = 1.0,
    du: float | None = None,
    dl: float | None = None,
    min_constant_depth: float = 5.9,
    ku: int = 0,
    kl: int = 0,
    zku: list[float] | None = None,
    zkl: list[float] | None = None,
) -> str:
    if levels < 2:
        raise ValueError("NUMBER OF SIGMA LEVELS must be at least 2")
    kind = sigma_type.upper()
    if kind not in SIGMA_TYPES:
        raise ValueError(f"Unsupported sigma type {sigma_type!r}; choose from {sorted(SIGMA_TYPES)}")

    lines = [
        f"NUMBER OF SIGMA LEVELS = {levels}",
        f"SIGMA COORDINATE TYPE = {kind}",
    ]

    if kind == "GEOMETRIC":
        lines.append(f"SIGMA POWER = {native_real(sigma_power)}")
    elif kind == "TANH":
        du = 1.0 if du is None else du
        dl = 1.0 if dl is None else dl
        lines.extend([f"DU = {native_real(du)}", f"DL = {native_real(dl)}"])
    elif kind == "GENERALIZED":
        zku = zku or []
        zkl = zkl or []
        if ku < 0 or kl < 0:
            raise ValueError("KU and KL must be non-negative")
        if any(n == 1 or n > 150 for n in (ku,kl)):
            raise ValueError("The native SCAN_FILE FVEC reader accepts 2–150 fixed layers per cap or zero")
        if len(zku) != ku:
            raise ValueError("ZKU length must equal KU")
        if len(zkl) != kl:
            raise ValueError("ZKL length must equal KL")
        du = sum(zku) if du is None else du
        dl = sum(zkl) if dl is None else dl
        if (ku + kl >= levels - 1 or not math.isfinite(min_constant_depth)
                or min_constant_depth <= du + dl):
            raise ValueError("GENERALIZED requires positive middle thickness at its transition depth")
        if any(not math.isfinite(v) or v <= 0 for v in [*zku, *zkl]):
            raise ValueError("GENERALIZED fixed layer thicknesses must be positive and finite")
        if not (math.isclose(sum(zku), du) and math.isclose(sum(zkl), dl)):
            raise ValueError("GENERALIZED DU and DL must equal their respective layer thickness sums")
        lines.extend(
            [
                f"DU = {native_real(du)}",
                f"DL = {native_real(dl)}",
                f"MIN CONSTANT DEPTH = {native_real(min_constant_depth)}",
                f"KU = {ku}",
                f"KL = {kl}",
            ]
        )
        if ku:
            lines.append("ZKU = " + " ".join(native_real(value) for value in zku))
        if kl:
            lines.append("ZKL = " + " ".join(native_real(value) for value in zkl))
        if any(len(line) > 400 for line in lines):
            raise ValueError("GENERALIZED sigma header exceeds native SCAN_FILE physical record width (400)")
    elif kind == "USER":
        lines.append("! USER sigma requires sigma_level_user.inp in INPUT_DIR.")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write an FVCOM sigma-coordinate configuration file.")
    parser.add_argument("--out", required=True, help="Output _sig.dat file")
    parser.add_argument("--levels", type=int, default=10, help="NUMBER OF SIGMA LEVELS")
    parser.add_argument("--type", default="UNIFORM", choices=sorted(SIGMA_TYPES), help="Sigma coordinate type")
    parser.add_argument("--sigma-power", type=float, default=1.0)
    parser.add_argument("--du", type=float)
    parser.add_argument("--dl", type=float)
    parser.add_argument("--min-constant-depth", type=float, default=5.9)
    parser.add_argument("--ku", type=int, default=0)
    parser.add_argument("--kl", type=int, default=0)
    parser.add_argument("--zku", default=None, help="Comma or space separated ZKU values")
    parser.add_argument("--zkl", default=None, help="Comma or space separated ZKL values")
    parser.add_argument("--manifest", default=None, help="Optional JSON manifest path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    text = sigma_text(
        levels=args.levels,
        sigma_type=args.type,
        sigma_power=args.sigma_power,
        du=args.du,
        dl=args.dl,
        min_constant_depth=args.min_constant_depth,
        ku=args.ku,
        kl=args.kl,
        zku=parse_float_list(args.zku),
        zkl=parse_float_list(args.zkl),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="ascii", newline="\n")

    manifest = {
        "sig_file": str(out),
        "levels": args.levels,
        "sigma_type": args.type.upper(),
        "notes": "FVCOM counts NUMBER OF SIGMA LEVELS as KB; the simulation workflow defaults to 10 uniform levels.",
    }
    if args.manifest:
        Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
