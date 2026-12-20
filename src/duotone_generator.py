"""Duotonics: pure duotone processing with GUI and CLI shells."""

from __future__ import annotations

# Plain string literal so setuptools reads the version without importing this
# module, whose OpenCV and NumPy dependencies are absent from the build env.
__version__ = "1.2.1"

import argparse
import contextlib
import csv
import hashlib
import os
import random
import re
import shutil
import stat
import struct
import tempfile
import warnings
from collections.abc import Iterable, Iterator, Sequence
from typing import BinaryIO

import cv2
import numpy as np

DEFAULT_VARIATION_COUNT = 100

# Extensions accepted by convert_to_duotone. Anything else is rejected before
# loading, so failures are reported against the advertised formats.
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# Longest permitted image side in pixels. Images whose total pixel count
# exceeds MAX_IMAGE_DIMENSION ** 2 are rejected from the file header before
# any decode, so accidental gigapixel inputs cannot exhaust memory.
MAX_IMAGE_DIMENSION = 15000

# Blend spaces accepted by convert_to_duotone and create_duotone_image.
# 'srgb' preserves the pre-Duotonics implementation behavior exactly;
# 'linear' and 'oklab' blend over a relative-luminance key instead of the
# legacy luma key.
SPACES = ("srgb", "linear", "oklab")

# Tone curves accepted by convert_to_duotone and create_duotone_image.
# Each is a closed, named family with fixed parameters, so the curve name
# alone serializes and reproduces a setting. 'linear' is the identity and
# preserves byte-identical legacy output; the others remap the normalized
# tonal key while keeping exact endpoints (0 -> 0, 1 -> 1).
CURVES = ("linear", "gamma", "sigmoid", "spline")

# Fixed parameters of the closed curve families above.
_GAMMA_CURVE_EXPONENT = 2.2  # classic display gamma (Poynton, 2003)
_SIGMOID_CURVE_STEEPNESS = 12.0  # logistic slope around the 0.5 midpoint

# Number of anchor colors accepted per color specification: two (duotone,
# legacy) up to four (quadtone). Anchors sit at equally spaced tonal
# positions in [0, 1].
MIN_ANCHORS = 2
MAX_ANCHORS = 4

# Maximum pixels processed together for the CIEDE2000 metric. The full
# difference plane is retained for statistics, but Lab arrays stay tile-sized.
_CIEDE2000_TILE_PIXELS = 1_000_000

# Fixed sRGB (IEC 61966-2-1) to XYZ matrix and D65 white point, used by the
# CIEDE2000 metric only.
_SRGB_TO_XYZ = np.array((
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
), dtype=np.float32)
_D65_WHITE = np.array((0.95047, 1.0, 1.08883), dtype=np.float32)

_HEX_COLOR_RE = re.compile(r"[0-9A-Fa-f]{6}")


def _success_message(output_folder: str, count: int) -> str:
    """Build the completion message shared by the GUI and CLI shells."""
    noun = "variation" if count == 1 else "variations"
    return f"{count} duotone {noun} generated successfully in '{output_folder}'."


def select_image() -> None:
    """Open file dialogs to select a source image and output directory, then process."""
    from tkinter import filedialog, messagebox

    image_path = filedialog.askopenfilename(
        filetypes=[("Image files", " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS))]
    )
    if not image_path:
        return
    output_dir = filedialog.askdirectory(title="Select output directory")
    if not output_dir:
        return
    try:
        output_folder, records = convert_to_duotone(image_path, output_dir=output_dir)
    except (ValueError, OSError, RuntimeError) as e:
        messagebox.showerror("Error", f"An error occurred: {e!s}")
        return
    messagebox.showinfo("Success", _success_message(output_folder, len(records)))


def generate_random_color(rng: random.Random | None = None) -> list[int]:
    """
    Generate a random RGB color, optionally from a seeded Random instance.

    Examples:
        >>> generate_random_color(random.Random(7))
        [165, 77, 202]
    """
    source = rng if rng is not None else random
    return [source.randint(0, 255) for _ in range(3)]


def rgb_to_hex(color: list[int]) -> str:
    """
    Convert an RGB list to a hex string.

    Examples:
        >>> rgb_to_hex([44, 210, 180])
        '#2CD2B4'
    """
    return f"#{color[0]:02X}{color[1]:02X}{color[2]:02X}"


def hex_to_rgb(value: str) -> list[int]:
    """
    Convert a hex color string to an RGB list.

    Accepts '#RRGGBB' and 'RRGGBB', case-insensitively.
    Raises ValueError for anything else.

    Examples:
        >>> hex_to_rgb("#2CD2B4")
        [44, 210, 180]
    """
    text = value.strip().removeprefix("#")
    if _HEX_COLOR_RE.fullmatch(text) is None:
        raise ValueError(f"Invalid hex color '{value}': expected '#RRGGBB'.")
    return [int(text[i:i + 2], 16) for i in (0, 2, 4)]


def parse_color_spec(spec: str) -> list[list[int]]:
    """
    Parse a 'HEX1,HEX2[,HEX3[,HEX4]]' string into two to four RGB lists.

    Raises ValueError if the spec does not hold MIN_ANCHORS to MAX_ANCHORS
    hex colors or any part is not a valid hex color.

    Examples:
        >>> parse_color_spec("#000000,#FFFFFF")
        [[0, 0, 0], [255, 255, 255]]
    """
    parts = spec.split(",")
    if not MIN_ANCHORS <= len(parts) <= MAX_ANCHORS:
        raise ValueError(
            f"Invalid color specification '{spec}': expected "
            f"'HEX1,HEX2[,HEX3[,HEX4]]' with two to four colors."
        )
    return [hex_to_rgb(part) for part in parts]


def _validate_space(space: str) -> None:
    """Raise ValueError unless space is one of SPACES."""
    if space not in SPACES:
        raise ValueError(f"space must be one of {', '.join(SPACES)}, got '{space}'.")


def _validate_curve(curve: str) -> None:
    """Raise ValueError unless curve is one of CURVES."""
    if curve not in CURVES:
        raise ValueError(f"curve must be one of {', '.join(CURVES)}, got '{curve}'.")


def _validate_rgb_color(color: object) -> None:
    """Raise ValueError unless color is three integers in [0, 255]."""
    try:
        values = list(color)  # type: ignore[call-overload]
    except TypeError as exc:
        raise ValueError(
            f"Invalid RGB color {color!r}: expected three integers in [0, 255]."
        ) from exc
    if len(values) != 3 or not all(
        isinstance(v, (int, np.integer)) and 0 <= v <= 255 for v in values
    ):
        raise ValueError(
            f"Invalid RGB color {color}: expected three integers in [0, 255]."
        )


def _validate_color_specs(colors: Sequence[Sequence[list[int]]]) -> None:
    """
    Validate explicit color specifications and reject duplicates.

    Each specification holds MIN_ANCHORS to MAX_ANCHORS RGB colors.
    Raises ValueError if a specification has the wrong length, any color is
    not three integers in [0, 255], or two specifications are identical:
    identical specifications map to identical filenames, so the second
    variation would silently overwrite the first.
    """
    seen = set()
    for spec in colors:
        try:
            spec_len = len(spec)
        except TypeError as exc:
            raise ValueError(
                f"Invalid color specification {spec!r}: expected "
                "two to four RGB colors."
            ) from exc
        if not MIN_ANCHORS <= spec_len <= MAX_ANCHORS:
            raise ValueError(
                f"Invalid color specification {spec!r}: expected "
                "two to four RGB colors."
            )
        for color in spec:
            _validate_rgb_color(color)
        hexes = tuple(rgb_to_hex(color) for color in spec)
        if hexes in seen:
            raise ValueError(
                f"Duplicate color specification {','.join(hexes)}: "
                "each specification may appear only once."
            )
        seen.add(hexes)


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """
    Linearize gamma-encoded sRGB code values in [0, 1].

    Applies the inverse EOTF of IEC 61966-2-1; see Poynton (2003),
    "Digital Video and HDTV". Returns an array of the same shape.

    Args:
        rgb: sRGB code values in [0, 1], any shape.

    Returns:
        Linear-light values with the input's shape, float32.
    """
    x = np.asarray(rgb, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """
    Encode linear-light values as sRGB code values in [0, 1].

    Applies the forward EOTF of IEC 61966-2-1; see Poynton (2003).

    Args:
        linear: Linear-light values, treated as zero below zero.

    Returns:
        sRGB code values with the input's shape, float32.
    """
    v = np.maximum(np.asarray(linear, dtype=np.float32), 0.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def _rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """
    Convert gamma-encoded sRGB in [0, 1] to Oklab (Ottosson, 2020).

    Oklab is a perceptually uniform space; interpolating in it avoids the
    midpoint desaturation and hue drift of gamma-space blending.

    Args:
        rgb: sRGB code values in [0, 1], shape (..., 3).

    Returns:
        Oklab values (L, a, b) with the input's shape, float32.
    """
    linear = _srgb_to_linear(rgb)
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    lms_l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    lms_m = 0.2119034980 * r + 0.6806995451 * g + 0.1073969566 * b
    lms_s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    lms_l, lms_m, lms_s = np.cbrt(lms_l), np.cbrt(lms_m), np.cbrt(lms_s)
    return np.stack((
        0.2104542553 * lms_l + 0.7936177850 * lms_m - 0.0040720468 * lms_s,
        1.9779984951 * lms_l - 2.4285922050 * lms_m + 0.4505937099 * lms_s,
        0.0259040371 * lms_l + 0.7827717662 * lms_m - 0.8086757660 * lms_s,
    ), axis=-1).astype(np.float32)


def _oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """
    Convert Oklab (Ottosson, 2020) to gamma-encoded sRGB in [0, 1].

    Args:
        lab: Oklab values (L, a, b), shape (..., 3).

    Returns:
        sRGB code values with the input's shape, float32. Values outside
        the sRGB gamut are negative or above 1; callers must clip.
    """
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    lms_l, lms_m, lms_s = l_ ** 3, m_ ** 3, s_ ** 3
    rgb_linear = np.stack((
        4.0767416621 * lms_l - 3.3077115913 * lms_m + 0.2309699292 * lms_s,
        -1.2684380036 * lms_l + 2.6097574011 * lms_m - 0.3413193965 * lms_s,
        -0.0041960863 * lms_l - 0.7034186147 * lms_m + 1.7076147010 * lms_s,
    ), axis=-1)
    return _linear_to_srgb(rgb_linear).astype(np.float32)


def _anchors_in_space(anchors: Sequence[Sequence[int]], space: str) -> np.ndarray:
    """
    Return anchors as an (N, 3) float32 array converted into the blend space.

    'srgb' keeps gamma-encoded code values in [0, 1]; 'linear' holds linear
    light (IEC 61966-2-1; Poynton, 2003); 'oklab' holds Oklab (Ottosson, 2020).
    """
    values = np.array(anchors, dtype=np.float32) / 255
    if space == "srgb":
        return values
    if space == "linear":
        return _srgb_to_linear(values)
    return _rgb_to_oklab(values)


def _duotone_rgb(
    key: np.ndarray,
    color1: list[int],
    color2: list[int],
    space: str,
) -> np.ndarray:
    """
    Blend color1 -> color2 over key, returning RGB in [0, 1].

    'srgb' interpolates gamma-encoded values (legacy behavior);
    'linear' interpolates linear light (IEC 61966-2-1; Poynton, 2003);
    'oklab' interpolates in Oklab (Ottosson, 2020) per channel and converts
    back to sRGB.

    Args:
        key: Blend weight as a float array normalized to [0, 1].
        color1: RGB color mapped to key 0, three integers in [0, 255].
        color2: RGB color mapped to key 1, three integers in [0, 255].
        space: One of SPACES.

    Returns:
        RGB image with the key's height and width in [0, 1], except for
        minor range drift from numeric error. The srgb path retains the
        key dtype for legacy rounding; newer spaces use float32. Callers
        clip.
    """
    c1, c2 = _anchors_in_space([color1, color2], space)
    c1 = c1.reshape(1, 1, 3)
    c2 = c2.reshape(1, 1, 3)
    w = np.asarray(key)[:, :, np.newaxis]
    if space == "srgb":
        # Legacy path: the key's dtype is kept on purpose, so a float64 key
        # rounds exactly as the pre-Duotonics implementation did.
        return (1 - w) * c1 + w * c2
    w = w.astype(np.float32, copy=False)
    if space == "linear":
        return _linear_to_srgb((1 - w) * c1 + w * c2)
    return np.clip(_oklab_to_rgb((1 - w) * c1 + w * c2), 0.0, 1.0)


def _blend_anchors(
    key: np.ndarray,
    anchors: Sequence[list[int]],
    space: str,
) -> np.ndarray:
    """
    Blend ordered anchor colors over key, returning RGB in [0, 1].

    Two anchors use the legacy two-color path in _duotone_rgb unchanged, so
    seeded duotone batches stay byte-identical. Three or four anchors sit at
    equally spaced tonal positions in [0, 1] and are interpolated per channel
    with np.interp in the requested blend space; np.interp returns the exact
    endpoint anchors at key 0 and 1.

    Args:
        key: Blend weight as a float array normalized to [0, 1].
        anchors: Two to four RGB colors, three integers in [0, 255] each, in
            tonal order: anchors[0] maps to key 0, the last to key 1.
        space: One of SPACES.

    Returns:
        RGB image with the key's height and width in [0, 1]. Callers clip.
    """
    if len(anchors) == 2:
        return _duotone_rgb(key, anchors[0], anchors[1], space)
    t = np.asarray(key, dtype=np.float32)
    positions = np.linspace(0.0, 1.0, len(anchors), dtype=np.float32)
    values = _anchors_in_space(anchors, space)
    blended = np.stack(
        [np.interp(t, positions, values[:, i]) for i in range(3)],
        axis=-1,
    ).astype(np.float32)
    if space == "linear":
        return _linear_to_srgb(blended)
    if space == "oklab":
        return np.clip(_oklab_to_rgb(blended), 0.0, 1.0)
    return blended


def _apply_curve(key: np.ndarray, curve: str) -> np.ndarray:
    """
    Remap a normalized tonal key in [0, 1] through a named tone curve.

    Closed, named families with fixed parameters, all vectorized and all
    with exact endpoints (0 maps to 0, 1 maps to 1):

    - 'linear': identity; returns the key with its dtype unchanged so the
      legacy srgb rounding path stays byte-identical.
    - 'gamma': ``x ** 2.2``, the classic display-gamma power law
      (Poynton, 2003); darkens midtones toward the shadow anchor.
    - 'sigmoid': logistic curve of steepness 12 around 0.5, renormalized
      to [0, 1]; an S-curve that opens the midtones while protecting
      highlights and shadows.
    - 'spline': cubic smoothstep ``3x^2 - 2x^3`` (Perlin, 1985,
      "Texturing and Modeling: A Procedural Approach"); a gentle S-curve
      with zero slope at both endpoints.

    Args:
        key: Tonal key as a float array normalized to [0, 1], any shape.
        curve: One of CURVES.

    Returns:
        The remapped key in [0, 1], float32 for every curve except 'linear',
        which preserves the input array and dtype.

    Raises:
        ValueError: If curve is not one of CURVES.
    """
    if curve == "linear":
        return np.asarray(key)
    _validate_curve(curve)
    x = np.asarray(key, dtype=np.float32)
    if curve == "gamma":
        out = x ** _GAMMA_CURVE_EXPONENT
    elif curve == "sigmoid":
        s = 1.0 / (1.0 + np.exp(-_SIGMOID_CURVE_STEEPNESS * (x - 0.5)))
        s0 = 1.0 / (1.0 + np.exp(_SIGMOID_CURVE_STEEPNESS * 0.5))
        out = (s - s0) / (1.0 - 2.0 * s0)
    else:  # spline
        out = x * x * (3.0 - 2.0 * x)
    # Snap the endpoints so float32 rounding cannot move pure black or white.
    out = np.where(x <= 0.0, 0.0, out)
    return np.where(x >= 1.0, 1.0, out)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """
    Convert gamma-encoded sRGB in [0, 1] to CIE L*a*b* under D65.

    Uses the fixed sRGB-to-XYZ matrix and white point assumed by IEC
    61966-2-1. Used only as input to the CIEDE2000 metric.

    Args:
        rgb: sRGB code values in [0, 1], shape (..., 3).

    Returns:
        L*a*b* values with the input's shape, float32. L is in [0, 100];
        a and b are unbounded.
    """
    xyz = _srgb_to_linear(rgb) @ _SRGB_TO_XYZ.T
    ratio = xyz / _D65_WHITE
    delta = 6 / 29
    t = np.where(ratio > delta ** 3, np.cbrt(ratio),
                 ratio / (3 * delta ** 2) + 4 / 29)
    L = 116 * t[..., 1] - 16
    a = 500 * (t[..., 0] - t[..., 1])
    b = 200 * (t[..., 1] - t[..., 2])
    return np.stack((L, a, b), axis=-1).astype(np.float32)


def _ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """
    CIEDE2000 color difference between two arrays of L*a*b* values.

    Implements the reference formula with the corrections published by
    Sharma, Wu & Dalal (2005), "The CIEDE2000 Color-Difference Formula:
    Implementation Notes, Supplementary Test Data, and Observations".

    Args:
        lab1, lab2: L*a*b* arrays of the same shape (..., 3).

    Returns:
        ΔE00 values with the inputs' leading shape, float32.
    """
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(C_bar ** 7 / (C_bar ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360

    dLp = L2 - L1
    dCp = C2p - C1p
    # Hue difference folded into (-180, 180] so averaging is continuous.
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, dh)
    dh = np.where(dh < -180, dh + 360, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh) / 2)

    # Mean hue h_bar; the case branches follow Sharma, Wu & Dalal (2005).
    h_diff = np.abs(h1p - h2p)
    h_sum = h1p + h2p
    h_bar = h_sum / 2
    wrap = h_diff > 180
    h_bar = np.where(wrap & (h_sum < 360), (h_sum + 360) / 2, h_bar)
    h_bar = np.where(wrap & (h_sum >= 360), (h_sum - 360) / 2, h_bar)
    h_bar = np.where(C1p * C2p == 0, h_sum, h_bar)

    T = (1
         - 0.17 * np.cos(np.radians(h_bar - 30))
         + 0.24 * np.cos(np.radians(2 * h_bar))
         + 0.32 * np.cos(np.radians(3 * h_bar + 6))
         - 0.20 * np.cos(np.radians(4 * h_bar - 63)))
    L_bar = (L1 + L2) / 2
    S_L = 1 + (0.015 * (L_bar - 50) ** 2) / np.sqrt(20 + (L_bar - 50) ** 2)
    C_barp = (C1p + C2p) / 2
    S_C = 1 + 0.045 * C_barp
    S_H = 1 + 0.015 * C_barp * T
    d_theta = 30 * np.exp(-(((h_bar - 275) / 25) ** 2))
    R_C = 2 * np.sqrt(C_barp ** 7 / (C_barp ** 7 + 25 ** 7))
    R_T = -R_C * np.sin(np.radians(2 * d_theta))

    dE = ((dLp / S_L) ** 2
          + (dCp / S_C) ** 2
          + (dHp / S_H) ** 2
          + R_T * (dCp / S_C) * (dHp / S_H))
    return np.sqrt(np.maximum(dE, 0.0))


def _duotone_delta_e00_tile(
    key: np.ndarray,
    output_bgr: np.ndarray,
    anchors: Sequence[list[int]],
) -> np.ndarray:
    """Return CIEDE2000 differences for one bounded row tile."""
    output_rgb = output_bgr[:, :, ::-1].astype(np.float32) / 255
    reference_rgb = _blend_anchors(key, anchors, "oklab")
    return _ciede2000(_rgb_to_lab(output_rgb), _rgb_to_lab(reference_rgb))


def create_duotone_image(
    gray: np.ndarray,
    color1: list[int],
    color2: list[int],
    space: str = "srgb",
    curve: str = "linear",
    extra_colors: Sequence[list[int]] | None = None,
) -> np.ndarray:
    """
    Create a duotone image from a blend key and two to four anchor colors.

    Args:
        gray: Blend key as a float array normalized to [0, 1], with the
            output's height and width. Values come from convert_to_duotone:
            grayscale BT.601 luma for 'srgb' (legacy), or relative
            luminance for 'linear' and 'oklab'.
        color1: First RGB color, three integers in [0, 255]. Maps to key 0.
        color2: Second RGB color, three integers in [0, 255]. With only two
            anchors it maps to key 1; with more anchors the anchors sit at
            equally spaced tonal positions.
        space: Where the interpolation runs: 'srgb' (default) blends
            gamma-encoded sRGB exactly as the pre-Duotonics implementation
            did; 'linear' blends linear light (IEC 61966-2-1; Poynton, 2003);
            'oklab' blends in Oklab (Ottosson, 2020).
        curve: Tone curve applied to the key before blending: 'linear'
            (default) is the identity; 'gamma', 'sigmoid', and 'spline' are
            the closed families documented in _apply_curve. All preserve
            the exact endpoints 0 and 1.
        extra_colors: Zero to two additional RGB anchor colors for tritone
            and quadtone output, in tonal order after color2. Three or four
            anchors are interpolated with np.interp over equally spaced
            positions; two anchors keep the legacy two-color path.

    Returns:
        The duotone image as a uint8 array in OpenCV's BGR channel order,
        ready for cv2.imwrite.

    Raises:
        ValueError: If space is not one of 'srgb', 'linear', 'oklab', curve
            is not one of CURVES, or the anchor count is not two to four.

    Examples:
        >>> key = np.zeros((1, 1), dtype=np.float32)
        >>> create_duotone_image(key, [255, 0, 0], [0, 0, 255])[0, 0].tolist()
        [0, 0, 255]
    """
    _validate_space(space)
    _validate_curve(curve)
    anchors = [color1, color2, *(extra_colors or ())]
    if not MIN_ANCHORS <= len(anchors) <= MAX_ANCHORS:
        raise ValueError(
            f"expected two to four anchor colors, got {len(anchors)}."
        )
    duotone = np.clip(
        _blend_anchors(_apply_curve(gray, curve), anchors, space), 0.0, 1.0
    )
    duotone_rgb = np.clip(np.rint(duotone * 255), 0, 255).astype(np.uint8)
    return cv2.cvtColor(duotone_rgb, cv2.COLOR_RGB2BGR)


_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
})


def _png_dimensions(fh: BinaryIO, image_path: str) -> tuple[int, int]:
    """Return (width, height) read from the fixed 24-byte PNG header."""
    hdr = fh.read(24)
    if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"'{image_path}' is not a valid PNG file.")
    width, height = struct.unpack(">II", hdr[16:24])
    return width, height


def _jpeg_truncated(image_path: str) -> ValueError:
    """Return the error raised when a JPEG header ends before its dimensions."""
    return ValueError(f"Truncated JPEG header in '{image_path}'.")


def _read_jpeg_marker(fh: BinaryIO, image_path: str) -> int:
    """Read the next JPEG marker code, skipping fill 0xFF bytes."""
    prefix = fh.read(1)
    if not prefix:
        raise _jpeg_truncated(image_path)
    if prefix != b"\xff":
        raise ValueError(f"Failed to read JPEG dimensions from '{image_path}'.")
    # Skip fill bytes (repeated 0xFF) before the marker code.
    while prefix == b"\xff":
        prefix = fh.read(1)
        if not prefix:
            raise _jpeg_truncated(image_path)
    return prefix[0]


def _skip_jpeg_segment(fh: BinaryIO, image_path: str) -> None:
    """Validate and skip one variable-length JPEG marker segment."""
    length_bytes = fh.read(2)
    if len(length_bytes) < 2:
        raise _jpeg_truncated(image_path)
    segment_length = struct.unpack(">H", length_bytes)[0]
    if segment_length < 2:
        raise ValueError(f"Invalid JPEG segment length in '{image_path}'.")
    fh.seek(segment_length - 2, 1)


def _jpeg_dimensions(fh: BinaryIO, image_path: str) -> tuple[int, int]:
    """Scan JPEG marker segments up to the first SOF header for (width, height)."""
    if fh.read(2) != b"\xff\xd8":
        raise ValueError(f"'{image_path}' is not a valid JPEG file.")
    while True:
        marker = _read_jpeg_marker(fh, image_path)
        if marker in _SOF_MARKERS:
            header = fh.read(7)
            if len(header) < 7:
                raise _jpeg_truncated(image_path)
            height, width = struct.unpack(">HH", header[3:7])
            return width, height
        if marker in (0xD9, 0xDA):
            raise ValueError(f"Failed to read JPEG dimensions from '{image_path}'.")
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        _skip_jpeg_segment(fh, image_path)


def _bmp_dimensions(fh: BinaryIO, image_path: str) -> tuple[int, int]:
    """Return (width, height) read from the fixed 26-byte BMP file header."""
    hdr = fh.read(26)
    if len(hdr) < 26 or hdr[:2] != b"BM":
        raise ValueError(f"'{image_path}' is not a valid BMP file.")
    dib_size = struct.unpack("<I", hdr[14:18])[0]
    if dib_size == 12:  # OS/2 BITMAPCOREHEADER
        return struct.unpack("<HH", hdr[18:22])
    if dib_size >= 40:
        width = abs(struct.unpack("<i", hdr[18:22])[0])
        height = abs(struct.unpack("<i", hdr[22:26])[0])
        return width, height
    raise ValueError(
        f"Unsupported DIB header size {dib_size} in '{image_path}'."
    )


def _read_image_dimensions(image_path: str, ext: str) -> tuple[int, int]:
    """
    Return (width, height) by reading only the file header.

    Dispatches to a fixed-size PNG or BMP header read, or an incremental JPEG
    marker scan. Raises ValueError on truncated or unrecognised headers.
    """
    handlers = {
        ".png": _png_dimensions,
        ".jpg": _jpeg_dimensions,
        ".jpeg": _jpeg_dimensions,
        ".bmp": _bmp_dimensions,
    }
    handler = handlers.get(ext)
    if handler is None:
        raise ValueError(f"Unsupported extension '{ext}'.")
    try:
        with open(image_path, "rb") as fh:
            return handler(fh, image_path)
    except OSError as exc:
        raise ValueError(f"Failed to load image '{image_path}': {exc}") from exc
    except struct.error as exc:
        raise ValueError(
            f"Failed to read image dimensions from '{image_path}': {exc}"
        ) from exc


def _load_image(image_path: str) -> np.ndarray:
    """
    Load an image as a BGR uint8 array.

    Raises ValueError for unsupported extensions, empty files, images whose
    total pixel count exceeds MAX_IMAGE_DIMENSION ** 2 (checked from the file
    header before any decode), and undecodable content.
    """
    ext = os.path.splitext(image_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{ext or '(none)'}' for "
            f"'{image_path}'. Supported formats: JPEG, PNG, BMP."
        )
    if os.path.isfile(image_path) and os.path.getsize(image_path) == 0:
        raise ValueError(
            f"Failed to load image '{image_path}': the file is empty (0 bytes)."
        )

    width, height = _read_image_dimensions(image_path, ext)
    if width * height > MAX_IMAGE_DIMENSION ** 2:
        raise ValueError(
            f"Image '{image_path}' is {width}x{height} pixels, exceeding the "
            f"maximum supported dimension of {MAX_IMAGE_DIMENSION} pixels."
        )

    try:
        image = cv2.imread(image_path)
    except cv2.error as exc:
        # OpenCV raises cv2.error (not ValueError/OSError) for inputs that
        # pass our header checks but violate its own decoder limits, e.g. a
        # width above CV_IO_MAX_IMAGE_WIDTH. Translate it at this boundary so
        # the CLI/GUI handlers keep catching one documented exception type.
        raise ValueError(f"Failed to load image '{image_path}': {exc}") from exc
    if image is None:
        raise ValueError(f"Failed to load image '{image_path}'.")
    return image


def _duotone_key(image: np.ndarray, space: str) -> np.ndarray:
    """
    Return the blend key in [0, 1] used by the given space.

    'srgb' keeps the legacy key, ITU-R BT.601 luma weights applied to
    gamma-encoded code values, so seeded batches remain byte-identical to
    the pre-Duotonics implementation. 'linear' and 'oklab' use relative
    luminance instead: ITU-R BT.709 weights applied to linearized RGB
    (IEC 61966-2-1; Poynton, 2003).

    Args:
        image: BGR uint8 image.
        space: One of SPACES.

    Returns:
        Float32 key array normalized to [0, 1], same height and width as
        the input.
    """
    if space == "srgb":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    rgb = image[:, :, ::-1].astype(np.float32) / 255
    linear = _srgb_to_linear(rgb)
    return (0.2126 * linear[..., 0]
            + 0.7152 * linear[..., 1]
            + 0.0722 * linear[..., 2])


def _open_regular_file(path: str) -> int:
    """Open a regular file without blocking or following symlinks."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"Unable to open '{path}' safely: {exc}") from exc
    try:
        regular = stat.S_ISREG(os.fstat(descriptor).st_mode)
    except OSError:
        os.close(descriptor)
        raise
    if not regular:
        os.close(descriptor)
        raise ValueError(f"Unsupported special file in output folder: '{path}'.")
    return descriptor


def _manifest_layout(fieldnames: Sequence[str] | None) -> tuple[int, bool] | None:
    """
    Return (color_count, has_curve) if fieldnames is a valid manifest header.

    Valid headers are 'variation', then 'color_1_hex' .. 'color_N_hex' for
    N in [MIN_ANCHORS, MAX_ANCHORS] in order, then an optional trailing
    'curve' column. This accepts the original three-column schema, the
    curve-only extension, and tritone/quadtone extensions alike, so batches
    written by earlier releases remain readable.
    """
    if not fieldnames or fieldnames[0] != "variation":
        return None
    rest = list(fieldnames[1:])
    has_curve = bool(rest) and rest[-1] == "curve"
    if has_curve:
        rest.pop()
    count = len(rest)
    if not MIN_ANCHORS <= count <= MAX_ANCHORS:
        return None
    if rest != [f"color_{i + 1}_hex" for i in range(count)]:
        return None
    return count, has_curve


def _variation_filename(index: int, hexes: Iterable[str]) -> str:
    """Filename for one variation: 'NNN_RRGGBB_RRGGBB[_RRGGBB[_RRGGBB]].png', no '#'."""
    return f"{index:03d}_{'_'.join(hexes)}.png"


def _csv_row(
    index: int, hexes: Sequence[str], max_colors: int, trailing: Sequence[object]
) -> list[object]:
    """One sidecar row: index, hex columns padded to max_colors, trailing cells."""
    padding = [""] * (max_colors - len(hexes))
    return [index, *hexes, *padding, *trailing]


def _manifest_hexes(
    cells: Sequence[str | None], manifest_path: str
) -> list[str]:
    """Validate and return the populated color cells of one manifest row."""
    hexes: list[str] = []
    for cell in cells:
        if not cell:
            break  # rows shorter than the batch's max anchor count pad with ""
        color = cell.upper().removeprefix("#")
        if _HEX_COLOR_RE.fullmatch(color) is None:
            raise ValueError(f"Invalid batch manifest '{manifest_path}'.")
        hexes.append(color)
    if len(hexes) < MIN_ANCHORS or any(cells[len(hexes):]):
        # Fewer than two populated colors, or an empty cell followed
        # by a populated one (interior gap).
        raise ValueError(f"Invalid batch manifest '{manifest_path}'.")
    return hexes


def _read_previous_manifest(output_folder: str) -> set[str]:
    """Return filenames owned by the previous batch manifest."""
    manifest_path = os.path.join(output_folder, "colors.csv")
    if not os.path.exists(manifest_path):
        return set()
    owned = {"colors.csv", "metrics.csv"}
    with os.fdopen(_open_regular_file(manifest_path), "r", newline="") as stream:
        reader = csv.DictReader(stream)
        layout = _manifest_layout(reader.fieldnames)
        if layout is None:
            raise ValueError(f"Invalid batch manifest '{manifest_path}'.")
        count, has_curve = layout
        for row in reader:
            try:
                index = int(row["variation"])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid batch manifest '{manifest_path}'.") from None
            if index < 0:
                raise ValueError(f"Invalid batch manifest '{manifest_path}'.")
            cells = [row[f"color_{j + 1}_hex"] for j in range(count)]
            hexes = _manifest_hexes(cells, manifest_path)
            if has_curve and row["curve"] not in CURVES:
                raise ValueError(f"Invalid batch manifest '{manifest_path}'.")
            owned.add(_variation_filename(index, hexes))
    return owned


def _file_digest(path: str) -> str:
    """Hash one file's contents to detect same-size, same-mtime edits."""
    digest = hashlib.sha256()
    with os.fdopen(_open_regular_file(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unrelated_snapshot(
    output_folder: str, excluded: set[str]
) -> dict[str, tuple[str, int, str]]:
    """Capture unrelated file metadata to detect live-folder changes."""
    snapshot: dict[str, tuple[str, int, str]] = {}
    if not os.path.isdir(output_folder):
        return snapshot
    for directory, directories, filenames in os.walk(output_folder):
        for name in directories + filenames:
            path = os.path.join(directory, name)
            relative = os.path.relpath(path, output_folder)
            if relative in excluded:
                continue
            if os.path.islink(path):
                snapshot[relative] = ("link", 0, os.readlink(path))
            elif os.path.isdir(path):
                snapshot[relative] = (
                    "directory", os.lstat(path).st_mtime_ns, ""
                )
            else:
                snapshot[relative] = ("file", 0, _file_digest(path))
    return snapshot


def _assert_no_unowned_conflicts(
    output_folder: str, planned_files: set[str], previous_owned: set[str]
) -> None:
    """Reject planned output names that would overwrite unowned files."""
    if not os.path.isdir(output_folder):
        return
    for name in planned_files - previous_owned:
        path = os.path.join(output_folder, name)
        if os.path.exists(path):
            raise ValueError(
                f"Planned output '{path}' conflicts with an unowned file."
            )


def _copy_unowned_files(source: str, dest: str, owned: set[str]) -> None:
    """Copy the output folder tree, skipping files owned by the previous batch."""
    def ignore(directory: str, names: list[str]) -> set[str]:
        if os.path.abspath(directory) != os.path.abspath(source):
            return set()
        return {name for name in names if name in owned}

    shutil.copytree(source, dest, symlinks=True, ignore=ignore)


def _swap_published_batch(
    output_folder: str, next_folder: str, workdir: str
) -> tuple[bool, bool, BaseException | None]:
    """
    Move the staged batch into place, rolling the previous batch back on failure.

    Returns (published, preserve_workdir, error): error is the exception the
    caller must re-raise, if any. preserve_workdir is True only when publication
    failed and the rollback also failed, leaving the previous batch stranded
    inside the workdir.
    """
    previous_folder = os.path.join(workdir, "previous")
    try:
        if os.path.exists(output_folder):
            os.replace(output_folder, previous_folder)
        os.replace(next_folder, output_folder)
    except (OSError, KeyboardInterrupt) as exc:
        if os.path.exists(previous_folder) and not os.path.exists(output_folder):
            try:
                os.replace(previous_folder, output_folder)
            except OSError as rollback_error:
                error = OSError(
                    f"Failed to publish '{output_folder}'; the previous batch "
                    f"is retained at '{previous_folder}'."
                )
                error.__cause__ = rollback_error
                return False, True, error
        return False, False, exc
    return True, False, None


def _cleanup_workdir(
    workdir: str, output_folder: str, published: bool, preserve: bool
) -> None:
    """Remove the staging workdir; warn if a published batch cannot be cleaned."""
    if preserve:
        return
    if not published:
        shutil.rmtree(workdir)
        return
    try:
        shutil.rmtree(workdir)
    except OSError as cleanup_error:
        warnings.warn(
            f"Batch published at '{output_folder}', but temporary files "
            f"remain at '{workdir}': {cleanup_error}",
            RuntimeWarning,
            stacklevel=2,
        )


@contextlib.contextmanager
def _batch_output_folder(
    output_folder: str, base: str, stem: str, planned_files: set[str]
) -> Iterator[str]:
    """Stage a complete batch and publish it with a directory swap."""
    os.makedirs(base or ".", exist_ok=True)
    workdir = tempfile.mkdtemp(prefix=f".{stem}_duotone_", dir=base or ".")
    published = False
    preserve_workdir = False
    try:
        previous_owned = (
            _read_previous_manifest(output_folder)
            if os.path.isdir(output_folder)
            else set()
        )
        _assert_no_unowned_conflicts(output_folder, planned_files, previous_owned)
        excluded = previous_owned | planned_files
        snapshot = _unrelated_snapshot(output_folder, excluded)
        next_folder = os.path.join(workdir, "next")
        if os.path.isdir(output_folder):
            _copy_unowned_files(output_folder, next_folder, previous_owned)
        elif os.path.exists(output_folder):
            raise NotADirectoryError(
                f"Output path '{output_folder}' is not a directory."
            )
        else:
            os.makedirs(next_folder)

        yield next_folder

        _assert_no_unowned_conflicts(output_folder, planned_files, previous_owned)
        if _unrelated_snapshot(output_folder, excluded) != snapshot:
            raise RuntimeError(
                "Output folder changed during generation; previous output was "
                "left unchanged."
            )
        published, preserve_workdir, error = _swap_published_batch(
            output_folder, next_folder, workdir
        )
        if error is not None:
            raise error
    finally:
        _cleanup_workdir(workdir, output_folder, published, preserve_workdir)


def _validate_batch_arguments(
    count: int,
    colors: Sequence[Sequence[list[int]]] | None,
    space: str,
    curve: str,
) -> None:
    """Validate convert_to_duotone arguments before any file access."""
    _validate_space(space)
    _validate_curve(curve)
    if colors is None:
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}.")
    elif not colors:
        raise ValueError("colors must contain at least one color specification.")
    else:
        _validate_color_specs(colors)


def _build_color_specs(
    count: int,
    seed: int | None,
    colors: Sequence[Sequence[list[int]]] | None,
) -> list[Sequence[list[int]]]:
    """Return explicit specs, or a seeded batch of random color pairs."""
    if colors is not None:
        return list(colors)
    # Seeded colors support reproducible art direction, not security.
    rng = random.Random(seed)  # nosec B311
    return [
        (generate_random_color(rng), generate_random_color(rng))
        for _ in range(count)
    ]


def _delta_e_statistics(
    key: np.ndarray,
    duotone: np.ndarray,
    spec: Sequence[list[int]],
) -> tuple[float, float, float]:
    """Return rounded mean, median, and p95 CIEDE2000 for one variation."""
    # Per-pixel CIEDE2000 (Sharma, Wu & Dalal, 2005) between this variation
    # and its perceptual reference: the same anchors blended in Oklab over
    # the same key. In the 'oklab' space this measures only quantization
    # error; in the other spaces it measures the perceptual cost of that
    # blend space.
    height, width = key.shape
    tile_rows = max(1, _CIEDE2000_TILE_PIXELS // width)
    delta_e = np.empty((height, width), dtype=np.float32)
    for row_start in range(0, height, tile_rows):
        row_end = min(row_start + tile_rows, height)
        delta_e[row_start:row_end] = _duotone_delta_e00_tile(
            key[row_start:row_end],
            duotone[row_start:row_end],
            spec,
        )
    return (
        round(float(delta_e.mean()), 4),
        round(float(np.median(delta_e)), 4),
        round(float(np.percentile(delta_e, 95)), 4),
    )


def _render_variations(
    staged_folder: str,
    key: np.ndarray,
    specs: Sequence[Sequence[list[int]]],
    spec_hexes: list[list[str]],
    space: str,
) -> tuple[
    list[list[int | str]],
    list[tuple[int, list[str], str, float, float, float]],
]:
    """Render each variation PNG and collect sidecar records."""
    color_records: list[list[int | str]] = []
    metric_records: list[tuple[int, list[str], str, float, float, float]] = []
    for i, spec in enumerate(specs):
        # The key is already curved, so pass curve="linear" explicitly:
        # create_duotone_image must not curve it a second time.
        duotone = create_duotone_image(
            key, spec[0], spec[1], space, curve="linear",
            extra_colors=spec[2:],
        )

        hexes = spec_hexes[i]
        filename = _variation_filename(i, (h.removeprefix("#") for h in hexes))
        output_path = os.path.join(staged_folder, filename)
        if not cv2.imwrite(output_path, duotone):
            raise OSError(f"Failed to write '{output_path}'.")
        color_records.append([i, *hexes])
        mean, median, p95 = _delta_e_statistics(key, duotone, spec)
        metric_records.append((i, hexes, space, mean, median, p95))
    return color_records, metric_records


def _write_colors_sidecar(
    staged_folder: str,
    color_columns: Sequence[str],
    max_colors: int,
    spec_hexes: Sequence[Sequence[str]],
    curve: str,
) -> None:
    """Write colors.csv listing each variation's anchors and tone curve."""
    csv_path = os.path.join(staged_folder, "colors.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variation", *color_columns, "curve"])
        for i, hexes in enumerate(spec_hexes):
            writer.writerow(_csv_row(i, hexes, max_colors, [curve]))


def _write_metrics_sidecar(
    staged_folder: str,
    color_columns: Sequence[str],
    max_colors: int,
    metric_records: Sequence[tuple[int, list[str], str, float, float, float]],
) -> None:
    """Write metrics.csv reporting each variation's blend-space distance."""
    metrics_path = os.path.join(staged_folder, "metrics.csv")
    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["variation", *color_columns, "space",
             "mean_deltaE00", "median_deltaE00", "p95_deltaE00"]
        )
        for index, hexes, space_name, mean, median, p95 in metric_records:
            writer.writerow(
                _csv_row(index, hexes, max_colors, [space_name, mean, median, p95])
            )


def convert_to_duotone(
    image_path: str,
    output_dir: str | None = None,
    count: int = DEFAULT_VARIATION_COUNT,
    seed: int | None = None,
    colors: Sequence[Sequence[list[int]]] | None = None,
    space: str = "srgb",
    curve: str = "linear",
) -> tuple[str, list[list[int | str]]]:
    """
    Convert an image to duotone variations and save them to disk.

    For each variation a color specification of two to four anchor colors
    is blended over the source's tonal key and written as a lossless PNG.
    Filenames encode the hex color values in tonal order (e.g.
    '083_2CD2B4_DC1E5A.png' for a duotone, '000_000000_808080_FFFFFF.png'
    for a tritone). A 'colors.csv' sidecar lists every variation's anchor
    colors and tone curve, and a 'metrics.csv' sidecar reports the mean,
    median, and 95th-percentile CIEDE2000 (Sharma, Wu & Dalal, 2005)
    between each output and its perceptual reference: the same anchors
    blended in Oklab (Ottosson, 2020) over the same key.

    Args:
        image_path: Absolute or relative path to the source image.
            Supported formats: JPEG, PNG, BMP. Loading uses cv2.imread
            with IMREAD_COLOR, so 16-bit images are downconverted to
            8-bit and alpha channels are dropped.
        output_dir: Directory under which the
            '<image_stem>_duotone_variations' folder is created. When None
            (default) the folder is placed alongside the source image.
        count: Number of random variations to generate
            (default: DEFAULT_VARIATION_COUNT). Ignored when `colors` is given.
        seed: Seed for random color generation. Pass an integer to reproduce
            a batch exactly; None (default) produces a different batch
            every run.
        colors: Explicit color specifications, one variation per
            specification, each holding two to four RGB anchor colors in
            tonal order, e.g. [([44, 210, 180], [220, 30, 90])] for a
            duotone or [([0, 0, 0], [128, 128, 128], [255, 255, 255])] for
            a tritone. When given, `count` and `seed` are unused.
        space: Where the blend runs: 'srgb' (default) interpolates
            gamma-encoded sRGB over the legacy grayscale key, byte-identical
            to the pre-Duotonics implementation; 'linear' and 'oklab'
            interpolate in linear sRGB (IEC 61966-2-1; Poynton, 2003) and
            Oklab (Ottosson, 2020) over an ITU-R BT.709 relative-luminance
            key.
        curve: Tone curve applied to the normalized tonal key before
            blending (default: 'linear', the identity). 'gamma', 'sigmoid',
            and 'spline' are the closed families documented in
            _apply_curve; all preserve the exact endpoints 0 and 1. The
            selected curve is recorded in the 'colors.csv' sidecar.

    Returns:
        A tuple ``(output_folder, color_records)``: the path of the created
        '<image_stem>_duotone_variations' folder and a list of
        ``[index, color_1_hex, ..., color_N_hex]`` rows, one per variation,
        with two to four hex colors per row in tonal order.

    Raises:
        ValueError: If `image_path` has an unsupported extension (supported
            formats: JPEG, PNG, BMP), the file is empty (0 bytes), the image
            cannot be decoded, or its total pixel count exceeds
            MAX_IMAGE_DIMENSION ** 2 (checked from the file header before
            decoding). Also if `count` is below 1, `colors` is an empty list,
            a specification does not hold two to four colors, an explicit
            color is not three integers in [0, 255], two specifications are
            identical, `space` is not one of 'srgb', 'linear', 'oklab', or
            `curve` is not one of CURVES.
        OSError: If a variation file cannot be written to disk.

    Side effects:
        Creates '<output_dir>/<image_stem>_duotone_variations/' (or a sibling
        folder when output_dir is None) containing one PNG per variation,
        one 'colors.csv' file, and one 'metrics.csv' file. Sidecar columns
        are 'variation', 'color_1_hex' .. 'color_N_hex' (N is the largest
        anchor count in the batch, at most four; shorter rows leave the
        extra cells empty), then 'curve' in colors.csv and 'space' plus the
        metric columns in metrics.csv. A pure two-color batch therefore
        keeps the 'variation,color_1_hex,color_2_hex,curve' schema. The
        batch is written to a temporary sibling directory before publication.
        Existing generated files listed in the previous batch manifest are
        replaced (manifests from earlier releases, including the original
        three-column schema, remain readable), and unrelated files are
        preserved. If generation fails or unrelated files change during
        generation, the previous output remains unchanged.
    """
    _validate_batch_arguments(count, colors, space, curve)

    # The curve remaps the tonal key once, before any blending; the metrics
    # reference then compares against Oklab over the same curved key.
    key = _apply_curve(_duotone_key(_load_image(image_path), space), curve)
    specs = _build_color_specs(count, seed, colors)

    stem = os.path.splitext(os.path.basename(image_path))[0]
    base = output_dir if output_dir is not None else os.path.dirname(image_path)
    output_folder = os.path.join(base, f"{stem}_duotone_variations")

    spec_hexes = [[rgb_to_hex(color) for color in spec] for spec in specs]
    planned_files = {
        _variation_filename(i, (h.removeprefix("#") for h in hexes))
        for i, hexes in enumerate(spec_hexes)
    }
    max_colors = max(len(spec) for spec in specs)
    color_columns = [f"color_{j + 1}_hex" for j in range(max_colors)]
    with _batch_output_folder(
        output_folder, base, stem, planned_files
    ) as staged_folder:
        color_records, metric_records = _render_variations(
            staged_folder, key, specs, spec_hexes, space
        )
        _write_colors_sidecar(
            staged_folder, color_columns, max_colors, spec_hexes, curve
        )
        _write_metrics_sidecar(
            staged_folder, color_columns, max_colors, metric_records
        )

    return output_folder, color_records


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the duotonics command."""
    parser = argparse.ArgumentParser(
        description="Generate duotone variations of an image."
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "image",
        nargs="?",
        help="Path to the source image (JPEG, PNG, BMP). "
             "When omitted, file dialogs open instead.",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Directory under which the output folder is created "
             "(default: alongside the source image).",
    )
    parser.add_argument(
        "-n", "--count",
        type=int,
        default=None,
        help=f"Number of random variations to generate "
             f"(default: {DEFAULT_VARIATION_COUNT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for random color generation; reuse a seed to reproduce "
             "a batch exactly.",
    )
    parser.add_argument(
        "--colors",
        action="append",
        default=None,
        metavar="HEX1,HEX2[,HEX3[,HEX4]]",
        help="Explicit color specification(s) instead of random pairs, each "
             "with two to four colors in tonal order, e.g. "
             "--colors '#2CD2B4,#DC1E5A' or a tritone "
             "--colors '#000000,#808080,#FFFFFF'. Repeatable; one variation "
             "per specification. Cannot be combined with --count or --seed.",
    )
    parser.add_argument(
        "--space",
        choices=SPACES,
        default=None,
        help="Color space for the blend: srgb is the legacy gamma-space "
             "blend; linear and oklab blend in linear sRGB and Oklab "
             "(Ottosson, 2020) over a relative-luminance key "
             "(default: srgb).",
    )
    parser.add_argument(
        "--curve",
        choices=CURVES,
        default=None,
        help="Tone curve applied to the normalized tonal key before "
             "blending: linear (default) keeps the key unchanged; gamma "
             "applies x^2.2 (Poynton, 2003); sigmoid applies a renormalized "
             "logistic S-curve; spline applies the cubic smoothstep "
             "3x^2 - 2x^3 (Perlin, 1985). All preserve exact black and "
             "white endpoints and are recorded in colors.csv.",
    )
    return parser


def _launch_gui(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Launch the GUI, rejecting options that require an image path."""
    flags_used = (
        args.output_dir is not None
        or args.count is not None
        or args.seed is not None
        or args.colors
        or args.space is not None
        or args.curve is not None
    )
    if flags_used:
        parser.error(
            "--output-dir, --count, --seed, --colors, --space and --curve "
            "require an image path"
        )
    try:
        select_image()
    except ImportError:
        parser.exit(1, "Error: tkinter is not installed; "
                       "pass an image path to use CLI mode.\n")


def _parse_cli_colors(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> Sequence[Sequence[list[int]]] | None:
    """Parse repeatable --colors values, rejecting --count/--seed conflicts."""
    if not args.colors:
        return None
    if args.count is not None or args.seed is not None:
        parser.error("--colors cannot be combined with --count or --seed")
    try:
        return [parse_color_spec(spec) for spec in args.colors]
    except ValueError as e:
        parser.error(str(e))


def main(argv: list[str] | None = None) -> None:
    """Console entry point: process the image argument, or launch the GUI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.image:
        _launch_gui(parser, args)
        return

    space = args.space or "srgb"
    curve = args.curve or "linear"
    colors = _parse_cli_colors(parser, args)
    count = args.count if args.count is not None else DEFAULT_VARIATION_COUNT

    try:
        output_folder, records = convert_to_duotone(
            args.image, output_dir=args.output_dir, count=count,
            seed=args.seed, colors=colors, space=space, curve=curve,
        )
    except (ValueError, OSError, RuntimeError) as e:
        parser.exit(1, f"Error: {e}\n")

    print(_success_message(output_folder, len(records)))


if __name__ == "__main__":
    main()
