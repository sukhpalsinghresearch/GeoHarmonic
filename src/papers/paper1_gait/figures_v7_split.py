"""Lossless vector PDF splitter and horizontal strip composer for Paper 1 v7 layout.

Preserves 100% original vector curves, embedded Times New Roman fonts, and exact
executed Colab data points by cropping/composing `figure2_v6_track_a_nature.pdf` and
`figure4_v6_conformal_nature.pdf` with pypdf (no rasterization or re-plotting drift).

Outputs (both PDF and 300-DPI cropped PNG previews):
- fig2_track_a_forest.{pdf,png}: single-column Panel a (16-model AUROC forest plot)
- fig3_track_a_bcd.{pdf,png}: single-column stacked Panels b, c, d (ROC, PR, Chaibub Neto)
- fig4_conformal_abc_horiz.{pdf,png}: full-width horizontal strip of Panels a, b, c
- fig5_layer2_review_col.{pdf,png}: single-column Panel d (Layer-2 Review Prioritization)
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Tuple

from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation


def _crop_pdf(
    src_pdf: Path,
    dst_pdf: Path,
    frac_box: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Crop PDF page by fractional (x0, y0_from_bottom, x1, y1_from_bottom)."""
    reader = PdfReader(str(src_pdf))
    page = reader.pages[0]
    w = float(page.mediabox.width)
    h = float(page.mediabox.height)
    x0, y0, x1, y1 = frac_box
    llx, lly, urx, ury = w * x0, h * y0, w * x1, h * y1
    new_w, new_h = urx - llx, ury - lly

    out_page = PageObject.create_blank_page(width=new_w, height=new_h)
    page_copy = copy.deepcopy(page)
    page_copy.cropbox.lower_left = (llx, lly)
    page_copy.cropbox.upper_right = (urx, ury)
    page_copy.mediabox.lower_left = (llx, lly)
    page_copy.mediabox.upper_right = (urx, ury)
    out_page.merge_transformed_page(page_copy, Transformation().translate(-llx, -lly))

    writer = PdfWriter()
    writer.add_page(out_page)
    dst_pdf.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_pdf, "wb") as f:
        writer.write(f)
    return new_w / 72.0, new_h / 72.0


def _compose_horizontal_pdf(
    panel_pdfs: list[Path],
    dst_pdf: Path,
    gap_pt: float = 8.0,
) -> Tuple[float, float]:
    """Place cropped vector PDF panels side by side aligned by top edge at equal height."""
    pages = [PdfReader(str(p)).pages[0] for p in panel_pdfs]
    heights = [float(p.mediabox.height) for p in pages]
    target_h = min(heights)
    scaled_widths = [float(p.mediabox.width) * (target_h / float(p.mediabox.height)) for p in pages]
    total_w = sum(scaled_widths) + gap_pt * (len(pages) - 1)

    canvas = PageObject.create_blank_page(width=total_w, height=target_h)
    cur_x = 0.0
    for p, sw in zip(pages, scaled_widths):
        scale = target_h / float(p.mediabox.height)
        p_copy = copy.deepcopy(p)
        canvas.merge_transformed_page(p_copy, Transformation().scale(scale, scale).translate(cur_x, 0.0))
        cur_x += sw + gap_pt

    writer = PdfWriter()
    writer.add_page(canvas)
    dst_pdf.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_pdf, "wb") as f:
        writer.write(f)
    return total_w / 72.0, target_h / 72.0


def _crop_png(src_png: Path, dst_png: Path, frac_box: Tuple[float, float, float, float]) -> None:
    """Mirror exact PDF fractional box (x0, y0_bottom, x1, y1_bottom) onto PNG."""
    im = Image.open(src_png).convert("RGB")
    w, h = im.size
    x0, y0_b, x1, y1_b = frac_box
    left = int(round(w * x0))
    right = int(round(w * x1))
    top = int(round(h * (1.0 - y1_b)))
    bottom = int(round(h * (1.0 - y0_b)))
    im.crop((left, top, right, bottom)).save(dst_png)


def _compose_horizontal_png(panel_pngs: list[Path], dst_png: Path, gap_px: int = 36) -> None:
    imgs = [Image.open(p).convert("RGB") for p in panel_pngs]
    target_h = min(im.size[1] for im in imgs)
    resized = [im.resize((int(round(im.size[0] * (target_h / im.size[1]))), target_h), Image.Resampling.LANCZOS) for im in imgs]
    total_w = sum(im.size[0] for im in resized) + gap_px * (len(resized) - 1)
    canvas = Image.new("RGB", (total_w, target_h), (255, 255, 255))
    cur_x = 0
    for im in resized:
        canvas.paste(im, (cur_x, 0))
        cur_x += im.size[0] + gap_px
    canvas.save(dst_png)


def build_all_splits() -> None:
    root = Path(__file__).resolve().parents[3]
    fdir = root / "manuscript" / "figures"
    rdir = root / "results" / "paper1_gait" / "figures"

    f2_pdf = fdir / "figure2_v6_track_a_nature.pdf"
    f2_png = fdir / "figure2_v6_track_a_nature.png"
    f4_pdf = fdir / "figure4_v6_conformal_nature.pdf"
    f4_png = fdir / "figure4_v6_conformal_nature.png"

    # Measured exact whitespace gutters (with breathing room):
    # figure2: X gutter 0.5251..0.5877 (mid 0.556)
    box_f2_a = (0.00, 0.00, 0.548, 1.00)
    box_f2_bcd = (0.562, 0.00, 1.00, 1.00)

    # figure4: X gutter 0.4525..0.4947 (mid 0.474), Y gutter from top 0.4517..0.5536 (from bottom 0.4464..0.5483)
    box_f4_a = (0.00, 0.495, 0.470, 1.00)
    box_f4_b = (0.482, 0.505, 1.00, 1.00)
    box_f4_c = (0.00, 0.00, 0.470, 0.495)
    box_f4_d = (0.482, 0.00, 1.00, 0.505)

    for label, src_p, src_g, box in [
        ("fig2_track_a_forest", f2_pdf, f2_png, box_f2_a),
        ("fig3_track_a_bcd", f2_pdf, f2_png, box_f2_bcd),
        ("fig5_layer2_review_col", f4_pdf, f4_png, box_f4_d),
    ]:
        wi, hi = _crop_pdf(src_p, fdir / f"{label}.pdf", box)
        _crop_png(src_g, fdir / f"{label}.png", box)
        _crop_pdf(src_p, rdir / f"{label}.pdf", box)
        _crop_png(src_g, rdir / f"{label}.png", box)
        print(f"  {label:28s}: {wi:.2f} x {hi:.2f} in")

    # Temporary individual crops for a, b, c
    tmp_dir = rdir / "_tmp_panels"
    tmp_dir.mkdir(exist_ok=True)
    parts_pdf, parts_png = [], []
    for k, box in [("a", box_f4_a), ("b", box_f4_b), ("c", box_f4_c)]:
        pp = tmp_dir / f"f4_{k}.pdf"
        pg = tmp_dir / f"f4_{k}.png"
        _crop_pdf(f4_pdf, pp, box)
        _crop_png(f4_png, pg, box)
        parts_pdf.append(pp)
        parts_png.append(pg)

    wi, hi = _compose_horizontal_pdf(parts_pdf, fdir / "fig4_conformal_abc_horiz.pdf", gap_pt=8.0)
    _compose_horizontal_png(parts_png, fdir / "fig4_conformal_abc_horiz.png", gap_px=42)
    _compose_horizontal_pdf(parts_pdf, rdir / "fig4_conformal_abc_horiz.pdf", gap_pt=8.0)
    _compose_horizontal_png(parts_png, rdir / "fig4_conformal_abc_horiz.png", gap_px=42)
    print(f"  {'fig4_conformal_abc_horiz':28s}: {wi:.2f} x {hi:.2f} in")

    # Clean up tmp crops
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    build_all_splits()
