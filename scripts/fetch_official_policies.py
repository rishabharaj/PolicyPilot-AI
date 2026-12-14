"""Download and prepare official Government of India statutory finance PDFs.

Sources (strictly official public portals):
- Ministry of Finance / CGA: General Financial Rules (GFR) 2017 (https://cga.nic.in/)
  - Chapter 2 (General System of Financial Management) + Chapter 12 (T.A. Claims, Advances, Records) + Appendix 1
  - Chapter 6 (Procurement of Goods and Services, Rules 142-206)
- CBIC / GST Council e-Version GST Flyers (https://www.gstcouncil.gov.in/e-version-gst-flyers)
  - Tax Invoice and Other Instruments in GST
  - Input Tax Credit Mechanism
  - Registration under GST Law
  - Reverse Charge Mechanism in GST
  - Integrated Goods and Services Tax (IGST) Act
"""

from __future__ import annotations

import argparse
import ssl
from pathlib import Path

import httpx
import pymupdf

GFR_URL = "https://cga.nic.in/writereaddata/file/GFR2017.pdf"

CBIC_FLYERS: dict[str, str] = {
    "cbic_gst_tax_invoice.pdf": (
        "https://www.gstcouncil.gov.in/sites/default/files/e-version-gst-flyers/"
        "Tax_Invoice_and_other_new.pdf"
    ),
    "cbic_gst_input_tax_credit.pdf": (
        "https://www.gstcouncil.gov.in/sites/default/files/e-version-gst-flyers/"
        "Input%20Tax%20Credit%20Mechanism-050819.pdf"
    ),
    "cbic_gst_registration.pdf": (
        "https://www.gstcouncil.gov.in/sites/default/files/e-version-gst-flyers/"
        "Registration_under_GST_Law_new.pdf"
    ),
    "cbic_gst_reverse_charge.pdf": (
        "https://www.gstcouncil.gov.in/sites/default/files/e-version-gst-flyers/"
        "Reverse%20charge%20Mechanism.pdf"
    ),
    "cbic_gst_igst_act.pdf": (
        "https://www.gstcouncil.gov.in/sites/default/files/e-version-gst-flyers/"
        "51_GST_Flyer_Chapter21.pdf"
    ),
}

# 0-based page indices inside official GFR2017.pdf
GFR_EXPENDITURE_PAGES = list(range(9, 15)) + list(range(92, 101))  # PDF p.10-15 (Ch.2) + p.93-101 (Ch.12 & App.1)
GFR_PROCUREMENT_PAGES = list(range(39, 56))  # PDF p.40-56 (Ch.6 Rules 142-206)

LEGACY_SYNTHETIC_FILES = ("expense_policy.pdf", "gst_guide.pdf", "po_policy.pdf")


def _download_pdf(client: httpx.Client, url: str) -> bytes:
    resp = client.get(url)
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise ValueError(f"Expected PDF response from {url}, got {resp.headers.get('content-type')}")
    return resp.content


def _extract_gfr_pages(gfr_bytes: bytes, page_indices: list[int], dest: Path) -> int:
    with pymupdf.open(stream=gfr_bytes, filetype="pdf") as src:
        out = pymupdf.open()
        for idx in page_indices:
            out.insert_pdf(src, from_page=idx, to_page=idx)
        out.save(dest)
        count = len(out)
        out.close()
    return count


def fetch_official_policies(
    output_dir: Path = Path("data/policies"),
    cache_dir: Path | None = None,
    clean_legacy: bool = True,
) -> dict[str, int]:
    """Download official Indian statutory finance PDFs and extract relevant GFR chapters."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if clean_legacy:
        for old_name in LEGACY_SYNTHETIC_FILES:
            old_path = output_dir / old_name
            if old_path.exists():
                old_path.unlink()

    ctx = ssl.create_default_context()
    gfr_cache_path = cache_dir / "GFR2017.pdf" if cache_dir else None

    with httpx.Client(verify=ctx, follow_redirects=True, timeout=45.0) as client:
        if gfr_cache_path and gfr_cache_path.exists():
            gfr_bytes = gfr_cache_path.read_bytes()
        else:
            gfr_bytes = _download_pdf(client, GFR_URL)
            if gfr_cache_path:
                gfr_cache_path.parent.mkdir(parents=True, exist_ok=True)
                gfr_cache_path.write_bytes(gfr_bytes)

        page_counts: dict[str, int] = {}
        page_counts["gfr2017_expenditure_rules.pdf"] = _extract_gfr_pages(
            gfr_bytes,
            GFR_EXPENDITURE_PAGES,
            output_dir / "gfr2017_expenditure_rules.pdf",
        )
        page_counts["gfr2017_procurement_rules.pdf"] = _extract_gfr_pages(
            gfr_bytes,
            GFR_PROCUREMENT_PAGES,
            output_dir / "gfr2017_procurement_rules.pdf",
        )

        for filename, url in CBIC_FLYERS.items():
            dest = output_dir / filename
            pdf_bytes = _download_pdf(client, url)
            dest.write_bytes(pdf_bytes)
            with pymupdf.open(dest) as doc:
                page_counts[filename] = len(doc)

    return page_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch official Government of India finance PDFs.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/policies"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    counts = fetch_official_policies(output_dir=args.output_dir, cache_dir=args.cache_dir)
    for fname, pages in sorted(counts.items()):
        print(f"{fname}: {pages} pages")


if __name__ == "__main__":
    main()
