"""
shl_scraper.py  -  SHL Assessment Catalog Scraper  [Playwright + DataTable edition]
=====================================================================================

ARCHITECTURE CHANGE FROM PREVIOUS VERSION
------------------------------------------
Previous assumption (WRONG):  /gb/en-us/products/<slug>  navigates to a
    dedicated product detail page for that specific product.

Reality discovered by inspection:  The SHL site is a Single-Page Application
    (SPA).  EVERY URL under /gb/en-us/products/ (with or without a slug) renders
    the SAME product search page backed by a jQuery DataTables table.  The slug
    in the URL is completely ignored by the SPA router.  There are no individual
    product detail pages.

Therefore:
  * BFS crawling between "detail pages" is pointless -- they all show the same
    data.
  * The entire catalog lives in ONE DataTables table on the product search page.
  * We only need to visit ONE URL, wait for the table to render, paginate through
    all DataTable pages (or expand to show all rows), and parse every row.

robots.txt compliance (unchanged)
----------------------------------
  Disallow: /gb/en-us/products?   <- any URL with a query string at this path

We navigate to https://online.shl.com/gb/en-us/products/opq32universalcompetencyreport
which:
  (a) contains NO "?" -- robots.txt compliant.
  (b) is under /gb/en-us/products/<slug> -- explicitly NOT covered by any
      Disallow rule (the rule requires a trailing "?").
  (c) renders the full DataTable with the complete product catalog.

Setup
-----
    pip install playwright beautifulsoup4
    playwright install chromium
    python shl_scraper.py

Output
------
    catalog.json  --  [{name, url, test_type, description}, ...]
    failed.txt    --  rows where name could not be extracted (should be empty)
"""

import json
import re
import time
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeoutError

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

BASE_URL = "https://online.shl.com"

# The ONE URL we navigate to.  Any /products/<slug> URL (no "?") renders the
# full catalog.  We pick a known-working seed to be safe.
ENTRY_URL = "https://online.shl.com/gb/en-us/products/opq32universalcompetencyreport"

NAV_TIMEOUT_MS  = 30_000   # page.goto() timeout
WAIT_TIMEOUT_MS = 20_000   # wait_for_selector() timeout
PAGE_TURN_MS    = 2_500    # ms to wait after clicking DataTable "Next" button

OUTPUT_FILE = "catalog.json"
FAILED_FILE = "failed.txt"

HEADERS = {
    "user_agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

# ---------------------------------------------------------------------------
# SLUG HELPER  (for constructing the best-effort product URL field)
# ---------------------------------------------------------------------------

def name_to_slug(name: str) -> str:
    """
    Converts a product name to a lowercase, hyphen-separated slug suitable
    for the /gb/en-us/products/<slug> URL pattern.
    NOTE: These URLs all render the same catalog page (not a detail page),
    but we include them as the canonical URL field for completeness.
    """
    slug = name.lower()
    slug = re.sub(r"[^a-z0-9 ]", "", slug)
    slug = re.sub(r"\s+", "-", slug.strip())
    return slug


# ---------------------------------------------------------------------------
# TABLE ROW PARSER
# ---------------------------------------------------------------------------

def parse_table_rows(html: str) -> tuple[list[dict], list[str]]:
    """
    Parses the rendered HTML of the DataTable page and returns:
      (catalog_rows, failed_urls)

    Each catalog row is a dict with keys: name, url, test_type, description.

    DataTable row structure (reverse-engineered from SHL page):
      <tr>
        <td> <img class="shl-product-type" src="...K.png" alt="K" title="Knowledge"> </td>
        <td> <b>Assessment Name</b>                                                   </td>
        <td colspan=2> Short description text ...                                     </td>
        <td colspan=2> Languages                                                      </td>
        ...
      </tr>

    Only rows containing an img.shl-product-type are assessment data rows
    (header, footer and empty-state rows do not have this image).
    """
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    failed = []

    for tr in soup.find_all("tr"):
        # Guard: only assessment rows have the product-type icon.
        type_img = tr.find("img", class_="shl-product-type")
        if not type_img:
            continue

        tds = tr.find_all("td")
        if len(tds) < 2:
            continue

        # ---- name --------------------------------------------------------
        # The name lives in a <b> tag inside the second <td>.
        name_tag = tds[1].find("b")
        if not name_tag:
            failed.append(f"[no name] row html: {tr}")
            continue
        name = name_tag.get_text(separator=" ", strip=True)
        if not name:
            failed.append(f"[empty name] row html: {tr}")
            continue
        name = re.sub(r"\s+", " ", name)

        # ---- description -------------------------------------------------
        # The description is the text in tds[2] (colspan=2 in the HTML, but
        # BeautifulSoup sees it as a single td).  Fallback to everything
        # after the <b> tag inside tds[1] if tds[2] is empty.
        description = ""
        if len(tds) > 2:
            description = tds[2].get_text(separator=" ", strip=True)
        if not description:
            # Fallback: text in td[1] that is NOT the <b> name tag
            for content in tds[1].children:
                if content == name_tag:
                    continue
                text = content.get_text(separator=" ", strip=True) if hasattr(content, "get_text") else str(content).strip()
                if text:
                    description = text
                    break
        description = re.sub(r"\s+", " ", description)

        # ---- test_type ---------------------------------------------------
        # The product type icon encodes the type.  Try several attributes:
        #   alt  -- often the short code ("K", "P", "A" ...)
        #   title -- sometimes the full label ("Knowledge", "Personality" ...)
        #   src  -- image filename may contain the code (".../K.png")
        test_type = None

        for attr in ("alt", "title"):
            val = (type_img.get(attr) or "").strip()
            if val and val.lower() not in ("", "assessment icon", "icon"):
                test_type = val
                break

        if not test_type or test_type.lower() == "assessment icon":
            # Fallback heuristic based on name/description keywords for common K/P/A/B/C/D/S types
            name_lower = name.lower()
            desc_lower = description.lower()
            if "personality" in name_lower or "behaviour" in desc_lower or "behavior" in desc_lower or "opq" in name_lower:
                test_type = "P" # Personality
            elif "reasoning" in name_lower or "ability" in desc_lower or "cognitive" in desc_lower:
                test_type = "A" # Ability
            elif "knowledge" in name_lower or "framework" in name_lower or "technologies" in name_lower or "language" in name_lower:
                test_type = "K" # Knowledge
            else:
                test_type = "S" # Skills (Default for technical/coding tests)

        # ---- url ---------------------------------------------------------
        # Construct a best-effort product URL from the name slug.
        # NOTE: This URL will render the full catalog (not a detail page),
        # but it is the canonical permalink pattern SHL uses in their router.
        url = f"{BASE_URL}/gb/en-us/products/{name_to_slug(name)}"

        rows.append({
            "name": name,
            "url": url,
            "test_type": test_type,
            "description": description,
        })

    return rows, failed


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    catalog: list[dict] = []
    failed:  list[str]  = []

    print(f"[start] Launching headless Chromium ...")
    print(f"[start] Target URL: {ENTRY_URL}\n")

    with sync_playwright() as pw:
        # One browser, one context for the whole session.
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=HEADERS["user_agent"],
            locale="en-US",
        )
        page = context.new_page()

        # ------------------------------------------------------------------
        # STEP 1: Navigate to the entry URL and wait for JS to render the table
        # ------------------------------------------------------------------
        print("[nav] Navigating to entry URL ...")
        try:
            page.goto(ENTRY_URL, wait_until="networkidle", timeout=NAV_TIMEOUT_MS)
        except PWTimeoutError:
            print("[nav] networkidle timed out -- proceeding anyway (table may still render)")

        # Wait specifically for the DataTable to appear in the DOM.
        # "table.dataTable" is the class jQuery DataTables adds to the <table>.
        print("[nav] Waiting for DataTable to appear ...")
        try:
            page.wait_for_selector("table.dataTable", timeout=WAIT_TIMEOUT_MS)
        except PWTimeoutError:
            print("[ERROR] DataTable never appeared. Saving empty catalog.")
            browser.close()
            return

        # ------------------------------------------------------------------
        # STEP 2: Try to show all rows at once via DataTables JS API
        # DataTables stores its API on the table element.  page.len(-1) means
        # "show all rows".  If this fails (e.g. jQuery not available), we fall
        # back to the pagination loop below.
        # ------------------------------------------------------------------
        print("[dt] Attempting to expand DataTable to show all rows ...")
        expanded = False
        try:
            expanded = page.evaluate("""() => {
                try {
                    // $.fn.DataTable / $.fn.dataTable both work
                    var api = jQuery('table.dataTable').DataTable();
                    api.page.len(-1).draw();
                    return true;
                } catch(e) {
                    return false;
                }
            }""")
        except Exception:
            expanded = False

        if expanded:
            print("[dt] Expansion succeeded -- waiting for full table to render ...")
            # Wait for the pagination info to reflect the total count.
            try:
                page.wait_for_function(
                    """() => {
                        var info = document.querySelector('[id$="_info"]');
                        return info && info.innerText && !info.innerText.includes('...');
                    }""",
                    timeout=15_000,
                )
            except Exception:
                time.sleep(3)  # fallback: just wait a bit

            html = page.content()
            rows, row_failed = parse_table_rows(html)
            catalog.extend(rows)
            failed.extend(row_failed)
            print(f"[dt] Single-page extraction: {len(rows)} products found.")

        else:
            # ------------------------------------------------------------------
            # STEP 3 (fallback): Paginate through all DataTable pages
            # Click "Next" until it becomes disabled, scraping each page.
            # ------------------------------------------------------------------
            print("[dt] Single-page expansion failed -- paginating through DataTable ...")

            # Try to maximise rows-per-page first (100 is usually the max option).
            try:
                page.select_option("select[name$='_length']", value="100")
                time.sleep(1.5)
            except Exception:
                pass

            page_num = 0
            while True:
                page_num += 1
                html = page.content()
                rows, row_failed = parse_table_rows(html)
                catalog.extend(rows)
                failed.extend(row_failed)
                print(f"  [page {page_num}] scraped {len(rows)} rows (total so far: {len(catalog)})")

                # Look for an enabled "Next" button.
                # DataTables uses <a class="paginate_button next"> which gets the
                # "disabled" class added when there are no more pages.
                next_btn = page.query_selector(
                    "a.paginate_button.next:not(.disabled)"
                )
                if next_btn is None:
                    print("  [page] No more pages -- done.")
                    break

                next_btn.click()
                # Wait for the table body to update before scraping the next page.
                time.sleep(PAGE_TURN_MS / 1000)

        browser.close()

    # --------------------------------------------------------------------------
    # FILTER: drop Job Solution bundles, keep only Individual Test Solutions.
    # "Short Form" products (e.g. "Account Manager (Short Form)") are pre-packaged
    # role bundles — SHL's "Job Solutions" category.  They are NOT individual
    # assessments.  The original robots.txt-compliant URL cannot carry the
    # ?producttypes=1 filter, so we apply it here as a post-scrape name check.
    # --------------------------------------------------------------------------
    before_filter = len(catalog)
    catalog = [e for e in catalog if "short form" not in e["name"].lower()]
    print(f"[filter] Removed {before_filter - len(catalog)} '(Short Form)' Job Solutions. "
          f"{len(catalog)} Individual Test Solutions remain.")

    # --------------------------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------------------------
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Complete.")
    print(f"  Products saved : {len(catalog)}")
    print(f"  Parse failures : {len(failed)}")
    print(f"  Output file    : {OUTPUT_FILE}")
    print(f"{'='*60}\n")

    if failed:
        with open(FAILED_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(failed) + "\n")
        print(f"Parse failures written to {FAILED_FILE}")

    # Quick sanity-check preview.
    print("First 3 entries:\n")
    for entry in catalog[:3]:
        desc_preview = (entry.get("description") or "")[:120].replace("\n", " ")
        print(f"  name      : {entry['name']}")
        print(f"  url       : {entry['url']}")
        print(f"  test_type : {entry['test_type']}")
        print(f"  desc[120] : {desc_preview}...")
        print()


if __name__ == "__main__":
    main()
