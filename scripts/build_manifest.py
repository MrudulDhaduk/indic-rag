"""Rebuild data/manifest.json from a curated list of public source pages.

    python scripts/build_manifest.py            # resolve PDF links, write manifest

The curated list below is the editorial decision (which documents are in the
corpus). This script only resolves each human-facing page to its direct PDF
link, so the manifest can be regenerated when a regulator re-uploads a file.
Existing sha256 values are dropped for entries whose URL changed.
"""

from __future__ import annotations

import html
import re
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from indic_rag.corpus.download import USER_AGENT  # noqa: E402
from indic_rag.corpus.manifest import DocEntry, Manifest, load_manifest, save_manifest  # noqa: E402

RBI_MD = "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={}"
RBI_FAQ_EN = "https://www.rbi.org.in/commonman/Upload/English/FAQs/PDFs/{}"
RBI_FAQ_HI = "https://www.rbi.org.in/commonman/Upload/Hindi/FAQs/PDFs/{}"
SEBI = "https://www.sebi.gov.in/legal/{}"

# (id, RBI master-direction page id)
RBI_DIRECTIONS = [
    ("rbi-kyc-directions-2025", 13141),
    ("rbi-credit-debit-cards-2025", 13155),
    ("rbi-interest-rate-deposits-2025", 13157),
    ("rbi-internal-ombudsman-2026", 13271),
    ("rbi-responsible-business-conduct-2025", 13140),
    ("rbi-wilful-defaulters-2025", 13144),
    ("rbi-fraud-risk-management-2026", 13641),
    ("rbi-outsourcing-risks-2025", 13139),
    ("rbi-priority-sector-lending-2025", 12799),
    ("rbi-exchange-notes-coins", 13362),
    ("rbi-counterfeit-notes", 13361),
    ("rbi-e-mandate-framework-2026", 13374),
    ("rbi-payment-aggregators", 12896),
    ("rbi-prepaid-payment-instruments", 12156),
]

# (id, language, file name, title)
RBI_FAQS = [
    ("rbi-faq-kyc-en", "en", "KYC09062025.pdf", "FAQs on Know Your Customer (KYC)"),
    ("rbi-faq-ombudsman-en", "en", "RBIOS01072026.pdf",
     "FAQs on the Reserve Bank - Integrated Ombudsman Scheme"),
    ("rbi-faq-digital-rupee-en", "en", "DIGITALRUPEE09012025.pdf",
     "FAQs on Central Bank Digital Currency (Digital Rupee / e₹)"),
    ("rbi-faq-indian-currency-en", "en", "INDIANCURRENCY15042025.pdf", "FAQs on Indian Currency"),
    ("rbi-faq-atm-en", "en", "FAQATM04072025.pdf", "FAQs on ATM / White Label ATM"),
    ("rbi-faq-udgam-en", "en", "FAQonUDGAMPortal.pdf",
     "FAQs on UDGAM Portal (Unclaimed Deposits)"),
    ("rbi-faq-kyc-hi", "hi", "FAQKYC09062025_H.pdf",
     "अपने ग्राहक को जानिए (केवाईसी) पर अक्सर पूछे जाने वाले प्रश्न"),
    ("rbi-faq-ombudsman-hi", "hi", "RBIOS01072026_HML.pdf",
     "रिज़र्व बैंक - एकीकृत ओम्बड्समैन योजना पर अक्सर पूछे जाने वाले प्रश्न"),
    ("rbi-faq-digital-rupee-hi", "hi", "DigitalRupee09012025_MLH.pdf",
     "केंद्रीय बैंक डिजिटल मुद्रा (डिजिटल रुपया / e₹) पर अक्सर पूछे जाने वाले प्रश्न"),
    ("rbi-faq-indian-currency-hi", "hi", "FAQINDIANCURRENCY_HIN.pdf",
     "भारतीय मुद्रा पर अक्सर पूछे जाने वाले प्रश्न"),
    ("rbi-faq-atm-hi", "hi", "FAQATM04072025_H.pdf",
     "एटीएम / व्हाइट लेबल एटीएम पर अक्सर पूछे जाने वाले प्रश्न"),
    ("rbi-faq-udgam-hi", "hi", "HUDGAM05032024.pdf",
     "उद्गम (UDGAM) पोर्टल पर अक्सर पूछे जाने वाले प्रश्न"),
    ("rbi-faq-priority-sector-hi", "hi", "FAQPSL08052025_HINDI.pdf",
     "प्राथमिकता-प्राप्त क्षेत्र को उधार पर अक्सर पूछे जाने वाले प्रश्न"),
    ("rbi-faq-microfinance-hi", "hi", "MICRO30072025E_HINDI.pdf",
     "माइक्रोफाइनेंस ऋणों पर अक्सर पूछे जाने वाले प्रश्न"),
    ("rbi-faq-cheque-hi", "hi", "HCheque07012026.pdf",
     "चेक समाशोधन पर अक्सर पूछे जाने वाले प्रश्न"),
]

# (id, doc_type, path under /legal/, published)
SEBI_DOCS = [
    ("sebi-mc-investment-advisers-2026", "master_circular",
     "master-circulars/feb-2026/master-circular-for-investment-advisers_99569.html", None),
    ("sebi-mc-research-analysts-2026", "master_circular",
     "master-circulars/feb-2026/master-circular-for-research-analysts_99571.html", None),
    ("sebi-mc-portfolio-managers-2025", "master_circular",
     "master-circulars/jul-2025/master-circular-for-portfolio-managers_95347.html", None),
    ("sebi-accredited-investors-review-2026", "circular",
     "circulars/nov-2026/review-of-the-framework-for-accredited-investors_105618.html",
     "2026-11-05"),
    ("sebi-kyc-proi-clients-2026", "circular",
     "circulars/nov-2026/review-of-know-your-client-process-for-individual-person-resident-"
     "outside-india-clients_105603.html", "2026-11-04"),
    ("sebi-credit-risk-o-meter-2026", "circular",
     "circulars/oct-2026/introduction-of-credit-risk-o-meter-as-an-additional-disclosure-"
     "mechanism-for-debt-securities_105081.html", "2026-10-07"),
    ("sebi-project-jagrook-2026", "circular",
     "circulars/oct-2026/display-of-investor-awareness-message-s-by-stock-brokers-on-their-"
     "trading-apps-and-websites-under-project-jagrook_104858.html", "2026-10-01"),
    ("sebi-ra-call-records-2026", "circular",
     "circulars/oct-2026/review-of-regulatory-requirement-for-maintenance-of-call-records-of-"
     "institutional-clients-by-research-analysts-or-research-entities_105400.html", "2026-10-23"),
]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<.*?>", "", text))).strip()


def _get(client: httpx.Client, url: str) -> str:
    for attempt in range(4):
        try:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def resolve_rbi_direction(client: httpx.Client, doc_id: str, page_id: int) -> DocEntry:
    page = RBI_MD.format(page_id)
    text = _get(client, page)
    pdf = re.search(r"https?://rbidocs\.rbi\.org\.in/rdocs/notification/PDFs/[^\"' >]+\.pdf", text,
                    flags=re.I)
    title = re.search(r"tableheader[\"']?>\s*<b>(.*?)</b>", text, flags=re.S | re.I)
    if not pdf or not title:
        raise RuntimeError(f"could not resolve {page}")
    return DocEntry(id=doc_id, regulator="RBI", title=_clean(title.group(1)), language="en",
                    doc_type="master_direction", source_page=page, url=pdf.group(0))


def resolve_sebi(client: httpx.Client, doc_id: str, doc_type: str, path: str,
                 published: str | None) -> DocEntry:
    page = SEBI.format(path)
    text = _get(client, page)
    pdf = re.search(r"https://www\.sebi\.gov\.in/sebi_data/attachdocs/[^\"' >&]+\.pdf", text)
    title = re.search(r"<h1[^>]*>(.*?)</h1>", text, flags=re.S | re.I)
    if not pdf or not title:
        raise RuntimeError(f"could not resolve {page}")
    return DocEntry(id=doc_id, regulator="SEBI", title=_clean(title.group(1)), language="en",
                    doc_type=doc_type, source_page=page, url=pdf.group(0), published=published)


def main() -> None:
    out = Path("data/manifest.json")
    old = {d.id: d for d in load_manifest(out).documents} if out.exists() else {}
    docs: list[DocEntry] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60,
                      follow_redirects=True) as client:
        for doc_id, page_id in RBI_DIRECTIONS:
            docs.append(resolve_rbi_direction(client, doc_id, page_id))
            print("resolved", doc_id)
            time.sleep(0.5)
        for doc_id, lang, fname, title in RBI_FAQS:
            base = RBI_FAQ_EN if lang == "en" else RBI_FAQ_HI
            listing = ("https://www.rbi.org.in/commonman/English/Scripts/FAQs.aspx" if lang == "en"
                       else "https://www.rbi.org.in/commonman/Hindi/Scripts/FAQs.aspx")
            docs.append(DocEntry(id=doc_id, regulator="RBI", title=title, language=lang,
                                 doc_type="faq", source_page=listing, url=base.format(fname)))
        for doc_id, doc_type, path, published in SEBI_DOCS:
            docs.append(resolve_sebi(client, doc_id, doc_type, path, published))
            print("resolved", doc_id)
            time.sleep(0.5)
    for doc in docs:  # keep checksums when the URL is unchanged
        prev = old.get(doc.id)
        if prev and prev.url == doc.url:
            doc.sha256, doc.bytes = prev.sha256, prev.bytes
    save_manifest(Manifest(documents=docs), out)
    print(f"wrote {out} with {len(docs)} documents")


if __name__ == "__main__":
    main()
