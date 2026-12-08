"""Generate SpendFlow AI synthetic corporate policy PDFs in data/policies/.

Creates three structured 5-8 page (target 6 pages) PDF documents:
- expense_policy.pdf
- gst_guide.pdf
- po_policy.pdf
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DEFAULT_OUTPUT_DIR = Path("data/policies")

# Font search candidates supporting Unicode Indian Rupee glyph (U+20B9)
_REGULAR_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/calibri.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
)

_BOLD_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/segoeuib.ttf"),
    Path("C:/Windows/Fonts/calibrib.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
)


def _register_unicode_fonts() -> tuple[str, str]:
    """Register Unicode TTF regular and bold fonts capable of rendering ₹."""
    regular_name = "PolicySans"
    bold_name = "PolicySans-Bold"

    regular_path = next((p for p in _REGULAR_FONT_CANDIDATES if p.exists()), None)
    bold_path = next((p for p in _BOLD_FONT_CANDIDATES if p.exists()), None)

    if regular_path is None:
        raise RuntimeError(
            "No Unicode TTF font supporting '₹' found. Install DejaVu Sans or Arial."
        )

    if regular_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(regular_name, str(regular_path)))

    if bold_path is not None:
        if bold_name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(bold_name, str(bold_path)))
    else:
        bold_name = regular_name

    return regular_name, bold_name


@dataclass(frozen=True)
class SectionSpec:
    heading: str
    paragraphs: tuple[str, ...]
    table: tuple[list[list[str]], list[float] | None] | None = None
    page_break_before: bool = False


@dataclass(frozen=True)
class PolicyDocumentSpec:
    filename: str
    doc_title: str
    doc_code: str
    effective_date: str
    owner: str
    summary: str
    sections: tuple[SectionSpec, ...]


def _build_policy_specs() -> tuple[PolicyDocumentSpec, ...]:
    po_policy = PolicyDocumentSpec(
        filename="po_policy.pdf",
        doc_title="SpendFlow AI — Corporate Purchase Order (PO) Policy",
        doc_code="POL-PROC-001 (v3.2)",
        effective_date="FY 2026-27",
        owner="Corporate Procurement & Finance Governance",
        summary=(
            "This Purchase Order (PO) Policy governs vendor commitments, requisition approvals, "
            "three-way invoice matching, and non-PO emergency exceptions across SpendFlow AI. "
            "All personnel, contractors, and budget owners must adhere to the mandatory ₹10,000 "
            "Purchase Order boundary and approval controls defined herein."
        ),
        sections=(
            SectionSpec(
                heading="Section 1.1: Purpose, Scope & Mandatory Governance",
                paragraphs=(
                    "SpendFlow AI enforces standardized procurement controls to protect working capital, "
                    "ensure vendor due diligence, and guarantee complete auditability across operating expenses "
                    "and capital purchases. This policy applies to all full-time employees, department heads, "
                    "cost-center owners, and subsidiaries procuring external goods or services.",
                    "PolicyPilot AI serves strictly as a read-only policy advisory tool for employees and finance "
                    "teams. Neither PolicyPilot AI nor informal email threads can issue Purchase Orders, initiate "
                    "vendor payments, release disbursements, or override finance approval workflows.",
                    "Every commercial engagement with an external supplier must be evaluated against the monetary "
                    "Purchase Order threshold prior to order placement, contract signature, or service start date. "
                    "Retroactive Purchase Orders created after delivery or invoicing are treated as compliance "
                    "exceptions subject to Finance Controller review.",
                ),
            ),
            SectionSpec(
                heading="Section 1.2: Core Definitions & Procurement Roles",
                paragraphs=(
                    "Purchase Order (PO): A formal, sequentially numbered commercial commitment issued through "
                    "the SpendFlow Procurement Portal specifying supplier details, GSTIN, itemized quantities, "
                    "unit prices, delivery milestones, and approved cost center.",
                    "Goods Receipt Note (GRN) / Service Confirmation: Electronic confirmation recorded by the "
                    "requesting team verifying that physical goods were delivered in satisfactory condition or "
                    "contracted services were rendered per statement of work.",
                    "Authorized Approvers: Budget accountability follows the Delegation of Authority (DoA) matrix. "
                    "Approvers cannot self-approve requisitions they initiated or where a conflict of interest exists.",
                ),
            ),
            SectionSpec(
                heading="Section 2.1: Mandatory Purchase Order Threshold (Above ₹10,000)",
                page_break_before=True,
                paragraphs=(
                    "A formal approved Purchase Order (PO) is MANDATORY for all purchases strictly ABOVE ₹10,000 "
                    "(> ₹10,000) in total transaction value inclusive of applicable taxes and ancillary fees. "
                    "No employee may instruct a vendor to supply goods or commence services exceeding ₹10,000 "
                    "without an approved PO number in hand.",
                    "Boundary Clarification for Exact ₹10,000 Purchases: Because a Purchase Order is mandatory "
                    "only for purchases strictly above ₹10,000 (> ₹10,000), a legitimate standalone purchase of "
                    "exactly ₹10,000 or less (<= ₹10,000) does NOT require a Purchase Order. Purchases at or "
                    "below ₹10,000 are settled under the Corporate Expense Policy and corporate card rules, "
                    "provided they remain within the applicable category cap and carry an itemized receipt.",
                    "Vendor invoices strictly above ₹10,000 received by Accounts Payable without a valid, "
                    "pre-approved PO reference will be placed on automatic payment hold until a formal No-PO "
                    "compliance waiver is approved by the Finance Controller or CFO.",
                ),
                table=(
                    [
                        ["Transaction Value Tier", "PO Required?", "Primary Workflow", "Required Approvals"],
                        ["Up to ₹10,000 (<= ₹10,000, including exact ₹10,000)", "No (Exempt)", "Expense Policy / Corp Card", "Auto-approve if valid & <= ₹10,000"],
                        ["₹10,001 to ₹50,000", "Yes (Mandatory)", "Standard Purchase Requisition", "Dept Manager + Finance Reviewer"],
                        ["₹50,001 to ₹2,50,000", "Yes (Mandatory)", "Competitive Quote + PO", "VP / Dept Head + Finance Controller"],
                        ["Above ₹2,50,000 (> ₹2,50,000)", "Yes (Mandatory)", "RFP / Legal Review + PO", "CFO + Procurement Head"],
                    ],
                    [44 * mm, 26 * mm, 44 * mm, 50 * mm],
                ),
            ),
            SectionSpec(
                heading="Section 2.2: Tax-Inclusive Valuation & Recurring Commitments",
                paragraphs=(
                    "For evaluating the ₹10,000 PO boundary, transaction value is measured on the gross total "
                    "commitment including GST, shipping, installation, and setup charges. For example, a software "
                    "or equipment order with a base price of ₹9,000 plus 18% GST equals ₹10,620 gross and "
                    "therefore exceeds ₹10,000, making a Purchase Order mandatory.",
                    "Annual or multi-month recurring subscriptions must be evaluated using the total committed "
                    "contract term value rather than a single monthly installment. Where an annual SaaS commitment "
                    "exceeds ₹10,000 in aggregate, an annual Blanket PO must be issued at contract inception.",
                ),
            ),
            SectionSpec(
                heading="Section 3.1: Emergency Non-PO Exception (< ₹10,000)",
                page_break_before=True,
                paragraphs=(
                    "SpendFlow AI permits a narrowly scoped Emergency Non-PO Exception ONLY for urgent, "
                    "unplanned operational incidents where the total purchase value is strictly less than "
                    "₹10,000 (< ₹10,000) and delaying procurement for a standard workflow would cause immediate "
                    "business interruption, safety risk, or production downtime.",
                    "Strict Eligibility Boundaries: The emergency non-PO exception CANNOT be used for purchases "
                    "of ₹10,000 or higher, routine office replenishment, planned marketing events, or vendor "
                    "onboarding convenience. Any urgent purchase above ₹10,000 must go through the expedited "
                    "Same-Day Emergency PO queue approved electronically by Finance.",
                    "Post-Incident Documentation: Employees utilizing the < ₹10,000 emergency exception must "
                    "submit a written incident justification, Director or VP email acknowledgment, and itemized "
                    "tax invoice into the procurement log within 48 hours of the transaction.",
                ),
                table=(
                    [
                        ["Exception Control", "Mandatory Requirement"],
                        ["Maximum Transaction Value", "Strictly under ₹10,000 (< ₹10,000)"],
                        ["Qualifying Scenarios", "Production outage, urgent facility safety repair, critical transit failure"],
                        ["Sign-Off Authority", "Director or VP written confirmation prior to or within 24 hours"],
                        ["Retroactive Logging SLA", "Must be logged with itemized receipt within 48 hours"],
                    ],
                    [56 * mm, 108 * mm],
                ),
            ),
            SectionSpec(
                heading="Section 3.2: Anti-Splitting & Threshold Circumvention Prohibition",
                paragraphs=(
                    "Structuring or splitting a single procurement requirement into multiple requisitions, "
                    "invoices, or corporate card charges of ₹10,000 or less to avoid Purchase Order issuance "
                    "or executive approval is strictly prohibited.",
                    "Automated duplicate-vendor monitoring flags consecutive invoices from the same supplier "
                    "within a 14-day rolling window whose cumulative total exceeds ₹10,000. Confirmed split "
                    "transactions result in immediate revocation of auto-approval privileges and escalation "
                    "to Internal Audit.",
                ),
            ),
            SectionSpec(
                heading="Section 4.1: Vendor Onboarding, KYC & GSTIN Validation",
                page_break_before=True,
                paragraphs=(
                    "Before a Purchase Order can be issued to a new supplier, the vendor must complete "
                    "digital onboarding via the Supplier Portal. Mandatory KYC records include legal entity "
                    "name, Permanent Account Number (PAN), cancelled bank cheque or IFSC bank verification, "
                    "registered business address, and MSME Udyam certificate where applicable.",
                    "Mandatory GSTIN Verification: In alignment with the SpendFlow AI GST Guide, vendor and "
                    "company 15-character GSTIN verification is mandatory for all vendor engagements where "
                    "total invoice value exceeds ₹10,000 (> ₹10,000). Accounts Payable must verify active "
                    "GST registration status prior to releasing PO-backed payments.",
                    "Security & Privacy Handling: Sensitive individual vendor PAN and Aadhaar documents are "
                    "stored exclusively in encrypted Finance KYC vaults and must never be pasted into unredacted "
                    "chat logs, public tickets, or shared spreadsheets.",
                ),
            ),
            SectionSpec(
                heading="Section 4.2: Competitive Quotes & Vendor Selection Standards",
                paragraphs=(
                    "To ensure fair market pricing, SpendFlow AI mandates tiered competitive bidding based "
                    "on total PO commitment:",
                    "1) ₹10,001 to ₹50,000: Minimum one written formal quotation from an onboarded vendor, "
                    "benchmarked against historical catalog pricing.",
                    "2) ₹50,001 to ₹2,50,000: Minimum two independent written quotations evaluated on total "
                    "cost of ownership, SLA terms, and GST credit eligibility.",
                    "3) Above ₹2,50,000: Minimum three competitive bids or structured RFP overseen by "
                    "Procurement, with sole-source waivers requiring written CFO sign-off.",
                ),
            ),
            SectionSpec(
                heading="Section 5.1: Three-Way Matching & Accounts Payable Settlement",
                page_break_before=True,
                paragraphs=(
                    "All PO-backed vendor invoices undergo mandatory Three-Way Matching before payment release. "
                    "Accounts Payable reconciles: (a) the approved Purchase Order, (b) the recorded Goods "
                    "Receipt Note (GRN) or Service Acceptance Certificate, and (c) the Supplier Tax Invoice.",
                    "Discrepancy Tolerance: Quantity variances are not permitted without a GRN update. Unit "
                    "price or total invoice variances exceeding 5% or ₹2,500 (whichever is lower) trigger an "
                    "automated AP hold requiring a formal PO amendment prior to payment scheduling.",
                    "Standard vendor payment terms are Net 30 days from receipt of a matched, GST-compliant "
                    "tax invoice unless shorter statutory MSME timelines (15–45 days) apply.",
                ),
                table=(
                    [
                        ["Match Document", "Owner", "Key Verified Attributes"],
                        ["Purchase Order (PO)", "Procurement / Cost Center", "Approved amount, vendor ID, GSTIN, line items, cost center"],
                        ["Goods Receipt Note (GRN)", "Requesting Department", "Delivered quantity, service completion date, quality sign-off"],
                        ["Vendor Tax Invoice", "Supplier / Accounts Payable", "PO number, HSN/SAC, GST slab (0/5/12/18/28%), tax & invoice total"],
                    ],
                    [44 * mm, 44 * mm, 76 * mm],
                ),
            ),
            SectionSpec(
                heading="Section 5.2: PO Amendments, Blanket POs & Closure",
                paragraphs=(
                    "Any scope expansion, unit rate increase, or term extension that pushes an existing PO "
                    "beyond the 5% / ₹2,500 tolerance requires a formal PO Amendment routed through the same "
                    "DoA approval tier corresponding to the revised total commitment.",
                    "Blanket POs may be established for up to 12 months with recurring infrastructure, cloud, "
                    "logistics, or office facility vendors. Monthly drawdowns against a Blanket PO do not require "
                    "separate POs provided cumulative spend stays within the approved Blanket PO ceiling.",
                ),
            ),
            SectionSpec(
                heading="Section 6.1: Non-Compliance, Audits & Document Retention",
                page_break_before=True,
                paragraphs=(
                    "Violations of this Purchase Order Policy include: committing to spend above ₹10,000 "
                    "without a prior PO, splitting orders to stay at or below ₹10,000, misusing the < ₹10,000 "
                    "emergency non-PO exception for routine purchases, or approving invoices with missing "
                    "three-way match documentation.",
                    "Remediation Path: First-time procedural breaches require written cost-center justification "
                    "and Finance Controller sign-off before vendor payment release. Repeated violations within "
                    "a 12-month period are escalated to Department Leadership and Internal Audit.",
                    "Statutory Retention: All Purchase Orders, competitive quotes, GRNs, amendments, and "
                    "matched vendor invoices are archived digitally in immutable storage for 8 financial years "
                    "to satisfy statutory tax and corporate audit requirements.",
                ),
                table=(
                    [
                        ["Audit Control Metric", "Policy Standard"],
                        ["PO Mandatory Threshold", "Strictly above ₹10,000 (> ₹10,000)"],
                        ["Exact ₹10,000 Purchase", "No PO required (Expense Policy applies unless split)"],
                        ["Emergency Non-PO Cap", "Strictly below ₹10,000 (< ₹10,000) + 48-hour log"],
                        ["Three-Way Match Tolerance", "Lower of 5% or ₹2,500"],
                        ["Record Retention Period", "8 Financial Years"],
                    ],
                    [62 * mm, 102 * mm],
                ),
            ),
        ),
    )

    expense_policy = PolicyDocumentSpec(
        filename="expense_policy.pdf",
        doc_title="SpendFlow AI — Corporate Expense & Reimbursement Policy",
        doc_code="POL-EXP-002 (v4.0)",
        effective_date="FY 2026-27",
        owner="Corporate Finance & People Operations",
        summary=(
            "This Corporate Expense Policy defines category spending limits, the ₹10,000 global "
            "auto-approval cap, receipt verification standards, travel and hospitality guidelines, "
            "and reimbursement SLAs for SpendFlow AI employees."
        ),
        sections=(
            SectionSpec(
                heading="Section 1.1: Purpose, Eligibility & Reimbursement Principles",
                paragraphs=(
                    "SpendFlow AI reimburses employees for reasonable, necessary, and properly documented "
                    "business expenses incurred while performing authorized company duties. Employees are "
                    "expected to exercise sound fiscal judgment and treat company funds with the same care "
                    "as personal resources.",
                    "All expense claims must be submitted through the SpendFlow Expense Portal accompanied by "
                    "itemized merchant invoices. PolicyPilot AI assists employees in checking policy limits and "
                    "rules prior to submission; it operates strictly in read-only advisory mode and cannot "
                    "approve expenses, bypass category caps, or disburse reimbursements.",
                    "Employees must separate personal and business charges on receipts. Any non-business item "
                    "appearing on a shared bill must be explicitly itemized and excluded from the claimed total.",
                ),
            ),
            SectionSpec(
                heading="Section 1.2: Global Auto-Approve Cap (₹10,000) & Approval Workflow",
                paragraphs=(
                    "Global Auto-Approve Cap: SpendFlow AI enforces a global auto-approve cap of ₹10,000 "
                    "per expense submission. Valid expense claims up to and including ₹10,000 (<= ₹10,000) "
                    "that remain strictly within the applicable category cap, include a legible itemized "
                    "receipt, and pass automated duplicate and GST checks are automatically approved without "
                    "waiting for manual manager queue review.",
                    "Claims Exceeding ₹10,000: Any expense claim strictly above ₹10,000 (> ₹10,000) — even "
                    "within a higher category cap such as Travel (₹20,000), Software & SaaS (₹25,000), "
                    "Hardware (₹35,000), or Cloud & Infra (₹50,000) — exits auto-approval and requires manual "
                    "Manager plus Finance approval.",
                    "Interaction with PO Policy: In addition to manual expense approval, any third-party vendor "
                    "purchase strictly above ₹10,000 (> ₹10,000) requires an approved prior Purchase Order "
                    "under PO Policy Section 2.1 unless covered under pre-approved employee travel booking.",
                ),
            ),
            SectionSpec(
                heading="Section 2.1: Expense Category Caps & Threshold Matrix",
                page_break_before=True,
                paragraphs=(
                    "Each corporate expense category carries an explicit maximum spending cap per claim/event. "
                    "Claims exceeding a category cap are rejected automatically unless written pre-approval "
                    "from Finance and the Department VP was obtained prior to incurring the cost.",
                    "The table below establishes the authoritative SpendFlow AI category limits alongside "
                    "the global ₹10,000 auto-approve boundary and mandatory PO interaction:",
                ),
                table=(
                    [
                        ["Expense Category", "Category Cap", "Global Auto-Approve Cap", "Additional Approval / PO Rule"],
                        ["Meals", "₹5,000", "₹10,000 (capped at ₹5,000)", "Auto-approved <= ₹5,000 with attendee list"],
                        ["Travel", "₹20,000", "₹10,000", "Manual Manager + Finance approval if > ₹10,000"],
                        ["Office Supplies", "₹10,000", "₹10,000", "Auto-approved <= ₹10,000; PO if > ₹10,000"],
                        ["Software & SaaS", "₹25,000", "₹10,000", "IT clearance + Manual approval & PO if > ₹10,000"],
                        ["Cloud & Infra", "₹50,000", "₹10,000", "Eng Lead + Finance approval & PO if > ₹10,000"],
                        ["Hardware", "₹35,000", "₹10,000", "IT Asset tag + Manual approval & PO if > ₹10,000"],
                    ],
                    [34 * mm, 26 * mm, 42 * mm, 62 * mm],
                ),
            ),
            SectionSpec(
                heading="Section 2.2: Interpreting Category Caps vs Auto-Approve Cap",
                paragraphs=(
                    "Category Caps represent the maximum reimbursable ceiling for that spend type, whereas "
                    "the ₹10,000 Global Auto-Approve Cap determines whether a claim can clear automatically "
                    "without manual reviewer sign-off.",
                    "Example 1 (Meals): Meals are capped at ₹5,000. Because ₹5,000 is below the ₹10,000 "
                    "global auto-approve cap, a compliant ₹4,200 team dinner claim auto-approves, whereas a "
                    "₹6,000 meal claim exceeds the Meals cap and requires pre-approved exception.",
                    "Example 2 (Hardware or Travel): A ₹18,000 domestic flight + hotel travel claim is within "
                    "the ₹20,000 Travel cap, but because ₹18,000 exceeds the ₹10,000 global auto-approve cap, "
                    "it routes to Manager and Finance approval rather than auto-approving.",
                ),
            ),
            SectionSpec(
                heading="Section 3.1: Meals & Client Hospitality Standards",
                page_break_before=True,
                paragraphs=(
                    "Business meals — including working team lunches, late-evening overtime meals, and client "
                    "hospitality — are capped at ₹5,000 per claim. Individual daily meal subsistence during "
                    "authorized outstation travel is subject to ₹1,500 per day within the overall ₹5,000 meal "
                    "event cap.",
                    "Mandatory Meal Documentation: Claims must include the itemized restaurant tax invoice "
                    "(not merely a card swipe slip), date, business purpose, and full names/organizations of all "
                    "attendees. In-town solo meals without travel or approved overtime are non-reimbursable.",
                    "Client entertainment involving modest beverages is allowed only when an external client "
                    "representative is hosted and the combined bill stays within the ₹5,000 Meals cap.",
                ),
            ),
            SectionSpec(
                heading="Section 3.2: Domestic & International Travel Guidelines",
                paragraphs=(
                    "Travel expenses are capped at ₹20,000 per trip claim for standard domestic business travel "
                    "(economy airfare, AC rail, airport transfers, local ride-share/cabs, and mid-tier hotel "
                    "accommodation). Employees must book economy-class flights at least 7 days in advance "
                    "whenever schedule permits.",
                    "Hotel & Lodging Limits: Standard tier-1 city hotel accommodation is benchmarked up to "
                    "₹6,500 per night excluding taxes, bundled within the overall ₹20,000 travel claim cap. "
                    "Room service, minibar, laundry (for trips under 4 nights), and pay-per-view entertainment "
                    "are personal charges.",
                    "International travel or domestic multi-city itineraries projected above ₹20,000 must be "
                    "booked directly via the Corporate Travel Desk with VP pre-authorization and a Purchase Order.",
                ),
            ),
            SectionSpec(
                heading="Section 4.1: Office Supplies & Hardware Procurement",
                page_break_before=True,
                paragraphs=(
                    "Office Supplies (stationery, printer consumables, desk organizers, whiteboard kits, and "
                    "ergonomic accessories) are capped at ₹10,000 per claim. Since the Office Supplies cap "
                    "matches the ₹10,000 global auto-approve cap, compliant claims up to ₹10,000 auto-approve "
                    "and do not require a Purchase Order.",
                    "Hardware Purchases (external monitors, mechanical keyboards, docking stations, webcams, "
                    "headsets, and surge protectors) carry a category cap of ₹35,000. All hardware items above "
                    "₹5,000 must be registered with IT Asset Management within 5 business days of delivery.",
                    "Because hardware claims exceeding ₹10,000 surpass both the ₹10,000 global auto-approve "
                    "cap and the ₹10,000 PO boundary, employees buying hardware above ₹10,000 (up to ₹35,000) "
                    "must secure a prior Purchase Order and Manager + Finance approval. Standard laptops and "
                    "workstations exceeding ₹35,000 are provisioned exclusively by IT Procurement.",
                ),
            ),
            SectionSpec(
                heading="Section 4.2: Software, SaaS & Cloud Infrastructure Rules",
                paragraphs=(
                    "Software & SaaS expenses (IDE licenses, design subscriptions, analytics plugins, and "
                    "team productivity seats) are capped at ₹25,000 per claim. All SaaS tools handling customer "
                    "or financial data require InfoSec clearance prior to card purchase.",
                    "Cloud & Infrastructure expenses (AWS, Google Cloud Platform, Azure sandbox workloads, "
                    "testing clusters, and domain/TLS certificates) are capped at ₹50,000 per claim and "
                    "require Engineering Lead confirmation that cost-alert budgets are active.",
                    "Both Software & SaaS (cap ₹25,000) and Cloud & Infra (cap ₹50,000) remain subject to the "
                    "₹10,000 global auto-approve cap and the > ₹10,000 Purchase Order rule for vendor orders.",
                ),
            ),
            SectionSpec(
                heading="Section 5.1: Receipts, GSTIN Capture & Submission Deadlines",
                page_break_before=True,
                paragraphs=(
                    "Itemized Receipts: Original merchant tax invoices or digital PDFs showing vendor name, "
                    "date, line items, and taxes are mandatory for all claims above ₹500. Credit card "
                    "authorization slips alone are insufficient for tax compliance.",
                    "GSTIN Mandate Above ₹10,000: Whenever any reimbursable tax invoice totals strictly above "
                    "₹10,000 (> ₹10,000), the invoice MUST display both the supplier's valid 15-character GSTIN "
                    "and SpendFlow AI's corporate GSTIN to protect Input Tax Credit eligibility.",
                    "Submission Window: Expense reports must be submitted within 30 calendar days of the "
                    "transaction date. Claims submitted between 31 and 60 days require Finance exception review; "
                    "claims older than 60 calendar days are forfeited unless approved in writing by a VP.",
                ),
            ),
            SectionSpec(
                heading="Section 5.2: Non-Reimbursable Items & Split-Claim Prohibition",
                paragraphs=(
                    "Non-Reimbursable Expenses include: personal leisure travel, family or guest travel add-ons, "
                    "traffic or parking fines, personal grooming, gym memberships, standalone alcohol purchases, "
                    "luxury cabin upgrades, cryptocurrency or gift cards, and home utility bills lacking an "
                    "approved remote-work stipend scheme.",
                    "Split-Claim Prohibition: Employees may not split a single purchase or meal bill into "
                    "multiple smaller claims to stay under the ₹5,000 Meals cap, the ₹10,000 global "
                    "auto-approve cap, or the ₹10,000 PO requirement.",
                ),
            ),
            SectionSpec(
                heading="Section 6.1: Reimbursement SLA, Audit Sampling & Escalation",
                page_break_before=True,
                paragraphs=(
                    "Reimbursement SLA: Approved expense claims finalized by Wednesday 17:00 IST are "
                    "disbursed within 7 business days via direct payroll bank transfer or corporate card "
                    "settlement. Rejected claims return immediately to the employee with specific deficiency codes.",
                    "Compliance Audit Sampling: Finance conducts automated duplicate-receipt screening on 100% "
                    "of claims and random human audit verification on 15% of auto-approved claims (<= ₹10,000). "
                    "Falsified receipts or intentional policy abuse may result in disciplinary action.",
                    "Dispute Escalation: Employees who believe a valid claim was wrongly declined may submit "
                    "an escalation ticket to Finance Operations within 10 business days referencing the exact "
                    "Policy Section number and attaching supporting correspondence.",
                ),
                table=(
                    [
                        ["Operational Control", "Expense Policy Standard"],
                        ["Global Auto-Approve Cap", "₹10,000 (<= ₹10,000 within category cap)"],
                        ["Receipt Requirement Threshold", "Mandatory itemized invoice > ₹500"],
                        ["Invoice GSTIN Requirement", "Mandatory when invoice total > ₹10,000"],
                        ["Submission Deadline", "30 calendar days (hard cutoff 60 days without VP waiver)"],
                        ["Reimbursement Settlement SLA", "7 business days post-approval"],
                    ],
                    [62 * mm, 102 * mm],
                ),
            ),
        ),
    )

    gst_guide = PolicyDocumentSpec(
        filename="gst_guide.pdf",
        doc_title="SpendFlow AI — Corporate GST & Tax Invoice Compliance Guide",
        doc_code="POL-TAX-003 (v2.5)",
        effective_date="FY 2026-27",
        owner="Corporate Taxation & Accounts Payable",
        summary=(
            "This Corporate GST Guide outlines Indian Goods and Services Tax (GST) compliance standards "
            "for SpendFlow AI procurement and employee expense workflows, covering the > ₹10,000 GSTIN "
            "threshold, all five GST slabs (0%, 5%, 12%, 18%, 28%), Input Tax Credit (ITC), HSN/SAC coding, "
            "and monthly GSTR-2B reconciliation."
        ),
        sections=(
            SectionSpec(
                heading="Section 1.1: Statutory Scope & Governance",
                paragraphs=(
                    "SpendFlow AI complies strictly with the Central Goods and Services Tax (CGST) Act, "
                    "Integrated Goods and Services Tax (IGST) Act, and State GST rules across all Indian "
                    "operating entities. Accurate tax invoice validation directly protects SpendFlow AI's "
                    "Input Tax Credit (ITC) claims and avoids statutory interest or penalties.",
                    "This guide applies to all vendor invoices processed under the Purchase Order Policy as "
                    "well as employee-paid corporate invoices submitted under the Expense Policy. PolicyPilot AI "
                    "answers GST compliance questions from this document in read-only mode and cannot modify "
                    "accounting entries or file GST returns.",
                ),
            ),
            SectionSpec(
                heading="Section 1.2: Mandatory GSTIN Threshold (Invoices Above ₹10,000)",
                paragraphs=(
                    "Mandatory GSTIN Rule: A valid 15-character Goods and Services Tax Identification Number "
                    "(GSTIN) MUST be printed on the tax invoice whenever the total invoice value is strictly "
                    "ABOVE ₹10,000 (> ₹10,000). Both the supplier's active GSTIN and SpendFlow AI's state-specific "
                    "corporate GSTIN must appear clearly on the document.",
                    "Boundary Clarification: Invoices with a gross total of ₹10,000 or less (<= ₹10,000, "
                    "including exact ₹10,000) are exempt from mandatory company-GSTIN rejection if procured "
                    "from a small retail supplier, although capturing GSTIN is still recommended whenever the "
                    "vendor is GST-registered so ITC can be claimed.",
                    "Any invoice strictly above ₹10,000 missing a valid 15-character GSTIN (or displaying "
                    "an inactive/cancelled GSTIN on the GST portal) will be rejected by Accounts Payable and "
                    "cannot be reimbursed until the vendor issues a compliant B2B tax invoice.",
                ),
            ),
            SectionSpec(
                heading="Section 2.1: Indian GST Rate Slabs (0%, 5%, 12%, 18%, 28%)",
                page_break_before=True,
                paragraphs=(
                    "SpendFlow AI validates vendor tax calculations against the five official Indian GST "
                    "rate slabs: 0%, 5%, 12%, 18%, and 28%. Finance reviewers and automated OCR validators "
                    "compare the billed GST rate against the HSN or SAC category before clearing payment.",
                    "The 18% GST slab represents the standard corporate rate applicable to most SaaS, cloud, "
                    "IT consulting, electronics, and professional services procured by SpendFlow AI.",
                ),
                table=(
                    [
                        ["GST Slab", "Representative Corporate Categories", "ITC Availability"],
                        ["0% (Exempt / Nil)", "Printed books, technical journals, essential unbranded staples", "Not applicable (no tax charged)"],
                        ["5%", "Economy air travel, cab/rail transport (standard), essential supplies", "Available if B2B invoice compliant (restricted for cab unless specified)"],
                        ["12%", "Business-class air travel, select telecom/office peripherals, processed food", "Available when business-use & B2B GSTIN present"],
                        ["18% (Standard)", "Software & SaaS, Cloud/Infra, IT hardware/monitors, consulting, hotels (<= ₹7,500)", "Full ITC available with compliant B2B invoice & GSTR-2B match"],
                        ["28% (Luxury / Demerit)", "Luxury automobiles, high-end luxury durables, aerated beverages", "Mostly blocked under Section 17(5) CGST Act"],
                    ],
                    [26 * mm, 76 * mm, 62 * mm],
                ),
            ),
            SectionSpec(
                heading="Section 2.2: 15-Character GSTIN Structure & Mandatory Invoice Fields",
                paragraphs=(
                    "Every valid Indian GSTIN follows a strict 15-character alphanumeric structure: "
                    "Positions 1–2 represent the two-digit State Code (e.g., 27 for Maharashtra, 29 for Karnataka); "
                    "Positions 3–12 embed the entity's 10-character PAN; Position 13 indicates entity registration "
                    "count; Position 14 is the letter 'Z' by default; and Position 15 is an alphanumeric checksum.",
                    "Privacy & Security Note: While standalone 10-character PAN numbers and 12-digit Aadhaar "
                    "numbers are treated as sensitive PII and redacted in logs and chat histories, valid "
                    "15-character corporate GSTINs (such as 27AABCS1429B1ZS) are public B2B tax identifiers "
                    "and are preserved intact for tax verification.",
                    "Mandatory Tax Invoice Fields: Supplier legal name & GSTIN, sequential invoice number "
                    "(<= 16 chars), invoice date, SpendFlow AI billing name & GSTIN, Place of Supply, HSN/SAC "
                    "code, taxable base value, CGST/SGST or IGST rate and amount, and grand invoice total.",
                ),
            ),
            SectionSpec(
                heading="Section 3.1: Input Tax Credit (ITC) Eligibility Criteria",
                page_break_before=True,
                paragraphs=(
                    "Under Section 16 of the CGST Act, SpendFlow AI may claim Input Tax Credit (ITC) on "
                    "qualifying business purchases only when ALL five statutory conditions are satisfied:",
                    "1) Possession of a valid B2B Tax Invoice or Debit Note carrying both vendor and SpendFlow AI GSTINs.",
                    "2) Physical receipt of goods or completion of underlying services (verified via GRN or receipt).",
                    "3) Actual tax remittance to the government by the supplier and accurate reporting in GSTR-1.",
                    "4) Appearance of the matched invoice in SpendFlow AI's auto-drafted GSTR-2B statement.",
                    "5) Settlement of the supplier invoice within 180 days from the invoice date (failing which "
                    "claimed ITC must be reversed with statutory interest).",
                ),
            ),
            SectionSpec(
                heading="Section 3.2: Blocked Credits Under Section 17(5)",
                paragraphs=(
                    "Certain legitimate corporate expenses incur GST on the merchant bill yet remain legally "
                    "ineligible for Input Tax Credit under Section 17(5) of the CGST Act ('Blocked Credits'). "
                    "Accounts Payable books these tax amounts as part of the department expense cost rather "
                    "than recoverable GST asset.",
                    "Key Blocked Credits: Food, beverages, and outdoor catering (including most Meals expenses "
                    "under the ₹5,000 cap); club or fitness memberships; travel benefits extended to employees "
                    "on personal vacation; motor vehicles with seating capacity <= 13 persons (unless used for "
                    "specified taxable supplies); and works contract services for immovable office construction.",
                ),
            ),
            SectionSpec(
                heading="Section 4.1: Intra-State (CGST + SGST) vs Inter-State (IGST)",
                page_break_before=True,
                paragraphs=(
                    "GST tax component breakdown depends on Place of Supply relative to the supplier's "
                    "registered state:",
                    "Intra-State Supply (Supplier state == SpendFlow AI billing state): The applicable GST slab "
                    "is split equally into Central GST (CGST) and State GST (SGST). For example, an 18% SaaS "
                    "or consulting invoice within Karnataka charges 9% CGST + 9% SGST.",
                    "Inter-State Supply (Supplier state != SpendFlow AI billing state): Integrated GST (IGST) "
                    "is charged at the full composite slab rate (e.g., 18% IGST on a Mumbai vendor billing "
                    "SpendFlow AI's Bengaluru office).",
                ),
                table=(
                    [
                        ["Transaction Geography", "Tax Components Charged", "Example on ₹20,000 (18% Slab)"],
                        ["Intra-State (Same State)", "CGST (50%) + SGST (50%)", "9% CGST (₹1,800) + 9% SGST (₹1,800) = ₹23,600"],
                        ["Inter-State (Cross State)", "IGST (100%)", "18% IGST (₹3,600) = ₹23,600"],
                        ["Import of Services (Foreign SaaS)", "Reverse Charge IGST (18%)", "SpendFlow AI self-assesses 18% IGST under RCM"],
                    ],
                    [50 * mm, 50 * mm, 64 * mm],
                ),
            ),
            SectionSpec(
                heading="Section 4.2: HSN & SAC Code Verification Standards",
                paragraphs=(
                    "Every B2B tax invoice must quote the proper Harmonized System of Nomenclature (HSN) code "
                    "for physical goods or Services Accounting Code (SAC) for services. Suppliers with annual "
                    "aggregate turnover above ₹5 crore must display at least 6-digit HSN/SAC codes.",
                    "Common Corporate Codes: SAC 998314 / 998315 for Cloud & SaaS subscriptions (18%), "
                    "SAC 998311 for IT consulting (18%), HSN 8471 for laptops/workstations/computing hardware "
                    "(18%), HSN 8528 for computer monitors (18%), and SAC 9964 for passenger transport (5%/12%).",
                ),
            ),
            SectionSpec(
                heading="Section 5.1: Reverse Charge Mechanism (RCM) & Credit/Debit Notes",
                page_break_before=True,
                paragraphs=(
                    "Reverse Charge Mechanism (RCM): For specified supplies — notably Goods Transport Agency "
                    "(GTA) freight services, legal services from advocates/law firms, and imports of software "
                    "or cloud services from overseas vendors lacking Indian GST registration — SpendFlow AI "
                    "as recipient must self-assess and pay GST (typically 18% IGST on foreign SaaS imports) "
                    "directly to the government via cash ledger.",
                    "Credit & Debit Notes: Price reductions, returned hardware, or post-invoice discounts "
                    "require a GST Credit Note referencing the original invoice number and adjusting tax "
                    "proportionally. Credit notes must be recorded prior to the statutory November 30 cutoff "
                    "following the close of the financial year.",
                ),
            ),
            SectionSpec(
                heading="Section 5.2: GSTR-2B Reconciliation, AP Holds & Archival",
                paragraphs=(
                    "Monthly Reconciliation: Corporate Taxation reconciles the purchase register against "
                    "GSTR-2B by the 14th of every month. Invoices missing from GSTR-2B, invoices above "
                    "₹10,000 lacking SpendFlow AI's GSTIN, or invoices with mismatched HSN/GST slabs are "
                    "placed on vendor compliance hold.",
                    "E-Invoicing Mandate: Suppliers crossing statutory e-invoicing turnover thresholds must "
                    "include a valid Invoice Reference Number (IRN) and signed QR code on all B2B tax invoices; "
                    "invoices lacking a mandatory IRN are invalid for ITC and rejected automatically.",
                    "Retention: All GST tax invoices, RCM self-invoices, e-way bills, and GSTR-2B "
                    "reconciliation workpapers are archived securely for 8 financial years.",
                ),
                table=(
                    [
                        ["GST Compliance Control", "SpendFlow AI Standard"],
                        ["Mandatory GSTIN Threshold", "Total invoice strictly above ₹10,000 (> ₹10,000)"],
                        ["Official GST Rate Slabs", "0%, 5%, 12%, 18%, 28%"],
                        ["Standard SaaS / Cloud / Hardware Slab", "18% (CGST 9% + SGST 9% or IGST 18%)"],
                        ["Monthly GSTR-2B Reconciliation", "Completed by 14th of following month"],
                        ["Invoice Payment Cutoff for ITC", "Within 180 days of invoice date"],
                    ],
                    [62 * mm, 102 * mm],
                ),
            ),
            SectionSpec(
                heading="Section 6.1: Vendor Hold Remediation, Penalties & Audit Escalation",
                page_break_before=True,
                paragraphs=(
                    "When Accounts Payable places an invoice on GST Compliance Hold — such as for a missing "
                    "GSTIN on an invoice above ₹10,000, incorrect GST rate slab application, or GSTR-2B "
                    "non-reflection — the vendor must issue a revised GST-compliant tax invoice or credit/debit "
                    "note within 15 business days.",
                    "Employees submitting expense claims above ₹10,000 without SpendFlow AI's corporate "
                    "GSTIN printed on the tax invoice risk reimbursement delay until a corrected B2B invoice "
                    "is obtained from the merchant.",
                    "Statutory Penalties & Interest: Unreconciled ITC claims expose the company to 18%–24% "
                    "annual statutory interest plus tax audit penalties. Repeated vendor GSTR-1 non-filing "
                    "across two consecutive quarters triggers suspension of vendor onboarding privileges "
                    "until Tax Compliance clears the supplier.",
                ),
                table=(
                    [
                        ["Exception Type", "Resolution Action", "Escalation Owner"],
                        ["Missing GSTIN on invoice > ₹10,000", "Hold AP payout; request corrected B2B tax invoice", "Accounts Payable & Tax Team"],
                        ["Incorrect GST slab billed (non-0/5/12/18/28%)", "Reject invoice; supplier issues credit note & re-bills", "Corporate Taxation"],
                        ["Invoice missing in GSTR-2B by 14th", "Withhold GST tax portion until supplier files GSTR-1", "Vendor Manager & Tax Lead"],
                    ],
                    [54 * mm, 66 * mm, 44 * mm],
                ),
            ),
        ),
    )

    return (expense_policy, gst_guide, po_policy)


def _draw_page_chrome(canvas, doc, doc_title: str, doc_code: str) -> None:
    canvas.saveState()
    page_num = canvas.getPageNumber()
    width, height = A4

    # Header bar
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, height - 15 * mm, width - 18 * mm, height - 15 * mm)

    canvas.setFont(doc._policy_bold_font, 8.5)
    canvas.setFillColor(colors.HexColor("#0F172A"))
    canvas.drawString(18 * mm, height - 12.5 * mm, doc_title)

    canvas.setFont(doc._policy_regular_font, 8)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.drawRightString(width - 18 * mm, height - 12.5 * mm, doc_code)

    # Footer bar
    canvas.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
    canvas.drawString(
        18 * mm,
        9.5 * mm,
        "PolicyPilot AI | SpendFlow AI Corporate Policy Corpus (Read-Only Reference)",
    )
    canvas.drawRightString(width - 18 * mm, 9.5 * mm, f"Page {page_num}")
    canvas.restoreState()


def generate_single_pdf(spec: PolicyDocumentSpec, output_dir: Path) -> Path:
    """Render one PolicyDocumentSpec to a multi-page PDF and verify page count."""
    regular_font, bold_font = _register_unicode_fonts()
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / spec.filename

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PolicyTitle",
        parent=styles["Title"],
        fontName=bold_font,
        fontSize=17,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "PolicyMeta",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334155"),
        spaceAfter=10,
    )
    summary_style = ParagraphStyle(
        "PolicySummary",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#1E293B"),
        backColor=colors.HexColor("#F1F5F9"),
        borderColor=colors.HexColor("#CBD5E1"),
        borderWidth=0.75,
        borderPadding=8,
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "PolicySectionHeading",
        parent=styles["Heading2"],
        fontName=bold_font,
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#0F4C81"),
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "PolicyBody",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=10.2,
        leading=14.8,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=7,
    )
    table_cell_style = ParagraphStyle(
        "PolicyTableCell",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=8.8,
        leading=11.8,
        textColor=colors.HexColor("#0F172A"),
    )
    table_header_style = ParagraphStyle(
        "PolicyTableHeader",
        parent=styles["Normal"],
        fontName=bold_font,
        fontSize=9.0,
        leading=12.0,
        textColor=colors.white,
    )

    doc = SimpleDocTemplate(
        str(target_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
        title=spec.doc_title,
        author=spec.owner,
    )
    doc._policy_regular_font = regular_font  # type: ignore[attr-defined]
    doc._policy_bold_font = bold_font  # type: ignore[attr-defined]

    story: list[object] = [
        Paragraph(spec.doc_title, title_style),
        Paragraph(
            f"<b>Document ID:</b> {spec.doc_code} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Effective:</b> {spec.effective_date} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Owner:</b> {spec.owner}",
            meta_style,
        ),
        Paragraph(spec.summary, summary_style),
    ]

    for section in spec.sections:
        if section.page_break_before:
            story.append(PageBreak())
        story.append(Paragraph(section.heading, heading_style))
        for para in section.paragraphs:
            story.append(Paragraph(para, body_style))

        if section.table is not None:
            raw_rows, col_widths = section.table
            formatted_rows = []
            for row_idx, row in enumerate(raw_rows):
                cell_style = table_header_style if row_idx == 0 else table_cell_style
                formatted_rows.append([Paragraph(cell, cell_style) for cell in row])

            tbl = Table(formatted_rows, colWidths=col_widths, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F4C81")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(Spacer(1, 4))
            story.append(tbl)
            story.append(Spacer(1, 10))

    doc.build(
        story,  # type: ignore[arg-type]
        onFirstPage=lambda c, d: _draw_page_chrome(c, d, spec.doc_title, spec.doc_code),
        onLaterPages=lambda c, d: _draw_page_chrome(c, d, spec.doc_title, spec.doc_code),
    )
    return target_path


def generate_all_policies(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, int]:
    """Generate all 3 SpendFlow AI policy PDFs and return {filename: page_count}."""
    results: dict[str, int] = {}
    for spec in _build_policy_specs():
        pdf_path = generate_single_pdf(spec, output_dir)
        with pymupdf.open(pdf_path) as pdf_doc:
            results[spec.filename] = len(pdf_doc)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SpendFlow AI synthetic corporate policy PDFs."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated PDFs (default: data/policies)",
    )
    args = parser.parse_args()

    page_counts = generate_all_policies(args.output_dir)
    for filename, pages in page_counts.items():
        print(f"Generated {args.output_dir / filename} ({pages} pages)")
        if not (5 <= pages <= 8):
            raise RuntimeError(f"{filename} has {pages} pages; expected 5-8 pages.")


if __name__ == "__main__":
    main()
