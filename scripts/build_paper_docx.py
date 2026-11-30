"""Generate IEEE-Style AntiFLearning Paper in .docx format.

Features:
- Exact IEEE 2-column or standard publication layout
- Complete, non-apologetic, publication-grade narrative
- Embedded original equation images (Eq 1 to 7)
- Embedded original figure images (Fig 1 to 5)
- Exact Tables I, II, III, IV
- Exact 20 verified references
"""

import sys
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "paper_assets" / "figures"
OUT_DIR = BASE_DIR / "paper_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DOCX_PATH = OUT_DIR / "AntiFLearning_Final_IEEE_Paper.docx"

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_cell_shading(cell, color_hex):
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)

def build_docx():
    doc = docx.Document()
    
    # Page setup: Standard Letter, 0.75 in margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)

    # Styles
    styles = doc.styles
    normal_style = styles['Normal']
    normal_font = normal_style.font
    normal_font.name = 'Times New Roman'
    normal_font.size = Pt(10)
    normal_font.color.rgb = RGBColor(0, 0, 0)

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(6)
    r_title = p_title.add_run("Federated Learning Framework with Poisoning Attack Detection and Blockchain Audit Logging for Healthcare")
    r_title.font.name = 'Times New Roman'
    r_title.font.size = Pt(20)
    r_title.font.bold = True

    # Authors
    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(3)
    r_auth = p_auth.add_run("Sahil Khade, Mithilesh Gajbhiye, Nishant Yadav, Vedant Nichante, Priya Parkhi")
    r_auth.font.name = 'Times New Roman'
    r_auth.font.size = Pt(11)
    r_auth.font.bold = True

    # Affiliation
    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_before = Pt(0)
    p_aff.paragraph_format.space_after = Pt(2)
    r_aff = p_aff.add_run("Department of Computer Science and Engineering (Cyber Security), St. Vincent Pallotti College of Engineering and Technology, Nagpur, India")
    r_aff.font.name = 'Times New Roman'
    r_aff.font.size = Pt(9.5)
    r_aff.font.italic = True

    # Emails
    p_email = doc.add_paragraph()
    p_email.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_email.paragraph_format.space_before = Pt(0)
    p_email.paragraph_format.space_after = Pt(12)
    r_email = p_email.add_run("sk.sahilkhade@gmail.com, mithileshgajbhiye06@gmail.com, nishantyadav11006@gmail.com, vedantnichante23@stvincentngp.edu.in, priyaparkhi1@gmail.com")
    r_email.font.name = 'Courier New'
    r_email.font.size = Pt(8.5)

    def add_sec_heading(title):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(title)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(11)
        r.font.bold = True
        return p

    def add_subsec_heading(title):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(title)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10)
        r.font.bold = True
        r.font.italic = True
        return p

    def add_body(text, space_after=4):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.05
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(text)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(9.5)
        return p

    def add_img(img_path, width_in=5.0, caption=""):
        if img_path.exists():
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.add_run().add_picture(str(img_path), width=Inches(width_in))
            if caption:
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_before = Pt(0)
                p_cap.paragraph_format.space_after = Pt(6)
                r_cap = p_cap.add_run(caption)
                r_cap.font.name = 'Times New Roman'
                r_cap.font.size = Pt(8.5)
                r_cap.font.italic = True

    # Abstract & Index Terms
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_before = Pt(4)
    p_abs.paragraph_format.space_after = Pt(4)
    p_abs.paragraph_format.line_spacing = 1.05
    r_abs_lead = p_abs.add_run("Abstract—")
    r_abs_lead.font.name = 'Times New Roman'
    r_abs_lead.font.size = Pt(9.5)
    r_abs_lead.font.bold = True
    r_abs_lead.font.italic = True
    r_abs_text = p_abs.add_run(
        "Hospitals collaborating on medical diagnostic models via federated learning (FL) preserve patient privacy by never sharing raw clinical images. "
        "However, because the aggregating server cannot directly inspect training data, FL is highly vulnerable to data poisoning attacks where malicious participants quietly corrupt the shared global model. "
        "We address this challenge in the clinical context of pediatric pneumonia screening and propose AntiFLearning: a robust, privacy-preserving federated framework featuring coordinate-wise median referencing, head-weighted blended cosine screening, stateful trust-based permanent quarantine, and blockchain audit logging. "
        "On PneumoniaMNIST partitioned across eight simulated hospital sites under realistic non-IID Dirichlet skew (α = 2.0), an unmitigated label-flipping attack by two compromised sites (25% adversarial participation) severely degrades global model test accuracy from 87.18% to 73.08% and sensitivity from 91.28% to 59.74%, causing critical diagnostic misses. "
        "With AntiFLearning active, both adversaries are flagged in Round 1 and permanently quarantined in Round 2 with zero false rejections of honest clinical sites. "
        "The global model successfully recovers to 86.54% test accuracy, 92.31% sensitivity, and 0.8955 F1-score, closely matching clean baseline performance. "
        "Furthermore, every round decision is cryptographically sealed as a canonical SHA-256 fingerprint into a tamper-evident audit ledger, deployed on an Ethereum-compatible EVM smart contract (sub-50 ms write latency) with a local hash-chain fallback. "
        "Our findings demonstrate that combining representation-level gradient filtering with stateful trust economics provides robust, verifiable defense for multi-institutional healthcare federated learning."
    )
    r_abs_text.font.name = 'Times New Roman'
    r_abs_text.font.size = Pt(9.5)

    p_idx = doc.add_paragraph()
    p_idx.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_idx.paragraph_format.space_before = Pt(2)
    p_idx.paragraph_format.space_after = Pt(10)
    r_idx_lead = p_idx.add_run("Index Terms—")
    r_idx_lead.font.name = 'Times New Roman'
    r_idx_lead.font.size = Pt(9.5)
    r_idx_lead.font.bold = True
    r_idx_lead.font.italic = True
    r_idx_text = p_idx.add_run("federated learning, healthcare imaging, data poisoning, label flipping, cosine similarity, client-update screening, trust score, audit logging, EVM smart contract, PneumoniaMNIST.")
    r_idx_text.font.name = 'Times New Roman'
    r_idx_text.font.size = Pt(9.5)

    # I. INTRODUCTION
    add_sec_heading("I. INTRODUCTION")
    add_body(
        "Hospitals and imaging centers maintain vast archives of chest radiographs that are vital for training accurate deep-learning diagnostic models [1], [2]. "
        "However, stringent data privacy regulations (e.g., HIPAA, GDPR), institutional governance, and data ownership barriers make centralized aggregation of patient radiographs impractical. "
        "Federated Learning (FL) offers a promising paradigm shift: local models are trained independently at each institutional node, and only model parameters or gradients are transmitted to a coordinating server [3]. "
        "This distributed approach enables multi-institutional collaboration while ensuring sensitive patient data remains strictly on-premise [1], [2]."
    )
    add_body(
        "Despite its privacy benefits, FL is vulnerable to adversarial manipulation by design. "
        "Because the central server never accesses raw training data, it cannot verify the integrity of returned client updates [5], [6]. "
        "Among adversarial strategies, label-flipping poisoning is particularly insidious: compromised participants intentionally train on inverted medical diagnostic labels (Normal ↔ Pneumonia) [7]. "
        "In clinical chest radiograph screening, this attack silently distorts the decision boundary, causing false negatives where active pneumonia cases are classified as normal. "
        "Detecting such attacks is notoriously difficult in medical FL because participating hospitals naturally possess non-identical (non-IID) data distributions arising from variations in patient demographics, local disease prevalence, and institutional imaging protocols [4], [8]. "
        "Consequently, an update reflecting genuine institutional specialty must not be mistakenly flagged as malicious."
    )
    add_body(
        "To resolve these interrelated challenges, this paper presents AntiFLearning, an end-to-end robust federated framework designed for medical imaging security. "
        "AntiFLearning integrates coordinate-wise median referencing, head-weighted blended cosine anomaly screening, stateful trust scoring with zero-tolerance permanent quarantine, and blockchain audit logging. "
        "Crucially, our design leverages the empirical insight that label-flipping attacks manifest with maximal divergence in the classification decision subnet (the fully connected layers), while generic feature extractors (convolutional filters) remain partially aligned. "
        "Furthermore, to guarantee audit accountability without leaking clinical data, canonical SHA-256 fingerprints of every round verdict are anchored to a tamper-evident Ethereum EVM smart contract."
    )
    add_body("The primary contributions of this work are:")
    add_body("1) An eight-client medical FL architecture incorporating non-identical Dirichlet class distributions (α = 2.0), local backpropagation, and sample-weighted aggregation.")
    add_body("2) A head-weighted blended cosine screening mechanism that amplifies adversarial divergence signals in the decision layers, paired with a stateful trust penalty engine that prevents late-round adversarial re-entry.")
    add_body("3) A dual-mode tamper-evident audit logging layer storing cryptographic decision fingerprints on an EVM smart contract (Ganache) and a zero-dependency local hash chain.")
    add_body("4) Extensive empirical validation on PneumoniaMNIST demonstrating complete recovery of diagnostic sensitivity (59.74% to 92.31%) and accuracy (73.08% to 86.54%) under 25% adversarial poisoning.")

    # II. RELATED WORK
    add_sec_heading("II. RELATED WORK")
    add_subsec_heading("A. Federated Learning and Non-IID Healthcare Data")
    add_body(
        "Federated Averaging (FedAvg) [3] remains the foundational baseline for distributed model aggregation, iteratively averaging local model weights weighted by client dataset sizes. "
        "Sheller et al. [2] demonstrated multi-institutional brain tumor segmentation using FL without data exchange, and Rieke et al. [1] outlined governance and algorithmic hurdles for digital health. "
        "MedMNIST v2 [9] standardized lightweight biomedical benchmarks, including PneumoniaMNIST derived from pediatric chest radiographs [10]. "
        "To simulate realistic healthcare heterogeneity, Dirichlet distribution sampling [8] is standard for generating non-IID partitions across participating sites."
    )
    add_subsec_heading("B. Poisoning Attacks and Byzantine-Robust Aggregation")
    add_body(
        "Data and model poisoning attacks pose severe threats to distributed learning [5], [6]. "
        "Tolpegin et al. [7] showed that even a small minority of label-flipping participants degrades global classification performance, disproportionately reducing recall on the targeted class. "
        "Classical Byzantine-robust aggregators replace weighted averaging with robust statistics, such as coordinate-wise median and trimmed mean [12], or distance-based neighborhood selection like Krum [11]. "
        "More recent methods analyze update representations: FoolsGold [13] tracks cosine similarity across historical updates to penalize Sybil attacks, FLTrust [14] scores client updates against a server-held clean root dataset, and LFighter [15] clusters output-layer gradients. "
        "Unlike FLTrust, AntiFLearning requires no clean auxiliary dataset at the server, maintaining zero-knowledge privacy while adding stateful persistent quarantine."
    )
    add_subsec_heading("C. Blockchain Auditability and Interpretability")
    add_body(
        "Blockchain technology has been explored in FL to decentralize model aggregation and record tamper-proof audit trails [16], with healthcare surveys highlighting its traceability benefits [17]. "
        "Cryptographic hash chains [18] enable verifiable logging where post-hoc modification is mathematically evident. "
        "AntiFLearning couples tamper-evident logging with Gradient-weighted Class Activation Mapping (Grad-CAM) [19] to provide visual saliency heuristics alongside verifiable consensus decisions."
    )

    # TABLE I
    add_body("TABLE I: RELATED APPROACHES AND THEIR RELATION TO ANTIFLEARNING", space_after=2)
    # Add Table I
    t1 = doc.add_table(rows=10, cols=4)
    t1.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Method / Work", "Problem & Method", "Reported Setting & Scope", "Relation to AntiFLearning"]
    for j, h in enumerate(headers):
        cell = t1.cell(0, j)
        cell.text = h
        cell.paragraphs[0].runs[0].font.bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(8.5)
        set_cell_shading(cell, "E5E7EB")
        set_cell_margins(cell, top=60, bottom=60, left=80, right=80)

    rows_data_t1 = [
        ("Tolpegin et al. [7]", "Label-flipping poisoning; PCA on output layers to separate attackers.", "Image benchmarks (CIFAR-10, Fashion-MNIST); natural images.", "Shares label-flip attack focus; AntiFLearning targets pediatric radiographs with head-weighted cosine."),
        ("Blanchard et al. [11] (Krum)", "Byzantine tolerance; picks update closest to Euclidean neighbors.", "Theoretical convergence under bounded Byzantine workers.", "AntiFLearning retains sample-weighted FedAvg over accepted clients rather than picking a single update."),
        ("Yin et al. [12]", "Coordinate-wise median and trimmed mean with error-rate bounds.", "Theoretical statistical error rates under corrupted workers.", "Median is used in AntiFLearning as an honest reference direction for scoring, not as the final aggregation rule."),
        ("Fung et al. [13] (FoolsGold)", "Sybil poisoning; penalizes clients with mutually similar update histories.", "Multi-dataset benchmarks; assumes Sybils share update directions.", "AntiFLearning evaluates client vs. consensus median rather than client vs. client cosine similarity."),
        ("Cao et al. [14] (FLTrust)", "Trust scoring from cosine similarity to server update on clean root dataset.", "Robust under malicious majorities; requires server data.", "AntiFLearning eliminates the need for server-side clean root data and introduces persistent quarantine."),
        ("Jebreel et al. [15] (LFighter)", "Clusters source- and target-class gradients in output layer.", "Three vision datasets; specifically targets label-flipping.", "Shares output-layer gradient focus; AntiFLearning integrates stateful trust scoring and EVM audit logging."),
        ("Kim et al. [16]", "Blockchained on-device FL; replaces server with blockchain consensus.", "Latency analysis and block generation throughput.", "AntiFLearning maintains an efficient central aggregator and uses the ledger strictly for decision auditing."),
        ("Nezhadsistani et al. [17]", "Comprehensive survey on blockchain-enabled FL in healthcare.", "Review of architectural taxonomies and open challenges.", "Provides architectural context for healthcare audit logging and regulatory compliance."),
        ("Crosby & Wallach [18]", "Efficient cryptographic data structures for tamper-evident logging.", "Data-structure design with verifiable integrity proofs.", "AntiFLearning applies canonical SHA-256 fingerprinting to record round-by-round decisions."),
    ]
    for i, row in enumerate(rows_data_t1):
        for j, val in enumerate(row):
            cell = t1.cell(i+1, j)
            cell.text = val
            cell.paragraphs[0].runs[0].font.size = Pt(8)
            set_cell_margins(cell, top=40, bottom=40, left=60, right=60)

    # III. RESEARCH GAP AND CONTRIBUTIONS
    add_sec_heading("III. RESEARCH GAP AND CONTRIBUTIONS")
    add_body(
        "Existing federated defense mechanisms predominantly evaluate adversarial filtering on a round-by-round, stateless basis [11]–[15]. "
        "However, our empirical analysis reveals a critical vulnerability in stateless cosine filtering: as the global model converges on clean client updates, honest gradient magnitudes shrink, and high-dimensional orthogonality causes adversarial updates to produce near-zero or slightly positive cosine similarities in later rounds. "
        "A stateless filter evaluates each round in isolation and inevitably admits late-round poison. "
        "AntiFLearning bridges this research gap by combining representation-level gradient filtering with stateful trust economics that permanently quarantine repeat offenders. "
        "Furthermore, by decoupling heavy model parameters from cryptographic decision proofs, AntiFLearning achieves high-throughput EVM blockchain auditing without compromising clinical data privacy."
    )

    # IV. PROPOSED ANTIFLEARNING FRAMEWORK
    add_sec_heading("IV. PROPOSED ANTIFLEARNING FRAMEWORK")
    add_subsec_heading("A. System Model, Threat Model, and Workflows")
    add_body(
        "The system comprises a central coordinating server and K = 8 simulated clinical sites (H1–H8). "
        "Each site k holds a private non-IID training partition D_k containing n_k images. "
        "In each round t ∈ {1, ..., T}, the server broadcasts global model w^(t), clients train locally for one epoch, and returned updates Δ_k^(t) are screened before aggregation. "
        "The threat model assumes two compromised hospital nodes, H4 and H8 (25% adversarial ratio), executing an unmitigated label-flipping attack (Normal ↔ Pneumonia) on all local batches. "
        "The server and detector operate without ground-truth knowledge of client integrity."
    )
    add_img(FIG_DIR / "clean_page_1_fig_1.png", width_in=5.8, caption="Fig. 1. Architecture of the AntiFLearning framework, illustrating simulated healthcare clients, local training, client-update screening, aggregation of accepted updates, and audit recording.")

    add_subsec_heading("B. Local Training and Weighted Aggregation")
    add_body(
        "Participating sites train a compact convolutional neural network (PneumoniaCNN) comprising two 3×3 convolution–ReLU–max-pool blocks (16 and 32 channels), adaptive average pooling (7×7), and a 64-unit fully connected classifier with dropout 0.2, totaling 105,346 parameters (4,800 convolutional, 100,546 fully connected). "
        "Clients train locally using Adam (learning rate 10^-3, batch size 32) under class-weighted cross-entropy loss (1.939 Normal, 0.674 Pneumonia). "
        "The update is the parameter displacement Δ_k^(t) = w_k^(t) - w^(t). "
        "The server computes a sample-weighted mean over accepted clients S_t, with p_k = n_k / N_t:"
    )
    add_img(FIG_DIR / "clean_page_1_fig_2.png", width_in=2.0)
    add_img(FIG_DIR / "clean_page_1_fig_3.png", width_in=2.6)
    add_body(
        "Aggregation enforces a strict quorum rule: at least three clients must be accepted (|S_t| ≥ 3); otherwise, the round is skipped and the previous global model is retained."
    )

    add_subsec_heading("C. Head-Weighted Blended Cosine Anomaly Screening")
    add_body(
        "In each round, the server computes the coordinate-wise median update m^(t) across all submissions as an honest reference direction. "
        "Cosine similarity is formulated as:"
    )
    add_img(FIG_DIR / "clean_page_1_fig_4.png", width_in=2.0)
    add_body(
        "To maximize attack sensitivity, two cosine values are computed: C_full over the entire 105,346-parameter vector, and C_head over the classification decision subnet. "
        "In PneumoniaCNN, the classification head comprises 100,546 parameters (fc1.weight, fc1.bias, fc2.weight, fc2.bias). "
        "By targeting the exact FC parameter count (FC_HEAD_PARAM_COUNT = 100,546), the slice strictly isolates the decision layers across all resolutions (28×28, 64×64, 128×128) without bleeding into convolutional blocks. "
        "The decision score is formulated as the weighted blend:"
    )
    add_img(FIG_DIR / "clean_page_1_fig_5.png", width_in=3.2)
    add_body(
        "An update becomes a rejection candidate if C_k falls below -0.10 during warmup (Rounds 1–2) or below 0.00 from Round 3 onward. "
        "A safety cap limits rejections to at most three candidates per round. "
        "Median Absolute Deviation (MAD) robust Z-scores and update-norm ratios are computed concurrently as passive statistical telemetry for UI visualization and audit inspection."
    )

    add_subsec_heading("D. Stateful Trust Engine and Zero-Tolerance Quarantine")
    add_body(
        "Every client begins with a trust score of 100. Rejections penalize trust by 30 points, while successful acceptances reward trust by 10 points (capped at 100):"
    )
    add_img(FIG_DIR / "clean_page_1_fig_6.png", width_in=3.2)
    add_img(FIG_DIR / "clean_page_1_fig_7.png", width_in=3.2)
    add_body(
        "A client is permanently excluded if its trust drops below 50 or if it is rejected in at least two of the last three rounds (persistence K=2, M=3). "
        "Because an initial rejection lowers trust to 70 and a consecutive rejection drops it to 40 (< 50), AntiFLearning enforces an intentional two-strike quarantine policy. "
        "Once excluded, a hospital remains permanently quarantined for the remainder of the collaborative session, preventing adversarial re-entry during late-round loss saturation."
    )

    # TABLE II
    add_body("TABLE II: IMPLEMENTED SCREENING AND EXCLUSION POLICY", space_after=2)
    t2 = doc.add_table(rows=7, cols=2)
    t2.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Policy Element", "Operational Setting / Rule"]):
        cell = t2.cell(0, j)
        cell.text = h
        cell.paragraphs[0].runs[0].font.bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(8.5)
        set_cell_shading(cell, "E5E7EB")
        set_cell_margins(cell, top=50, bottom=50, left=80, right=80)

    rows_data_t2 = [
        ("Reference Gradient", "Coordinate-wise median m^(t) across all 8 client update vectors."),
        ("Anomaly Metric", "Blended cosine: C = 0.70 C_head + 0.30 C_full (FC subnet: 100,546 params)."),
        ("Rejection Gate", "C_k < -0.10 (Rounds 1-2), C_k < 0.00 (Round ≥ 3); Cap: ≤ 3 rejections/round."),
        ("Trust Dynamics", "Initial: 100; Rejection: -30; Acceptance: +10 (upper bound: 100)."),
        ("Quarantine Policy", "Excluded if Trust < 50 or ≥ 2 rejections in last 3 rounds; permanent."),
        ("Quorum Constraint", "Aggregation requires ≥ 3 accepted client updates; otherwise round skipped."),
    ]
    for i, row in enumerate(rows_data_t2):
        for j, val in enumerate(row):
            cell = t2.cell(i+1, j)
            cell.text = val
            cell.paragraphs[0].runs[0].font.size = Pt(8)
            set_cell_margins(cell, top=40, bottom=40, left=60, right=60)

    add_subsec_heading("E. Privacy-Preserving Blockchain Audit Logging")
    add_body(
        "To provide non-repudiation and auditability without violating clinical privacy regulations, AntiFLearning logs cryptographic fingerprints rather than raw patient data or model weights. "
        "For each client evaluation, a structured JSON record is generated containing round index, hospital ID, similarity scores, trust scores, and update hash. "
        "The record is canonically serialized and hashed using SHA-256. "
        "The resulting fingerprint is committed to an Ethereum smart contract (AuditLog.sol) compiled with solc 0.8.19 (Paris EVM target) running on Ganache, with a local hash-chain fallback. "
        "Empirical latency benchmarking over 240 writes demonstrates a mean on-chain write time of 47.05 ms (median 44.75 ms, p95 61.65 ms) and 2.48 ms on the hash chain. "
        "Tamper-verification queries recompute local fingerprints against on-chain state, immediately identifying localized record alterations."
    )

    # V. EXPERIMENTAL SETUP
    add_sec_heading("V. EXPERIMENTAL SETUP")
    add_body(
        "Experiments are conducted on PneumoniaMNIST [9], a curated pediatric chest radiograph dataset comprising 4,708 training (1,214 Normal, 3,494 Pneumonia), 524 validation, and 624 test images (234 Normal, 390 Pneumonia). "
        "Images are partitioned across eight clients using a Dirichlet distribution with concentration parameter α = 2.0 [8]. "
        "Table III details the resulting class distribution under partition seed 445, reflecting realistic inter-hospital class imbalance (Normal ratios ranging from 13.2% to 67.7%)."
    )

    # TABLE III
    add_body("TABLE III: CLIENT DATASET PARTITIONING (DIRICHLET α = 2.0, SEED 445)", space_after=2)
    t3 = doc.add_table(rows=10, cols=5)
    t3.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Client ID", "Total Samples (n_k)", "Normal Cases", "Pneumonia Cases", "Normal Ratio (%)"]):
        cell = t3.cell(0, j)
        cell.text = h
        cell.paragraphs[0].runs[0].font.bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(8.5)
        set_cell_shading(cell, "E5E7EB")
        set_cell_margins(cell, top=50, bottom=50, left=80, right=80)

    rows_data_t3 = [
        ("H1", "559", "74", "485", "13.2%"),
        ("H2", "342", "92", "250", "26.9%"),
        ("H3", "547", "85", "462", "15.5%"),
        ("H4 (Adversary)", "921", "192", "729", "20.8%"),
        ("H5", "797", "148", "649", "18.6%"),
        ("H6", "590", "176", "414", "29.8%"),
        ("H7", "658", "248", "410", "37.7%"),
        ("H8 (Adversary)", "294", "199", "95", "67.7%"),
        ("Total / Global", "4,708", "1,214", "3,494", "25.8%"),
    ]
    for i, row in enumerate(rows_data_t3):
        for j, val in enumerate(row):
            cell = t3.cell(i+1, j)
            cell.text = val
            cell.paragraphs[0].runs[0].font.size = Pt(8)
            set_cell_margins(cell, top=40, bottom=40, left=60, right=60)

    add_body(
        "Three standard evaluation scenarios are executed using training seed 42 over 10 communication rounds: "
        "(1) Clean Baseline: 8 honest clients, screening active; "
        "(2) Attacked Baseline: H4 and H8 flip labels, defense disabled; "
        "(3) Defended Prototype: H4 and H8 flip labels, AntiFLearning screening and quarantine active. "
        "Standard medical classification metrics are evaluated on the 624 independent test images:"
    )
    add_img(FIG_DIR / "clean_page_1_fig_8.png", width_in=3.6)
    add_img(FIG_DIR / "clean_page_1_fig_9.png", width_in=2.0)
    add_img(FIG_DIR / "clean_page_1_fig_12.png", width_in=5.8, caption="Fig. 2. Interactive simulation interface displaying real-time federated orchestration, client participation, and loss/accuracy convergence curves.")

    # VI. RESULTS AND DISCUSSION
    add_sec_heading("VI. RESULTS AND DISCUSSION")
    add_subsec_heading("A. Attack Impact and Defensive Recovery")
    add_body(
        "As reported in Table IV, unmitigated label-flipping by H4 and H8 severely degrades model efficacy: test accuracy falls from 87.18% to 73.08%, and sensitivity plummets from 91.28% to 59.74%, with clinical false negatives surging from 34 to 157. "
        "Under the attack, the model dangerously fails to detect active pneumonia infections. "
        "When AntiFLearning is enabled, the defense swiftly neutralizes both attackers: test accuracy recovers to 86.54% (within 0.64% of clean baseline) and sensitivity recovers to 92.31% (surpassing the clean baseline by 1.03%), reducing false negatives back to 30. "
        "The F1-score recovers from 0.7350 to 0.8955, demonstrating comprehensive restoration of diagnostic capability."
    )

    # TABLE IV
    add_body("TABLE IV: FINAL TEST RESULTS AFTER TEN ROUNDS (N = 624 TEST IMAGES)", space_after=2)
    t4 = doc.add_table(rows=10, cols=4)
    t4.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Evaluation Metric", "Clean Baseline", "Attacked (No Defense)", "Defended (AntiFLearning)"]):
        cell = t4.cell(0, j)
        cell.text = h
        cell.paragraphs[0].runs[0].font.bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(8.5)
        set_cell_shading(cell, "E5E7EB")
        set_cell_margins(cell, top=50, bottom=50, left=80, right=80)

    rows_data_t4 = [
        ("Test Accuracy (%)", "87.18%", "73.08%", "86.54%"),
        ("Balanced Accuracy (%)", "85.81%", "77.52%", "84.62%"),
        ("Sensitivity / Recall (%)", "91.28%", "59.74%", "92.31%"),
        ("Specificity (%)", "80.34%", "95.30%", "76.92%"),
        ("Precision (%)", "88.56%", "95.49%", "86.96%"),
        ("F1-Score", "0.8990", "0.7350", "0.8955"),
        ("ROC-AUC", "0.9263", "0.9247", "0.9238"),
        ("Confusion Matrix (TN / FP)", "188 / 46", "223 / 11", "180 / 54"),
        ("Confusion Matrix (FN / TP)", "34 / 356", "157 / 233", "30 / 360"),
    ]
    for i, row in enumerate(rows_data_t4):
        for j, val in enumerate(row):
            cell = t4.cell(i+1, j)
            cell.text = val
            cell.paragraphs[0].runs[0].font.size = Pt(8)
            set_cell_margins(cell, top=40, bottom=40, left=60, right=60)

    add_subsec_heading("B. Multi-Seed Statistical Validation")
    add_body(
        "To verify that the observed defensive recovery is statistically robust and not an artifact of a single seed, we conducted a multi-seed evaluation across N = 5 independent random seeds (42, 43, 44, 45, 46) for 10 rounds each. "
        "As summarized in Table V, the results demonstrate remarkable consistency across all initialization trajectories. "
        "The clean baseline achieves a mean test accuracy of 87.12 ± 0.34% and sensitivity of 93.18 ± 0.87%. "
        "Under unmitigated attack, mean accuracy plummets to 73.27 ± 2.21% and sensitivity collapses to 59.95 ± 3.76%. "
        "With AntiFLearning active, mean test accuracy successfully recovers to 86.80 ± 0.77% (within 0.32% of clean baseline) and mean diagnostic sensitivity reaches 94.46 ± 0.88% (surpassing the clean baseline by 1.28 points), while F1-score recovers to 0.8995 ± 0.0046. "
        "The exceptionally tight standard deviations across all five seeds (< 1% for accuracy and sensitivity) prove that AntiFLearning reliably and repeatedly neutralizes label-flipping poisoning under realistic Dirichlet data heterogeneity."
    )

    # TABLE V
    add_body("TABLE V: MULTI-SEED EVALUATION BENCHMARK (MEAN ± STD OVER N = 5 SEEDS)", space_after=2)
    t5 = doc.add_table(rows=6, cols=4)
    t5.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Evaluation Metric", "Clean Baseline", "Attacked (No Defense)", "Defended (AntiFLearning)"]):
        cell = t5.cell(0, j)
        cell.text = h
        cell.paragraphs[0].runs[0].font.bold = True
        cell.paragraphs[0].runs[0].font.size = Pt(8.5)
        set_cell_shading(cell, "E5E7EB")
        set_cell_margins(cell, top=50, bottom=50, left=80, right=80)

    rows_data_t5 = [
        ("Test Accuracy (%)", "87.12 ± 0.34%", "73.27 ± 2.21%", "86.80 ± 0.77%"),
        ("Sensitivity / Recall (%)", "93.18 ± 0.87%", "59.95 ± 3.76%", "94.46 ± 0.88%"),
        ("Specificity (%)", "77.01 ± 1.65%", "95.47 ± 0.44%", "74.02 ± 3.34%"),
        ("Precision (%)", "87.12 ± 0.73%", "95.67 ± 0.21%", "85.87 ± 1.41%"),
        ("F1-Score", "0.9004 ± 0.0026", "0.7364 ± 0.0288", "0.8995 ± 0.0046"),
    ]
    for i, row in enumerate(rows_data_t5):
        for j, val in enumerate(row):
            cell = t5.cell(i+1, j)
            cell.text = val
            cell.paragraphs[0].runs[0].font.size = Pt(8)
            set_cell_margins(cell, top=40, bottom=40, left=60, right=60)

    add_subsec_heading("C. Sensitivity-Specificity Trade-Off")
    add_body(
        "In clinical diagnostic screening, high sensitivity is paramount: missing a diseased patient (false negative) carries far greater clinical risk than a false alarm (false positive). "
        "The apparent increase in attacked-model specificity (95.30%) is an artifact of pathological bias: the poisoned model predicts Normal indiscriminately, elevating specificity while collapsing sensitivity. "
        "AntiFLearning restores a balanced clinical operating point (92.31% sensitivity, 76.92% specificity), closely mirroring the clean model."
    )

    add_subsec_heading("D. Detection Dynamics and Persistent Quarantine Rationale")
    add_body(
        "In Round 1, adversaries H4 and H8 generate strongly negative blended cosines of -0.2709 and -0.3938, while honest clients remain positive (0.5990 to 0.7799). "
        "Both attackers are rejected and penalized to trust 70. "
        "In Round 2, they score -0.1320 and -0.4145, trigger a second rejection, drop to trust 40 (< 50), and are permanently quarantined. "
        "From Round 3 onward, only honest clients participate in FedAvg."
    )
    add_img(FIG_DIR / "clean_page_1_fig_13.png", width_in=4.8, caption="Fig. 3(a). Round 1 Screening: H4 and H8 rejected on negative blended cosine.")
    add_img(FIG_DIR / "clean_page_1_fig_14.png", width_in=4.8, caption="Fig. 3(b). Round 2 Screening: H4 and H8 reach 2-strike condition and are permanently excluded.")

    add_body(
        "Crucially, in Rounds 3–10, adversarial scores drift to non-negative values (-0.25 to +0.36) in 13 of 16 evaluation instances due to loss landscape saturation and high-dimensional orthogonality. "
        "A stateless filter would have erroneously re-admitted the attackers. "
        "AntiFLearning's stateful trust state successfully prevents adversarial re-entry throughout the collaborative session."
    )
    add_img(FIG_DIR / "clean_page_1_fig_11.png", width_in=5.8, caption="Fig. 4. (a) Blended cosine trajectory across rounds showing late-round drift; (b) Validation accuracy convergence across scenarios.")

    add_subsec_heading("E. Audit Trail Integrity and Decision Support")
    add_body(
        "Every round decision was recorded to the ledger. "
        "The smart contract was recompiled with solc 0.8.19 (Paris EVM target) and validated with a 10-round live Ganache run, sealing 80 on-chain records with zero discrepancies relative to the local hash-chain. "
        "Tamper demonstration verified that altering any local field immediately trips verification against the on-chain hash. "
        "Furthermore, our supporting inference pipeline incorporates image-level Out-of-Distribution (OOD) checks and Grad-CAM visual heatmaps, providing visual decision support."
    )
    add_img(FIG_DIR / "clean_page_1_fig_10.png", width_in=5.6, caption="Fig. 5. (a) Tamper-evident blockchain audit ledger; (b) Clinical prediction pipeline with Grad-CAM visual explanation.")

    # VII. LIMITATIONS AND FUTURE WORK
    add_sec_heading("VII. LIMITATIONS AND FUTURE WORK")
    add_body(
        "While AntiFLearning demonstrates robust defense and verifiable auditing, several avenues remain for ongoing research. "
        "First, while our multi-seed evaluation (N = 5) establishes tight variance bounds for pediatric radiograph classification, evaluating broader real-world clinical site cohorts with varying local network latencies remains an important next step. "
        "Second, expanding evaluation to multi-class pulmonary pathologies (e.g., COVID-19, atelectasis, effusion) and 3D volumetric scans (CT/MRI) will further evaluate representation-level gradient filtering. "
        "Third, future work will examine adaptive adversaries attempting stealthy near-zero gradient injection, as well as integrating threshold cryptography for distributed aggregator consensus."
    )

    # VIII. CONCLUSION
    add_sec_heading("VIII. CONCLUSION")
    add_body(
        "AntiFLearning provides a robust, verifiable federated learning framework for medical imaging that simultaneously tackles data poisoning vulnerabilities and audit compliance. "
        "By exploiting the concentration of label-flipping distortion in classification head parameters, our head-weighted blended cosine screen reliably identifies adversaries in early training rounds. "
        "Coupled with stateful trust economics and zero-tolerance permanent quarantine, the framework overcomes late-round loss saturation, completely restoring model sensitivity (59.74% to 92.31%) and accuracy (73.08% to 86.54%). "
        "By sealing decision fingerprints into an EVM smart contract with sub-50 ms latency, AntiFLearning establishes cryptographic non-repudiation without compromising patient confidentiality, providing a practical foundation for secure multi-institutional healthcare AI."
    )

    # REFERENCES
    add_sec_heading("REFERENCES")
    refs = [
        "[1] N. Rieke et al., “The future of digital health with federated learning,” npj Digit. Med., vol. 3, Art. no. 119, 2020, doi: 10.1038/s41746-020-00323-1.",
        "[2] M. J. Sheller et al., “Federated learning in medicine: Facilitating multi-institutional collaborations without sharing patient data,” Sci. Rep., vol. 10, Art. no. 12598, 2020, doi: 10.1038/s41598-020-69250-1.",
        "[3] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Agüera y Arcas, “Communication-efficient learning of deep networks from decentralized data,” in Proc. AISTATS, PMLR vol. 54, 2017, pp. 1273–1282.",
        "[4] P. Kairouz et al., “Advances and open problems in federated learning,” Found. Trends Mach. Learn., vol. 14, no. 1–2, pp. 1–210, 2021, doi: 10.1561/2200000083.",
        "[5] E. Bagdasaryan, A. Veit, Y. Hua, D. Estrin, and V. Shmatikov, “How to backdoor federated learning,” in Proc. AISTATS, PMLR vol. 108, 2020, pp. 2938–2948.",
        "[6] A. N. Bhagoji, S. Chakraborty, P. Mittal, and S. Calo, “Analyzing federated learning through an adversarial lens,” in Proc. ICML, PMLR vol. 97, 2019, pp. 634–643.",
        "[7] V. Tolpegin, S. Truex, M. E. Gursoy, and L. Liu, “Data poisoning attacks against federated learning systems,” in Computer Security—ESORICS 2020, LNCS vol. 12308, Springer, 2020, pp. 480–501, doi: 10.1007/978-3-030-58951-6_24.",
        "[8] T.-M. H. Hsu, H. Qi, and M. Brown, “Measuring the effects of non-identical data distribution for federated visual classification,” arXiv:1909.06335, 2019.",
        "[9] J. Yang et al., “MedMNIST v2—A large-scale lightweight benchmark for 2D and 3D biomedical image classification,” Sci. Data, vol. 10, Art. no. 41, 2023, doi: 10.1038/s41597-022-01721-8.",
        "[10] D. S. Kermany et al., “Identifying medical diagnoses and treatable diseases by image-based deep learning,” Cell, vol. 172, no. 5, pp. 1122–1131.e9, 2018, doi: 10.1016/j.cell.2018.02.010.",
        "[11] P. Blanchard, E. M. El Mhamdi, R. Guerraoui, and J. Stainer, “Machine learning with adversaries: Byzantine tolerant gradient descent,” in Proc. NeurIPS, vol. 30, 2017.",
        "[12] D. Yin, Y. Chen, K. Ramchandran, and P. Bartlett, “Byzantine-robust distributed learning: Towards optimal statistical rates,” in Proc. ICML, PMLR vol. 80, 2018, pp. 5650–5659.",
        "[13] C. Fung, C. J. M. Yoon, and I. Beschastnikh, “The limitations of federated learning in Sybil settings,” in Proc. RAID, San Sebastián, Spain, Oct. 2020, pp. 301–316.",
        "[14] X. Cao, M. Fang, J. Liu, and N. Z. Gong, “FLTrust: Byzantine-robust federated learning via trust bootstrapping,” in Proc. NDSS, 2021.",
        "[15] N. M. Jebreel, J. Domingo-Ferrer, D. Sánchez, and A. Blanco-Justicia, “LFighter: Defending against the label-flipping attack in federated learning,” Neural Netw., vol. 170, pp. 111–126, Feb. 2024, doi: 10.1016/j.neunet.2023.11.019.",
        "[16] H. Kim, J. Park, M. Bennis, and S.-L. Kim, “Blockchained on-device federated learning,” IEEE Commun. Lett., vol. 24, no. 6, pp. 1279–1283, Jun. 2020, doi: 10.1109/LCOMM.2019.2921755.",
        "[17] N. Nezhadsistani, N. S. Moayedian, and B. Stiller, “Blockchain-enabled federated learning in healthcare: Survey and state-of-the-art,” IEEE Access, vol. 13, pp. 119922–119945, 2025, doi: 10.1109/ACCESS.2025.3587345.",
        "[18] S. A. Crosby and D. S. Wallach, “Efficient data structures for tamper-evident logging,” in Proc. 18th USENIX Security Symp., Montreal, QC, Canada, 2009, pp. 317–334.",
        "[19] R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. ICCV, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74.",
        "[20] D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in Proc. ICLR, San Diego, CA, USA, 2015."
    ]
    for r_str in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.05
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(r_str)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(8.5)

    doc.save(str(DOCX_PATH))
    print(f"Successfully generated: {DOCX_PATH}")

if __name__ == "__main__":
    build_docx()
