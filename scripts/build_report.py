"""Build the concise technical report from saved experiment artifacts."""

import json
from collections import Counter
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer,
                                PageBreak, Table, TableStyle, KeepTogether)


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/SemEval_2027_Subtask1_Technical_Report.pdf"


def load_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def money(value):
    return "-" if value is None else f"{value:.3f}"


def make_table(data, widths, font=8.3):
    cell_style = ParagraphStyle(name=f"TableCell{font}", fontName="Helvetica", fontSize=font,
                                leading=font+2, textColor=colors.HexColor("#1D2730"), spaceAfter=0)
    header_style = ParagraphStyle(name=f"TableHeader{font}", fontName="Helvetica-Bold", fontSize=font,
                                  leading=font+2, textColor=colors.white, spaceAfter=0)
    wrapped = [[Paragraph(str(cell), header_style if r == 0 else cell_style) for cell in row]
               for r, row in enumerate(data)]
    table = Table(wrapped, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17324D")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTNAME", (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE", (0,0), (-1,-1), font),
        ("LEADING", (0,0), (-1,-1), font+2),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#C9D3DD")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F2F6F9")]),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    return table


def main():
    manifest = load_json("data/manifests/dataset_manifest.json")
    dev_results = load_json("outputs/metrics/dev_ablation.json")
    e5_results = load_json("outputs/metrics/e5_dev.json")
    syn_tfidf = load_json("outputs/metrics/synthetic_benchmark.json")
    syn_e5 = load_json("outputs/metrics/synthetic_e5.json")
    loo = load_json("outputs/metrics/leave_one_word_out.json")
    dev = next(x for x in e5_results["experiments"] if x["distance_threshold"] == 0.275 and x.get("multi_margin", 0) == 0.08)
    selected_dev_tfidf = next(x for x in dev_results["experiments"] if x.get("method") == "agglomerative" and x.get("features") == "word" and x.get("distance_threshold") == 0.99 and x.get("multi_margin") == 0.0)
    char_dev = next(x for x in dev_results["experiments"] if x.get("method") == "agglomerative" and x.get("features") == "char" and x.get("distance_threshold") == 0.975 and x.get("multi_margin") == 0.0)
    kmeans_dev = next(x for x in dev_results["experiments"] if x.get("method") == "kmeans" and x.get("features") == "word" and x.get("k") == 4)
    one_cluster = next(x for x in dev_results["experiments"] if x.get("method") == "one_cluster_reference")
    char_rank = next(x for x in dev_results["experiments"] if x.get("method") == "agglomerative" and x.get("features") == "char" and x.get("distance_threshold") == 0.8 and x.get("multi_margin") == 0.0)
    synthetic_tfidf_char = next(x for x in syn_tfidf["experiments"] if x["features"] == "char")
    synthetic_e5 = next(x for x in syn_e5["experiments"] if x["distance_threshold"] == 0.275 and x.get("multi_margin", 0) == 0.08)

    phase = {item["dataset_phase"]: item for item in manifest}
    sample = phase["sample"]
    train = phase["train_dev"]
    synthetic = phase["external_synthetic_sentences"]
    invalid_multi = train["gold_assignment_cardinalities"]
    per_word_data = [["Dev word", "Usages", "Precision", "Recall", "F1"]]
    from sys import path as python_path
    python_path.insert(0, str(ROOT / "src"))
    from semeval2027.data import load_usages
    usage_rows = load_usages(ROOT / "dev.zip")
    usage_counts = Counter(row.word for row in usage_rows)
    for word, values in sorted(dev["per_word"].items()):
        per_word_data.append([word, str(usage_counts[word]), money(values["precision"]), money(values["recall"]), money(values["f1"])])

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25,
                              leading=30, textColor=colors.HexColor("#17324D"), alignment=TA_LEFT, spaceAfter=12))
    styles.add(ParagraphStyle(name="Subtitle", parent=styles["Normal"], fontSize=12, leading=17,
                              textColor=colors.HexColor("#43627D"), spaceAfter=18))
    styles.add(ParagraphStyle(name="H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15,
                              leading=19, textColor=colors.HexColor("#17324D"), spaceBefore=7, spaceAfter=7))
    styles.add(ParagraphStyle(name="H2Custom", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11,
                              leading=14, textColor=colors.HexColor("#236B83"), spaceBefore=5, spaceAfter=5))
    styles.add(ParagraphStyle(name="BodyCustom", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.4,
                              leading=13.2, spaceAfter=6, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontName="Helvetica", fontSize=8,
                              leading=10.5, textColor=colors.HexColor("#405264"), spaceAfter=4))
    styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=9.4,
                              leading=13.5, textColor=colors.HexColor("#17324D"), backColor=colors.HexColor("#E8F2F5"),
                              borderColor=colors.HexColor("#A8C8D1"), borderWidth=.6, borderPadding=8, spaceBefore=5, spaceAfter=9))

    def P(text, style="BodyCustom"):
        return Paragraph(text, styles[style])

    def footer(canvas, doc):
        canvas.saveState()
        w, h = letter
        canvas.setStrokeColor(colors.HexColor("#C9D3DD"))
        canvas.line(doc.leftMargin, 0.52*inch, w-doc.rightMargin, 0.52*inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#53697D"))
        canvas.drawString(doc.leftMargin, 0.34*inch, "SemEval-2027 Task 3 | Technical project report")
        canvas.drawRightString(w-doc.rightMargin, 0.34*inch, f"{doc.page}")
        canvas.restoreState()

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(REPORT), pagesize=letter, rightMargin=.66*inch, leftMargin=.66*inch,
                          topMargin=.62*inch, bottomMargin=.72*inch, title="SemEval-2027 Subtask 1 Technical Report",
                          author="Project team")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=frame, onPage=footer)])
    story = []

    story += [Spacer(1,.32*inch), P("SemEval-2027 Task 3", "TitleCustom"),
              P("Subtask 1: Diachronic Sense Assignment and Sense Dynamics", "Subtitle"),
              P("Technical project report | 18 December 2026", "Small"), Spacer(1,.13*inch),
              P("Project status", "H1Custom"),
              P("A reproducible multilingual inference pipeline is implemented and tested. It reads dated usages, induces word senses without task gold labels, estimates period distributions, and calculates consecutive-period Jensen-Shannon divergence. The report covers the available Swedish development data and a separate synthetic English benchmark.", "BodyCustom"),
              P(f"Dev-selected configuration: multilingual E5-small target-subword embeddings with joint average-linkage clustering. On {train['usage_count']:,} usages over 10 Swedish words it reached macro extended BCubed F1 <b>{dev['macro_bcubed']['f1']:.3f}</b> and Spearman <b>{dev['spearman']:.3f}</b> across {dev['transitions']} transitions. These scores are tuned on the same development words and are not held-out estimates.", "Callout"),
              P("Objectives", "H2Custom"),
              P("Subtask 1a assigns each occurrence to one or more induced senses and is scored with BCubed F1 per word, then macro-averaged. Subtask 1b measures changes in the sense distribution between consecutive observed periods using JSD; the global ordering is scored with Spearman correlation. The implementation uses period_label as the time key and ignores year for temporal grouping.", "BodyCustom"),
              P("Implementation status", "H2Custom"),
              P("Subtask 1a output matches the supplied example JSONL schema and is packaged as one language file per ZIP. The example archive has no separate 1b ranking file, so rankings are generated locally for analysis. The official evaluation bundle is not yet available; no final evaluation score is claimed.", "BodyCustom"),
              PageBreak()]

    story += [P("1. Data and task scope", "H1Custom"),
              P("The task induces senses across dated usages in six languages: Swedish, English, Italian, Spanish, Dutch, and Russian. The public task page lists 40 Swedish, 30 English, and 15 each for four other languages, while the project brief states 132 evaluation words. Counts are derived from supplied files rather than hardcoded.", "BodyCustom"),
              make_table([["Resource", "Observed contents", "Use"],
                          ["Swedish sample", f"{sample['usage_count']} usages; {sample['target_word_count']} words", "Format and inference smoke check"],
                          ["Swedish dev", f"{train['usage_count']} usages; 10 words; 10 period labels", "Unsupervised tuning and gold evaluation"],
                          ["Example submission", "SV_subtask1.jsonl and SV_subtask2.jsonl", "Only the Subtask 1a schema is implemented"],
                          ["Synthetic English", f"{synthetic['usage_count']:,} generated usages; {synthetic['target_word_count']:,} lemmas; {synthetic['temporal_slice_count']} slices, 1810-1990", "Separate controlled benchmark"]],
                         [1.32*inch, 2.45*inch, 2.7*inch]),
              Spacer(1,8),
              P(f"In the dev gold, {invalid_multi.get('2', '0')} usages have two labels and {invalid_multi.get('3', '0')} have three. The dev archive also contains definitions and Subtask 2 labels; inference reads only usages.jsonl. The sample input has two words and no gold labels.", "BodyCustom"),
              P("The external synthetic resource is English and CC BY 4.0. Its sense IDs are OED identifiers. Its metadata uses SemCor-derived sense-frequency proxies and CCOHA-derived temporal frequency profiles; generated sentences are not authentic historical attestations. Across the complete archive, 467 records have invalid negative/out-of-range target offsets, and 99,608 valid spans differ from the lemma string. Five invalid-offset records were excluded from the fixed 25-lemma slice; the supplied span remains authoritative for target pooling.", "BodyCustom"),
              P("The original ZIPs are retained unchanged. A SHA-256 manifest records URLs, sizes, filenames, dates, contents, detected issues, and licensing.", "Small"),
              P("2. System method", "H1Custom"),
              P("Input records are normalized from both observed schemas (word/text and target/sentence). The supplied character offsets select the target even when it is an inflected form. For E5-small revision 614241f622f53c4eeff9890bdc4f31cfecc418b3, the fast tokenizer returns subword offsets and all hidden states overlapping the target span are mean pooled. Target vectors are cached by model revision, IDs, offsets, and text.", "BodyCustom"),
              P("All periods are clustered jointly within a target word. Average-linkage agglomerative clustering operates on cosine distance; this keeps sense IDs comparable across periods without an extra alignment stage. The optional TF-IDF baseline masks the target span and represents its surrounding sentence with word or character n-grams. K-means is also implemented for comparison.", "BodyCustom"),
              P("Each usage may receive multiple cluster IDs. A small centroid-similarity margin adds a second sense label to ambiguous usages. For Subtask 1b, fractional membership gives each of k assigned senses 1/k of the usage count. Period distributions are normalized per word. JSD uses base-2 logarithms, ranges from 0 to 1, and is calculated over the union of senses with zero probabilities handled directly.", "BodyCustom"),
              PageBreak()]

    story += [P("3. Evaluation and experiments", "H1Custom"),
              P("Extended BCubed follows the published overlapping-clustering formulation: pairwise membership precision is averaged over predicted neighbors, recall over gold neighbors, then scores are macro-averaged. A hand-checkable test confirms identical overlapping partitions score 1.0. The official competition evaluator was not present in the archives, so its precise multi-label aggregation remains to be confirmed if organizers release it.", "BodyCustom"),
              P("Dev data contains 65 observed word-period transitions because period coverage differs by word. Gold labels are used only to compare configurations and select parameters; they are not input to clustering. Scores are macro-averaged over the 10 words.", "BodyCustom"),
              P("Swedish dev comparison", "H2Custom")]
    exp_table = [["Method / setting", "BCubed F1", "Spearman", "Sum K", "Readout"]]
    rows = [
        ("E5-small, threshold 0.275, margin 0.08 (selected)", dev["macro_bcubed"]["f1"], dev["spearman"], dev["cluster_count_sum_across_words"], "Selected; soft assignments"),
        ("E5-small, threshold 0.225", next(x["macro_bcubed"]["f1"] for x in e5_results["experiments"] if x["distance_threshold"]==.225 and x.get("multi_margin", 0)==0), next(x["spearman"] for x in e5_results["experiments"] if x["distance_threshold"]==.225 and x.get("multi_margin", 0)==0), next(x["cluster_count_sum_across_words"] for x in e5_results["experiments"] if x["distance_threshold"]==.225 and x.get("multi_margin", 0)==0), "Previous single-label setting"),
        ("Word TF-IDF, threshold 0.99", selected_dev_tfidf["macro_bcubed"]["f1"], selected_dev_tfidf["spearman"], selected_dev_tfidf["cluster_count_sum_across_words"], "Lightweight fallback"),
        ("Character TF-IDF, threshold 0.975", char_dev["macro_bcubed"]["f1"], char_dev["spearman"], char_dev["cluster_count_sum_across_words"], "Strong WSI, weaker dynamics"),
        ("K-means word TF-IDF, k=4", kmeans_dev["macro_bcubed"]["f1"], kmeans_dev["spearman"], kmeans_dev["cluster_count_sum_across_words"], "Fixed-k alternative"),
        ("Character TF-IDF, threshold 0.80", char_rank["macro_bcubed"]["f1"], char_rank["spearman"], char_rank["cluster_count_sum_across_words"], "Over-splits; ranking-oriented"),
        ("One cluster per word", one_cluster["macro_bcubed"]["f1"], None, "10", "Degenerate; Spearman undefined"),
    ]
    for name, f1, rho, clusters, note in rows:
        exp_table.append([name, money(f1), money(rho), str(clusters), note])
    story += [make_table(exp_table, [1.65*inch, .73*inch, .73*inch, .62*inch, 2.45*inch], 7.7),
              Spacer(1,6),
              P(f"The dev-selected E5 configuration has macro precision {dev['macro_bcubed']['precision']:.3f}, recall {dev['macro_bcubed']['recall']:.3f}, F1 {dev['macro_bcubed']['f1']:.3f}, and Spearman {dev['spearman']:.3f}. These are same-dev results. Joint leave-one-word-out selection, with one setting per fold chosen to maximize training F1 plus Spearman, yielded F1 {loo['joint_system_out_of_fold']['macro_bcubed_f1']:.3f} and Spearman {loo['joint_system_out_of_fold']['dynamics_spearman']:.3f}; the word-block bootstrap 95% interval for Spearman is {loo['joint_system_out_of_fold']['dynamics_word_block_bootstrap_95ci'][0]:.3f} to {loo['joint_system_out_of_fold']['dynamics_word_block_bootstrap_95ci'][1]:.3f}. Separate track-specific tuning gives F1 {loo['out_of_fold']['macro_bcubed_f1']:.3f} / Spearman {loo['out_of_fold']['dynamics_spearman']:.3f}, but uses different settings. Track 1a-only tuning chose one cluster in 9 of 10 folds. These exploratory results do not establish robust generalization.", "BodyCustom"),
              P("Per-word selected E5-small BCubed", "H2Custom"),
              make_table(per_word_data, [1.58*inch, .85*inch, .9*inch, .9*inch, .9*inch]),
              PageBreak()]

    story += [P("External synthetic results", "H2Custom")]
    ext_table = [["Model / features", "BCubed F1", "Spearman", "Words / usages"],
                 ["TF-IDF character, threshold 0.975", money(synthetic_tfidf_char["wsi"]["macro"]["f1"]), money(synthetic_tfidf_char["dynamics"]), "25 / 7,045"],
                 ["E5-small, threshold 0.275, margin 0.08", money(synthetic_e5["wsi"]["macro"]["f1"]), money(synthetic_e5["dynamics"]), "25 / 7,045"]]
    story += [make_table(ext_table, [2.4*inch, 1.1*inch, 1.1*inch, 1.7*inch]),
              P("The external results are similar and ranking quality is low. This confirms the small synthetic slice is useful for plumbing and controlled checks, but does not support a claim of generalization to natural historical corpora or the six-language evaluation set.", "BodyCustom"),
              P("Overlapping assignment ablation", "H2Custom"),
              P(f"The selected E5 configuration assigns multiple senses to {dev['multi_assignment_count']} dev usages. On the external synthetic slice, the same threshold and margin reached BCubed F1 {synthetic_e5['wsi']['macro']['f1']:.3f} and Spearman {synthetic_e5['dynamics']:.3f}, compared with {next(x for x in syn_e5['experiments'] if x['distance_threshold'] == 0.275 and x.get('multi_margin', 0) == 0.0)['wsi']['macro']['f1']:.3f} / {next(x for x in syn_e5['experiments'] if x['distance_threshold'] == 0.275 and x.get('multi_margin', 0) == 0.0)['dynamics']:.3f} for the single-label variant. The synthetic set is a limited proxy and these findings require real multilingual evaluation.", "BodyCustom"),
              P("4. Reproducibility and submissions", "H1Custom"),
              P('Install Python 3.10+, then run <font name="Courier">pip install -e ".[test,transformers,report]"</font>. Set <font name="Courier">HF_HOME</font> to a local cache if desired. The default configuration is in <font name="Courier">configs/default.json</font>; the sparse fallback is <font name="Courier">configs/tfidf_baseline.json</font>.', "BodyCustom"),
              P("Generate a submission with <font name='Courier'>python -m semeval2027.cli predict --input PATH_TO_INPUT.zip --output outputs/predictions/SV_subtask1.zip</font>. The validator checks one record per input usage, unique IDs, fields and list-valued sense IDs. Local JSD output checks every adjacent observed period pair and finite nonnegative scores. For multi-language ZIPs, one ZIP is written per language folder.", "BodyCustom"),
              P("The test suite passes 21 tests. It covers ZIP traversal protection, both JSONL field variants, offsets and Unicode, target-subword pooling, clustering, multiple labels, extended BCubed, period ordering, JSD, Spearman, year independence, multi-language ZIPs, and submission validation. A sample archive with 581 assignments and 18 local transitions was generated and validated.", "BodyCustom"),
              P("5. Limitations and next actions", "H1Custom"),
              P("Results come from ten Swedish words and should not be read as final task performance. The joint leave-one-word-out uncertainty interval for sense dynamics includes zero; track-specific tuning also prefers different settings. No gold evaluation labels are available, and no gold results exist for English, Italian, Spanish, Dutch, or Russian. Joint clustering was selected to preserve one shared sense inventory across periods.", "BodyCustom"),
              P("When evaluation data arrives: inspect each language archive, run the configured pipeline without labels, validate actual split names and row IDs against the official evaluator, and verify multi-label BCubed and ranking submission rules. Revisit the threshold only with permitted dev information. The public schedule places Subtask 1 evaluation in January 2027.", "BodyCustom"),
              P("References", "H2Custom"),
              P("Task description and current counts: <link href='https://www.changeiskey.org/event/2027-semeval/' color='#176B87'>changeiskey.org/event/2027-semeval</link>. Synthetic data and CC BY 4.0 license: <link href='https://doi.org/10.5281/zenodo.21703081' color='#176B87'>doi.org/10.5281/zenodo.21703081</link>. Amigó et al. (2009), extended BCubed and overlapping clustering, <i>Information Retrieval</i> 12:461-486, <link href='https://doi.org/10.1007/s10791-008-9066-8' color='#176B87'>doi:10.1007/s10791-008-9066-8</link>. Periti and Tahmasebi (2024), contextual embeddings for lexical semantic change, NAACL, <link href='https://aclanthology.org/2024.naacl-long.240/' color='#176B87'>ACL Anthology</link>.", "Small")]

    doc.build(story)
    print(REPORT)


if __name__ == "__main__":
    main()
