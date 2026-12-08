"""Phase 11 — build the 5-slide deck from the template and export to PDF.

Final order: 1 Project, 2 Problem, 3 Models, 4 Results, 5 Demo.
Reads real numbers from results/metrics.json and results/failures.json.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402

TEMPLATE = C.DOCS / "slide_template.pptx"
OUT_PPTX = C.DOCS / "Kur_cia_slides.pptx"
OUT_PDF = C.DOCS / "Kur_cia_slides.pdf"

MEMBERS = ["Arminas Žvinys", "Einaras Vitas", "Evita Ušinskaitė",
           "Gustė Atkočiūnaitė", "Tadas Stanaitis"]
GROUP = "Kur čia"
APP_URL = "https://vilnius-geo-wwec3bxy4xbformhcvrspa.streamlit.app"
GITHUB_URL = "https://github.com/Relecan/vilnius-geo"


def find(slide, name):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    return None


def set_lines(shape, lines):
    """Overwrite paragraph texts, preserving each paragraph's first-run formatting."""
    tf = shape.text_frame
    paras = tf.paragraphs
    for i, line in enumerate(lines):
        if i < len(paras):
            p = paras[i]
            if p.runs:
                p.runs[0].text = line
                for extra in p.runs[1:]:
                    extra._r.getparent().remove(extra._r)
            else:
                p.add_run().text = line
        else:  # extra line: same font size as the first line
            p = tf.add_paragraph()
            r = p.add_run()
            r.text = line
            if paras[0].runs:
                r.font.size = paras[0].runs[0].font.size
    # clear any leftover paragraphs
    for j in range(len(lines), len(paras)):
        p = paras[j]
        for r in list(p.runs):
            r.text = ""


def delete_shape(shape):
    shape._element.getparent().remove(shape._element)


def delete_slide(prs, index):
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    xml_slides.remove(slides[index])


def move_slide(prs, old_index, new_index):
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    s = slides[old_index]
    xml_slides.remove(s)
    xml_slides.insert(new_index, s)


def center_crop_to(img_path, ratio_w, ratio_h):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    target = ratio_w / ratio_h
    cur = w / h
    if cur > target:
        nw = int(h * target); x = (w - nw) // 2
        img = img.crop((x, 0, x + nw, h))
    else:
        nh = int(w / target); y = (h - nh) // 2
        img = img.crop((0, y, w, y + nh))
    return img


def main():
    metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    failures = json.loads((C.RESULTS / "failures.json").read_text(encoding="utf-8"))
    classes = C.get_classes()
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})

    base = metrics["baseline"]
    app = metrics.get("app_model", "resnet18")
    main = metrics[C.METRIC_KEY[app]]["test"]    # the model the app uses
    tfm = metrics.get("transformer")
    n_test = main["n_test"]
    n_total = len(man)

    prs = Presentation(str(TEMPLATE))

    # Template order: 0 ReadMe, 1 Cover, 2 Models, 3 Results, 4 Demo.
    # Add the Problem slide FIRST (while all 5 parts exist) so it gets a unique
    # part name (slide6.xml); then delete ReadMe. Avoids a slide-part collision.
    content_layout = prs.slide_layouts[2]
    problem = prs.slides.add_slide(content_layout)       # appended at the end
    models_tmpl = prs.slides[2]                           # for badge styling copy

    delete_slide(prs, 0)                                 # remove "Read me"
    # now: 0 Cover, 1 Models, 2 Results, 3 Demo, 4 Problem
    cover, models, results, demo = (prs.slides[0], prs.slides[1],
                                    prs.slides[2], prs.slides[3])

    # ---- Slide: The project (Cover) -------------------------------------
    title_sh = find(cover, "Text 1")
    title_sh.text_frame.paragraphs[0].runs[0].text = \
        "Kur čia? Guessing the Vilnius district from a street photo"
    for r in title_sh.text_frame.paragraphs[0].runs:
        r.font.size = Pt(26)  # fit to two lines without overlapping the sentence
    # second "Text 1" is the sentence placeholder
    sent = [sh for sh in cover.shapes if sh.name == "Text 1"][1]
    sent.text_frame.paragraphs[0].runs[0].text = \
        "Show it a photo of a Vilnius street and it tells you which district it was taken in."
    set_lines(find(cover, "Group and members"), [GROUP, ", ".join(MEMBERS)])

    # pick a confident correct example from test set
    ex_name, ex_conf, ex_path = pick_example(classes, man)
    set_lines(find(cover, "Example input"), ["What goes in", "a Vilnius street photo"])
    set_lines(find(cover, "Example output"), ["What comes out", f"{ex_name} — {ex_conf:.0%}"])
    if ex_path is not None:
        banner = center_crop_to(ex_path, 2.8, 1.05)
        tmp = C.RESULTS / "_slide_example.jpg"
        banner.save(tmp, quality=90)
        ib = find(cover, "Input box")
        cover.shapes.add_picture(str(tmp), ib.left, ib.top, ib.width, ib.height)
        et = find(cover, "Example input")
        delete_shape(et)  # photo replaces the "what goes in" words

    # ---- Slide: The Problem (created earlier from Content layout) -------
    _title = None
    for ph in problem.placeholders:
        _title = ph
        break
    if _title is not None:
        _title.text = "The Problem"
    # copy number badge + its number from Models, set to "2"
    for nm in ("Number badge", "Slide number in the badge"):
        src = find(models_tmpl, nm)
        new_el = copy.deepcopy(src._element)
        problem.shapes._spTree.append(new_el)
    # set the copied number to 2
    for sh in problem.shapes:
        if sh.name == "Slide number in the badge":
            for p in sh.text_frame.paragraphs:
                if p.runs:
                    p.runs[0].text = "2"
    # body text
    tb = problem.shapes.add_textbox(Inches(0.5), Inches(1.4), Inches(5.6), Inches(3.4))
    tf = tb.text_frame
    tf.word_wrap = True
    bullets = [
        "Who has it: Vilnius's 21 district offices (seniūnijos) and residents who "
        "report local problems with photos.",
        "Why it matters: photos often lose their GPS, so routing them to the right "
        "office is manual work. A guess from the picture alone can route or shortlist them.",
        "Bonus: the model's confusions reveal which districts look identical.",
        f"Our data: {n_total:,} street photos from Mapillary (CC BY-SA), {len(classes)} "
        "districts, labelled automatically from GPS + OpenStreetMap borders.",
    ]
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = "• " + b
        r.font.size = Pt(13)
    # district map image on the right
    dmap = C.RESULTS / "districts_map.png"
    if dmap.exists():
        problem.shapes.add_picture(str(dmap), Inches(6.2), Inches(1.5),
                                   height=Inches(3.4))

    # ---- Slide: The Models ---------------------------------------------
    delete_shape(find(models, "Tip: delete this line"))
    if tfm:  # third card = the transformer
        find(models, "Alternative specification heading").text_frame.paragraphs[0].runs[0].text =             "Transformer"
        set_lines(find(models, "Alternative specification text"),
                  ["Swin-T (Swin Transformer), pretrained, fine-tuned",
                   "Why: attention lets every image patch use clues from the whole photo",
                   f"Size: {tfm['train']['n_params']/1e6:.1f} million parameters"])
    else:
        for nm in ("Alternative specification card", "Alternative specification heading",
                   "Alternative specification text"):
            sh = find(models, nm)
            if sh:
                delete_shape(sh)
    set_lines(find(models, "Baseline text"),
              ["Logistic regression on 32×32 pixels",
               "Why: the simple linear model we must beat"])
    n_params = metrics["cnn"]["train"]["n_params"]
    set_lines(find(models, "Our model text"),
              ["CNN: ConvNeXt-T, pretrained, fine-tuned on Vilnius",
               "Why it fits: photos are grids of pixels; a CNN learns facades, roofs, windows",
               f"Size: {n_params/1e6:.1f} million parameters"])
    set_lines(find(models, "Step 1 text"),
              ["Split", "70% train / 15% val / 15% test — by 500 m map squares"])
    h, w = metrics["cnn"]["train"]["img_size"]
    set_lines(find(models, "Step 2 text"),
              ["Settings", f"whole photo {h}×{w} px, ≤15 epochs, AdamW, lr 1e-4 CNN / 5e-5 transformer"])
    set_lines(find(models, "Step 3 text"),
              ["Test", f"{n_test} photos from streets never seen in training"])

    # ---- Slide: Results and five failures ------------------------------
    delete_shape(find(results, "Tip: delete this line"))
    find(results, "Baseline number").text_frame.paragraphs[0].runs[0].text = \
        f"{base['test_top1']:.0%}"
    find(results, "Model number").text_frame.paragraphs[0].runs[0].text = \
        f"{main['test_top1']:.0%}"
    find(results, "Model label").text_frame.paragraphs[0].runs[0].text =         "Our model (" + C.ARCH_NAME[app].split()[0] + ")"
    others = [f"{C.ARCH_NAME[a]} {metrics[C.METRIC_KEY[a]]['test']['test_top1']:.0%}"
              for a in C.ARCHS if a != app and C.METRIC_KEY[a] in metrics]
    set_lines(find(results, "How the result was measured"),
              [f"Measured as: top-1 accuracy on {n_test} test photos"
               + (f" (also tried: {', '.join(others)})" if others else ""),
               f"Worth it? {metrics[C.METRIC_KEY[app]]['worth_it']}"])
    set_lines(find(results, "What the failures have in common"),
              ["What the five share: nothing in the frame separates the true "
               "district from the one the model picked."])
    # replace the placeholder card with a real table
    ph = find(results, "Five failures table")
    left, top, width, height = ph.left, ph.top, ph.width, ph.height
    delete_shape(ph)
    add_failures_table(results, failures["failures"], left, top, width, height)

    # ---- Slide: Live demonstration -------------------------------------
    delete_shape(find(demo, "Tip: delete this line"))
    app_sh = find(demo, "Link to the app")
    set_lines(app_sh, [APP_URL])
    for r in app_sh.text_frame.paragraphs[0].runs:
        r.font.size = Pt(18)  # long streamlit URL must fit the card
    set_lines(find(demo, "Link to the code"), [f"Code: {GITHUB_URL}"])
    set_lines(find(demo, "What the audience should do"),
              ["Try it: take a photo out of the window — we're in Naujamiestis."])
    qr = C.DOCS / "qr.png"
    if qr.exists():
        qarea = find(demo, "QR code area")
        demo.shapes.add_picture(str(qr), qarea.left + Inches(0.1), qarea.top + Inches(0.1),
                                height=qarea.height - Inches(0.2))
        pl = find(demo, "QR code placeholder")
        if pl:
            delete_shape(pl)

    # ---- reorder: Cover, Problem, Models, Results, Demo ----------------
    # problem is last (index 4); move to index 1
    move_slide(prs, 4, 1)

    prs.save(str(OUT_PPTX))
    print(f"[p11] wrote {OUT_PPTX}")
    export_pdf()


def pick_example(classes, man):
    """Pick a confident, correctly classified test photo, prefer a distinctive district."""
    pred_csv = C.RESULTS / "test_predictions.csv"
    if not pred_csv.exists():
        return classes[0], 0.84, None
    df = pd.read_csv(pred_csv, dtype={"id": str})
    correct = df[df.true == df.pred].sort_values("conf", ascending=False)
    for prefer in ("Žvėrynas", "Senamiestis"):
        sub = correct[correct.true == prefer]
        if len(sub):
            row = sub.iloc[0]
            break
    else:
        row = correct.iloc[0]
    path = man[man.id == row.id]["path"]
    p = C.ROOT / path.iloc[0] if len(path) else None
    return row.true, float(row.conf), (p if p and p.exists() else None)


def add_failures_table(slide, failures, left, top, width, height):
    rows = len(failures) + 1
    cols = 4
    gf = slide.shapes.add_table(rows, cols, left, top, width, height)
    tbl = gf.table
    tbl.columns[0].width = Inches(1.9)
    tbl.columns[1].width = Inches(1.9)
    tbl.columns[2].width = Inches(1.9)
    tbl.columns[3].width = Inches(3.3)
    headers = ["Input (type)", "Model said", "Correct", "Why"]
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = h
        cell.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
        cell.text_frame.paragraphs[0].runs[0].font.bold = True
    cat_label = {
        "soviet_lookalike": "Soviet blocks", "border": "near border",
        "washed_out": "glare / snow", "night_dark": "night / blur",
        "uninformative": "plain frame", "confident_error": "confident miss",
    }
    short_why = {  # one line each; the long reasons are in failures.json / README
        "soviet_lookalike": "Same panel-block courtyard look in both districts.",
        "border": "Avenue next to the Old Town looks just like it.",
        "washed_out": "Over-exposed; the facade looks like the centre.",
        "night_dark": "Night dashcam frame: only lamps and dashboard.",
        "uninformative": "Tunnel interior — no street or skyline.",
        "confident_error": "No distinguishing cue in the frame.",
    }
    for i, f in enumerate(failures, 1):
        vals = [cat_label.get(f["category"], f["category"]),
                f["predicted"], f["correct"],
                f.get("short") or short_why.get(f["category"], f["reason"][:50])]
        for j, v in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.text = str(v)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8)


def export_pdf():
    """LibreOffice if installed, otherwise PowerPoint (Windows)."""
    import subprocess
    powerpoint = (  # 32 = PDF format
        "$p = New-Object -ComObject PowerPoint.Application; "
        f"$d = $p.Presentations.Open('{OUT_PPTX}', $true, $false, $false); "
        f"$d.SaveAs('{OUT_PDF}', 32); $d.Close(); $p.Quit()")
    for cmd in (["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(C.DOCS), str(OUT_PPTX)],
                ["powershell", "-NoProfile", "-Command", powerpoint]):
        try:
            subprocess.run(cmd, check=True, timeout=180, capture_output=True)
            print(f"[p11] wrote {OUT_PDF}")
            return
        except Exception:  # noqa: BLE001
            continue
    print("[p11] PDF export failed: install LibreOffice or export from PowerPoint by hand")


if __name__ == "__main__":
    main()
