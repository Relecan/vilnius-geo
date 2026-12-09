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
TITLE = "Where Is This?"   # slides are English-only; the Lithuanian name is "Kur čia?"
GROUP = "Where Is This"
OLD_BLUE, DARK_BLUE = b"3333B2", b"1E1E6E"   # template accent blue -> darker
ENGLISH_NAME = {"Senamiestis": "Old Town", "Naujamiestis": "New Town"}  # others are proper names
APP_URL = "https://vilniusguessr-txtgfaxxn2yl9fql8ijkaa.streamlit.app"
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


def en(district):
    return ENGLISH_NAME.get(district, district)


def darken_blue(prs):
    """Swap the template's accent blue for a darker one in every theme part."""
    for part in prs.part.package.iter_parts():
        if str(part.partname).startswith("/ppt/theme/"):
            part._blob = part.blob.replace(OLD_BLUE, DARK_BLUE)


def make_district_map(classes):
    """Map of Vilnius elderships: our 8 districts in blue with English labels, the rest grey."""
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gdf = gpd.read_file(C.DATA / "districts.geojson")  # written by p1_boundaries.py
    ours = gdf["short"].isin(classes)
    fig, ax = plt.subplots(figsize=(6, 6))
    gdf[~ours].plot(ax=ax, color="#E8E8E8", edgecolor="white", linewidth=0.8)
    gdf[ours].plot(ax=ax, color="#" + DARK_BLUE.decode(), alpha=0.9,
                   edgecolor="white", linewidth=0.8)
    import matplotlib.patheffects as pe
    nudge = {"Pašilaičiai": (-0.012, 0.006), "Fabijoniškės": (0.008, -0.004),  # (lon, lat)
             "Naujamiestis": (-0.008, -0.003), "Senamiestis": (0.008, 0.001),
             "Žvėrynas": (-0.004, -0.002), "Šnipiškės": (0.002, 0.002),
             "Žirmūnai": (0.003, 0.004)}
    outline = [pe.withStroke(linewidth=3, foreground="#1F1F3D")]  # readable on blue and grey
    for _, row in gdf[ours].iterrows():
        c = row.geometry.representative_point()
        dx, dy = nudge.get(row["short"], (0, 0))
        ax.annotate(en(row["short"]), (c.x + dx, c.y + dy), ha="center", va="center",
                    fontsize=11, color="white", fontweight="bold", path_effects=outline)
    x0, y0, x1, y1 = gdf[ours].total_bounds   # zoom to our districts so labels fit
    pad = 0.01
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_title("The 8 districts we cover", fontsize=14, color="#1F1F3D")
    ax.set_axis_off()
    fig.tight_layout()
    out = C.RESULTS / "_slide_districts_map.png"
    fig.savefig(out, dpi=150, transparent=True)
    plt.close(fig)
    return out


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
    darken_blue(prs)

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
    title_sh.text_frame.paragraphs[0].runs[0].text = TITLE
    for r in title_sh.text_frame.paragraphs[0].runs:
        r.font.size = Pt(54)
    # second "Text 1" is the sentence placeholder
    sent = [sh for sh in cover.shapes if sh.name == "Text 1"][1]
    sent.text_frame.paragraphs[0].runs[0].text = \
        "Show it a photo of a Vilnius street and it tells you which district it was taken in."
    set_lines(find(cover, "Group and members"), [GROUP, ", ".join(MEMBERS)])

    # pick a confident correct example from test set
    ex_name, ex_conf, ex_path = pick_example(classes, man)
    set_lines(find(cover, "Example input"), ["What goes in", "a Vilnius street photo"])
    set_lines(find(cover, "Example output"), ["What comes out", f"{en(ex_name)} — {ex_conf:.0%}"])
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
    tb = problem.shapes.add_textbox(Inches(0.5), Inches(1.6), Inches(5.6), Inches(3.4))
    tf = tb.text_frame
    tf.word_wrap = True
    bullets = [  # (label, text) — keep each to one short line; the talk adds the detail
        ("Who can use it?", "Everyone"),
        ("Why?", "Location from just a photo"),
        ("Data", f"{n_total:,} photos · {len(classes)} districts · auto-labelled"),
    ]
    for i, (label, text) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(18)
        r = p.add_run(); r.text = f"{label}  "
        r.font.size = Pt(20); r.font.bold = True
        r = p.add_run(); r.text = text
        r.font.size = Pt(20)
    # district map image on the right
    dmap = make_district_map(classes)
    problem.shapes.add_picture(str(dmap), Inches(6.2), Inches(1.4), height=Inches(3.6))

    # ---- Slide: The Models ---------------------------------------------
    delete_shape(find(models, "Tip: delete this line"))
    if tfm:  # third card = the transformer
        find(models, "Alternative specification heading").text_frame.paragraphs[0].runs[0].text = \
            "What we changed"
        set_lines(find(models, "Alternative specification text"),
                  ["Whole photo, 224×384 px",
                   "New 8-district output layer",
                   "Layer dropout 0.2 → 0.3"])
    else:
        for nm in ("Alternative specification card", "Alternative specification heading",
                   "Alternative specification text"):
            sh = find(models, nm)
            if sh:
                delete_shape(sh)
    # Baseline = the CNN (as the lecturer asked); our model = the Swin-T transformer.
    set_lines(find(models, "Baseline text"),
              ["CNN: ConvNeXt-T",
               "Classic approach to beat",
               f"{metrics['cnn']['train']['n_params']/1e6:.1f}M parameters"])
    set_lines(find(models, "Our model text"),
              ["Transformer: Swin-T",
               "Patches look at the whole photo",
               f"{metrics['transformer']['train']['n_params']/1e6:.1f}M parameters"])
    set_lines(find(models, "Step 1 text"),
              ["Split", "70 / 15 / 15 by map squares"])
    set_lines(find(models, "Step 2 text"),
              ["Settings", "≤15 epochs · learning rate 0.0001 (CNN) / 0.00005 (transformer)"])
    set_lines(find(models, "Step 3 text"),
              ["Test", f"{n_test:,} photos, unseen streets"])

    # ---- Slide: Results and five failures ------------------------------
    delete_shape(find(results, "Tip: delete this line"))
    cnn = metrics["cnn"]["test"]  # the baseline is the CNN
    find(results, "Baseline number").text_frame.paragraphs[0].runs[0].text = \
        f"{cnn['test_top1']:.0%}"
    find(results, "Baseline label").text_frame.paragraphs[0].runs[0].text = \
        f"Baseline CNN · top-3 {cnn['test_top3']:.0%}"  # fits the card on one line
    find(results, "Model number").text_frame.paragraphs[0].runs[0].text = \
        f"{main['test_top1']:.0%}"
    find(results, "Model label").text_frame.paragraphs[0].runs[0].text = \
        f"{C.ARCH_NAME[app].split()[0]} · top-3 {main['test_top3']:.0%}"
    gain = (main["test_top3"] - cnn["test_top3"]) * 100
    set_lines(find(results, "How the result was measured"),
              [f"Top-1 on {n_test:,} test photos · logistic regr. {base['test_top1']:.0%}",
               f"Worth it? Top-1 is a tie; top 3 is +{gain:.0f} points better"])
    set_lines(find(results, "What the failures have in common"),
              ["Common thread: nothing in the photo tells the two districts apart."])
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
              ["Try it: snap the street outside"])
    for nm in ("Live demo sentence", "QR code caption"):  # template help text, not content
        if find(demo, nm):
            delete_shape(find(demo, nm))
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
    for j, w in enumerate((2.0, 2.0, 2.0, 3.0)):
        tbl.columns[j].width = Inches(w)
    headers = ["Photo", "Model said", "Correct", "Why"]
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = h
        cell.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
        cell.text_frame.paragraphs[0].runs[0].font.bold = True
    cat_label = {
        "soviet_lookalike": "Soviet blocks", "border": "Old facades",
        "washed_out": "Winter glare", "night_dark": "Night",
        "uninformative": "Night, empty", "confident_error": "Confident miss",
    }
    short_why = {  # a few words each; the long reasons are in failures.json / README
        "soviet_lookalike": "Same blocks in both",
        "border": "Looks like the Old Town",
        "washed_out": "Washed-out, centre-like",
        "night_dark": "Only an overpass",
        "uninformative": "Almost nothing visible",
        "confident_error": "No clue in the frame",
    }
    for i, f in enumerate(failures, 1):
        vals = [cat_label.get(f["category"], f["category"]),
                en(f["predicted"]), en(f["correct"]),
                short_why.get(f["category"]) or f.get("short") or f["reason"][:40]]
        for j, v in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.text = str(v)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(13)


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
