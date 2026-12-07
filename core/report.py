"""Class and student reports: PDF (English), HTML (UI language) and CSV."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime, timezone

import pandas as pd
from fpdf import FPDF

from . import viz
from .branding import APP_NAME, APP_VERSION, BRAND, COMPANY, COMPANY_EMAIL, COMPANY_SITE, COMPANY_TAGLINE
from .i18n import RTL_LANGUAGES, translate

_REPLACE = {"—": "-", "–": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "≈": "~",
            "→": "->", "•": "-", "×": "x", "₂": "2", "≤": "<=", "≥": ">="}

RESPONSIBLE_USE = ("These are statistical estimates from past Open University students, for early "
                   "support only. Use them to start a conversation with the student - never to "
                   "grade, exclude or label anyone.")


def _l1(text) -> str:
    s = str(text)
    for a, b in _REPLACE.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def _hex(c: str):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class _PDF(FPDF):
    title_text = "Report"

    def header(self):
        self.set_fill_color(*_hex(BRAND["primary"]))
        self.rect(0, 0, self.w, 18, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 13)
        self.set_xy(10, 4)
        self.cell(0, 6, _l1(f"{APP_NAME}  |  {self.title_text}"))
        self.set_font("Helvetica", "", 8)
        self.set_xy(10, 10)
        self.cell(0, 5, _l1(f"{COMPANY} - {COMPANY_TAGLINE}"))
        self.set_text_color(20, 35, 31)
        self.set_y(24)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(91, 107, 122)
        self.cell(0, 5, _l1(f"{APP_NAME} v{APP_VERSION} by {COMPANY} | {COMPANY_SITE} | {COMPANY_EMAIL}"
                            f" | Page {self.page_no()}"), align="C")


def _new_pdf(title: str) -> _PDF:
    pdf = _PDF(format="A4")
    pdf.title_text = title
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_page()
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, _l1(f"Generated {_now()}"), new_x="LMARGIN", new_y="NEXT")
    return pdf


def _section(pdf: _PDF, title: str):
    pdf.ln(2)
    pdf.set_text_color(*_hex(BRAND["primary"]))
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, _l1(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(20, 35, 31)
    pdf.set_font("Helvetica", "", 9.5)


def _kv(pdf: _PDF, rows):
    pdf.set_font("Helvetica", "", 9)
    with pdf.table(col_widths=(55, 125), text_align="LEFT", line_height=5.5,
                   first_row_as_headings=False) as table:
        for k, v in rows:
            r = table.row()
            r.cell(_l1(k))
            r.cell(_l1(v))


def _df_table(pdf: _PDF, df: pd.DataFrame, font: float = 8, widths=None):
    pdf.set_font("Helvetica", "", font)
    with pdf.table(text_align="LEFT", line_height=4.8, col_widths=widths) as table:
        head = table.row()
        for c in df.columns:
            head.cell(_l1(c))
        for _, rec in df.iterrows():
            row = table.row()
            for v in rec.values:
                row.cell(_l1(v))


def _image(pdf: _PDF, png: bytes, w: float):
    from PIL import Image
    iw, ih = Image.open(io.BytesIO(png)).size
    h = w * ih / iw
    if pdf.get_y() + h > pdf.h - 16:
        pdf.add_page()
    pdf.image(io.BytesIO(png), x=(pdf.w - w) / 2, w=w)
    pdf.ln(2)


def _note(pdf: _PDF, text: str):
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4.5, _l1(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)


# ---------------------------------------------------------------- class report
def class_table(results: pd.DataFrame) -> pd.DataFrame:
    """English table used in PDF and CSV. `results` comes from views (already sorted by risk)."""
    cols = {"student_id": "Student", "code_module": "Module", "Risk": "Risk %", "Risk level": "Level",
            "Predicted result": "Likely result", "Top reason": "Main factor"}
    t = results[[c for c in cols if c in results.columns]].rename(columns=cols).copy()
    if "Risk %" in t:
        t["Risk %"] = (t["Risk %"] * 100).round(0).astype(int)
    return t


def class_pdf(results: pd.DataFrame, model_name: str, mode_note: str) -> bytes:
    pdf = _new_pdf("Class Early-Warning Report")
    counts = results["Risk level"].value_counts().to_dict()
    _section(pdf, "1. Summary")
    _kv(pdf, [("Students analysed", str(len(results))), ("High risk", str(counts.get("High", 0))),
              ("Medium risk", str(counts.get("Medium", 0))), ("Low risk", str(counts.get("Low", 0))),
              ("Average risk", f"{results['Risk'].mean() * 100:.0f}%"), ("Model", model_name),
              ("Features", mode_note)])
    _note(pdf, "Risk = estimated chance the student fails or withdraws. High >= 65%, Medium 35-65%, "
               "Low < 35%. " + RESPONSIBLE_USE)
    _image(pdf, viz.level_counts_png(counts), w=95)
    _image(pdf, viz.risk_hist_png(results["Risk"].to_numpy()), w=120)
    pdf.add_page()
    _section(pdf, "2. Students, highest risk first")
    _df_table(pdf, class_table(results), font=7.5)
    return bytes(pdf.output())


def class_csv(results: pd.DataFrame) -> bytes:
    out = results.copy()
    for c in [c for c in out.columns if c == "Risk" or c.startswith("P(")]:
        out[c] = (out[c] * 100).round(1)
    out = out.rename(columns={"Risk": "Risk %"})
    return out.to_csv(index=False).encode("utf-8-sig")


# ---------------------------------------------------------------- student report
def student_pdf(inputs: dict, pred: dict, reasons: pd.DataFrame, model_name: str, labels: dict) -> bytes:
    pdf = _new_pdf("Student Outcome Estimate")
    _section(pdf, "1. Student details")
    _kv(pdf, [(labels.get(k, k), str(v)) for k, v in inputs.items()])
    _section(pdf, "2. Estimate")
    _kv(pdf, [("Most likely result", pred["result"]), ("Risk of Fail or Withdrawn", f"{pred['risk'] * 100:.0f}%"),
              ("Risk level", pred["level"]), ("Model", model_name)])
    _image(pdf, viz.proba_png(pred["probs"]), w=110)
    _section(pdf, "3. What drives this estimate")
    _df_table(pdf, reasons, font=8.5)
    _note(pdf, "Each row shows how much the risk would change if that one factor were typical for OULAD "
               "students (positive = this factor raises the risk). " + RESPONSIBLE_USE)
    return bytes(pdf.output())


# ---------------------------------------------------------------- HTML
def _img(png: bytes) -> str:
    return f'<img style="max-width:100%;height:auto" src="data:image/png;base64,{base64.b64encode(png).decode()}"/>'


def _html(title: str, body: str, lang: str) -> bytes:
    rtl = lang in RTL_LANGUAGES
    b = BRAND
    doc = f"""<!DOCTYPE html><html lang="{lang}" dir="{'rtl' if rtl else 'ltr'}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>
body{{font-family:'Segoe UI','Noto Sans','Noto Sans Devanagari','Noto Nastaliq Urdu',sans-serif;margin:0;background:{b['bg']};color:{b['ink']}}}
header{{background:{b['primary']};color:#fff;padding:18px 28px}} header h1{{margin:0;font-size:22px}} header p{{margin:4px 0 0;opacity:.85}}
main{{max-width:980px;margin:0 auto;padding:20px 24px}} h2{{color:{b['primary']};border-bottom:2px solid {b['accent']};padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;background:#fff;margin:8px 0 16px}} th,td{{border:1px solid {b['border']};padding:6px 10px;text-align:start;font-size:14px}}
th{{background:#eef3fa}} .note{{color:{b['muted']};font-size:13px}} .High{{color:#C8423B;font-weight:600}} .Medium{{color:#B07A10;font-weight:600}} .Low{{color:#2E7D46}}
footer{{text-align:center;color:{b['muted']};font-size:13px;padding:20px}}
</style></head><body>
<header><h1>{html.escape(title)}</h1><p>{APP_NAME} · {COMPANY} — {COMPANY_TAGLINE} · {_now()}</p></header>
<main>{body}</main>
<footer>{APP_NAME} v{APP_VERSION} · <a href="{COMPANY_SITE}">{COMPANY}</a> · {COMPANY_EMAIL}</footer>
</body></html>"""
    return doc.encode("utf-8")


def _rows_html(rows) -> str:
    return "<table>" + "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
                               for k, v in rows) + "</table>"


def class_html(results: pd.DataFrame, model_name: str, lang: str, labels: dict) -> bytes:
    t = lambda k, **kw: translate(k, lang, **kw)  # noqa: E731
    counts = results["Risk level"].value_counts().to_dict()
    body = [f"<h2>{t('summary')}</h2>",
            _rows_html([(t("students"), len(results)), (t("lvl_high"), counts.get("High", 0)),
                        (t("lvl_medium"), counts.get("Medium", 0)), (t("lvl_low"), counts.get("Low", 0)),
                        (t("avg_risk"), f"{results['Risk'].mean() * 100:.0f}%"), (t("sidebar_model"), model_name)]),
            f'<p class="note">{html.escape(t("risk_def"))} {html.escape(t("responsible_use"))}</p>',
            _img(viz.level_counts_png(counts)), _img(viz.risk_hist_png(results["Risk"].to_numpy())),
            f"<h2>{t('students_by_risk')}</h2><table><tr>"
            + "".join(f"<th>{html.escape(h)}</th>" for h in
                      [t("student"), t("f_code_module"), t("risk"), t("risk_level"), t("likely_result"), t("main_factor")])
            + "</tr>"]
    for _, r in results.iterrows():
        body.append(
            f"<tr><td>{html.escape(str(r.get('student_id', '')))}</td><td>{html.escape(str(r['code_module']))}</td>"
            f"<td>{r['Risk'] * 100:.0f}%</td><td class='{r['Risk level']}'>{html.escape(labels['levels'][r['Risk level']])}</td>"
            f"<td>{html.escape(labels['results'][r['Predicted result']])}</td>"
            f"<td>{html.escape(str(r.get('Top reason local', r.get('Top reason', ''))))}</td></tr>")
    body.append("</table>")
    return _html(f"{APP_NAME} — {t('class_report_title')}", "\n".join(body), lang)


def student_html(inputs: dict, pred: dict, reasons: pd.DataFrame, model_name: str, lang: str,
                 labels: dict) -> bytes:
    t = lambda k, **kw: translate(k, lang, **kw)  # noqa: E731
    body = [f"<h2>{t('student_details')}</h2>",
            _rows_html([(labels["features"].get(k, k), v) for k, v in inputs.items()]),
            f"<h2>{t('estimate')}</h2>",
            _rows_html([(t("likely_result"), labels["results"][pred["result"]]),
                        (t("risk"), f"{pred['risk'] * 100:.0f}%"),
                        (t("risk_level"), labels["levels"][pred["level"]]), (t("sidebar_model"), model_name)]),
            _img(viz.proba_png(pred["probs"])),
            f"<h2>{t('why_title')}</h2>", reasons.to_html(index=False, border=0),
            f'<p class="note">{html.escape(t("why_note"))} {html.escape(t("responsible_use"))}</p>']
    return _html(f"{APP_NAME} — {t('student_report_title')}", "\n".join(body), lang)
