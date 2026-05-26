"""Generate a 3-page A3 *landscape* vector PDF poster for Mini Open-Claw.

Each page is A3 landscape (1191 × 842 pt).  When printed and stacked
vertically the three sheets form a tall academic poster:

  Page 1 — Title / Abstract / Initial Situation (+ ReAct loop diagram)
  Page 2 — Approach (full system architecture diagram + detail columns)
  Page 3 — Results & Demo / Learnings & Limitations

Uses reportlab to emit a true vector PDF — every shape and glyph is a
vector primitive, so the result prints crisply at any size.

Run:    python docs/build_poster.py
Output: docs/poster.pdf
"""
from __future__ import annotations

import math
from pathlib import Path

from reportlab.lib.colors import Color
from reportlab.lib.pagesizes import A3
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas


# ----------------------------- Page geometry --------------------------------
PAGE_W_PT = A3[1]   # 1191 pt
PAGE_H_PT = A3[0]   # 842 pt

W = 3307
H = 2338
SCALE = PAGE_W_PT / W

OUT_PDF = Path(__file__).with_name("poster.pdf")


# ----------------------------- Palette --------------------------------------
def _rgb(r: int, g: int, b: int) -> Color:
    return Color(r / 255.0, g / 255.0, b / 255.0)


INDIGO       = _rgb(30, 27, 75)
INDIGO_DEEP  = _rgb(15, 12, 50)
INDIGO_SOFT  = _rgb(79, 70, 229)
EMERALD      = _rgb(4, 120, 87)
EMERALD_SOFT = _rgb(16, 185, 129)
AMBER        = _rgb(180, 83, 9)
ROSE         = _rgb(190, 18, 60)
SLATE_900    = _rgb(15, 23, 42)
SLATE_700    = _rgb(51, 65, 85)
SLATE_500    = _rgb(100, 116, 139)
SLATE_400    = _rgb(148, 163, 184)
SLATE_300    = _rgb(203, 213, 225)
SLATE_200    = _rgb(226, 232, 240)
SLATE_100    = _rgb(241, 245, 249)
WHITE        = _rgb(255, 255, 255)
PAPER        = _rgb(250, 250, 247)
INK_HEADER   = _rgb(235, 234, 250)


# ----------------------------- Fonts ----------------------------------------
FONTS_DIR = Path(__file__).parent / "fonts"
_FONT_FILES = {
    "regular": ("MiniclawSans",        "DejaVuSans.ttf"),
    "bold":    ("MiniclawSans-Bold",   "DejaVuSans-Bold.ttf"),
    "italic":  ("MiniclawSans-Italic", "DejaVuSans-Oblique.ttf"),
    "mono":    ("MiniclawMono",        "DejaVuSansMono.ttf"),
    "monob":   ("MiniclawMono-Bold",   "DejaVuSansMono-Bold.ttf"),
}
for _style, (name, file) in _FONT_FILES.items():
    pdfmetrics.registerFont(TTFont(name, str(FONTS_DIR / file)))


def font(style: str, size_px: int) -> tuple[str, int]:
    return (_FONT_FILES[style][0], size_px)


# ----------------------------- Vector draw wrapper --------------------------
class V:
    def __init__(self, c: rl_canvas.Canvas):
        self.c = c

    def _x(self, x: float) -> float:
        return x * SCALE

    def _y(self, y: float) -> float:
        return PAGE_H_PT - y * SCALE

    def _s(self, v: float) -> float:
        return v * SCALE

    def _apply_fill(self, fill):
        if fill is not None:
            self.c.setFillColor(fill)

    def _apply_stroke(self, outline, width):
        if outline is not None:
            self.c.setStrokeColor(outline)
            self.c.setLineWidth(max(width * SCALE, 0.1))

    def text(self, xy, msg, fnt, fill=SLATE_900):
        name, size_px = fnt
        size_pt = size_px * SCALE
        ascent, _ = pdfmetrics.getAscentDescent(name, size_pt)
        x, y_top = xy
        self.c.setFont(name, size_pt)
        self.c.setFillColor(fill)
        self.c.drawString(self._x(x), self._y(y_top) - ascent, msg)

    def text_vcenter(self, xy, msg, fnt, fill=SLATE_900):
        name, size_px = fnt
        size_pt = size_px * SCALE
        ascent, descent = pdfmetrics.getAscentDescent(name, size_pt)
        x, y_center = xy
        self.c.setFont(name, size_pt)
        self.c.setFillColor(fill)
        baseline = self._y(y_center) - (ascent + descent) / 2.0
        self.c.drawString(self._x(x), baseline, msg)

    def text_w(self, msg, fnt) -> float:
        name, size_px = fnt
        size_pt = size_px * SCALE
        return pdfmetrics.stringWidth(msg, name, size_pt) / SCALE

    def line(self, points, fill=SLATE_900, width=1):
        self.c.setStrokeColor(fill)
        self.c.setLineWidth(max(width * SCALE, 0.1))
        self.c.setLineCap(1)
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            self.c.line(self._x(x1), self._y(y1), self._x(x2), self._y(y2))

    def rectangle(self, xy, fill=None, outline=None, width=1):
        (x1, y1), (x2, y2) = xy
        rx = self._x(x1)
        ry = self._y(y2)
        rw = self._s(x2 - x1)
        rh = self._s(y2 - y1)
        self._apply_fill(fill)
        self._apply_stroke(outline, width)
        self.c.rect(rx, ry, rw, rh,
                    fill=1 if fill is not None else 0,
                    stroke=1 if outline is not None else 0)

    def rounded_rectangle(self, xy, radius, fill=None, outline=None, width=1):
        (x1, y1), (x2, y2) = xy
        rx = self._x(x1)
        ry = self._y(y2)
        rw = self._s(x2 - x1)
        rh = self._s(y2 - y1)
        r = self._s(radius)
        self._apply_fill(fill)
        self._apply_stroke(outline, width)
        self.c.roundRect(rx, ry, rw, rh, r,
                         fill=1 if fill is not None else 0,
                         stroke=1 if outline is not None else 0)

    def polygon(self, points, fill=None, outline=None, width=1):
        p = self.c.beginPath()
        p.moveTo(self._x(points[0][0]), self._y(points[0][1]))
        for x, y in points[1:]:
            p.lineTo(self._x(x), self._y(y))
        p.close()
        self._apply_fill(fill)
        self._apply_stroke(outline, width)
        self.c.drawPath(p,
                        fill=1 if fill is not None else 0,
                        stroke=1 if outline is not None else 0)

    def image(self, path, xy, preserve_aspect=True, mask="auto"):
        """Draw a raster image fit inside the box xy=[(x1,y1),(x2,y2)] (poster coords)."""
        (x1, y1), (x2, y2) = xy
        bx = self._x(x1)
        by = self._y(y2)
        bw = self._s(x2 - x1)
        bh = self._s(y2 - y1)
        if preserve_aspect:
            try:
                from reportlab.lib.utils import ImageReader
                ir = ImageReader(str(path))
                iw, ih = ir.getSize()
            except Exception:
                ir, iw, ih = str(path), bw, bh
            scale = min(bw / iw, bh / ih)
            dw, dh = iw * scale, ih * scale
            dx = bx + (bw - dw) / 2
            dy = by + (bh - dh) / 2
            self.c.drawImage(ir, dx, dy, width=dw, height=dh, mask=mask)
        else:
            self.c.drawImage(str(path), bx, by, width=bw, height=bh, mask=mask)

    def dashed_line(self, points, fill=SLATE_700, width=1, dash=(8, 4)):
        self.c.setStrokeColor(fill)
        self.c.setLineWidth(max(width * SCALE, 0.1))
        self.c.setDash(dash[0], dash[1])
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            self.c.line(self._x(x1), self._y(y1), self._x(x2), self._y(y2))
        self.c.setDash()  # reset


# ----------------------------- Layout helpers -------------------------------
def wrap(d: V, msg, fnt, max_w):
    out, line = [], ""
    for word in msg.split():
        cand = (line + " " + word).strip()
        if d.text_w(cand, fnt) <= max_w:
            line = cand
        else:
            if line:
                out.append(line)
            line = word
    if line:
        out.append(line)
    return out


def rounded(d: V, xy, radius, fill=None, outline=None, width=1):
    d.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def card(d: V, x, y, w, h, fill=WHITE, border=SLATE_200, radius=18, shadow=True):
    if shadow:
        for off in range(6, 0, -1):
            shade = 245 - off * 2
            d.rounded_rectangle(
                [(x + off, y + off), (x + w + off, y + h + off)],
                radius=radius, fill=_rgb(shade, shade, shade))
    rounded(d, [(x, y), (x + w, y + h)], radius=radius,
            fill=fill, outline=border, width=2)


def section_title(d: V, x, y, title, accent=INDIGO, size=52):
    f = font("bold", size)
    d.text((x, y), title, f, fill=accent)
    w = d.text_w(title, f)
    d.line([(x, y + size + 12), (x + w, y + size + 12)], fill=accent, width=4)
    return y + size + 30


def kicker(d: V, x, y, msg, color=SLATE_500, size=26, max_w=None):
    f = font("italic", size)
    if max_w is None:
        d.text((x, y), msg, f, fill=color)
        return y + size + 12
    cy = y
    for ln in wrap(d, msg, f, max_w):
        d.text((x, cy), ln, f, fill=color)
        cy += size + 6
    return cy


def chip(d: V, x, y, label, fill=SLATE_100, border=SLATE_300, text_color=SLATE_700,
         padx=14, pady=6, font_style="bold", font_size=22, min_w=None):
    f = font(font_style, font_size)
    tw = d.text_w(label, f)
    th = font_size + 4
    chip_h = th + 2 * pady
    chip_w = tw + 2 * padx
    if min_w is not None and chip_w < min_w:
        chip_w = min_w
        text_x = x + (chip_w - tw) / 2
    else:
        text_x = x + padx
    rounded(d, [(x, y), (x + chip_w, y + chip_h)],
            radius=chip_h // 2, fill=fill, outline=border, width=2)
    d.text_vcenter((text_x, y + chip_h / 2), label, f, fill=text_color)
    return chip_w


def draw_arrow(d: V, p1, p2, color=SLATE_700, width=4, head=14):
    d.line([p1, p2], fill=color, width=width)
    angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    left  = (p2[0] - head * math.cos(angle - math.pi / 7),
             p2[1] - head * math.sin(angle - math.pi / 7))
    right = (p2[0] - head * math.cos(angle + math.pi / 7),
             p2[1] - head * math.sin(angle + math.pi / 7))
    d.polygon([p2, left, right], fill=color)


# ----------------------------- Shared page elements -------------------------
MARGIN = 80


def draw_header(d: V, slim=False):
    if slim:
        hh = 100
        d.rectangle([(0, 0), (W, hh)], fill=INDIGO)
        d.polygon([(0, hh - 16), (W, hh - 36),
                   (W, hh), (0, hh)], fill=INDIGO_DEEP)
        d.rectangle([(0, hh), (W, hh + 6)], fill=EMERALD)
        d.text((MARGIN, 18), "MINI  OPEN-CLAW", font("bold", 60), fill=WHITE)
        return hh + 6
    else:
        hh = 250
        d.rectangle([(0, 0), (W, hh)], fill=INDIGO)
        d.polygon([(0, hh - 30), (W, hh - 70),
                   (W, hh), (0, hh)], fill=INDIGO_DEEP)
        d.rectangle([(0, hh), (W, hh + 8)], fill=EMERALD)
        for i in range(3):
            x0 = W - 420 + i * 60
            y0 = 30
            d.polygon(
                [(x0, y0), (x0 + 18, y0),
                 (x0 + 90, y0 + 180), (x0 + 72, y0 + 180)],
                fill=EMERALD_SOFT)
        d.text((MARGIN, 26), "MINI  OPEN-CLAW", font("bold", 110), fill=WHITE)
        d.text((MARGIN, 148),
               "A Lightweight, Provider-Agnostic ReAct Agent Harness",
               font("regular", 38), fill=INK_HEADER)
        d.text((MARGIN, 196),
               "Built on LangGraph + LangChain  ·  Brains vs. Hands by design",
               font("italic", 28), fill=_rgb(180, 185, 220))
        d.text((MARGIN, 226),
               "Applied Generative AI  —  TU Wien 2025S",
               font("regular", 22), fill=_rgb(150, 160, 200))
        return hh + 8


def draw_footer(d: V):
    foot_h = 56
    foot_y = H - foot_h
    d.rectangle([(0, foot_y), (W, H)], fill=INDIGO_DEEP)
    d.text((MARGIN, foot_y + 16),
           "Mini Open-Claw  —  Reason / Act / Observe  —  LangGraph + LangChain  —  "
           "Brains vs. Hands  —  Human-in-the-Loop by default",
           font("italic", 22), fill=_rgb(200, 205, 230))


# ======================== REUSABLE: ReAct loop diagram ======================
def draw_react_loop(d: V, ox, oy, avail_w, avail_h):
    """Draw the Reason/Act/Observe state machine loop within a bounding box
    anchored at (ox, oy) with dimensions (avail_w, avail_h).
    Used on page 1 (Initial Situation)."""
    node_h = 100
    node_w = 230

    cy_main = oy + avail_h // 2 - 20
    slot_w = avail_w // 5
    cx0 = ox + slot_w
    cx1 = ox + slot_w * 2
    cx2 = ox + slot_w * 3
    cx3 = ox + slot_w * 4

    def node(cx, cy, label, sub, w=node_w, h=node_h, fill_c=WHITE,
             border=INDIGO, label_color=INDIGO):
        x0 = cx - w // 2
        y0 = cy - h // 2
        rounded(d, [(x0, y0), (x0 + w, y0 + h)],
                radius=h // 2, fill=fill_c, outline=border, width=4)
        f_lbl = font("bold", 26)
        lw = d.text_w(label, f_lbl)
        d.text((cx - lw // 2, cy - 28), label, f_lbl, fill=label_color)
        if sub:
            f_sub = font("italic", 16)
            sw = d.text_w(sub, f_sub)
            d.text((cx - sw // 2, cy + 6), sub, f_sub, fill=SLATE_500)
        return (x0, y0, x0 + w, y0 + h)

    # COMPACT above REASON
    compact_cy = cy_main - 170
    n_compact = node(cx1, compact_cy, "COMPACT",
                     "tokens > N: summarise",
                     fill_c=_rgb(243, 232, 255), border=INDIGO_DEEP,
                     label_color=INDIGO_DEEP, w=380)

    n_start  = node(cx0, cy_main, "START",   "user task",
                    fill_c=SLATE_100, border=SLATE_500, label_color=SLATE_700, w=200)
    n_reason = node(cx1, cy_main, "REASON",  "LLM proposes step",
                    border=INDIGO_SOFT, label_color=INDIGO)
    n_act    = node(cx2, cy_main, "ACT",     "tool call (gated)",
                    fill_c=_rgb(255, 247, 237), border=AMBER, label_color=AMBER)
    n_obs    = node(cx3, cy_main, "OBSERVE", "tool result",
                    border=EMERALD, label_color=EMERALD)

    draw_arrow(d, (cx1, n_compact[3] + 4), (cx1, n_reason[1] - 8),
               color=INDIGO_DEEP, width=4)
    draw_arrow(d, (n_start[2] + 4, cy_main), (n_reason[0] - 8, cy_main),
               color=SLATE_700, width=4)
    draw_arrow(d, (n_reason[2] + 4, cy_main), (n_act[0] - 8, cy_main),
               color=INDIGO_SOFT, width=4)
    draw_arrow(d, (n_act[2] + 4, cy_main), (n_obs[0] - 8, cy_main),
               color=AMBER, width=4)

    # HITL pill
    hitl_cx = (cx1 + cx2) // 2
    hitl_w, hitl_h = 80, 34
    rounded(d, [(hitl_cx - hitl_w // 2, cy_main - hitl_h // 2),
                (hitl_cx + hitl_w // 2, cy_main + hitl_h // 2)],
            radius=hitl_h // 2, fill=_rgb(255, 247, 237), outline=AMBER, width=3)
    f_hitl = font("bold", 18)
    hw = d.text_w("HITL", f_hitl)
    d.text_vcenter((hitl_cx - hw // 2, cy_main), "HITL", f_hitl, fill=AMBER)

    d.text((hitl_cx - 120, cy_main - 90),
           "interrupt_before=['act']", font("monob", 17), fill=AMBER)
    d.text((hitl_cx - 140, cy_main - 66),
           "[y]es / [a]ll-session / [n]o", font("italic", 16), fill=AMBER)

    # END below REASON
    end_cx = cx1 - 60
    end_cy = cy_main + 160
    n_end = node(end_cx, end_cy, "END", "final answer",
                 fill_c=SLATE_100, border=SLATE_500, label_color=SLATE_700, w=200)
    draw_arrow(d, (end_cx, n_reason[3] + 4), (end_cx, n_end[1] - 8),
               color=SLATE_500, width=4)

    label_x = end_cx + 120
    d.text((label_x, n_reason[3] + 22),
           "if no tool_calls -> finish", font("italic", 18), fill=SLATE_500)

    # Loop back
    loop_y = cy_main + 124
    loop_enter_x = cx1 + 60
    d.line([(cx3, n_obs[3] + 4), (cx3, loop_y)], fill=EMERALD, width=4)
    d.line([(cx3, loop_y), (loop_enter_x, loop_y)], fill=EMERALD, width=4)
    draw_arrow(d, (loop_enter_x, loop_y),
               (loop_enter_x, n_reason[3] + 4), color=EMERALD, width=4)

    d.text((cx2 - 70, loop_y + 12),
           "loop back  —  observation feeds next REASON",
           font("italic", 18), fill=EMERALD)


# ============================================================================
# PAGE 1 — Title / Abstract / Initial Situation (+ ReAct diagram below)
# ============================================================================
def build_page1(c: rl_canvas.Canvas) -> None:
    d = V(c)
    d.rectangle([(0, 0), (W, H)], fill=PAPER)
    top = draw_header(d, slim=False)

    inner_w = W - 2 * MARGIN
    content_top = top + 18
    gap = 28

    # ---- Layout: Abstract (left, portrait) + Initial Situation (right) ----
    abs_w = int(inner_w * 0.30)
    sit_w = inner_w - abs_w - gap
    top_h = 1100  # height for both top cards

    # ---- Abstract card (portrait shape — taller than wide) ----
    card(d, MARGIN, content_top, abs_w, top_h)
    y = section_title(d, MARGIN + 30, content_top + 22,
                      "Abstract", accent=INDIGO_SOFT, size=44)
    abstract_text = (
        "Mini Open-Claw is an educational, provider-agnostic ReAct (Reasoning "
        "and Acting) agent harness built to explore autonomous local task "
        "delegation. Developed using low-level LangGraph and LangChain "
        "components, it avoids high-level \"magic\" wrappers to give developers "
        "absolute control over the core execution loop."
    )
    abstract_text2 = (
        "The system features a strict separation between an agent's physical "
        "capabilities (Hands/Tools) and its contextual execution playbooks "
        "(Brains/Skills)."
    )
    abstract_text3 = (
        "Featuring a multi-layered memory model, a containerized security "
        "architecture, and a dual-interface delivery (CLI and Telegram), Mini "
        "Open-Claw demonstrates how local code execution can be made safe, "
        "modular, and fully auditable."
    )
    f_abs = font("regular", 28)
    for para in [abstract_text, abstract_text2, abstract_text3]:
        for ln in wrap(d, para, f_abs, abs_w - 64):
            d.text((MARGIN + 30, y), ln, f_abs, fill=SLATE_700)
            y += 36
        y += 18

    # Key concepts chips at bottom of abstract
    y += 10
    concepts = [
        ("LangGraph", INDIGO_SOFT, _rgb(245, 243, 255)),
        ("LangChain", INDIGO, SLATE_100),
        ("ReAct Loop", EMERALD, _rgb(236, 253, 245)),
        ("Docker", AMBER, _rgb(255, 247, 237)),
        ("HITL", ROSE, _rgb(255, 241, 242)),
        ("Provider-Agnostic", INDIGO_SOFT, _rgb(245, 243, 255)),
        ("Multi-Layer Memory", EMERALD, _rgb(236, 253, 245)),
    ]
    cx = MARGIN + 30
    for label, border_c, bg_c in concepts:
        cw = chip(d, cx, y, label, fill=bg_c, border=border_c,
                  text_color=border_c, padx=12, pady=5, font_size=20)
        cx += cw + 10
        if cx > MARGIN + abs_w - 120:
            cx = MARGIN + 30
            y += 42

    # ---- Initial Situation / Problem (right column) ----
    sit_x = MARGIN + abs_w + gap
    card(d, sit_x, content_top, sit_w, top_h)
    y = section_title(d, sit_x + 30, content_top + 22,
                      "Initial Situation / Problem", accent=AMBER, size=44)
    y = kicker(d, sit_x + 30, y,
               "As LLMs shift from passive chat to autonomous agents, "
               "engineering challenges move from prompt tuning to "
               "infrastructural safety and execution control:",
               max_w=sit_w - 64, size=28, color=SLATE_700)
    y += 18

    problems = [
        ("Black-Box Dilemma",
         "High-level frameworks hide loop mechanics, preventing granular "
         "tracking of agent decisions. Developers cannot inspect why the "
         "agent chose a particular tool or how it handles errors.",
         INDIGO_SOFT, _rgb(245, 243, 255)),
        ("Attack Surface",
         "Granting an LLM shell access introduces massive vulnerabilities "
         "to prompt injection and destructive commands. Without isolation, "
         "a single rogue tool call can compromise the host system.",
         ROSE, _rgb(255, 241, 242)),
        ("Token Explosion & Amnesia",
         "Agents in cyclic loops consume context rapidly. Without memory "
         "compaction, systems hit context limits or lose critical parameters "
         "mid-task, leading to infinite retry loops.",
         AMBER, _rgb(255, 247, 237)),
        ("Rigid Capabilities",
         "Coupling business logic to tool execution makes systems brittle "
         "and difficult to extend. Adding a new domain requires editing "
         "tool code rather than dropping in a markdown playbook.",
         EMERALD, _rgb(236, 253, 245)),
    ]
    f_title_p = font("bold", 28)
    f_desc_p = font("regular", 24)
    for title, desc, accent, bg in problems:
        lines = wrap(d, desc, f_desc_p, sit_w - 80)
        box_h = 38 + len(lines) * 30 + 18
        rounded(d, [(sit_x + 26, y), (sit_x + sit_w - 26, y + box_h)],
                radius=14, fill=bg, outline=accent, width=3)
        d.text((sit_x + 44, y + 12), title, f_title_p, fill=accent)
        ty = y + 44
        for ln in lines:
            d.text((sit_x + 44, ty), ln, f_desc_p, fill=SLATE_700)
            ty += 30
        y = ty + 18

    # ---- Screenshot Placeholders (full width, below both columns) ----
    scr_y = content_top + top_h + 18
    scr_h = H - scr_y - 76
    card(d, MARGIN, scr_y, inner_w, scr_h)
    ry = section_title(d, MARGIN + 34, scr_y + 16,
                       "Dual Interface  —  CLI & Telegram", accent=INDIGO, size=40)
    kicker(d, MARGIN + 34, ry,
           "Interactive REPL for developers, Telegram bot for mobile use — "
           "both backed by the same engine.",
           max_w=inner_w - 70, size=24, color=SLATE_500)

    scr_gap = 28
    scr_inner_w = (inner_w - 80 - scr_gap) // 2
    scr_inner_h = scr_h - 130
    scr_inner_y = scr_y + 110

    # CLI screenshot
    cli_x = MARGIN + 36
    rounded(d, [(cli_x, scr_inner_y),
                (cli_x + scr_inner_w, scr_inner_y + scr_inner_h)],
            radius=14, fill=SLATE_100, outline=INDIGO_SOFT, width=2)
    f_ph = font("bold", 28)
    f_sub = font("italic", 22)
    sub = "[ paste screenshot here ]"

    cli_img_path = Path(__file__).parent / "img" / "repl.png"
    cap_h = 36
    if cli_img_path.exists():
        pad = 14
        d.image(cli_img_path,
                [(cli_x + pad, scr_inner_y + pad),
                 (cli_x + scr_inner_w - pad,
                  scr_inner_y + scr_inner_h - cap_h)])
        lbl = "Developer CLI"
        lw = d.text_w(lbl, f_ph)
        d.text((cli_x + (scr_inner_w - lw) // 2,
                scr_inner_y + scr_inner_h - cap_h + 4),
               lbl, f_ph, fill=INDIGO)
    else:
        lbl = "Developer CLI"
        lw = d.text_w(lbl, f_ph)
        d.text((cli_x + (scr_inner_w - lw) // 2,
                scr_inner_y + scr_inner_h // 2 - 30),
               lbl, f_ph, fill=SLATE_400)
        sw = d.text_w(sub, f_sub)
        d.text((cli_x + (scr_inner_w - sw) // 2,
                scr_inner_y + scr_inner_h // 2 + 10),
               sub, f_sub, fill=SLATE_300)

    # Telegram screenshot
    tg_x = cli_x + scr_inner_w + scr_gap
    rounded(d, [(tg_x, scr_inner_y),
                (tg_x + scr_inner_w, scr_inner_y + scr_inner_h)],
            radius=14, fill=SLATE_100, outline=EMERALD, width=2)

    tg_img_path = Path(__file__).parent / "img" / "telegram-bot.png"
    cap_h = 36
    if tg_img_path.exists():
        pad = 14
        d.image(tg_img_path,
                [(tg_x + pad, scr_inner_y + pad),
                 (tg_x + scr_inner_w - pad,
                  scr_inner_y + scr_inner_h - cap_h)])
        lbl2 = "Telegram Bot"
        lw2 = d.text_w(lbl2, f_ph)
        d.text((tg_x + (scr_inner_w - lw2) // 2,
                scr_inner_y + scr_inner_h - cap_h + 4),
               lbl2, f_ph, fill=EMERALD)
    else:
        lbl2 = "Telegram Bot"
        lw2 = d.text_w(lbl2, f_ph)
        d.text((tg_x + (scr_inner_w - lw2) // 2,
                scr_inner_y + scr_inner_h // 2 - 30),
               lbl2, f_ph, fill=SLATE_400)
        sw2 = d.text_w(sub, f_sub)
        d.text((tg_x + (scr_inner_w - sw2) // 2,
                scr_inner_y + scr_inner_h // 2 + 10),
               sub, f_sub, fill=SLATE_300)

    draw_footer(d)


# ======================== FULL SYSTEM ARCHITECTURE DIAGRAM ==================
def draw_system_architecture(d: V, ox, oy, avail_w, avail_h):
    """Draw the full system architecture diagram with adequate margins."""

    # ---- Docker container boundary (dashed) ----
    docker_x = ox + 20
    docker_y = oy + 10
    docker_w = avail_w - 40
    docker_h = avail_h - 20
    rounded(d, [(docker_x, docker_y), (docker_x + docker_w, docker_y + docker_h)],
            radius=20, fill=None, outline=SLATE_300, width=3)
    d.dashed_line([(docker_x, docker_y + 20), (docker_x + docker_w, docker_y + 20)],
                  fill=SLATE_300, width=0)
    d.text((docker_x + 16, docker_y + 6),
           "Docker Container  (agent-env/)", font("monob", 20), fill=SLATE_400)

    # ---- Layout zones (wider gaps to prevent overlap) ----
    pad = 40  # increased from 30
    inner_x = docker_x + pad
    inner_y = docker_y + 44
    inner_w = docker_w - 2 * pad
    inner_h = docker_h - pad - 44

    # Vertical zones: Frontends | Engine Core | Data Stores
    fe_w = int(inner_w * 0.13)
    engine_w = int(inner_w * 0.56)
    data_w = inner_w - fe_w - engine_w - 2 * pad

    fe_x = inner_x
    engine_x = fe_x + fe_w + pad
    data_x = engine_x + engine_w + pad

    # =========== FRONTENDS column ===========
    fe_h = inner_h
    rounded(d, [(fe_x, inner_y), (fe_x + fe_w, inner_y + fe_h)],
            radius=16, fill=SLATE_100, outline=SLATE_300, width=2)
    d.text((fe_x + 14, inner_y + 12), "Frontends", font("bold", 24), fill=INDIGO)

    cli_y = inner_y + 48
    cli_h = int((fe_h - 90) * 0.45)
    rounded(d, [(fe_x + 12, cli_y), (fe_x + fe_w - 12, cli_y + cli_h)],
            radius=12, fill=WHITE, outline=INDIGO_SOFT, width=2)
    d.text((fe_x + 24, cli_y + 14), "Developer CLI", font("bold", 20), fill=INDIGO)
    d.text((fe_x + 24, cli_y + 42), "repl_ui.py", font("mono", 15), fill=SLATE_500)
    d.text((fe_x + 24, cli_y + 64), "Interactive REPL", font("regular", 15), fill=SLATE_500)
    d.text((fe_x + 24, cli_y + 84), "Trace viewer", font("regular", 15), fill=SLATE_500)
    d.text((fe_x + 24, cli_y + 104), "HITL stdin gate", font("regular", 15), fill=SLATE_500)

    tg_y = cli_y + cli_h + 20
    tg_h = fe_h - (tg_y - inner_y) - 20
    rounded(d, [(fe_x + 12, tg_y), (fe_x + fe_w - 12, tg_y + tg_h)],
            radius=12, fill=WHITE, outline=EMERALD, width=2)
    d.text((fe_x + 24, tg_y + 14), "Telegram Bot", font("bold", 20), fill=EMERALD)
    d.text((fe_x + 24, tg_y + 42), "telegram_bot.py", font("mono", 15), fill=SLATE_500)
    d.text((fe_x + 24, tg_y + 64), "Single-user", font("regular", 15), fill=SLATE_500)
    d.text((fe_x + 24, tg_y + 84), "notify_user tool", font("regular", 15), fill=SLATE_500)

    # Arrows from frontends -> engine (with gap)
    arrow_fe_x = fe_x + fe_w + 6
    arrow_eng_x = engine_x - 6
    cli_mid_y = cli_y + cli_h // 2
    tg_mid_y = tg_y + tg_h // 2
    draw_arrow(d, (arrow_fe_x, cli_mid_y), (arrow_eng_x, cli_mid_y),
               color=INDIGO_SOFT, width=3)
    draw_arrow(d, (arrow_fe_x, tg_mid_y), (arrow_eng_x, tg_mid_y),
               color=EMERALD, width=3)

    # =========== ENGINE CORE ===========
    rounded(d, [(engine_x, inner_y), (engine_x + engine_w, inner_y + inner_h)],
            radius=16, fill=_rgb(252, 251, 255), outline=INDIGO, width=3)
    d.text((engine_x + 16, inner_y + 10), "Engine  (engine.py)",
           font("bold", 24), fill=INDIGO)

    # --- Main Agent Graph (with extra internal padding) ---
    mg_pad = 18  # internal padding
    mg_x = engine_x + mg_pad
    mg_y = inner_y + 48
    mg_w = engine_w - 2 * mg_pad
    mg_h = int(inner_h * 0.38)
    rounded(d, [(mg_x, mg_y), (mg_x + mg_w, mg_y + mg_h)],
            radius=14, fill=WHITE, outline=INDIGO_SOFT, width=2)
    d.text((mg_x + 16, mg_y + 10), "Main Agent Graph  (StateGraph)",
           font("bold", 20), fill=INDIGO_SOFT)

    node_h_sm = 50
    node_w_sm = 130
    row_cy = mg_y + mg_h // 2 + 10

    def sm_node(cx, cy, label, fill_c, border_c, lbl_c, w=node_w_sm, h=node_h_sm):
        x0 = cx - w // 2
        y0 = cy - h // 2
        rounded(d, [(x0, y0), (x0 + w, y0 + h)],
                radius=h // 2, fill=fill_c, outline=border_c, width=3)
        f_n = font("bold", 18)
        lw = d.text_w(label, f_n)
        d.text((cx - lw // 2, cy - 10), label, f_n, fill=lbl_c)
        return (x0, y0, x0 + w, y0 + h)

    # Use wider spacing for nodes
    slots = mg_w // 6
    n_s = sm_node(mg_x + slots, row_cy, "START", SLATE_100, SLATE_500, SLATE_700)
    n_r = sm_node(mg_x + slots * 2, row_cy, "REASON", WHITE, INDIGO_SOFT, INDIGO)
    n_a = sm_node(mg_x + slots * 3, row_cy, "ACT", _rgb(255, 247, 237), AMBER, AMBER)
    n_o = sm_node(mg_x + slots * 4, row_cy, "OBSERVE", WHITE, EMERALD, EMERALD)
    n_e = sm_node(mg_x + slots * 5, row_cy, "END", SLATE_100, SLATE_500, SLATE_700)

    # Arrows with adequate gap (6px clearance from node edges)
    draw_arrow(d, (n_s[2] + 6, row_cy), (n_r[0] - 6, row_cy), color=SLATE_700, width=3)
    draw_arrow(d, (n_r[2] + 6, row_cy), (n_a[0] - 6, row_cy), color=INDIGO_SOFT, width=3)
    draw_arrow(d, (n_a[2] + 6, row_cy), (n_o[0] - 6, row_cy), color=AMBER, width=3)
    draw_arrow(d, (n_o[2] + 6, row_cy), (n_e[0] - 6, row_cy), color=EMERALD, width=3)

    # Loop back (OBSERVE -> REASON)
    loop_y_mg = row_cy + node_h_sm // 2 + 20
    obs_cx = mg_x + slots * 4
    rea_cx = mg_x + slots * 2 + 30
    d.line([(obs_cx, n_o[3] + 4), (obs_cx, loop_y_mg)], fill=EMERALD, width=3)
    d.line([(obs_cx, loop_y_mg), (rea_cx, loop_y_mg)], fill=EMERALD, width=3)
    draw_arrow(d, (rea_cx, loop_y_mg), (rea_cx, n_r[3] + 4), color=EMERALD, width=3)

    # COMPACT above REASON
    compact_cx = mg_x + slots * 2
    compact_cy = row_cy - node_h_sm - 28
    sm_node(compact_cx, compact_cy, "COMPACT",
            _rgb(243, 232, 255), INDIGO_DEEP, INDIGO_DEEP)
    draw_arrow(d, (compact_cx, compact_cy + node_h_sm // 2 + 4),
               (compact_cx, n_r[1] - 4), color=INDIGO_DEEP, width=3)

    # HITL label between REASON and ACT
    hitl_cx = (mg_x + slots * 2 + mg_x + slots * 3) // 2
    d.text((hitl_cx - 20, row_cy - node_h_sm // 2 - 14),
           "HITL", font("bold", 15), fill=AMBER)

    # --- Vertical layout: LLM strip at bottom, Research/Tools/Skills fill middle ---
    llm_strip_h = 56
    arrow_gap = 36  # breathing room for delegation arrows
    bottom_y = mg_y + mg_h + arrow_gap
    llm_y_pos = inner_y + inner_h - llm_strip_h - 10
    mid_h = llm_y_pos - bottom_y - 12  # height for Research / Tools+Skills

    # --- Research Subagent (left, pipeline flow diagram) ---
    rg_x = engine_x + mg_pad
    rg_y = bottom_y
    rg_w = int(mg_w * 0.48)
    rg_h = mid_h
    rounded(d, [(rg_x, rg_y), (rg_x + rg_w, rg_y + rg_h)],
            radius=14, fill=_rgb(236, 253, 245), outline=EMERALD, width=2)
    d.text((rg_x + 16, rg_y + 10), "Research Subagent",
           font("bold", 20), fill=EMERALD)
    d.text((rg_x + 16, rg_y + 34), "research.py — invoked via deep_research tool",
           font("italic", 16), fill=SLATE_500)

    # Pipeline stages (horizontal flow)
    pipe_y = rg_y + 62
    pipe_h = 44
    pipe_gap = 10
    stages = [
        ("Query In", SLATE_100, SLATE_700),
        ("Search", _rgb(255, 247, 237), AMBER),
        ("Inspect", _rgb(245, 243, 255), INDIGO_SOFT),
        ("Synthesize", _rgb(236, 253, 245), EMERALD),
        ("Report", SLATE_100, SLATE_700),
    ]
    n_stages = len(stages)
    total_gap = pipe_gap * (n_stages - 1)
    stage_w = (rg_w - 32 - total_gap) // n_stages
    sx = rg_x + 16
    stage_positions = []
    for label, bg, border in stages:
        rounded(d, [(sx, pipe_y), (sx + stage_w, pipe_y + pipe_h)],
                radius=pipe_h // 2, fill=bg, outline=border, width=2)
        f_s = font("bold", 14)
        sw = d.text_w(label, f_s)
        d.text((sx + (stage_w - sw) // 2, pipe_y + 13), label, f_s, fill=border)
        stage_positions.append((sx, sx + stage_w))
        sx += stage_w + pipe_gap

    # Arrows between stages
    for i in range(len(stage_positions) - 1):
        x1 = stage_positions[i][1] + 2
        x2 = stage_positions[i + 1][0] - 2
        draw_arrow(d, (x1, pipe_y + pipe_h // 2), (x2, pipe_y + pipe_h // 2),
                   color=EMERALD, width=2, head=8)

    # Detail annotations below the pipeline
    det_y = pipe_y + pipe_h + 14
    f_det = font("regular", 15)
    details = [
        ("Isolated state", "Separate MemorySaver, own thread_id"),
        ("Read-only tools", "internet_search + inspect_webpage only"),
        ("Auto-approve", "No HITL gates — subagent runs unattended"),
        ("Structured return", "Findings injected as ToolMessage to parent"),
    ]
    for title, desc in details:
        d.text((rg_x + 22, det_y), "•", font("bold", 15), fill=EMERALD)
        d.text((rg_x + 36, det_y), title, font("bold", 15), fill=EMERALD)
        tw = d.text_w(title, font("bold", 15))
        d.text((rg_x + 40 + tw, det_y), " — " + desc, f_det, fill=SLATE_700)
        det_y += 22

    # Delegation arrow from main ACT -> subagent (routed through the gap)
    act_cx = mg_x + slots * 3
    mid_arrow_y = mg_y + mg_h + arrow_gap // 2
    d.dashed_line([(act_cx, mg_y + mg_h + 4), (act_cx, mid_arrow_y)],
                  fill=EMERALD, width=3, dash=(10, 6))
    d.dashed_line([(act_cx, mid_arrow_y), (rg_x + rg_w // 2, mid_arrow_y)],
                  fill=EMERALD, width=3, dash=(10, 6))
    draw_arrow(d, (rg_x + rg_w // 2, mid_arrow_y),
               (rg_x + rg_w // 2, rg_y - 2), color=EMERALD, width=3, head=10)
    d.text((act_cx + 8, mid_arrow_y - 16), "deep_research",
           font("monob", 15), fill=EMERALD)

    # --- Tools & Skills (right side of engine) ---
    ts_x = rg_x + rg_w + mg_pad
    ts_w = mg_w - rg_w - mg_pad
    ts_y = bottom_y
    tools_h = int(mid_h * 0.55)
    skills_h = mid_h - tools_h - 12

    # Tools box (grouped by category, chip layout)
    rounded(d, [(ts_x, ts_y), (ts_x + ts_w, ts_y + tools_h)],
            radius=14, fill=_rgb(255, 247, 237), outline=AMBER, width=2)
    d.text((ts_x + 14, ts_y + 10), "Tools — the Hands",
           font("bold", 20), fill=AMBER)

    tool_groups = [
        ("File I/O", [("read_file", EMERALD), ("write_file", ROSE)]),
        ("Exec", [("run_shell", ROSE)]),
        ("Web", [("internet_search", EMERALD), ("inspect_webpage", EMERALD)]),
        ("Memory", [("remember", ROSE), ("forget", ROSE), ("load_skill", EMERALD)]),
        ("Meta", [("think", EMERALD), ("notify_user", ROSE)]),
    ]
    ty = ts_y + 38
    for group_name, tools in tool_groups:
        d.text((ts_x + 14, ty), group_name, font("bold", 14), fill=SLATE_500)
        tx = ts_x + 14 + d.text_w(group_name, font("bold", 14)) + 10
        for tname, col in tools:
            cw = chip(d, tx, ty - 2, tname, fill=SLATE_100, border=col,
                      text_color=SLATE_900, padx=8, pady=2, font_style="mono",
                      font_size=13)
            tx += cw + 6
            if tx > ts_x + ts_w - 80:
                tx = ts_x + 60
                ty += 24
        ty += 26

    # Skills box (3-stage funnel)
    sk_y = ts_y + tools_h + 12
    rounded(d, [(ts_x, sk_y), (ts_x + ts_w, sk_y + skills_h)],
            radius=14, fill=_rgb(236, 253, 245), outline=EMERALD, width=2)
    d.text((ts_x + 14, sk_y + 10), "Skills — the Brains",
           font("bold", 20), fill=EMERALD)
    d.text((ts_x + 14, sk_y + 34), ".miniclaw/skills/*.md",
           font("mono", 15), fill=SLATE_500)
    # Skills are author-written by the user, not generated by the agent.
    path_w = d.text_w(".miniclaw/skills/*.md", font("mono", 15))
    d.text((ts_x + 14 + path_w + 10, sk_y + 36),
           "— user-authored playbooks, drop-in markdown",
           font("italic", 13), fill=EMERALD)

    # 3-stage disclosure pipeline
    funnel_y = sk_y + 56
    funnel_h = 32
    stage_gap = 8
    funnel_stages = [
        ("Index", "name + 1-line desc", SLATE_100, SLATE_700),
        ("load_skill()", "LLM requests by name", _rgb(245, 243, 255), INDIGO_SOFT),
        ("Full SOP", "injected as observation", _rgb(236, 253, 245), EMERALD),
    ]
    fw_total = ts_w - 28
    fw_each = (fw_total - stage_gap * 2) // 3
    fx = ts_x + 14
    funnel_pos = []
    for label, sub, bg, border in funnel_stages:
        rounded(d, [(fx, funnel_y), (fx + fw_each, funnel_y + funnel_h)],
                radius=8, fill=bg, outline=border, width=2)
        f_fl = font("bold", 14)
        lw = d.text_w(label, f_fl)
        d.text((fx + (fw_each - lw) // 2, funnel_y + 4), label, f_fl, fill=border)
        f_fs = font("italic", 11)
        sw_f = d.text_w(sub, f_fs)
        d.text((fx + (fw_each - sw_f) // 2, funnel_y + 20), sub, f_fs, fill=SLATE_500)
        funnel_pos.append((fx, fx + fw_each))
        fx += fw_each + stage_gap

    # Arrows between funnel stages
    for i in range(len(funnel_pos) - 1):
        x1 = funnel_pos[i][1] + 2
        x2 = funnel_pos[i + 1][0] - 2
        draw_arrow(d, (x1, funnel_y + funnel_h // 2),
                   (x2, funnel_y + funnel_h // 2),
                   color=EMERALD, width=2, head=7)

    # Benefit note
    d.text((ts_x + 14, funnel_y + funnel_h + 10),
           "→  70% prompt reduction via progressive disclosure",
           font("bold", 14), fill=EMERALD)

    # Arrow from main ACT -> Tools (routed through the gap)
    tools_arrow_y = mid_arrow_y
    tools_cx = ts_x + ts_w // 2
    d.line([(mg_x + mg_w - 30, mg_y + mg_h + 4),
            (mg_x + mg_w - 30, tools_arrow_y)], fill=AMBER, width=3)
    d.line([(mg_x + mg_w - 30, tools_arrow_y),
            (tools_cx, tools_arrow_y)], fill=AMBER, width=3)
    draw_arrow(d, (tools_cx, tools_arrow_y),
               (tools_cx, ts_y - 2), color=AMBER, width=3, head=10)

    # --- LLM Factory (compact strip, full engine width, pinned to bottom) ---
    llm_x = engine_x + mg_pad
    llm_w = engine_w - 2 * mg_pad
    rounded(d, [(llm_x, llm_y_pos), (llm_x + llm_w, llm_y_pos + llm_strip_h)],
            radius=12, fill=_rgb(245, 243, 255), outline=INDIGO_SOFT, width=2)
    d.text((llm_x + 14, llm_y_pos + 6), "LLM Factory (llm.py)",
           font("bold", 18), fill=INDIGO)
    fw_label = d.text_w("LLM Factory (llm.py)", font("bold", 18))
    d.text((llm_x + 20 + fw_label, llm_y_pos + 8),
           "— single LLMConfig → 7 backends",
           font("italic", 15), fill=SLATE_500)
    providers = ["Anthropic", "OpenAI", "Gemini", "Vertex AI",
                 "Ollama", "OpenRouter", "Mock"]
    px = llm_x + 14
    py = llm_y_pos + 30
    for prov in providers:
        cw = chip(d, px, py, prov, fill=SLATE_100, border=INDIGO_SOFT,
                  text_color=INDIGO, padx=8, pady=2, font_size=14)
        px += cw + 8
    # =========== DATA STORES column ===========
    rounded(d, [(data_x, inner_y), (data_x + data_w, inner_y + inner_h)],
            radius=16, fill=SLATE_100, outline=SLATE_300, width=2)
    d.text((data_x + 14, inner_y + 10), "Memory & State",
           font("bold", 24), fill=INDIGO_SOFT)

    mem_y = inner_y + 48
    mem_gap = 14
    mem_h = (inner_h - 62 - 3 * mem_gap) // 4

    # Short-term
    rounded(d, [(data_x + 10, mem_y), (data_x + data_w - 10, mem_y + mem_h)],
            radius=12, fill=WHITE, outline=INDIGO_SOFT, width=2)
    d.text((data_x + 22, mem_y + 10), "Short-term", font("bold", 18), fill=INDIGO)
    d.text((data_x + 22, mem_y + 34), "Message buffer", font("regular", 16), fill=SLATE_700)
    d.text((data_x + 22, mem_y + 54), "8K token threshold", font("regular", 16), fill=SLATE_700)
    d.text((data_x + 22, mem_y + 74), "-> COMPACT node", font("mono", 15), fill=SLATE_500)

    lt_y = mem_y + mem_h + mem_gap
    rounded(d, [(data_x + 10, lt_y), (data_x + data_w - 10, lt_y + mem_h)],
            radius=12, fill=WHITE, outline=INDIGO_SOFT, width=2)
    d.text((data_x + 22, lt_y + 10), "Long-term", font("bold", 18), fill=INDIGO)
    d.text((data_x + 22, lt_y + 34), "AGENTS.md", font("monob", 16), fill=SLATE_700)
    d.text((data_x + 22, lt_y + 54), "Facts / Prefs /", font("regular", 16), fill=SLATE_700)
    d.text((data_x + 22, lt_y + 74), "Open Questions", font("regular", 16), fill=SLATE_700)

    sp_y = lt_y + mem_h + mem_gap
    rounded(d, [(data_x + 10, sp_y), (data_x + data_w - 10, sp_y + mem_h)],
            radius=12, fill=WHITE, outline=EMERALD, width=2)
    d.text((data_x + 22, sp_y + 10), "Sessions", font("bold", 18), fill=EMERALD)
    d.text((data_x + 22, sp_y + 34), "SQLite ckpts", font("mono", 16), fill=SLATE_700)
    d.text((data_x + 22, sp_y + 54), "per thread_id", font("regular", 16), fill=SLATE_700)
    d.text((data_x + 22, sp_y + 74), "--resume flag", font("regular", 16), fill=SLATE_500)

    vol_y = sp_y + mem_h + mem_gap
    rounded(d, [(data_x + 10, vol_y), (data_x + data_w - 10, vol_y + mem_h)],
            radius=12, fill=WHITE, outline=SLATE_500, width=2)
    d.text((data_x + 22, vol_y + 10), "Docker Volumes", font("bold", 18), fill=SLATE_700)
    d.text((data_x + 22, vol_y + 34), "main_state", font("mono", 15), fill=EMERALD)
    d.text((data_x + 22, vol_y + 52), "subagent_wks", font("mono", 15), fill=EMERALD)
    d.text((data_x + 22, vol_y + 70), "agent_logs", font("mono", 15), fill=EMERALD)

    # Arrow from engine -> data stores
    draw_arrow(d, (engine_x + engine_w + 6, inner_y + inner_h // 2),
               (data_x - 6, inner_y + inner_h // 2),
               color=INDIGO_SOFT, width=4)


# ============================================================================
# PAGE 2 — Approach (Full System Architecture + detail columns)
# ============================================================================
def build_page2(c: rl_canvas.Canvas) -> None:
    d = V(c)
    d.rectangle([(0, 0), (W, H)], fill=PAPER)
    top = draw_header(d, slim=True)

    inner_w = W - 2 * MARGIN

    # ---- Full Architecture Diagram (centrepiece) ----
    diag_y = top + 14
    diag_h = 1200
    card(d, MARGIN, diag_y, inner_w, diag_h)
    y = section_title(d, MARGIN + 36, diag_y + 18,
                      "Approach  —  Full System Architecture",
                      accent=INDIGO, size=44)
    kicker(d, MARGIN + 36, y,
           "The entire runtime modelled as explicit LangGraph state machines — "
           "main agent graph with HITL gates, research subagent delegation, "
           "containerised execution.",
           max_w=inner_w - 80, size=24, color=SLATE_500)

    draw_system_architecture(d, MARGIN + 20, diag_y + 120, inner_w - 40, diag_h - 140)

    # ---- Three detail columns below ----
    col_y = diag_y + diag_h + 18
    col_gap = 24
    col_w = (inner_w - 2 * col_gap) // 3
    col_h = H - col_y - 78

    f_body = font("regular", 26)
    f_bold_c = font("bold", 26)

    # Helper: draw a sub-box with title + wrapped description
    def detail_box(dx, dy, dw, title, desc, accent, bg, f_title=None, f_desc=None):
        if f_title is None:
            f_title = font("bold", 26)
        if f_desc is None:
            f_desc = font("regular", 24)
        lines = wrap(d, desc, f_desc, dw - 36)
        box_h = 38 + len(lines) * 30 + 16
        rounded(d, [(dx, dy), (dx + dw, dy + box_h)],
                radius=12, fill=bg, outline=accent, width=2)
        d.text((dx + 16, dy + 10), title, f_title, fill=accent)
        by = dy + 40
        for ln in lines:
            d.text((dx + 16, by), ln, f_desc, fill=SLATE_700)
            by += 30
        return dy + box_h + 12

    # --- Column 1: Brains vs. Hands ---
    card(d, MARGIN, col_y, col_w, col_h)
    ty = section_title(d, MARGIN + 24, col_y + 16,
                       "Brains vs. Hands", accent=EMERALD, size=38)
    box_w = col_w - 48

    ty = detail_box(MARGIN + 24, ty + 4, box_w,
                    "The Hands (Tools)",
                    "Executable @tool functions: read_file, run_shell, "
                    "internet_search, calendar_*, etc. Raw, stateless "
                    "capabilities — no business logic, no domain knowledge.",
                    AMBER, _rgb(255, 247, 237))

    ty = detail_box(MARGIN + 24, ty, box_w,
                    "The Brains (Skills)",
                    "Markdown SOPs under .miniclaw/skills/. Progressive "
                    "disclosure: 1-line index at startup, full body via "
                    "load_skill() on demand. Reduces initial prompt "
                    "overhead by 70%+.",
                    EMERALD, _rgb(236, 253, 245))

    ty = detail_box(MARGIN + 24, ty, box_w,
                    "Why Separate?",
                    "Adding a new domain (e.g. Kubernetes ops) requires "
                    "only a new .md file — zero tool code changes. Skills "
                    "are version-controlled, auditable, and composable.",
                    INDIGO_SOFT, _rgb(245, 243, 255))

    # --- Column 2: 3-Layer Memory ---
    cx2_left = MARGIN + col_w + col_gap
    card(d, cx2_left, col_y, col_w, col_h)
    ty = section_title(d, cx2_left + 24, col_y + 16,
                       "3-Layer Memory", accent=INDIGO_SOFT, size=38)

    ty = detail_box(cx2_left + 24, ty + 4, box_w,
                    "Short-Term Buffer",
                    "Token estimator watches messages. Over 8K tokens → "
                    "COMPACT node summarises older turns, keeps last 6 "
                    "verbatim. Prevents infinite-loop token exhaustion.",
                    INDIGO, SLATE_100)

    ty = detail_box(cx2_left + 24, ty, box_w,
                    "Long-Term (AGENTS.md)",
                    "Persistent markdown: Facts, Preferences, Open "
                    "Questions. Mutated via remember/forget tools. "
                    "Auto-prepended to system prompt every session.",
                    INDIGO_SOFT, _rgb(245, 243, 255))

    ty = detail_box(cx2_left + 24, ty, box_w,
                    "Session Persistence",
                    "SQLite checkpointer per thread_id. --resume picks "
                    "up mid-turn. Full state snapshots enable replay "
                    "and debugging of past agent runs.",
                    EMERALD, _rgb(236, 253, 245))

    # --- Column 3: Safety & Sandbox ---
    cx3_left = MARGIN + 2 * (col_w + col_gap)
    card(d, cx3_left, col_y, col_w, col_h)
    ty = section_title(d, cx3_left + 24, col_y + 16,
                       "Safety & Sandbox", accent=AMBER, size=38)

    ty = detail_box(cx3_left + 24, ty + 4, box_w,
                    "Human-in-the-Loop",
                    "interrupt_before=['act'] halts after REASON. Engine "
                    "prompts [y/a/n]. Denial injects error ToolMessage "
                    "— LLM adapts its strategy automatically.",
                    AMBER, _rgb(255, 247, 237))

    ty = detail_box(cx3_left + 24, ty, box_w,
                    "Docker Isolation",
                    "python:3.12-slim, non-root user, bubblewrap, tini "
                    "PID 1. Read-only mounts, named volumes for state. "
                    "Host filesystem never exposed.",
                    EMERALD, _rgb(236, 253, 245))

    ty = detail_box(cx3_left + 24, ty, box_w,
                    "Provider-Agnostic Factory",
                    "Single LLMConfig → 7 backends: Anthropic, OpenAI, "
                    "Gemini, Vertex AI, Ollama, OpenRouter, and a "
                    "deterministic mock for cost-free eval.",
                    INDIGO, SLATE_100)

    draw_footer(d)


# ============================================================================
# PAGE 3 — Results / Demo + Learnings & Limitations
# ============================================================================
def build_page3(c: rl_canvas.Canvas) -> None:
    d = V(c)
    d.rectangle([(0, 0), (W, H)], fill=PAPER)
    top = draw_header(d, slim=True)

    inner_w = W - 2 * MARGIN
    col_gap = 28

    # ---- Results / Demo ----
    results_y = top + 14
    results_h = 1080
    card(d, MARGIN, results_y, inner_w, results_h)
    y = section_title(d, MARGIN + 36, results_y + 20,
                      "Results / Demo", accent=INDIGO, size=46)
    y = kicker(d, MARGIN + 36, y,
               "Validated by an automated eval-as-code framework and "
               "live testing with local Gemma 4 via Ollama.",
               max_w=inner_w - 80, size=26, color=SLATE_700)
    y += 14

    res_col_w = (inner_w - 80 - col_gap) // 2
    f_body = font("regular", 24)

    # -- Left: Testing Suite Description --
    lx = MARGIN + 36
    ly = y

    d.text((lx, ly), "Evaluation Framework", font("bold", 34), fill=INDIGO_SOFT)
    ly += 46

    f_body_l = font("regular", 24)
    for ln in wrap(d, "\"Eval-as-code\" architecture: 15 progressively complex tasks, "
                   "each executed in an isolated temp-directory sandbox with deterministic "
                   "fixtures. A JSONL trace captures every reasoning step, tool call, and "
                   "observation for post-hoc scoring.",
                   f_body_l, res_col_w - 20):
        d.text((lx + 14, ly), ln, f_body_l, fill=SLATE_700)
        ly += 30
    ly += 16

    # Sub-boxes for eval features
    def eval_box(bx, by, bw, title, desc, accent, bg):
        f_t = font("bold", 24)
        f_d = font("regular", 22)
        lines = wrap(d, desc, f_d, bw - 36)
        box_h = 36 + len(lines) * 28 + 14
        rounded(d, [(bx, by), (bx + bw, by + box_h)],
                radius=12, fill=bg, outline=accent, width=2)
        d.text((bx + 16, by + 10), title, f_t, fill=accent)
        ey = by + 38
        for ln in lines:
            d.text((bx + 16, ey), ln, f_d, fill=SLATE_700)
            ey += 28
        return by + box_h + 10

    ebox_w = res_col_w - 30

    ly = eval_box(lx, ly, ebox_w,
                  "Sandbox Isolation",
                  "Each task gets a fresh temp directory with fixture files. "
                  "Tools are monkey-patched to operate within the sandbox. "
                  "Cleanup on exit — zero cross-contamination.",
                  EMERALD, _rgb(236, 253, 245))

    ly = eval_box(lx, ly, ebox_w,
                  "Assertion Scoring",
                  "tool_called, tool_input_contains, final_contains, "
                  "file_exists, file_parses_json, trace_contains_denial, "
                  "max_steps — 9+ assertion types cover routing, output, "
                  "and behavioural correctness.",
                  INDIGO_SOFT, _rgb(245, 243, 255))

    ly = eval_box(lx, ly, ebox_w,
                  "Mock & Live Modes",
                  "Deterministic MockLLM for CI/CD (zero API cost). "
                  "Live mode: --provider ollama --model gemma4:26b runs "
                  "the same suite against real models.",
                  AMBER, _rgb(255, 247, 237))

    ly = eval_box(lx, ly, ebox_w,
                  "Task Categories",
                  "Core (file I/O, shell), Subagent delegation, HITL "
                  "denial adaptation, Reasoning (think tool), Error "
                  "recovery, Multi-step synthesis, Web+Code pipelines.",
                  INDIGO, SLATE_100)

    # -- Right: Eval Results with gemma4:26b --
    rx = MARGIN + 36 + res_col_w + col_gap
    ry = y

    d.text((rx, ry), "Eval Results  —  gemma4:26b (local)", font("bold", 32), fill=EMERALD)
    ry += 40

    for ln in wrap(d, "15 isolated tasks run against Google Gemma 4 (26B) via Ollama. "
                   "Each task scored on routing accuracy, tool-chain correctness, "
                   "file output validation, and step budget compliance.",
                   f_body, res_col_w - 20):
        d.text((rx + 14, ry), ln, f_body, fill=SLATE_700)
        ry += 28
    ry += 14

    # Eval results table
    eval_results = [
        ("read-single-file",           True,  4, 4, "Core"),
        ("count-lines",                False, 2, 3, "Core"),
        ("shell-list-files",           True,  4, 4, "Core"),
        ("write-file-via-shell",       True,  4, 4, "Core"),
        ("multi-tool-chain",           True,  3, 3, "Core"),
        ("research-delegation",        True,  4, 4, "Subagent"),
        ("permission-denial-adapt.",   False, 3, 5, "HITL"),
        ("think-before-acting",        False, 2, 5, "Reasoning"),
        ("error-recovery",             False, 3, 5, "Resilience"),
        ("multi-file-synthesis",       False, 3, 6, "Multi-step"),
        ("hardware-spec-extractor",    True,  5, 5, "Web+Code"),
        ("local-infra-auditor",        True,  6, 6, "Web+Code"),
        ("admin-threshold-calculator", True,  4, 4, "Web+Code"),
        ("logistics-data-pipeline",    False, 0, 4, "Web+Code"),
        ("viz-data-formatter",         False, 0, 6, "Web+Code"),
    ]

    table_x = rx + 6
    col_task_w = res_col_w * 0.48
    col_status_w = res_col_w * 0.12
    col_assert_w = res_col_w * 0.14

    f_hdr = font("bold", 18)
    f_row = font("mono", 16)
    f_row_b = font("bold", 16)
    row_h = 28

    rounded(d, [(table_x, ry), (table_x + res_col_w - 30, ry + row_h)],
            radius=6, fill=INDIGO, outline=INDIGO, width=1)
    d.text_vcenter((table_x + 10, ry + row_h // 2), "TASK", f_hdr, fill=WHITE)
    d.text_vcenter((table_x + col_task_w, ry + row_h // 2), "RESULT", f_hdr, fill=WHITE)
    d.text_vcenter((table_x + col_task_w + col_status_w, ry + row_h // 2),
                   "ASSERT", f_hdr, fill=WHITE)
    d.text_vcenter((table_x + col_task_w + col_status_w + col_assert_w, ry + row_h // 2),
                   "CATEGORY", f_hdr, fill=WHITE)
    ry += row_h + 2

    for i, (task_id, passed, ap, at, cat) in enumerate(eval_results):
        bg = WHITE if i % 2 == 0 else SLATE_100
        rounded(d, [(table_x, ry), (table_x + res_col_w - 30, ry + row_h)],
                radius=4, fill=bg, outline=None, width=0)
        d.text_vcenter((table_x + 10, ry + row_h // 2), task_id, f_row, fill=SLATE_900)
        status_label = "PASS" if passed else "FAIL"
        status_color = EMERALD if passed else ROSE
        d.text_vcenter((table_x + col_task_w, ry + row_h // 2),
                       status_label, f_row_b, fill=status_color)
        d.text_vcenter((table_x + col_task_w + col_status_w, ry + row_h // 2),
                       f"{ap}/{at}", f_row, fill=SLATE_700)
        d.text_vcenter((table_x + col_task_w + col_status_w + col_assert_w, ry + row_h // 2),
                       cat, f_row, fill=SLATE_500)
        ry += row_h

    ry += 10

    total_pass = sum(1 for r in eval_results if r[1])
    total_tasks = len(eval_results)
    total_ap = sum(r[2] for r in eval_results)
    total_at = sum(r[3] for r in eval_results)

    rounded(d, [(table_x, ry), (table_x + res_col_w - 30, ry + 50)],
            radius=10, fill=_rgb(236, 253, 245), outline=EMERALD, width=2)
    f_sum = font("bold", 24)
    d.text_vcenter((table_x + 14, ry + 25),
                   f"{total_pass}/{total_tasks} tasks passed", f_sum, fill=EMERALD)
    d.text_vcenter((table_x + 280, ry + 25),
                   f"{total_ap}/{total_at} assertions",
                   font("regular", 22), fill=SLATE_700)
    rate = total_pass / total_tasks * 100
    chip(d, table_x + res_col_w - 200, ry + 8, f"{rate:.0f}% pass@1",
         fill=EMERALD, border=EMERALD, text_color=WHITE,
         padx=16, pady=6, font_size=22)
    ry += 64

    # Quick-start
    d.text((rx, ry), "Quick Start", font("bold", 26), fill=INDIGO_DEEP)
    ry += 34
    box_x = rx
    box_w = res_col_w - 20
    code_lines = [
        ("$ uv run python -m evals.run \\", EMERALD_SOFT),
        ("    --provider ollama --model gemma4:26b", EMERALD_SOFT),
        ("$ python main.py --yes  # bare metal", WHITE),
        ("$ python main.py --telegram  # bot mode", EMERALD_SOFT),
    ]
    code_h = len(code_lines) * 26 + 24
    rounded(d, [(box_x, ry), (box_x + box_w, ry + code_h)],
            radius=14, fill=INDIGO_DEEP, outline=INDIGO_DEEP, width=2)
    f_code = font("mono", 18)
    cy_code = ry + 12
    for txt, col in code_lines:
        d.text((box_x + 18, cy_code), txt, f_code, fill=col)
        cy_code += 26

    # ---- Learnings & Limitations ----
    learn_y = results_y + results_h + 20
    learn_h = H - learn_y - 76
    card(d, MARGIN, learn_y, inner_w, learn_h)
    y = section_title(d, MARGIN + 36, learn_y + 18,
                      "Learnings & Limitations", accent=INDIGO_DEEP, size=46)

    learn_col_w = (inner_w - 80 - col_gap) // 2
    box_w_learn = learn_col_w - 8

    # Helper for consistent sub-boxes
    def learn_box(bx, by, bw, title, desc, accent, bg):
        f_t = font("bold", 26)
        f_d = font("regular", 24)
        lines = wrap(d, desc, f_d, bw - 36)
        box_h = 38 + len(lines) * 30 + 16
        rounded(d, [(bx, by), (bx + bw, by + box_h)],
                radius=12, fill=bg, outline=accent, width=2)
        d.text((bx + 16, by + 10), title, f_t, fill=accent)
        ey = by + 42
        for ln in lines:
            d.text((bx + 16, ey), ln, f_d, fill=SLATE_700)
            ey += 30
        return by + box_h + 10

    # -- What Worked (left) --
    wx = MARGIN + 36
    wy = y + 8

    wy = learn_box(wx, wy, box_w_learn,
                   "State Machine Transparency",
                   "Eschewing magical abstractions made debugging agent loops "
                   "incredibly straightforward. Graph state tracking illuminated "
                   "exactly where routing decisions drifted — no guesswork.",
                   EMERALD, _rgb(236, 253, 245))

    wy = learn_box(wx, wy, box_w_learn,
                   "Dynamic Skill Loading",
                   "Progressive disclosure reduced initial prompt overhead by "
                   "over 70% on complex tasks — agents hold vast domain "
                   "expertise without exhausting context windows.",
                   EMERALD, _rgb(236, 253, 245))

    wy = learn_box(wx, wy, box_w_learn,
                   "Compaction Resilience",
                   "The COMPACT node reliably protected against infinite loops, "
                   "letting the agent self-correct failing shell syntax across "
                   "10+ retries without running out of tokens.",
                   EMERALD, _rgb(236, 253, 245))

    wy = learn_box(wx, wy, box_w_learn,
                   "Eval-as-Code Pays Off",
                   "Deterministic mock tests caught 3 graph-routing regressions "
                   "during development. Live eval with gemma4 revealed the HITL "
                   "resume bug that would have gone unnoticed in manual testing.",
                   EMERALD, _rgb(236, 253, 245))

    # -- Limitations & Next Steps (right) --
    lim_x = MARGIN + 36 + learn_col_w + col_gap
    lim_y2 = y + 8

    lim_y2 = learn_box(lim_x, lim_y2, box_w_learn,
                       "Model Capability Gap",
                       "gemma4:26b achieves 53% pass@1 — strong on core tool "
                       "routing (4/5 Core tasks) but struggles with multi-step "
                       "reasoning, error recovery, and HITL adaptation. "
                       "A frontier model run (Claude 3.5 Sonnet, GPT-4o) is "
                       "needed to separate framework limits from model limits.",
                       AMBER, _rgb(255, 247, 237))

    lim_y2 = learn_box(lim_x, lim_y2, box_w_learn,
                       "Empty-Response Crashes",
                       "gemma4:26b occasionally returns empty outputs (no text, "
                       "no tool calls), crashing the agent loop. Two Web+Code "
                       "tasks timed out from repeated empty responses. Robust "
                       "retry/backoff logic is a priority for production use.",
                       ROSE, _rgb(255, 241, 242))

    lim_y2 = learn_box(lim_x, lim_y2, box_w_learn,
                       "Telegram Security Gap",
                       "The Telegram bot defaults to auto-approve mode. "
                       "Priority: migrate LangGraph interrupt signals to "
                       "interactive inline Telegram buttons for remote HITL.",
                       AMBER, _rgb(255, 247, 237))

    lim_y2 = learn_box(lim_x, lim_y2, box_w_learn,
                       "Granular Shell Sandboxing",
                       "Docker isolates the host, but a rogue shell tool can "
                       "still corrupt data inside the container. Future work: "
                       "transient micro-sandboxes per execution step.",
                       INDIGO, SLATE_100)

    lim_y2 = learn_box(lim_x, lim_y2, box_w_learn,
                       "Tavily API Dependency",
                       "Web search currently relies on Tavily's paid API, "
                       "breaking the fully-local promise. Planned migration "
                       "to Crawl4AI for self-hosted, cost-free web retrieval "
                       "with local scraping and embedding.",
                       ROSE, _rgb(255, 241, 242))

    draw_footer(d)


# ============================================================================
# Main
# ============================================================================
def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    c = rl_canvas.Canvas(str(OUT_PDF), pagesize=(PAGE_W_PT, PAGE_H_PT))
    c.setTitle("Mini Open-Claw — Academic Poster")
    c.setAuthor("Mini Open-Claw")
    c.setSubject("3-page A3 landscape poster: Abstract, Approach, Results")

    build_page1(c)
    c.showPage()

    build_page2(c)
    c.showPage()

    build_page3(c)
    c.showPage()

    c.save()
    size_kb = OUT_PDF.stat().st_size / 1024
    print(
        f"wrote {OUT_PDF}  ({PAGE_W_PT:.0f} × {PAGE_H_PT:.0f} pt/page = "
        f"A3 landscape, 3 pages, {size_kb:.1f} KB, vector)"
    )


if __name__ == "__main__":
    main()
