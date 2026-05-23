"""Generate an A3 portrait *vector* PDF poster describing Mini Open-Claw's
functionality.

Uses reportlab to emit a true vector PDF — every shape and glyph is a
vector primitive, so the result prints crisply at any size (A3 and beyond).

Run: python docs/build_poster.py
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
# We keep coordinates in "logical pixels" (a 2338x3307 canvas that mirrors
# the prior 200-DPI raster layout) and convert to PDF points on the fly.
PAGE_W_PT, PAGE_H_PT = A3                       # 842 x 1191 pt (portrait)
W = 2338                                        # logical pixel width
H = 3307                                        # logical pixel height
SCALE = PAGE_W_PT / W                           # ~0.360 pt per logical pixel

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
# Vendored DejaVu fonts (Bitstream Vera + public-domain additions) — see
# docs/fonts/LICENSE. Free to redistribute; identical look across OSes.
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
    """Return (registered_font_name, size_in_logical_px)."""
    return (_FONT_FILES[style][0], size_px)


# ----------------------------- Vector draw wrapper --------------------------
class V:
    """Thin wrapper exposing a PIL-like API but emitting reportlab vector
    primitives. Logical pixel coords (top-left origin, Y growing down) are
    converted to PDF points (bottom-left origin) on every call."""

    def __init__(self, c: rl_canvas.Canvas):
        self.c = c

    # --- coord helpers ------------------------------------------------------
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

    # --- primitives ---------------------------------------------------------
    def text(self, xy, msg, fnt, fill=SLATE_900):
        name, size_px = fnt
        size_pt = size_px * SCALE
        ascent, _ = pdfmetrics.getAscentDescent(name, size_pt)
        x, y_top = xy
        self.c.setFont(name, size_pt)
        self.c.setFillColor(fill)
        # PIL anchors at top-left; reportlab at baseline.
        # Baseline ~ y_top + ascent.
        self.c.drawString(self._x(x), self._y(y_top) - ascent, msg)

    def text_vcenter(self, xy, msg, fnt, fill=SLATE_900):
        """Draw text horizontally at x, vertically centered on y.
        Uses the font's actual ascent so cap-height-only text (like 'READ',
        'WRITE') looks centered in chips and pills."""
        name, size_px = fnt
        size_pt = size_px * SCALE
        ascent, descent = pdfmetrics.getAscentDescent(name, size_pt)
        x, y_center = xy
        self.c.setFont(name, size_pt)
        self.c.setFillColor(fill)
        # The visible glyph spans roughly (baseline + descent) up to
        # (baseline + ascent). Centering its midpoint at y_center gives:
        baseline = self._y(y_center) - (ascent + descent) / 2.0
        self.c.drawString(self._x(x), baseline, msg)

    def text_w(self, msg, fnt) -> float:
        name, size_px = fnt
        size_pt = size_px * SCALE
        return pdfmetrics.stringWidth(msg, name, size_pt) / SCALE

    def line(self, points, fill=SLATE_900, width=1):
        self.c.setStrokeColor(fill)
        self.c.setLineWidth(max(width * SCALE, 0.1))
        self.c.setLineCap(1)  # round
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


# ----------------------------- Layout helpers -------------------------------
def text(d: V, xy, msg, fnt, fill=SLATE_900):
    d.text(xy, msg, fnt, fill=fill)


def text_w(d: V, msg, fnt) -> float:
    return d.text_w(msg, fnt)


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
                radius=radius,
                fill=_rgb(shade, shade, shade),
            )
    rounded(d, [(x, y), (x + w, y + h)], radius=radius,
            fill=fill, outline=border, width=2)


def section_title(d: V, x, y, title, accent=INDIGO, size=46):
    f = font("bold", size)
    d.text((x, y), title, f, fill=accent)
    w = d.text_w(title, f)
    d.line([(x, y + size + 12), (x + w, y + size + 12)], fill=accent, width=4)
    return y + size + 30


def kicker(d: V, x, y, msg, color=SLATE_500, size=22, max_w=None):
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
         padx=14, pady=6, font_style="bold", font_size=18, min_w=None):
    """Draw a pill-shaped chip. If `min_w` is provided and the natural chip
    width is smaller, the chip is padded to `min_w` and the label centered."""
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
    # Vertically center the label inside the pill using true font metrics.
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


# ----------------------------- Build ---------------------------------------
def build(c: rl_canvas.Canvas) -> None:
    d = V(c)

    # Page background
    d.rectangle([(0, 0), (W, H)], fill=PAPER)

    MARGIN = 90

    # ============= 1. HEADER BAND =============================================
    HEADER_H = 290
    d.rectangle([(0, 0), (W, HEADER_H)], fill=INDIGO)
    d.polygon([(0, HEADER_H - 36), (W, HEADER_H - 80),
               (W, HEADER_H), (0, HEADER_H)], fill=INDIGO_DEEP)
    d.rectangle([(0, HEADER_H), (W, HEADER_H + 8)], fill=EMERALD)

    # decorative claw mark (three diagonal slashes top right)
    for i in range(3):
        x0 = W - 350 + i * 60
        y0 = 50
        d.polygon(
            [(x0, y0), (x0 + 20, y0), (x0 + 100, y0 + 200), (x0 + 80, y0 + 200)],
            fill=EMERALD_SOFT,
        )

    d.text((MARGIN, 44),  "MINI  OPEN-CLAW", font("bold", 110), fill=WHITE)
    d.text((MARGIN, 170),
           "A lightweight, provider-agnostic ReAct agent harness",
           font("regular", 36), fill=INK_HEADER)
    d.text((MARGIN, 214),
           "Built on LangGraph + LangChain  ·  Brains vs. Hands by design",
           font("italic", 28), fill=_rgb(180, 185, 220))
    d.text((MARGIN, 250),
           "Applied Generative AI  —  Functionality Overview",
           font("regular", 22), fill=_rgb(150, 160, 200))

    # ============= 2. ARCHITECTURE DIAGRAM ===================================
    diag_y = HEADER_H + 30
    diag_h = 720
    card(d, MARGIN, diag_y, W - 2 * MARGIN, diag_h)
    y = section_title(d, MARGIN + 36, diag_y + 24,
                      "Architecture  —  the Reason / Act / Observe loop",
                      accent=INDIGO, size=42)
    kicker(d, MARGIN + 36, y,
           "A LangGraph state machine: explicit nodes & edges, native HITL "
           "breakpoints, and on-demand context compaction.",
           max_w=W - 2 * MARGIN - 80)

    # --- Diagram geometry -------------------------------------------------
    node_h = 110
    node_w = 240
    inner_w = W - 2 * MARGIN

    cy_main = diag_y + 410
    slot_w = inner_w // 5
    cx0 = MARGIN + slot_w                       # START
    cx1 = MARGIN + slot_w * 2                   # REASON
    cx2 = MARGIN + slot_w * 3                   # ACT
    cx3 = MARGIN + slot_w * 4                   # OBSERVE

    def node(cx, cy, label, sub, w=node_w, h=node_h, fill=WHITE,
             border=INDIGO, label_color=INDIGO):
        x0 = cx - w // 2
        y0 = cy - h // 2
        rounded(d, [(x0, y0), (x0 + w, y0 + h)],
                radius=h // 2, fill=fill, outline=border, width=4)
        f_lbl = font("bold", 28)
        lw = d.text_w(label, f_lbl)
        d.text((cx - lw // 2, cy - 32), label, f_lbl, fill=label_color)
        if sub:
            f_sub = font("italic", 18)
            sw = d.text_w(sub, f_sub)
            d.text((cx - sw // 2, cy + 4), sub, f_sub, fill=SLATE_500)
        return (x0, y0, x0 + w, y0 + h)

    # COMPACT above REASON
    compact_cy = cy_main - 210
    n_compact = node(cx1, compact_cy, "COMPACT",
                     "tokens > N: summarise + keep last N",
                     fill=_rgb(243, 232, 255), border=INDIGO_DEEP,
                     label_color=INDIGO_DEEP, w=460)

    # Main row
    n_start  = node(cx0, cy_main, "START",   "user task / chat turn",
                    fill=SLATE_100, border=SLATE_500, label_color=SLATE_700, w=210)
    n_reason = node(cx1, cy_main, "REASON",  "LLM proposes next step",
                    border=INDIGO_SOFT, label_color=INDIGO)
    n_act    = node(cx2, cy_main, "ACT",     "tool call (gated)",
                    fill=_rgb(255, 247, 237), border=AMBER, label_color=AMBER)
    n_obs    = node(cx3, cy_main, "OBSERVE", "tool result -> messages",
                    border=EMERALD, label_color=EMERALD)

    # COMPACT -> REASON
    draw_arrow(d, (cx1, n_compact[3] + 4), (cx1, n_reason[1] - 8),
               color=INDIGO_DEEP, width=5)

    # Main row forward arrows
    draw_arrow(d, (n_start[2]  + 4, cy_main), (n_reason[0] - 8, cy_main),
               color=SLATE_700, width=5)
    draw_arrow(d, (n_reason[2] + 4, cy_main), (n_act[0]    - 8, cy_main),
               color=INDIGO_SOFT, width=5)
    draw_arrow(d, (n_act[2]    + 4, cy_main), (n_obs[0]    - 8, cy_main),
               color=AMBER, width=5)

    # HITL gate chip on the REASON->ACT edge
    hitl_label = "HITL"
    f_hitl = font("bold", 20)
    hitl_tw = d.text_w(hitl_label, f_hitl)
    hitl_pad_x, hitl_pad_y = 16, 8
    hitl_w = hitl_tw + 2 * hitl_pad_x
    hitl_h = 22 + 2 * hitl_pad_y
    hitl_cx = (cx1 + cx2) // 2
    hitl_x0 = hitl_cx - hitl_w // 2
    hitl_y0 = cy_main - hitl_h // 2
    rounded(d, [(hitl_x0, hitl_y0), (hitl_x0 + hitl_w, hitl_y0 + hitl_h)],
            radius=hitl_h // 2, fill=_rgb(255, 247, 237), outline=AMBER, width=3)
    d.text_vcenter((hitl_x0 + hitl_pad_x, hitl_y0 + hitl_h / 2),
                   hitl_label, f_hitl, fill=AMBER)

    hitl_explain = "interrupt_before=['act']"
    hitl_keys = "[y]es / [a]ll-session / [n]o   (--yes bypasses)"
    f_exp = font("monob", 20)
    f_keys = font("italic", 18)
    ew = d.text_w(hitl_explain, f_exp)
    kw = d.text_w(hitl_keys, f_keys)
    d.text((hitl_cx - ew // 2, cy_main - 110), hitl_explain, f_exp,  fill=AMBER)
    d.text((hitl_cx - kw // 2, cy_main - 80),  hitl_keys,    f_keys, fill=AMBER)

    # END below REASON (moved a few pixels up from prior version)
    end_cx = cx1 - 70
    end_cy = cy_main + 190
    n_end = node(end_cx, end_cy, "END", "final answer to user",
                 fill=SLATE_100, border=SLATE_500, label_color=SLATE_700, w=210)
    draw_arrow(d, (end_cx, n_reason[3] + 4), (end_cx, n_end[1] - 8),
               color=SLATE_500, width=5)

    # Loop back: clean U-shape from OBSERVE bottom into REASON bottom-RIGHT
    loop_y = cy_main + 150
    loop_enter_x = cx1 + 70
    d.line([(cx3, n_obs[3] + 4),   (cx3, loop_y)],
           fill=EMERALD, width=5)
    d.line([(cx3, loop_y),         (loop_enter_x, loop_y)],
           fill=EMERALD, width=5)
    draw_arrow(d, (loop_enter_x, loop_y),
               (loop_enter_x, n_reason[3] + 4),
               color=EMERALD, width=5)

    # "if no tool_calls" label in the clear zone right of END.
    label_x = loop_enter_x + 20
    d.text((label_x, n_reason[3] + 30),
           "if no tool_calls", font("italic", 22), fill=SLATE_500)
    d.text((label_x, n_reason[3] + 58),
           "-> finish", font("italic", 22), fill=SLATE_500)

    # Loop-back caption below the horizontal line
    d.text((cx2 - 80, loop_y + 14),
           "loop back  —  observation feeds the next REASON",
           font("italic", 22), fill=EMERALD)

    # Legend
    leg_y = diag_y + diag_h - 50
    d.text((MARGIN + 36, leg_y), "Edges:", font("bold", 22), fill=SLATE_700)
    lx = MARGIN + 150
    legend = [
        ("forward",      SLATE_700),
        ("reason->act",  INDIGO_SOFT),
        ("act->observe", AMBER),
        ("loop back",    EMERALD),
        ("no-op exit",   SLATE_500),
        ("compact",      INDIGO_DEEP),
    ]
    for label, color in legend:
        rounded(d, [(lx, leg_y + 4), (lx + 22, leg_y + 26)],
                radius=6, fill=color)
        d.text((lx + 32, leg_y), label, font("regular", 22), fill=SLATE_700)
        lx += d.text_w(label, font("regular", 22)) + 80

    # ============= 3. ROW 1: TOOLS + SKILLS ==================================
    row1_y = diag_y + diag_h + 28
    row_h = 620
    col_gap = 40
    col_w = (W - 2 * MARGIN - col_gap) // 2

    # --- Tools card ---
    card(d, MARGIN, row1_y, col_w, row_h)
    y = section_title(d, MARGIN + 34, row1_y + 24,
                      "Tools  —  the Hands", accent=AMBER, size=42)
    kicker(d, MARGIN + 34, y,
           "Executable @tool functions. Side-effecting calls require approval.",
           max_w=col_w - 60)
    ty = y + 36

    tools = [
        ("read_file",       "Read a path from the filesystem.",                   False),
        ("run_shell",       "Execute a shell command (cwd, 60s timeout).",        True),
        ("internet_search", "DuckDuckGo top-5 results for a query.",              False),
        ("think",           "Scratchpad for planning; echoes back.",              False),
        ("remember",        "Append a durable note to AGENTS.md.",                True),
        ("forget",          "Remove matching lines from AGENTS.md.",              True),
        ("load_skill",      "Fetch full body of a named skill on demand.",        False),
        ("notify_user",     "Push a Telegram message to the configured user.",    True),
        ("calendar_*",      "Create / update / delete / list events.",            True),
        ("deep_research",   "Delegate to a research subagent (subgraph).",        False),
    ]
    f_name = font("monob", 22)
    f_desc = font("regular", 20)
    # Uniform chip width for the tools list — sized to fit the longer label.
    f_chip_tools = font("bold", 16)
    chip_uniform_w_tools = int(
        max(d.text_w("READ", f_chip_tools), d.text_w("WRITE", f_chip_tools))
    ) + 20
    for name, desc, mutates in tools:
        chip_w = chip(d, MARGIN + 34, ty - 2,
                      "WRITE" if mutates else "READ",
                      fill=_rgb(255, 241, 242) if mutates else _rgb(236, 253, 245),
                      border=ROSE if mutates else EMERALD,
                      text_color=ROSE if mutates else EMERALD,
                      padx=10, pady=4, font_size=16,
                      min_w=chip_uniform_w_tools)
        nx = MARGIN + 34 + chip_w + 14
        d.text((nx, ty), name, f_name, fill=INDIGO)
        nm_w = d.text_w(name, f_name)
        d.text((nx + nm_w + 12, ty + 2), "—", f_desc, fill=SLATE_400)
        d.text((nx + nm_w + 36, ty + 2), desc, f_desc, fill=SLATE_700)
        ty += 42

    cy_call = row1_y + row_h - 78
    rounded(d, [(MARGIN + 30, cy_call), (MARGIN + col_w - 30, cy_call + 60)],
            radius=12, fill=_rgb(255, 247, 237), outline=AMBER, width=2)
    d.text((MARGIN + 46, cy_call + 8),
           "Every WRITE pauses the graph via interrupt_before -> [y/a/n] gate.",
           font("italic", 20), fill=AMBER)
    d.text((MARGIN + 46, cy_call + 34),
           "--yes auto-approves everything (CI / evals only).",
           font("italic", 20), fill=AMBER)

    # --- Skills card ---
    sx = MARGIN + col_w + col_gap
    card(d, sx, row1_y, col_w, row_h)
    y = section_title(d, sx + 34, row1_y + 24,
                      "Skills  —  the Brains", accent=EMERALD, size=42)
    kicker(d, sx + 34, y,
           "Markdown SOP playbooks under .claude/skills/. Progressive disclosure.",
           max_w=col_w - 60)
    sy = y + 40

    d.text((sx + 34, sy), "How progressive disclosure works:",
           font("bold", 24), fill=SLATE_900)
    sy += 36
    steps = [
        "1.  At startup, each skill is discovered (name + 1-line description).",
        "2.  Only the short index is injected into the system prompt.",
        "3.  When a task matches, the LLM calls load_skill(name).",
        "4.  The full markdown body returns as the tool observation.",
    ]
    for s in steps:
        d.text((sx + 48, sy), s, font("regular", 22), fill=SLATE_700)
        sy += 34

    sy += 14
    d.text((sx + 34, sy), "Shipped skills:", font("bold", 24), fill=SLATE_900)
    sy += 36
    skills_data = [
        ("langgraph-fundamentals",
         "How state graphs, nodes, edges & routing fit together."),
        ("langgraph-human-in-the-loop",
         "interrupt_before, approval flows, state edits."),
        ("langgraph-persistence",
         "Checkpointers, thread_id, resume, prune, vacuum."),
    ]
    for nm, desc in skills_data:
        d.text((sx + 48, sy), "*", font("bold", 26), fill=EMERALD)
        d.text((sx + 68, sy), nm, font("monob", 22), fill=INDIGO)
        sy += 30
        for ln in wrap(d, desc, font("regular", 20), col_w - 130):
            d.text((sx + 88, sy), ln, font("regular", 20), fill=SLATE_700)
            sy += 26
        sy += 6

    cy_call2 = row1_y + row_h - 78
    rounded(d, [(sx + 30, cy_call2), (sx + col_w - 30, cy_call2 + 60)],
            radius=12, fill=_rgb(236, 253, 245), outline=EMERALD, width=2)
    d.text((sx + 46, cy_call2 + 8),
           "Hands act on the world. Brains tell hands what playbook to follow.",
           font("italic", 20), fill=EMERALD)
    d.text((sx + 46, cy_call2 + 34),
           "Add a capability: drop a .md file in .claude/skills/.",
           font("italic", 20), fill=EMERALD)

    # ============= 4. ROW 2: MEMORY + SAFETY ================================
    row2_y = row1_y + row_h + 24

    # --- Memory card ---
    card(d, MARGIN, row2_y, col_w, row_h)
    y = section_title(d, MARGIN + 34, row2_y + 24,
                      "Memory & Sessions", accent=INDIGO_SOFT, size=42)
    kicker(d, MARGIN + 34, y,
           "Three layers: in-context messages, persistent file, durable checkpointer.",
           max_w=col_w - 60)
    my = y + 36

    rounded(d, [(MARGIN + 34, my), (MARGIN + col_w - 34, my + 130)],
            radius=14, fill=SLATE_100, outline=SLATE_300, width=2)
    d.text((MARGIN + 50, my + 12), "Short-term  —  message buffer",
           font("bold", 24), fill=INDIGO)
    d.text((MARGIN + 50, my + 48),
           "Token estimator watches AgentState.messages.",
           font("regular", 20), fill=SLATE_700)
    d.text((MARGIN + 50, my + 74),
           "Over threshold (default 8K) -> compact node summarises old turns",
           font("regular", 20), fill=SLATE_700)
    d.text((MARGIN + 50, my + 100),
           "and keeps the last 6 verbatim. /compact forces it manually.",
           font("regular", 20), fill=SLATE_700)
    my += 150

    rounded(d, [(MARGIN + 34, my), (MARGIN + col_w - 34, my + 130)],
            radius=14, fill=_rgb(245, 243, 255), outline=INDIGO_SOFT, width=2)
    d.text((MARGIN + 50, my + 12), "Long-term  —  AGENTS.md",
           font("bold", 24), fill=INDIGO)
    d.text((MARGIN + 50, my + 48),
           "Plain markdown with Facts / Preferences / Open Questions.",
           font("regular", 20), fill=SLATE_700)
    d.text((MARGIN + 50, my + 74),
           "Auto-prepended to the system prompt every session.",
           font("regular", 20), fill=SLATE_700)
    d.text((MARGIN + 50, my + 100),
           "Mutated via the remember / forget tools.",
           font("regular", 20), fill=SLATE_700)
    my += 150

    rounded(d, [(MARGIN + 34, my), (MARGIN + col_w - 34, my + 152)],
            radius=14, fill=_rgb(236, 253, 245), outline=EMERALD, width=2)
    d.text((MARGIN + 50, my + 12), "Sessions  —  SQLite checkpointer",
           font("bold", 24), fill=EMERALD)
    d.text((MARGIN + 50, my + 48),
           "Every thread_id persists its full graph state.",
           font("regular", 20), fill=SLATE_700)
    d.text((MARGIN + 50, my + 74),
           "--resume picks up an old conversation mid-turn.",
           font("regular", 20), fill=SLATE_700)
    d.text((MARGIN + 50, my + 102),
           "/new  /session  /resume  /delete  /prune  /mem  /compact",
           font("mono", 20), fill=SLATE_900)
    d.text((MARGIN + 50, my + 126),
           "--list-sessions  --delete-session  --prune-older-than",
           font("mono", 20), fill=SLATE_900)

    # --- Safety card ---
    card(d, sx, row2_y, col_w, row_h)
    y = section_title(d, sx + 34, row2_y + 24,
                      "Safety & HITL", accent=AMBER, size=42)
    kicker(d, sx + 34, y,
           "Native LangGraph breakpoints: the agent pauses before every tool call.",
           max_w=col_w - 60)
    sy2 = y + 36

    rounded(d, [(sx + 34, sy2), (sx + col_w - 34, sy2 + 150)],
            radius=14, fill=_rgb(255, 247, 237), outline=AMBER, width=2)
    d.text((sx + 50, sy2 + 12),
           "graph.compile(interrupt_before=['act'])",
           font("monob", 22), fill=AMBER)
    d.text((sx + 50, sy2 + 50),
           "Reasoning produces tool_calls -> graph halts BEFORE act runs.",
           font("regular", 20), fill=SLATE_700)
    d.text((sx + 50, sy2 + 78),
           "Engine renders a prompt and reads stdin: [y] / [a] / [n].",
           font("regular", 20), fill=SLATE_700)
    d.text((sx + 50, sy2 + 106),
           "Denial injects a 'denied by user' ToolMessage -> LLM adapts.",
           font("regular", 20), fill=SLATE_700)
    sy2 += 170

    d.text((sx + 34, sy2),
           "Per-tool side-effect classification:",
           font("bold", 24), fill=SLATE_900)
    sy2 += 36

    pairs = [
        (("read_file", False),            ("run_shell", True)),
        (("internet_search", False),      ("remember", True)),
        (("think", False),                ("forget", True)),
        (("load_skill", False),           ("calendar_create_event", True)),
        (("calendar_list_events", False), ("calendar_delete_event", True)),
    ]
    col_left_x = sx + 50
    col_right_x = sx + col_w // 2 + 20
    # Uniform chip width — sized to fit the longer label so READ and WRITE
    # pills line up vertically across rows and columns.
    f_chip_grid = font("bold", 16)
    chip_uniform_w_grid = int(
        max(d.text_w("READ", f_chip_grid), d.text_w("WRITE", f_chip_grid))
    ) + 20
    label_gap = 12
    for i, ((ln, _), (rn, _)) in enumerate(pairs):
        cy_p = sy2 + i * 34
        chip(d, col_left_x, cy_p, "READ",
             fill=_rgb(236, 253, 245), border=EMERALD, text_color=EMERALD,
             padx=10, pady=3, font_size=16, min_w=chip_uniform_w_grid)
        d.text((col_left_x + chip_uniform_w_grid + label_gap, cy_p + 2),
               ln, font("mono", 20), fill=SLATE_900)
        chip(d, col_right_x, cy_p, "WRITE",
             fill=_rgb(255, 241, 242), border=ROSE, text_color=ROSE,
             padx=10, pady=3, font_size=16, min_w=chip_uniform_w_grid)
        d.text((col_right_x + chip_uniform_w_grid + label_gap, cy_p + 2),
               rn, font("mono", 20), fill=SLATE_900)

    cy_call3 = row2_y + row_h - 78
    rounded(d, [(sx + 30, cy_call3), (sx + col_w - 30, cy_call3 + 60)],
            radius=12, fill=SLATE_100, outline=SLATE_300, width=2)
    d.text((sx + 46, cy_call3 + 8),
           "Approve once, or 'all-session' to whitelist a tool name.",
           font("italic", 20), fill=SLATE_700)
    d.text((sx + 46, cy_call3 + 34),
           "Eval suite runs with --yes against deterministic mocks.",
           font("italic", 20), fill=SLATE_700)

    # ============= 5. ROW 3: PROVIDERS + CONTAINER RUNTIME ===================
    row3_y = row2_y + row_h + 24
    row3_h = 470

    # --- Providers card (left) ---
    card(d, MARGIN, row3_y, col_w, row3_h)
    y = section_title(d, MARGIN + 34, row3_y + 22,
                      "Provider-Agnostic LLM Factory",
                      accent=INDIGO, size=38)
    kicker(d, MARGIN + 34, y,
           "miniclaw.llm.get_llm(LLMConfig) picks the backend "
           "(CLI > env > miniclaw.toml).",
           max_w=col_w - 60)

    py = y + 60
    providers = [
        ("anthropic",     "claude-opus-4-7"),
        ("openai",        "gpt-4o-mini"),
        ("gemini",        "gemini-2.5-flash"),
        ("google",        "Vertex AI"),
        ("ollama",        "llama3 / gemma"),
        ("openai_compat", "OpenRouter etc."),
        ("mock",          "deterministic evals"),
    ]
    chip_w_fixed = (col_w - 88) // 3
    chip_h_fixed = 86
    chip_gap = 14
    for i, (name, model) in enumerate(providers):
        col = i % 3
        row = i // 3
        cx = MARGIN + 40 + col * (chip_w_fixed + chip_gap)
        cy = py + row * (chip_h_fixed + chip_gap)
        rounded(d, [(cx, cy), (cx + chip_w_fixed, cy + chip_h_fixed)],
                radius=14, fill=SLATE_100, outline=INDIGO_SOFT, width=2)
        d.text((cx + 16, cy + 12), name, font("monob", 20), fill=INDIGO)
        d.text((cx + 16, cy + 44), model, font("italic", 18), fill=SLATE_500)

    cy_call4 = row3_y + row3_h - 78
    rounded(d, [(MARGIN + 30, cy_call4), (MARGIN + col_w - 30, cy_call4 + 60)],
            radius=12, fill=_rgb(245, 243, 255), outline=INDIGO_SOFT, width=2)
    d.text((MARGIN + 46, cy_call4 + 8),
           "Single dataclass LLMConfig -> one of seven ChatModel classes.",
           font("italic", 20), fill=INDIGO)
    d.text((MARGIN + 46, cy_call4 + 34),
           "Add a provider by extending the factory; engine code untouched.",
           font("italic", 20), fill=INDIGO)

    # --- Container Runtime card (right) ---
    card(d, sx, row3_y, col_w, row3_h)
    y = section_title(d, sx + 34, row3_y + 22,
                      "Container Runtime  —  agent-env/",
                      accent=EMERALD, size=38)
    kicker(d, sx + 34, y,
           "docker compose v2 stack. Non-root user, source bind-mounted, "
           "state in named volumes, secrets via .env.",
           max_w=col_w - 60)

    cy_box = y + 62
    rounded(d, [(sx + 34, cy_box), (sx + col_w - 34, cy_box + 108)],
            radius=14, fill=_rgb(236, 253, 245), outline=EMERALD, width=2)
    d.text((sx + 50, cy_box + 8),
           "Dockerfile.runtime",
           font("monob", 22), fill=EMERALD)
    d.text((sx + 50, cy_box + 38),
           "python:3.12-slim  ·  non-root myagent (UID 10001)",
           font("regular", 18), fill=SLATE_700)
    d.text((sx + 50, cy_box + 60),
           "tini PID 1  ·  bubblewrap  ·  pip --user deps",
           font("regular", 18), fill=SLATE_700)
    d.text((sx + 50, cy_box + 82),
           "ENTRYPOINT = python main.py  (args from start.sh)",
           font("regular", 18), fill=SLATE_700)

    cy_box += 122
    rounded(d, [(sx + 34, cy_box), (sx + col_w - 34, cy_box + 196)],
            radius=14, fill=SLATE_100, outline=SLATE_300, width=2)
    d.text((sx + 50, cy_box + 8),
           "compose.yaml  —  3 services + 3 volumes",
           font("monob", 22), fill=INDIGO)
    d.text((sx + 50, cy_box + 40),
           "prepare-host    seeds config/settings.yaml (0644)",
           font("mono", 17), fill=SLATE_700)
    d.text((sx + 50, cy_box + 62),
           "setup-volumes   chowns 3 named volumes to UID 10001",
           font("mono", 17), fill=SLATE_700)
    d.text((sx + 50, cy_box + 84),
           "agent           runs miniclaw; bind ../ rw, /etc ro",
           font("mono", 17), fill=SLATE_700)
    d.line([(sx + 50, cy_box + 112), (sx + col_w - 50, cy_box + 112)],
           fill=SLATE_300, width=1)
    d.text((sx + 50, cy_box + 122),
           "main_state",     font("monob", 17), fill=EMERALD)
    d.text((sx + 50 + 160, cy_box + 122),
           "->  /home/myagent/.miniclaw  (sqlite ckpts)",
           font("regular", 17), fill=SLATE_700)
    d.text((sx + 50, cy_box + 144),
           "subagent_wks",   font("monob", 17), fill=EMERALD)
    d.text((sx + 50 + 160, cy_box + 144),
           "->  /srv/myagent/subagents",
           font("regular", 17), fill=SLATE_700)
    d.text((sx + 50, cy_box + 166),
           "agent_logs",     font("monob", 17), fill=EMERALD)
    d.text((sx + 50 + 160, cy_box + 166),
           "->  /srv/myagent/logs",
           font("regular", 17), fill=SLATE_700)

    # ============= 6. QUICK START STRIP ======================================
    qs_y = row3_y + row3_h + 22
    qs_h = 340
    card(d, MARGIN, qs_y, W - 2 * MARGIN, qs_h)
    y = section_title(d, MARGIN + 34, qs_y + 18,
                      "Quick start  —  CLI surface",
                      accent=INDIGO_DEEP, size=36)
    kicker(d, MARGIN + 34, y,
           "Interactive REPL by default; one-shot via --task.  "
           "start.sh / start.bat wrap docker compose.",
           max_w=W - 2 * MARGIN - 80)

    box_y = y + 44
    box_x = MARGIN + 40
    box_w = W - 2 * MARGIN - 80
    box_h = qs_h - (box_y - qs_y) - 24
    rounded(d, [(box_x, box_y), (box_x + box_w, box_y + box_h)],
            radius=14, fill=INDIGO_DEEP, outline=INDIGO_DEEP, width=2)
    left_lines = [
        ("# Docker (host) — builds the image then runs main.py",                            SLATE_400),
        ("$ ./start.sh --provider anthropic --task \"summarize notes.txt\" --yes",          EMERALD_SOFT),
        ("# Bare metal — local venv, default mock provider",                                SLATE_400),
        ("$ uv run python main.py --yes",                                                   WHITE),
        ("# Resume an old session (interactive picker if no id)",                           SLATE_400),
        ("$ python main.py --resume  session-1a2b3c4d",                                     WHITE),
    ]
    right_lines = [
        ("# Telegram bot frontend (single-user)",                                           SLATE_400),
        ("$ python main.py --telegram",                                                     EMERALD_SOFT),
        ("# Fire-and-forget push notification",                                             SLATE_400),
        ("$ python main.py --notify \"deploy done\"",                                       EMERALD_SOFT),
        ("# Full eval suite with deterministic mocks",                                      SLATE_400),
        ("$ uv run python -m evals.run",                                                    EMERALD_SOFT),
    ]
    f_code = font("mono", 20)
    col_pitch = 24
    col_x_left = box_x + 22
    col_x_right = box_x + box_w // 2 + 22
    ccy0 = box_y + 14
    for i, (txt_line, col) in enumerate(left_lines):
        d.text((col_x_left, ccy0 + i * col_pitch), txt_line, f_code, fill=col)
    for i, (txt_line, col) in enumerate(right_lines):
        d.text((col_x_right, ccy0 + i * col_pitch), txt_line, f_code, fill=col)

    # ============= 7. FOOTER =================================================
    foot_h = 70
    foot_y = H - foot_h
    d.rectangle([(0, foot_y), (W, H)], fill=INDIGO_DEEP)
    d.text((MARGIN, foot_y + 22),
           "Mini Open-Claw  —  Reason / Act / Observe  —  LangGraph + LangChain  —  "
           "Brains vs. Hands  —  Human-in-the-Loop by default",
           font("italic", 22), fill=_rgb(200, 205, 230))


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    c = rl_canvas.Canvas(str(OUT_PDF), pagesize=A3)
    c.setTitle("Mini Open-Claw — Functionality Overview")
    c.setAuthor("Mini Open-Claw")
    c.setSubject("A3 vector poster of the agent's architecture and features")
    build(c)
    c.showPage()
    c.save()
    size_kb = OUT_PDF.stat().st_size / 1024
    print(
        f"wrote {OUT_PDF}  ({PAGE_W_PT:.0f} x {PAGE_H_PT:.0f} pt = "
        f"A3 portrait, {size_kb:.1f} KB, vector)"
    )


if __name__ == "__main__":
    main()
