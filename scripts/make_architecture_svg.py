"""Generates docs/architecture.svg (hand-laid-out architecture diagram).

Run: python3 scripts/make_architecture_svg.py  (edit the coordinates below when the architecture changes)
"""
import sys
from pathlib import Path

OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "docs" / "architecture.svg")
W, H = 1100, 820
GREEN, DARK, INK, AMBER, AMBER_INK, MINT, CREAM, ORANGE = (
    "#2F7D6D", "#1F5C50", "#3D4A48", "#B9861A", "#7A5A0E", "#EEF6F3", "#FDF3DC", "#F4A261")
out = []
def add(s): out.append(s)

def text(x, y, lines, size=13, weight="600", fill=INK, anchor="middle", italic=False):
    lines = [lines] if isinstance(lines, str) else lines
    for i, ln in enumerate(lines):
        sz, wt = (size, weight) if i == 0 else (size - 2, "400")
        st = ' font-style="italic"' if italic else ""
        add(f'<text x="{x}" y="{y + i * (sz + 4)}" font-size="{sz}" font-weight="{wt}" fill="{fill}" '
            f'text-anchor="{anchor}"{st}>{ln}</text>')

def box(x, y, w, h, lines, fill="#FFFFFF", stroke=GREEN, ink=INK, dash=None, rx=10):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"{d}/>')
    n = 1 if isinstance(lines, str) else len(lines)
    text(x + w / 2, y + h / 2 - (n - 1) * 8 + 5, lines, fill=ink)

def cyl(x, y, w, h, lines, fill="#FFFFFF", stroke=INK):
    rx, ry = w / 2, 9
    add(f'<path d="M{x},{y+ry} v{h-2*ry} a{rx},{ry} 0 0,0 {w},0 v{-(h-2*ry)} a{rx},{ry} 0 0,0 {-w},0 z" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
    add(f'<path d="M{x},{y+ry} a{rx},{ry} 0 0,0 {w},0" fill="none" stroke="{stroke}" stroke-width="1.6"/>')
    n = 1 if isinstance(lines, str) else len(lines)
    text(x + w / 2, y + h / 2 - (n - 1) * 8 + 10, lines)

def line(pts, arrow=True, both=False, dash=None, color=INK, label=None, lx=0, ly=0, anchor="middle"):
    d = "M" + " L".join(f"{a},{b}" for a, b in pts)
    m = (' marker-end="url(#arr)"' if arrow else "") + (' marker-start="url(#arrs)"' if both else "")
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5"{ds}{m}/>')
    if label:
        text(lx, ly, label, size=11, weight="500", fill=INK, anchor=anchor)

add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">')
add(f'''<defs>
<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>
<marker id="arrs" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>
</defs>''')
add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

# entry points
box(240, 20, 260, 54, ["Streamlit UI", "dashboard · classes · progress · Wrapped · chat"], stroke=INK)
box(530, 20, 180, 54, ["CLI", "scripts/ask.py"], stroke=INK)

# orchestrator container
add(f'<rect x="30" y="100" width="770" height="450" rx="16" fill="{MINT}" stroke="{GREEN}" stroke-width="1.6" stroke-dasharray="6 4"/>')
text(48, 124, "LangGraph orchestrator", size=14, weight="700", fill=DARK, anchor="start")
text(48, 142, "checkpointed per thread", size=12, weight="400", fill=DARK, anchor="start")

line([(370, 74), (430, 140)])
line([(620, 74), (470, 140)])

box(300, 140, 300, 54, ["guardrail", "ok · red_flag · out_of_scope"])
add(f'<circle cx="705" cy="167" r="28" fill="{INK}"/>')
text(705, 172, "END", size=12, weight="700", fill="#FFFFFF")
line([(600, 167), (675, 167)])
text(637, 184, ["red_flag /"], size=10, weight="500")
text(637, 196, ["out_of_scope"], size=10, weight="500")

line([(450, 194), (450, 230)], label="ok", lx=462, ly=216, anchor="start")
box(300, 230, 300, 54, ["load_memory", "Mem0 search + SQLite profile"])
line([(450, 284), (450, 318)])

# supervisor
add(f'<polygon points="320,350 345,318 555,318 580,350 555,382 345,382" fill="{GREEN}" stroke="{DARK}" stroke-width="1.6"/>')
text(450, 346, ["supervisor", "structured Route · max 4 hops"], fill="#FFFFFF")

# FINISH -> save_memory -> END
line([(580, 350), (632, 350)])
text(606, 342, "FINISH", size=10, weight="700", fill=DARK)
box(632, 325, 150, 54, ["save_memory", "Mem0 add + constraints"])
line([(707, 325), (705, 197)])

# plan_week parallel lane
text(125, 240, "plan_week · parallel Send", size=11, weight="600", fill=AMBER_INK)
box(60, 250, 130, 40, "meal_part", stroke=ORANGE, dash="5 3")
box(60, 310, 130, 40, "workout_part", stroke=ORANGE, dash="5 3")
box(60, 400, 130, 40, "merge_plan", stroke=ORANGE)
line([(322, 344), (192, 272)], color=AMBER)
line([(322, 352), (192, 330)], color=AMBER)
line([(125, 350), (125, 398)], color=AMBER)
line([(60, 270), (44, 270), (44, 420), (58, 420)], color=AMBER)
line([(190, 420), (343, 384)], color=AMBER)

# specialist agents (two-way: routed to, then hand back to the supervisor)
agents = [(50, "booking agent", "MCP tools"), (235, "meal agent", "RAG · Pinecone"),
          (420, "workout agent", "fixed Cypher tools"), (605, "coach agent", "GraphRAG · Neo4j")]
for x, name, tech in agents:
    box(x, 470, 165, 54, [name, tech], fill=CREAM, stroke=AMBER, ink=AMBER_INK)
    line([(450, 382), (x + 82, 468)], both=True)
text(598, 418, "routes to one agent, which hands back", size=10, weight="500", anchor="start", italic=True)

# data stores
box(50, 610, 165, 50, ["FastMCP booking server", "stdio"], stroke=INK)
line([(132, 524), (132, 608)], label="MCP · interrupt() approval", lx=140, ly=572, anchor="start")
cyl(50, 700, 165, 84, ["SQLite", "classes · sessions · bookings", "profiles · logs"])
line([(132, 660), (132, 700)], arrow=False)

cyl(235, 610, 165, 70, ["Pinecone", "hybrid dense + BM25 · rerank"])
line([(317, 524), (317, 608)])
box(235, 712, 165, 54, ["foods.csv", "nutrition_calc · validator"], stroke=INK)
line([(400, 512), (410, 512), (410, 739), (402, 739)])

cyl(420, 610, 350, 84, ["Neo4j", "exercise knowledge graph", "107 nodes · 382 relationships"])
line([(502, 524), (502, 608)], label="fixed parameterised Cypher", lx=510, ly=572, anchor="start")
line([(687, 524), (687, 608)])
text(695, 566, ["LLM-written Cypher"], size=11, weight="500", anchor="start")
text(695, 580, ["+ vector index"], size=11, weight="500", anchor="start")

cyl(850, 215, 220, 110, ["Mem0", "soft long-term memories", "vectors in Pinecone"])
line([(600, 257), (848, 257)])
line([(782, 352), (848, 300)])

box(850, 470, 220, 54, ["Trace log", "logs/traces.jsonl + terminal"], stroke=INK, dash="5 3")
line([(800, 497), (848, 497)], dash="4 3", label="traces", lx=824, ly=489)

# legend
lx, ly = 850, 610
add(f'<rect x="{lx}" y="{ly}" width="220" height="174" rx="10" fill="#FFFFFF" stroke="#C9D3D1"/>')
text(lx + 14, ly + 22, "Legend", size=12, weight="700", anchor="start")
items = [("#FFFFFF", GREEN, "LangGraph node"), (GREEN, DARK, "router (supervisor)"),
         (CREAM, AMBER, "specialist agent"), ("#FFFFFF", ORANGE, "parallel plan_week branch"),
         ("#FFFFFF", INK, "external service / data")]
for i, (f, s, lab) in enumerate(items):
    y = ly + 40 + i * 22
    add(f'<rect x="{lx+14}" y="{y-10}" width="22" height="14" rx="3" fill="{f}" stroke="{s}" stroke-width="1.6"/>')
    text(lx + 44, y + 2, lab, size=11, weight="400", anchor="start")
y = ly + 40 + 5 * 22
add(f'<path d="M{lx+14},{y-3} L{lx+36},{y-3}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="4 3"/>')
text(lx + 44, y + 1, "tracing (observability)", size=11, weight="400", anchor="start")

add("</svg>")
open(OUT, "w").write("\n".join(out))
print("wrote", OUT)
