
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import os
import warnings
warnings.filterwarnings('ignore')

# ── Rutas ──────────────────────────────────────────────────────────────────────
CSV_PATH   = "Dataset_Viajes_Ascensor.csv"
GRAPH_IMG  = "grafo_ascensor.png"
PDF_OUT    = "Grafo_Cadena_Markov_Ascensor.pdf"

STATES = ['S1', 'L', '1', '2', '3']
LABELS = {'S1': 'Sótano 1', 'L': 'Lobby', '1': 'Piso 1', '2': 'Piso 2', '3': 'Piso 3'}

# ══════════════════════════════════════════════════════════════════════════════
#  1. CONSTRUCCIÓN DE LA MATRIZ DE TRANSICIÓN
# ══════════════════════════════════════════════════════════════════════════════

def build_transition_matrix(csv_path: str):
    """Lee el CSV y devuelve la matriz de transición P y la de conteos."""
    df = pd.read_csv(csv_path)
    counts = pd.DataFrame(0, index=STATES, columns=STATES, dtype=float)
    for _, row in df.iterrows():
        counts.loc[row['piso_origen'], row['piso_destino']] += 1
    P = counts.div(counts.sum(axis=1), axis=0).fillna(0)
    return P, counts


def print_matrix(matrix: pd.DataFrame, title: str, decimals: int = 4):
    """Imprime una matriz con formato de tabla."""
    sep = "─" * (8 + 8 * len(STATES))
    print(f"\n  {'═'*len(sep)}")
    print(f"  ║  {title}")
    print(f"  {'═'*len(sep)}")
    header = f"{'':>6} " + "  ".join(f"{s:>7}" for s in STATES)
    print(f"  {header}")
    print(f"  {sep}")
    for s in STATES:
        row_vals = "  ".join(f"{matrix.loc[s, d]:>7.{decimals}f}" for d in STATES)
        print(f"  {s:>6} | {row_vals}")
    print(f"  {sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  2. GRAFO + PDF
# ══════════════════════════════════════════════════════════════════════════════

def draw_graph(P: pd.DataFrame, save_path: str = GRAPH_IMG):
    """Dibuja y guarda el grafo de la cadena de Markov."""
    fig, ax = plt.subplots(figsize=(11, 8.5))
    fig.patch.set_facecolor('#fafafa')

    G = nx.DiGraph()
    G.add_nodes_from(STATES)
    edge_labels = {}
    for i in STATES:
        for j in STATES:
            p = P.loc[i, j]
            if p > 0.001:
                G.add_edge(i, j, weight=p)
                edge_labels[(i, j)] = f"{p:.3f}"

    pos = {'S1': (0, 0), 'L': (2, 0), '1': (4.5, 1.3), '2': (4.5, 0), '3': (4.5, -1.3)}
    node_colors = ['#4e79a7','#f28e2b','#59a14f','#e15759','#76b7b2']
    weights = [G[u][v]['weight'] for u, v in G.edges()]

    nx.draw_networkx_nodes(G, pos, node_size=2200, node_color=node_colors,
                           alpha=0.93, linewidths=2, edgecolors='white', ax=ax)
    # Etiquetas de nodo: nombre + descripción
    node_labels = {s: f"{s}\n({LABELS[s]})" for s in STATES}
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=8.5,
                            font_weight='bold', font_color='white', ax=ax)
    nx.draw_networkx_edges(G, pos,
                           edge_color=plt.cm.Blues([w * 0.75 + 0.25 for w in weights]),
                           width=[w * 7 + 0.5 for w in weights],
                           arrows=True, arrowsize=22,
                           connectionstyle='arc3,rad=0.18',
                           min_source_margin=32, min_target_margin=32, ax=ax)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7.5,
                                 bbox=dict(boxstyle='round,pad=0.25', fc='white',
                                           ec='#cccccc', alpha=0.85), ax=ax)

    ax.set_title('Cadena de Markov — Ascensor de 5 Pisos\n'
                 'Grosor de flecha proporcional a la probabilidad de transición',
                 fontsize=13, fontweight='bold', pad=18, color='#222222')
    ax.set_facecolor('#fafafa')
    ax.axis('off')

    # Leyenda de colores
    patches = [mpatches.Patch(color=node_colors[i], label=f"{STATES[i]}  {LABELS[STATES[i]]}")
               for i in range(len(STATES))]
    ax.legend(handles=patches, loc='lower left', framealpha=0.9,
              fontsize=9, title='Pisos', title_fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✔  Grafo guardado → {save_path}")


def generate_pdf(P: pd.DataFrame, counts: pd.DataFrame):
    """Genera PDF con grafo + matrices."""
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch

    doc = SimpleDocTemplate(PDF_OUT, pagesize=A4,
                            rightMargin=50, leftMargin=50,
                            topMargin=50, bottomMargin=50)
    sty = getSampleStyleSheet()
    T  = ParagraphStyle('T2', parent=sty['Title'],   fontSize=15, spaceAfter=10)
    H  = ParagraphStyle('H2', parent=sty['Heading2'], fontSize=11, spaceAfter=8, textColor=colors.HexColor('#2c5f8a'))
    B  = ParagraphStyle('B2', parent=sty['Normal'],  fontSize=9,  spaceAfter=5)

    def make_table(data_rows, header_color):
        t = Table(data_rows, colWidths=[58] + [68]*5)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor(header_color)),
            ('BACKGROUND', (0,0), (0,-1), colors.HexColor(header_color)),
            ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
            ('TEXTCOLOR',  (0,0), (0,-1), colors.white),
            ('FONTNAME',   (0,0), (-1,-1), 'Helvetica-Bold'),
            ('FONTNAME',   (1,1), (-1,-1), 'Helvetica'),
            ('FONTSIZE',   (0,0), (-1,-1), 9),
            ('ALIGN',      (0,0), (-1,-1), 'CENTER'),
            ('GRID',       (0,0), (-1,-1), 0.4, colors.grey),
            ('ROWBACKGROUNDS', (1,1), (-1,-1),
             [colors.white, colors.HexColor('#f4f8ff')]),
        ]))
        return t

    story = []
    story.append(Paragraph("Cadena de Markov — Ascensor de 5 Pisos", T))
    story.append(Paragraph(
        "Dataset: <i>Dataset_Viajes_Ascensor.csv</i> · 2 000 transiciones registradas · "
        "Pisos: S1 (Sótano 1) · L (Lobby) · 1 · 2 · 3", B))
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. Matriz de Conteo de Transiciones", H))
    story.append(Paragraph(
        "Cada celda (i, j) indica cuántas veces el ascensor pasó del piso i al piso j.", B))
    data = [['Origen \\ Destino'] + STATES]
    for s in STATES:
        data.append([f"{s}  ({LABELS[s]})"] + [str(int(counts.loc[s, d])) for d in STATES])
    story.append(make_table(data, '#4e79a7'))
    story.append(Spacer(1, 12))

    story.append(Paragraph("2. Matriz de Transición P", H))
    story.append(Paragraph(
        "Cada fila suma 1.0. El valor p(i,j) es la probabilidad de ir del piso i al piso j.", B))
    data2 = [['Origen \\ Destino'] + STATES]
    for s in STATES:
        data2.append([f"{s}  ({LABELS[s]})"] + [f"{P.loc[s, d]:.4f}" for d in STATES])
    story.append(make_table(data2, '#59a14f'))
    story.append(Spacer(1, 14))

    story.append(Paragraph("3. Grafo de la Cadena de Markov", H))
    story.append(Paragraph(
        "Las flechas representan transiciones posibles; su grosor es proporcional "
        "a la probabilidad. Los números sobre cada flecha indican p(i,j).", B))
    story.append(RLImage(GRAPH_IMG, width=5.8*inch, height=4.5*inch))

    doc.build(story)
    print(f"  ✔  PDF generado    → {PDF_OUT}")


# ══════════════════════════════════════════════════════════════════════════════
#  3. CONSULTAS MARKOV
# ══════════════════════════════════════════════════════════════════════════════

def state_vector(state: str) -> np.ndarray:
    """Devuelve el vector de estado inicial π₀."""
    v = np.zeros(len(STATES))
    v[STATES.index(state)] = 1.0
    return v


def A_next_step(P: pd.DataFrame, initial_state: str):
    """
    A. Distribución de probabilidad en el siguiente paso
       dado un estado inicial.
    """
    print(f"\n{'═'*62}")
    print("  OPCIÓN A — Probabilidad en el SIGUIENTE PASO")
    print(f"{'═'*62}")
    print(f"  Estado inicial: {initial_state} ({LABELS[initial_state]})\n")
    pi0 = state_vector(initial_state)
    pi1 = pi0 @ P.values
    print(f"  {'Piso':<6} {'Descripción':<15} {'Probabilidad':>14}")
    print(f"  {'─'*40}")
    for i, s in enumerate(STATES):
        bar = '█' * int(pi1[i] * 30)
        print(f"  {s:<6} {LABELS[s]:<15} {pi1[i]:>10.4f}   {bar}")
    print(f"\n  ➤  Piso más probable en el siguiente paso: "
          f"{STATES[np.argmax(pi1)]} "
          f"(p = {np.max(pi1):.4f})")


def B_prob_state_n_steps(P: pd.DataFrame, initial_state: str,
                          target_state: str, n_steps: int):
    """
    B. Probabilidad de estar en un estado específico después de n pasos.
    """
    print(f"\n{'═'*62}")
    print("  OPCIÓN B — Probabilidad de un estado en N PASOS")
    print(f"{'═'*62}")
    print(f"  Estado inicial : {initial_state} ({LABELS[initial_state]})")
    print(f"  Estado objetivo: {target_state} ({LABELS[target_state]})")
    print(f"  Pasos (n)      : {n_steps}\n")

    pi = state_vector(initial_state)
    Pmat = P.values
    target_idx = STATES.index(target_state)

    print(f"  {'Paso':>5}  {'P('+target_state+')':>12}   Evolución")
    print(f"  {'─'*52}")
    for step in range(1, n_steps + 1):
        pi = pi @ Pmat
        bar = '█' * int(pi[target_idx] * 40)
        print(f"  {step:>5}  {pi[target_idx]:>12.6f}   {bar}")

    print(f"\n  ➤  P(en piso {target_state} tras {n_steps} pasos) = "
          f"{pi[target_idx]:.6f}  ({pi[target_idx]*100:.3f} %)")


def C_long_run(P: pd.DataFrame, initial_state: str, max_steps: int = 200):
    """
    C. Estado más probable a lo largo del tiempo (distribución estacionaria).
    Muestra la evolución y la convergencia.
    """
    print(f"\n{'═'*62}")
    print("  OPCIÓN C — ESTADO MÁS PROBABLE A LARGO PLAZO")
    print(f"{'═'*62}")
    print(f"  Estado inicial: {initial_state} ({LABELS[initial_state]})\n")

    pi = state_vector(initial_state)
    Pmat = P.values

    # Evolución por pasos
    checkpoints = [1, 2, 5, 10, 20, 50, 100, 200]
    print(f"  {'Paso':>5}  " + "  ".join(f"{s:>8}" for s in STATES) +
          "    Más probable")
    print(f"  {'─'*70}")
    for step in range(1, max_steps + 1):
        pi = pi @ Pmat
        if step in checkpoints:
            vals = "  ".join(f"{p:>8.5f}" for p in pi)
            best = STATES[np.argmax(pi)]
            print(f"  {step:>5}  {vals}    {best}")

    # Distribución estacionaria analítica (eigenvalor = 1)
    eigenvalues, eigenvectors = np.linalg.eig(Pmat.T)
    idx_one = np.argmin(np.abs(eigenvalues - 1.0))
    stationary = np.real(eigenvectors[:, idx_one])
    stationary = np.abs(stationary) / np.sum(np.abs(stationary))

    print(f"\n  ┌─ Distribución Estacionaria (π*) ─────────────────────┐")
    for i, s in enumerate(STATES):
        bar = '█' * int(stationary[i] * 50)
        print(f"  │  {s:<4} {LABELS[s]:<14} {stationary[i]:.5f}  {bar}")
    print(f"  └───────────────────────────────────────────────────────┘")

    best_idx = np.argmax(stationary)
    print(f"\n  ➤  Estado más probable a largo plazo: "
          f"{STATES[best_idx]} ({LABELS[STATES[best_idx]]})")
    print(f"     Probabilidad estacionaria: {stationary[best_idx]:.5f} "
          f"({stationary[best_idx]*100:.2f} %)")

    # Gráfico de convergencia
    pi_hist = np.zeros((max_steps, len(STATES)))
    pi_cur = state_vector(initial_state)
    for step in range(max_steps):
        pi_cur = pi_cur @ Pmat
        pi_hist[step] = pi_cur

    fig, ax = plt.subplots(figsize=(10, 5))
    colors_plot = ['#4e79a7','#f28e2b','#59a14f','#e15759','#76b7b2']
    for i, s in enumerate(STATES):
        ax.plot(range(1, max_steps+1), pi_hist[:, i],
                label=f"{s} ({LABELS[s]})", color=colors_plot[i], linewidth=2)
        ax.axhline(stationary[i], color=colors_plot[i], linestyle='--',
                   alpha=0.5, linewidth=1)

    ax.set_xlabel('Número de pasos', fontsize=11)
    ax.set_ylabel('Probabilidad', fontsize=11)
    ax.set_title(f'Convergencia a la Distribución Estacionaria\n'
                 f'(Estado inicial: {initial_state})', fontsize=12)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(alpha=0.3)
    ax.set_facecolor('#fafafa')
    plt.tight_layout()
    conv_img = f"convergencia_{initial_state}.png"
    plt.savefig(conv_img, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\n  ✔  Gráfico de convergencia guardado → {conv_img}")


# ══════════════════════════════════════════════════════════════════════════════
#  4. MENÚ PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def select_state(prompt: str) -> str:
    while True:
        print(f"\n  Pisos disponibles: {', '.join(STATES)}")
        print(f"   ({' | '.join(f'{s}={LABELS[s]}' for s in STATES)})")
        val = input(f"  {prompt}: ").strip().upper()
        if val in STATES:
            return val
        print("  ⚠  Piso no válido. Intente de nuevo.")


def select_int(prompt: str, min_val: int = 1) -> int:
    while True:
        try:
            val = int(input(f"  {prompt}: ").strip())
            if val >= min_val:
                return val
            print(f"  ⚠  Debe ser ≥ {min_val}.")
        except ValueError:
            print("  ⚠  Ingrese un número entero.")


def main():
    print("\n" + "═"*62)
    print("  CADENA DE MARKOV — ASCENSOR DE 5 PISOS")
    print("═"*62)

    # Verificar CSV
    csv = CSV_PATH
    if not os.path.exists(csv):
        alt = input(f"  No se encontró '{CSV_PATH}'.\n  Ingrese la ruta al CSV: ").strip()
        if not os.path.exists(alt):
            print("  ✘  Archivo no encontrado. Saliendo.")
            return
        csv = alt

    print("\n  ► Cargando datos y construyendo matriz de transición…")
    P, counts = build_transition_matrix(csv)

    print_matrix(counts, "Matriz de Conteo de Transiciones", decimals=0)
    print_matrix(P, "Matriz de Transición P")

    # Generar grafo y PDF
    print("  ► Generando grafo…")
    draw_graph(P)
    print("  ► Generando PDF con grafo y matrices…")
    generate_pdf(P, counts)

    # Menú
    while True:
        print("\n" + "─"*62)
        print("  MENÚ PRINCIPAL")
        print("─"*62)
        print("  A. Probabilidad en el siguiente paso")
        print("  B. Probabilidad de un estado en N pasos")
        print("  C. Estado más probable a largo plazo")
        print("  S. Salir")
        print("─"*62)
        op = input("  Seleccione una opción [A/B/C/S]: ").strip().upper()

        if op == 'A':
            s0 = select_state("Estado inicial")
            A_next_step(P, s0)

        elif op == 'B':
            s0   = select_state("Estado inicial")
            st   = select_state("Estado objetivo (piso a consultar)")
            n    = select_int("Número de pasos n", min_val=1)
            B_prob_state_n_steps(P, s0, st, n)

        elif op == 'C':
            s0 = select_state("Estado inicial")
            C_long_run(P, s0)

        elif op == 'S':
            print("\n  ¡Hasta luego!\n")
            break
        else:
            print("  ⚠  Opción no reconocida.")


if __name__ == "__main__":
    main()
