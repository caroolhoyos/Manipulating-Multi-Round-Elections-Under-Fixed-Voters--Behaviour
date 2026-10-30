from pathlib import Path
import subprocess
import sys

SRC_DIR = Path(__file__).resolve().parent
MODULES_DIR = SRC_DIR.parent
if str(MODULES_DIR) not in sys.path:
    sys.path.insert(0, str(MODULES_DIR))

def blue_color(value, minimum, maximum):
    # Calculate a blue shade from the observed value
    if maximum == minimum:
        t = 0.5
    else:
        t = (value - minimum) / (maximum - minimum)

    claro = (219, 234, 254)  # #dbeafe
    dark = (29, 78, 216)   # #1d4ed8
    t = 0.12 + 0.88 * max(0, min(1, t))
    rgb = []

    for light_channel, dark_channel in zip(claro, dark):
        rgb.append(round(light_channel + (dark_channel - light_channel) * t))

    return tuple(rgb)


def contrast_text(rgb):
    # Choose light or dark text based on the background color
    r, g, b = [x / 255 for x in rgb]
    brightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (15, 23, 42) if brightness > 0.60 else (248, 250, 252)


def rgb_svg(rgb):
    # Convert an RGB color to the SVG format
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"


def escape_xml(text_value):
    # Escape XML special characters
    return (str(text_value) .replace("&", "&amp;") .replace("<", "&lt;") .replace(">", "&gt;") .replace('"', "&quot;"))


def escape_latex(text_value):
    # Escape LaTeX special characters
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    return "".join(replacements.get(character, character) for character in str(text_value))


def rgb_latex(rgb):
    # Convert an RGB color to the LaTeX format
    return f"{rgb[0]},{rgb[1]},{rgb[2]}"


def write_tikz(output_path, matrix, candidates, mean_positions=None, cell_w=1.45):
    # Write an individual heatmap in TikZ format
    num_positions = len(next(iter(matrix.values())))
    minimum = min(min(row) for row in matrix.values())
    maximum = max(max(row) for row in matrix.values())
    cell_h = 0.74

    lines = [
        r"\documentclass[tikz,border=2pt]{standalone}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{xcolor}",
        r"\begin{document}",
        r"\begin{tikzpicture}[x=1cm,y=1cm]",
        r"\definecolor{axisText}{RGB}{15,23,42}",
        r"\definecolor{mutedText}{RGB}{71,85,105}",
        r"\definecolor{lightCellText}{RGB}{248,250,252}",
        r"\definecolor{darkCellText}{RGB}{15,23,42}",
    ]

    for col, candidate in enumerate(candidates):
        x = col * cell_w + cell_w / 2
        lines.append(rf"\node[font=\bfseries\small, text=axisText] " rf"at ({x:.3f},0.35) {{{escape_latex(candidate)}}};")
        if mean_positions is not None:
            lines.append(rf"\node[font=\scriptsize, text=mutedText] " rf"at ({x:.3f},0.02) {{{mean_positions[candidate]:.3f}}};")

    for position in range(num_positions):
        y = -position * cell_h - 0.35
        lines.append(rf"\node[font=\bfseries\small, text=axisText, anchor=east] " rf"at (-0.25,{y - cell_h / 2:.3f}) {{{position + 1}}};")

        for col, candidate in enumerate(candidates):
            x = col * cell_w
            value = matrix[candidate][position]
            background = blue_color(value, minimum, maximum)
            text_value = contrast_text(background)
            color_name = f"celda{position}{col}"
            text_name = "darkCellText" if text_value == (15, 23, 42) else "lightCellText"

            lines.append(rf"\definecolor{{{color_name}}}{{RGB}}{{{rgb_latex(background)}}}")
            lines.append(rf"\filldraw[fill={color_name}, draw=white, line width=0.45pt] " rf"({x:.3f},{y:.3f}) rectangle ({x + cell_w:.3f},{y - cell_h:.3f});")
            lines.append(rf"\node[font=\bfseries\small, text={text_name}] " rf"at ({x + cell_w / 2:.3f},{y - cell_h / 2:.3f}) {{{value}}};")

    center_x = cell_w * len(candidates) / 2
    center_y = -cell_h * num_positions / 2 - 0.35
    candidate_label = (
        r"{Candidate (mean position)}"
        if mean_positions is not None
        else r"{Candidate}"
    )
    lines.extend([rf"\node[font=\small, text=mutedText] at ({center_x:.3f},{-cell_h * num_positions - 0.75:.3f}) " rf"{candidate_label};", rf"\node[font=\small, text=mutedText, rotate=90] at (-0.92,{center_y:.3f}) " r"{Position};", r"\end{tikzpicture}", r"\end{document}", "",])

    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def write_tikz_panels(output_path, paneles, candidates):
    # Write several heatmaps in a single TikZ figure
    cell_w = 1.45
    cell_h = 0.74
    panel_gap = 1.15
    panel_width = cell_w * len(candidates)
    num_positions = len(candidates)

    lines = [
        r"\documentclass[tikz,border=2pt]{standalone}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{xcolor}",
        r"\begin{document}",
        r"\begin{tikzpicture}[x=1cm,y=1cm]",
        r"\definecolor{axisText}{RGB}{15,23,42}",
        r"\definecolor{mutedText}{RGB}{71,85,105}",
        r"\definecolor{lightCellText}{RGB}{248,250,252}",
        r"\definecolor{darkCellText}{RGB}{15,23,42}",
    ]

    for panel_idx, panel in enumerate(paneles):
        matrix = panel["matrix"]
        label = panel.get("label")
        latex_label = panel.get("latex_label")
        minimum = min(min(row) for row in matrix.values())
        maximum = max(max(row) for row in matrix.values())
        x0 = panel_idx * (panel_width + panel_gap)

        for col, candidate in enumerate(candidates):
            x = x0 + col * cell_w + cell_w / 2
            lines.append(rf"\node[font=\bfseries\small, text=axisText] " rf"at ({x:.3f},0.35) {{{escape_latex(candidate)}}};")

        for position in range(num_positions):
            y = -position * cell_h - 0.35
            lines.append(rf"\node[font=\bfseries\small, text=axisText, anchor=east] " rf"at ({x0 - 0.25:.3f},{y - cell_h / 2:.3f}) {{{position + 1}}};")

            for col, candidate in enumerate(candidates):
                x = x0 + col * cell_w
                value = matrix[candidate][position]
                background = blue_color(value, minimum, maximum)
                text_value = contrast_text(background)
                color_name = f"panel{panel_idx}celda{position}{col}"
                text_name = "darkCellText" if text_value == (15, 23, 42) else "lightCellText"

                lines.append(rf"\definecolor{{{color_name}}}{{RGB}}{{{rgb_latex(background)}}}")
                lines.append(rf"\filldraw[fill={color_name}, draw=white, line width=0.45pt] " rf"({x:.3f},{y:.3f}) rectangle ({x + cell_w:.3f},{y - cell_h:.3f});")
                lines.append(rf"\node[font=\bfseries\small, text={text_name}] " rf"at ({x + cell_w / 2:.3f},{y - cell_h / 2:.3f}) {{{value}}};")

        center_x = x0 + panel_width / 2
        center_y = -cell_h * num_positions / 2 - 0.35
        lines.append(rf"\node[font=\small, text=mutedText] at ({center_x:.3f},{-cell_h * num_positions - 0.75:.3f}) " r"{Candidate};")
        lines.append(rf"\node[font=\small, text=mutedText, rotate=90] at ({x0 - 0.92:.3f},{center_y:.3f}) " r"{Position};")

        if label:
            panel_label = latex_label if latex_label is not None else escape_latex(label)
            lines.append(rf"\node[font=\small, text=axisText] at ({center_x:.3f},{-cell_h * num_positions - 1.18:.3f}) " rf"{{{panel_label}}};")

    lines.extend([r"\end{tikzpicture}", r"\end{document}", ""])
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def compile_latex_pdf(tex_path):
    # Compile the TikZ file as a PDF with LaTeX
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tex_path.parent}", tex_path.name,], cwd=tex_path.parent, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,)


def create_latex_heatmap(matrix, candidates, output_base, mean_positions=None, compile_pdf=True):
    # Generate a heatmap in SVG, TikZ, and optionally PDF
    output_base = Path(output_base)
    num_positions = len(next(iter(matrix.values())))
    minimum = min(min(row) for row in matrix.values())
    maximum = max(max(row) for row in matrix.values())

    cell_w = max(86, max(len(str(candidate)) for candidate in candidates) * 7 + 18)
    cell_h = 46
    left = 92
    top = 64 if mean_positions is not None else 48
    right = 40
    bottom = 54
    width = left + cell_w * len(candidates) + right
    height = top + cell_h * num_positions + bottom

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    for col, candidate in enumerate(candidates):
        x = left + col * cell_w
        label_x = x + cell_w / 2
        svg.append(f'<text x="{label_x}" y="{top - 30 if mean_positions is not None else top - 18}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="13" font-weight="700" text-anchor="middle" fill="#0f172a">' f"{escape_xml(candidate)}</text>")
        if mean_positions is not None:
            svg.append(f'<text x="{label_x}" y="{top - 12}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="11" text-anchor="middle" fill="#475569">' f"{mean_positions[candidate]:.3f}</text>")

    for position in range(num_positions):
        y = top + position * cell_h
        label = str(position + 1)
        svg.append(f'<text x="{left - 18}" y="{y + cell_h / 2 + 5}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" font-weight="700" text-anchor="end" fill="#334155">{label}</text>')

        for col, candidate in enumerate(candidates):
            x = left + col * cell_w
            value = matrix[candidate][position]
            background = blue_color(value, minimum, maximum)
            text_value = contrast_text(background)

            svg.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cell_w - 4}" height="{cell_h - 4}" ' f'fill="{rgb_svg(background)}" stroke="#ffffff" stroke-width="1.2"/>')
            svg.append(f'<text x="{x + cell_w / 2}" y="{y + cell_h / 2 + 5}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" font-weight="700" ' f'text-anchor="middle" fill="{rgb_svg(text_value)}">{value}</text>')

    svg.append(f'<text x="28" y="{top + (cell_h * num_positions) / 2}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" font-weight="700" ' f'text-anchor="middle" fill="#475569" ' f'transform="rotate(-90 28 {top + (cell_h * num_positions) / 2})">Position</text>')
    svg.append(f'<text x="{left + (cell_w * len(candidates)) / 2}" y="{height - 22}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" font-weight="700" ' f'text-anchor="middle" fill="#475569">' f'{"Candidate (mean position)" if mean_positions is not None else "Candidate"}</text>')
    svg.append("</svg>\n")

    svg_path = output_base.with_suffix(".svg")
    tex_path = output_base.with_suffix(".tex")
    pdf_path = output_base.with_suffix(".pdf")
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    write_tikz(tex_path, matrix, candidates, mean_positions=mean_positions, cell_w=1.45 * cell_w / 86,)
    if compile_pdf:
        compile_latex_pdf(tex_path)
    else:
        # Remove files generated by earlier compilations
        for extension in (".pdf", ".aux", ".log"):
            output_base.with_suffix(extension).unlink(missing_ok=True)

    return pdf_path, svg_path, tex_path


def create_latex_heatmap_panels(paneles, candidates, output_base):
    # Generate a figure with several heatmaps in a row
    output_base = Path(output_base)
    num_positions = len(candidates)
    cell_w = 86
    cell_h = 46
    left = 92
    top = 48
    right = 40
    bottom = 74
    panel_gap = 50
    panel_width = left + cell_w * len(candidates) + right
    panel_height = top + cell_h * num_positions + bottom
    width = len(paneles) * panel_width + max(0, len(paneles) - 1) * panel_gap
    height = panel_height

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    for panel_idx, panel in enumerate(paneles):
        matrix = panel["matrix"]
        label = panel.get("label")
        minimum = min(min(row) for row in matrix.values())
        maximum = max(max(row) for row in matrix.values())
        x_offset = panel_idx * (panel_width + panel_gap)

        for col, candidate in enumerate(candidates):
            x = x_offset + left + col * cell_w
            label_x = x + cell_w / 2
            svg.append(f'<text x="{label_x}" y="{top - 18}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="13" font-weight="700" text-anchor="middle" fill="#0f172a">' f"{escape_xml(candidate)}</text>")

        for position in range(num_positions):
            y = top + position * cell_h
            position_label = str(position + 1)
            svg.append(f'<text x="{x_offset + left - 18}" y="{y + cell_h / 2 + 5}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" font-weight="700" text-anchor="end" fill="#334155">' f"{position_label}</text>")

            for col, candidate in enumerate(candidates):
                x = x_offset + left + col * cell_w
                value = matrix[candidate][position]
                background = blue_color(value, minimum, maximum)
                text_value = contrast_text(background)

                svg.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cell_w - 4}" height="{cell_h - 4}" ' f'fill="{rgb_svg(background)}" stroke="#ffffff" stroke-width="1.2"/>')
                svg.append(f'<text x="{x + cell_w / 2}" y="{y + cell_h / 2 + 5}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" font-weight="700" text-anchor="middle" ' f'fill="{rgb_svg(text_value)}">{value}</text>')

        center_x = x_offset + left + (cell_w * len(candidates)) / 2
        svg.append(f'<text x="{x_offset + 28}" y="{top + (cell_h * num_positions) / 2}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" font-weight="700" text-anchor="middle" fill="#475569" ' f'transform="rotate(-90 {x_offset + 28} {top + (cell_h * num_positions) / 2})">' f"Position</text>")
        svg.append(f'<text x="{center_x}" y="{height - 42}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" font-weight="700" text-anchor="middle" fill="#475569">' f"Candidate</text>")

        if label:
            svg.append(f'<text x="{center_x}" y="{height - 14}" ' f'font-family="Latin Modern Roman, Computer Modern, serif" ' f'font-size="12" text-anchor="middle" fill="#0f172a">' f"{escape_xml(label)}</text>")

    svg.append("</svg>\n")

    svg_path = output_base.with_suffix(".svg")
    tex_path = output_base.with_suffix(".tex")
    pdf_path = output_base.with_suffix(".pdf")
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    write_tikz_panels(tex_path, paneles, candidates)
    compile_latex_pdf(tex_path)

    return pdf_path, svg_path, tex_path
