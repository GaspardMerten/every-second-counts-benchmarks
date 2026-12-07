# Paper figures: sources

Each script reads the JSON next to it and writes the PDF used in the paper (plus a PNG preview).

| Script | Writes | Data |
|---|---|---|
| figs_compact.py | fig_hook.pdf, fig_anatomy.pdf | fig_line9.json (tram 9, Sep-Oct 2024, 16-19 h, 10 m cells, ±20 %), fig_signals.json (OpenStreetMap traffic lights) |
| fig3_compact.py | fig1.pdf (Fig. 3, Jette) | fig1_data.json (tram 9, autumn 2024 vs autumn 2025, 16-19 h, 10 m cells, ±20 %) |

Run:

    pip install numpy matplotlib scipy
    python figs_compact.py
    python fig3_compact.py

Then upload the PDFs to figs/ in Overleaf. Sizes, colours, labels and fonts are set at the top of each script.

The JSON files are the demo API's answer (`/api/readable?line=9&a=..&b=..&hours=16-19&join=0&seg=10&target=0.2`).
