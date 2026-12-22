# Technical report for ICLDisco/dplasma#191

**[report-191.pdf](report-191.pdf)**: revision 9, 22 December 2026. The pull request was merged on 22 December 2026 (`f4de8fdc`).

| | |
|---|---|
| Evaluated | `4cbc8396`, with PaRSEC `e444c780` |
| Baseline | `b32ababb`, with PaRSEC `301bae27` |

The data behind every table and figure, and the scripts, are attached to the PDF (Appendix B lists them). To unpack them and recompute the measured numbers:

    mkdir data; pdfdetach -saveall -o data report-191.pdf
    python3 data/pr191-tables.py data

The files published with earlier revisions (logs, job scripts, report sources) are in the history of this branch, at commit `fee1a651`.
