---
name: write-paper
description: Draft or revise sections of the research paper in paper/ (LaTeX), manage references, and check claims against results. Use when the user asks to write, edit or review the paper, abstract, related work, method, results, or to prepare an arXiv/venue submission.
---

# Write the paper

Plan and outline: SPEC.md §7. Source: `paper/main.tex`, `paper/refs.bib`, `paper/tables/`, `paper/figures/`.

## Hard rules
- **Never invent numbers.** Every number in the text must come from a generated table in `paper/tables/` or from files in `outputs/`. If a result does not exist yet, write `\todo{result: <what>}` instead.
- **Never invent citations.** Add a BibTeX entry only after checking the paper exists (title, authors, year, venue/arXiv ID). Use Context7 or web search to confirm. Unverified references get `\todo{verify ref}`.
- Always cite the dataset paper (arXiv 2510.22916) and credit CSIRO, MLA and Google Australia as data providers.
- Claims of "better" need the significance result from `analyze-results`. Otherwise write "comparable".
- Report the cross-site (S2/S3) results next to the random-split results, not hidden in an appendix.
- Keep the licence conditions from SPEC.md §3.4 (for example, whether sample images may be shown).

## Section guidance
- **Abstract** (≤ 250 words): problem, gap, method in one sentence, 2–3 key numbers, code availability.
- **Introduction**: end with a numbered contributions list matching SPEC.md §2.
- **Related work**: pasture/grassland biomass (RGB, UAV, satellite), vision foundation models in agriculture, LUPI/distillation, constrained/hierarchical regression.
- **Method**: one figure of the pipeline (tiling → backbone → constrained head; teacher/student).
- **Experiments**: one table per RQ; mean ± std over 3 seeds × 5 folds; CIs.
- **Limitations**: 4 Australian states, 2014–2017, consumer cameras, small dataset.
- **Data and code availability** statement with repo and weights links.

## Style
Plain, precise English. Short sentences. Define every abbreviation on first use. Use the target venue's template once chosen (SPEC.md §7.3).

## Before submission
- Run `python .claude/skills/write-paper/scripts/check_paper.py paper/` and fix everything it reports: open `\todo`, missing citations, broken `\ref`, hand-typed numbers and missing figure files.
- Build the PDF (`latexmk -pdf paper/main.tex`) with no undefined references or `\todo`.
- Regenerate all tables/figures from `outputs/` and check nothing changed unexpectedly.
- Check venue page limit, anonymisation (for double-blind), and AI-use disclosure policy.
- Git commits and pushes use the `iam-nazmul` account only. Ask before pushing or creating a public repo.
