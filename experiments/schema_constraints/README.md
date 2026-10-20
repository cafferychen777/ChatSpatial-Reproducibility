# Typed interface: parameter counts

Manuscript: Results section 2.1 "Typed schemas expose 67 spatial methods across Python and R as one enumerable
parameter space", Figure 1b (parameter bar) and Methods "Schema-enforced invocation".

`constraint_surface_chatspatial_1.6.0.csv` counts the parameters of each of the 20 MCP tools of ChatSpatial 1.6.0
by constraint type: Literal enumerations, numeric bounds, default values and free text. Each tool also counts its
`data_id` (or `data_ids`) argument as one free-text parameter. Totals: 469 parameters, of which 389 (82.9%) are
constrained (138 by enumerations, 215 by numeric bounds, 36 by defaults) and 80 (17.1%) accept free text.

The table is written by `run_constraint_surface_analysis()` and `save_results()` of
`experiments/round1/scripts/reproducibility_analysis.py`, which read the Pydantic parameter models of the installed
ChatSpatial. Run against the source of release 1.6.0 (commit 4edeb09), they give this file byte for byte:

```
pip install "chatspatial==1.6.0"
python -c "
import sys; sys.path.insert(0, 'experiments/round1/scripts')
from pathlib import Path
import reproducibility_analysis as r
r.save_results(r.run_constraint_surface_analysis(), Path('constraint_surface.csv'))
"
```

`scripts/build_submission_package.py` reads this file for the Figure 1b source data (`source_data/Fig1b_parameters.csv`).
The number of methods per category (67 methods in 13 categories, Figure 1d) is in
`supplementary_tables/Supplementary_Table_2_Integrated_Methods.csv`.
