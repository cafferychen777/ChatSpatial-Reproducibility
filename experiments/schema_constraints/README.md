# Typed interface: parameter counts

Manuscript: Results section 2.1 "Typed schemas expose 67 spatial methods across Python and R as one enumerable
parameter space", Figure 1b (parameter bar) and Methods "Schema-enforced invocation".

`constraint_surface_chatspatial_1.7.0.csv` counts the parameters of each of the 21 MCP tools of ChatSpatial 1.7.0
by constraint type: Literal enumerations, numeric bounds, default values and state-dependent data identifiers. Each tool
also counts its `data_id` (or `data_ids`) argument as one data-identifier parameter. Totals: 479 parameters, of which
398 (83.1%) are constrained (141 by enumerations, 220 by numeric bounds, 37 by defaults) and 81 (16.9%) accept
dataset-specific identifiers such as dataset IDs, metadata column names or gene lists.

The table is written by `run_constraint_surface_analysis()` and `save_results()` of
`experiments/round1/scripts/reproducibility_analysis.py`, which read the Pydantic parameter models of the installed
ChatSpatial. Run against release 1.7.0 (commit `3ee4b67`), they give this file byte for byte:

```bash
pip install "chatspatial==1.7.0"
python -c "
import sys; sys.path.insert(0, 'experiments/round1/scripts')
from pathlib import Path
import reproducibility_analysis as r
r.save_results(r.run_constraint_surface_analysis(), Path('constraint_surface.csv'))
"
```

`figures/figure1_overview.py` and `scripts/build_submission_package.py` read this file for Figure 1b and its source data
(`source_data/Fig1b_parameters.csv`). The number of methods per category (67 methods in 13 categories, Figure 1d) is in
`supplementary_tables/Supplementary_Table_2_Integrated_Methods.csv`.
