# vit_mae raw evaluation outputs

Text outputs of `scripts/hpc/encoder_eval.sbatch` (repo commit `e02a1fc`) for `vit_mae_sto_anchor` (`vit_mae_anchor/`)
and `vit_mae_v4` (`vit_mae_v4/`): validation recordings 18 to 20, seed 0, `last.pt` at step 20000. Summary and
settings: `docs/vit_mae_v4_results.md`. Files are unedited (they mention the paths of the machine that ran them).

The per-window CSVs (`closed_val_*.csv`, `yield_val_react_*.csv`, per-recording and per-window ids) are not in the
repo: the `.gitignore` keeps everything derived from rounD out. They are in `enc_results.tgz`, held by Gaurav.
