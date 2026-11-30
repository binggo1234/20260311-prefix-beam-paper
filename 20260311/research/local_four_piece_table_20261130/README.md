# Four-piece capacity table labels

`table.py` and six tests are byte-identical archives of the post-hoc accounting used in the [fixed two-subset probe](../../docs/development/factory-local-capability-results-20261130.md). The helper never packs pieces. It requires all24distinct UID permutations with complete positive board counts and two initial receipts, freezes the selected initial sequence using the existing score/tie convention, and labels its4single-front/12ordered-pair-front sequences. It also reports minima after inheriting the common initial incumbent, initializer duplication costs and single-board counts.

The full24permutation table is a capacity diagnostic, not a replacement online policy or an extension to the project's two-piece prefix limit. Its retrospective family minima do not compare policy runtime or evaluation efficiency. A1board result on four selected pieces is not an82/93board full-order result or an innovation.

Run the standard-library-only synthetic accounting checks:

```sh
python3 -m unittest discover -s research/local_four_piece_table_20261130 -p test_table.py
```

The checks cover outside-K2 ordering opportunities, two-front versus one-front reachability, equal/different initializer counts, inherited initialization and incomplete-table rejection. They do not run the factory cases. The worker, original-row/derived-CSV mappings, full receipts, external fragment witnesses and independent saved-data review remain in private QA. Public code and anonymous summaries are not a complete end-to-end reproduction package; production defaults and dependencies are unchanged.
