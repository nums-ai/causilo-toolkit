# Original-file AQuA tabular manifest

`datasets.load_aqua_dataset(name, directory, adult_test_header="upstream")`
loads user-prepared files. It does not download datasets, inject noise, impute,
scale, or encode features. Install scikit-learn for split reconstruction and
openpyxl for Dry Bean. Exact source hashes, source-row ID sequence hashes,
class mapping, feature columns, split policy, and loader versions are returned
in `TabularDataset.manifest`. Save this manifest with benchmark results.

| Name | Required original file(s) | Target | Source and terms |
| --- | --- | --- | --- |
| `credit_fraud` | `creditcard.csv` | `Class` | [ULB Kaggle original](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), version 3; [official metadata](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) names “Database: Open Database, Contents: Database Contents.” Preserve original terms and attribution. |
| `mushrooms` | `agaricus-lepiota.data` | first column | [UCI Mushroom #73](https://archive.ics.uci.edu/dataset/73/mushroom), CC BY 4.0 |
| `adult` | `adult.data`, `adult.test` | last column | [UCI Adult #2](https://archive.ics.uci.edu/dataset/2/adult), CC BY 4.0 |
| `dry_bean` | `Dry_Bean_Dataset.xlsx` | `Class` | [UCI Dry Bean #602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset), CC BY 4.0 |
| `compas` | `propublica_data_for_fairml.csv` | `Two_yr_Recidivism` | [fairml processed CSV](https://github.com/adebayoj/fairml/blob/bb04b103ddb442925ca25fc79b271ea1d53bfed1/doc/example_notebooks/propublica_data_for_fairml.csv); third-party data provenance/rights require explicit review before use/publication. Fairml's software MIT license alone does not establish data rights. |
| `car_evaluation` | `car.data` | last column | [UCI Car Evaluation #19](https://archive.ics.uci.edu/dataset/19/car+evaluation), CC BY 4.0 |

Credit Fraud has an explicit allocated-worker acquisition candidate,
`fetch_sources --dataset credit_fraud --official-credit`, using only the official
version-3 API and its pinned HTTPS GCS object path. It checks publisher owner,
version/Ready state, exact declared license, the 150,828,752-byte CSV size, schema
and 284,807 records. Publication is limited to attributed aggregate research
results; no raw or per-row redistribution. Full source acquisition remains
unverified until the lead's allocated CPU job succeeds, and no canonical CSV
SHA is known yet. Default user-prepared copies retain unapproved provenance
and permission semantics. See [acquisition details](SOURCE_ACQUISITION.md).

The acquisition helper requires packaged `dataset_sources.lock.json` and fails
if it is missing or malformed. For sources with a lock entry, it
requires canonical original-file hashes by default. Explicit expected receipts
cannot override those locks. This loader does not download sources or certify
unlocked bytes as canonical merely because their schema/counts match.

Filename, complete column order, nonempty data, and source label vocabulary are
checked. These checks reject schema mismatches; file hashes identify the actual
supplied revision. They do **not** certify that arbitrary supplied bytes are the
published full dataset. Full benchmark acceptance must independently check
approved source hashes and coverage. Never replace originals with synthetic
fixtures or similarly named mirrors while claiming full coverage.

The [pinned AQuA loaders](https://github.com/autonlab/aqua/blob/84d3abd1c6e64b09057de854c4f908e733598457/aqua/data/preset_dataloaders.py)
use stratified `train_test_split(test_size=.15, random_state=1, shuffle=True)`
for the five non-Adult tables. Returned row order matches that split. Credit
Fraud omits `Time` as upstream does. COMPAS uses the processed fairml table,
including `score_factor` as a feature; substituting raw COMPAS is incompatible.
Dry Bean's original column spellings include `AspectRation` and `roundness`.
All other features remain raw. Fit all feature preprocessing on each OOF
training context, then apply it to held-out rows. The loader encodes labels in
sorted source-label order, recorded in `manifest["class_labels"]`.
`classes` contains the encoded integer IDs matching `y_train` and `y_test`.

Adult keeps official file membership. Upstream's `read_csv(header=1, names=...)`
skips the leading comment **and first actual test record**. The default
`adult_test_header="upstream"` reconstructs that behavior; `"official"` keeps
all original test records and is explicitly a different policy. Source IDs
count zero-based data records (excluding the comment), so the first retained
upstream test ID is `adult/adult.test:row:1`. Adult target whitespace and terminal
periods are normalized before label encoding. Feature whitespace remains raw.

IDs are `<dataset>/<filename>:row:<zero-based source record>`, independent of
DataFrame indices and retained through splitting. Original files and test
labels are never modified. Corruption must act only on a copied `y_train`;
keep clean labels and planted indices exclusively in the evaluator.

`grouped_oof_folds(X_train, observed_y_train, n_splits=5, seed=42)` uses
`StratifiedGroupKFold` on groups formed by every raw feature column, excluding
index and labels. Identical feature rows, even with conflicting observed
labels, stay together. It fails if any OOF training context loses a class.
Record returned fold IDs and sklearn version with cached probabilities.
Grouping does not rewrite the upstream outer test split or remove duplicates.

This helper implements source preparation and provenance, not benchmark
success or human adjudication. Data terms must permit the intended local,
hosted, or publication mode separately. The independent audit dataset,
permissions, and blinded reviewers remain a distinct required dependency.
