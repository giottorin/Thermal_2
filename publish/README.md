# Publishing checklist

Run `python publish/prepare_release.py` first — it stages everything under
`publish/build/`. Uploads are manual (your accounts).

## GitHub

```bash
git init && git add -A && git commit -m "thermal2: research release"
gh repo create thermal2 --public --source=. --push
```
Then on zenodo.org: Settings → GitHub → toggle this repo ON, and cut a
release (`git tag v1.0 && git push --tags`) — Zenodo mints a DOI for the
code automatically.

## Zenodo (dataset + report)

1. zenodo.org → New upload → upload `build/zenodo/thermal2_dataset_v2s.zip`
   + `build/zenodo/thermal2_results.zip` + `report/draft_report.pdf` (export md→pdf)
2. Metadata: title "Thermal-Imager Household Objects: session-aware dataset
   and benchmark", license CC-BY-4.0, keywords: thermal imaging, computer
   vision, object recognition, dataset
3. Publish → copy the DOI into README.md and `report/draft_report.md`

## Kaggle

```bash
kaggle datasets create -p publish/build/kaggle --dir-mode zip
```
(or New Dataset in the web UI, drag the `kaggle/` folder). Put the Kaggle
URL into README next to the DOI.

## After DOIs exist

- README.md: replace "DOI TBD/pending" with real DOI + badge
- report/draft_report.md: add a "Data availability" section with DOIs
