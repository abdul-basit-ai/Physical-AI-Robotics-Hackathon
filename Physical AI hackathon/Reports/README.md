# Reports

Generated inspection reports, one folder per dataset. Each folder holds `report.md` and its plots.

## Contents

| Folder | Dataset | Summary |
|---|---|---|
| `svla_so101_pickplace/` | `lerobot/svla_so101_pickplace` | Practice dataset: 50 pick-and-place episodes, 2 cameras, joint position actions leading state by 133 ms |

## Usage

Generate a new report with `Scripts/inspect_dataset.py`, writing straight into this folder:

```bash
python "Physical AI hackathon/Scripts/inspect_dataset.py" <repo_id_or_folder> \
    --out "Physical AI hackathon/Reports/<dataset_name>"
```

Add a row to the table above for every new report.
