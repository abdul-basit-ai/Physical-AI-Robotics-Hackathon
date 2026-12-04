# Project workflow

Workspace layout and operating instructions for the Physical AI & Robotics Hackathon.

## Challenge

Teach a robotic arm with a suction gripper to pick only the apples from an artificial tree that also holds pears and oranges, by learning from human demonstrations. Full details are in [`Docs/challenge_briefing.md`](challenge_briefing.md), and the confirmed robot, camera and software setup is in [`Docs/event_setup.md`](event_setup.md).

## Structure

```text
Physical-AI-Robotics-Hackathon/
├── README.md
├── AGENTS.md
├── worklog.md
├── Docs/
│   ├── README.md
│   ├── project_workflow.md
│   ├── challenge_briefing.md
│   ├── event_setup.md
│   ├── demonstration_plan.md
│   ├── pilot_recording_guide.md
│   ├── event_cheat_sheet.md
│   ├── Apple_Picking_Hackathon_Challenge_Introduction.pdf
│   └── Attendees_guidelines.pdf
├── Reports/
│   ├── README.md
│   └── svla_so101_pickplace/
├── Scripts/
│   ├── README.md
│   ├── check_storage.sh
│   ├── inspect_dataset.py
│   └── train_policy.sh
└── pick_assist/
    ├── README.md
    ├── approach_assist.py
    └── rollout_pick_assist.py
```

| Path | Purpose |
|---|---|
| `README.md` | Overview of the workspace and its layout |
| `AGENTS.md` | Rules every agent follows: worklog, sync, presentation and coordination |
| `worklog.md` | Single source of truth for goal, owners, open tasks, decisions and state |
| `Docs/` | Challenge briefing, confirmed event setup, demonstration plan, organiser PDFs and the event cheat sheet |
| `Reports/` | Generated dataset inspection reports with plots |
| `Scripts/` | Reusable tools for demonstration data and policies |
| `pick_assist/` | Assisted rollout scripts and offline validation notes |

More subfolders such as `Data/` and `Model/` are added here as the project grows.

## Workflow

1. Read `worklog.md` before starting any work.
2. Follow `AGENTS.md`.
3. Sync working-store changes to the S3 workspace.
4. Push to GitHub only on request.

## Locations

| Where | Link |
|---|---|
| S3 | `s3://sagemaker-us-west-2-905180523122/Physical AI hackathon/` |
| GitHub | [abdul-basit-ai/Physical-AI-Robotics-Hackathon](https://github.com/abdul-basit-ai/Physical-AI-Robotics-Hackathon) |
