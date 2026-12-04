# Physical AI · Selective apple picking

**A robotics hackathon project about learning from demonstration.**  
Benelux Robotics Hackathon · imec and Wageningen University & Research

> **Problem.** Teach a suction-equipped robot arm to pick apples from an artificial tree while leaving pears and oranges in place.
>
> **Approach.** Collect demonstrations on the event robot, check what the recorded actions actually represent, and train an Action Chunking Transformer (ACT) policy with LeRobot. The repository contains the collection plan, a dataset inspector, a training wrapper, and a report from a practice dataset.

[Practice results](#what-the-practice-data-showed) · [Event setup](Physical%20AI%20hackathon/Docs/event_setup.md) · [Inspect a dataset](#inspect-a-dataset) · [Repository guide](#repository-guide)

## What the practice data showed

The inspection report covers **50 pick-and-place episodes** and **11,939 frames** at **30 fps** from `lerobot/svla_so101_pickplace`. For all six recorded action channels, commands matched measured positions best **four frames later**, about **133 ms**. That is consistent with commanded targets leading the robot state. The practice task moved a Lego brick into a box and provides a check of the inspection workflow. Apple-picking performance has yet to be measured in the repository. [Full inspection report](Physical%20AI%20hackathon/Reports/svla_so101_pickplace/report.md)

![Six traces from a practice pick-and-place episode. Dashed orange lines are commands and solid blue lines are observed joint and gripper positions.](Physical%20AI%20hackathon/Reports/svla_so101_pickplace/episode_000.png)

*Recorded commands and observed positions for one practice episode. Comparing the traces helps check whether the action labels represent what the operator intended the robot to do next.*

## From demonstrations to a policy

```mermaid
flowchart LR
    A["Record demonstrations"] --> B["Inspect episodes and action timing"]
    B --> C["Train an ACT policy"]
    C --> D["Evaluate on the MechArm"]
    D -.-> A
    classDef tooling fill:#e1f4ef,stroke:#278576,color:#153c34
    classDef planned fill:#f8edda,stroke:#af7627,color:#4d3619
    class B,C tooling
    class A,D planned
```

The event setup pairs a six-joint **MechArm 270 M5** with a suction pump and one fixed **OAK-D Lite** camera. Each recorded step contains a camera observation plus seven state and action values, one per joint and one for the pump. The public practice dataset uses a different arm and a different camera setup. [Event setup](Physical%20AI%20hackathon/Docs/event_setup.md)

The pilot plan compares keyboard commands with hand-guided demonstrations. Keyboard recording stores the commanded target. Hand guiding records the measured position as both state and action in the same frame. The plan proposes testing whether future states can supply meaningful action targets for the hand-guided data. [Demonstration plan](Physical%20AI%20hackathon/Docs/demonstration_plan.md)

## Inspect a dataset

The Python inspector accepts a local LeRobot dataset directory containing `meta/info.json` and episode Parquet files under `data/`. It requires NumPy, pandas, a Parquet engine such as PyArrow, Matplotlib, and `huggingface_hub`. From the repository root, point it at a previously downloaded dataset and an output directory:

```bash
python "Physical AI hackathon/Scripts/inspect_dataset.py" /path/to/lerobot-dataset \
  --out /path/to/inspection-output
```

The script generates a Markdown report, episode-length and action-versus-state plots, and checks for issues such as timestamp gaps or missing numeric values. It also accepts a Hugging Face dataset ID. Set `--cache` to a writable download location when running outside the documented SageMaker environment. [Inspector source](Physical%20AI%20hackathon/Scripts/inspect_dataset.py)

The training wrapper targets a SageMaker GPU environment with the organiser-compatible LeRobot 0.6.0 setup. The project worklog records an environment smoke test that saved a checkpoint after 20 ACT steps. The organiser-provided MechArm adapter is needed for hardware evaluation. [Training setup](Physical%20AI%20hackathon/Scripts/README.md#training) · [Recorded checks](Physical%20AI%20hackathon/worklog.md#state)

## Repository guide

| Area | Contents |
| --- | --- |
| [Challenge documentation](Physical%20AI%20hackathon/Docs/) | Participant briefing, event setup, organiser PDFs, and pilot collection guide |
| [Data inspection](Physical%20AI%20hackathon/Reports/) | Practice dataset findings and plots |
| [Scripts](Physical%20AI%20hackathon/Scripts/) | Dataset inspection, GPU training, and storage checks |
| [Project workspace](Physical%20AI%20hackathon/README.md) | Detailed repository structure and workflow |

## Continuing work

Inspect the keyboard and hand-guided apple-picking pilot recordings, compare their action labels, and measure selective picking success on layouts held out from demonstration collection. [Pilot recording guide](Physical%20AI%20hackathon/Docs/pilot_recording_guide.md)
