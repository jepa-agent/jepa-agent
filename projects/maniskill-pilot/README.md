# ManiSkill data pilot

This project collects training data for world models on four ManiSkill3 cube tasks:
PushCube, PullCube, PokeCube and PickCube. The data comes from ManiSkill3's own PPO
policies with action noise and action transforms, recorded from the side camera without
the goal marker, and you can add a wrist camera view by replay. All four tasks share the
7-D `pd_ee_delta_pose` controller, so one model can train on all of them.

## Data

Each task in `configs/tasks/<task>.yaml` has one collection, `officialtf`, under
`<root>/<task>`. Every split is one LeRobot v3.0 dataset.

| Collection | Episodes | Scene seeds |
| --- | --- | --- |
| `officialtf-0` … `officialtf-5` | 672 each, split `train` | 8,000,000 on |
| `officialtf-val` | 360, split `val` | 9,000,000 on |
| `officialtf-<k>-wrist`, `officialtf-val-wrist` | the same episodes from the wrist camera | |

The policy is ManiSkill3's PPO baseline for the task, sampled stochastically. The scene
seed picks each episode's noise mode, which is none, Gaussian, Ornstein-Uhlenbeck, or a
mixture with uniform random actions. On 30% of the steps one transform then changes the
whole action, the gripper included. It is a random scale, per-dimension dropout, a sign
flip, a zero action, or a repeat of the previous action (Hansen & Wang 2026, App. D).

An episode starts from ManiSkill's own reset for its seed and runs 48 actions, so it has
49 frames of 224×224 RGB. Each action runs two controller steps, and the last frame
carries a zero action. Because the goal marker is not rendered, a frame shows only the
robot, the cube and, in PokeCube, the peg. The `episodes.jsonl` file beside each
collection records every episode's seed, noise mode, transforms and physical outcome.

The policies were trained to reach the goal, not to stay there, and the noise pushes
them off course, so few episodes end at the goal:

| Task | Ends in success | Succeeds at some frame |
| --- | --- | --- |
| PushCube | 15% | 79% |
| PullCube | 6% | 80% |
| PokeCube | 3% | 20% |
| PickCube | 1% | 21% |

The rates are over the 4,032 training episodes of each task.

## Using the Hub copy

The side views of all four tasks are in the lab's private Hub dataset
`agentic-learning-ai-lab/jepa-agent-maniskill`, without their wrist views, whose
lossless video is about five times as large. Fetch them, then render the wrist views
from their recorded states with the `render.txt` lines that step 1 below writes:

```bash
python -m jepa_agent.hub fetch maniskill   # into $DATASET_DIR/maniskill, checksums verified
python projects/maniskill-pilot/pilot.py manifests --root "$DATASET_DIR/maniskill" \
  --tasks pushcube pullcube pokecube pickcube --out manifests
```

## Collecting

Collection and rendering need a node with a GPU and Vulkan. On one GPU, a shard of 672
episodes takes 17 to 28 minutes to collect and about 6 minutes to render from the wrist.
With its wrist view it takes about 1.4 GB on disk. The collector downloads each task's
policy from ManiSkill3's Hub dataset on first use, pinned to one commit.

1. Write the job manifests, one command per line:

   ```bash
   python projects/maniskill-pilot/pilot.py manifests --root "$DATASET_DIR/maniskill" \
     --tasks pushcube pullcube pokecube pickcube --out manifests
   ```

2. Run every line of `manifests/collect.txt`, one GPU each. Each line collects one shard
   with `pilot.py collect`. A rerun skips a finished shard and sets aside an interrupted
   one before it starts over.

3. Run every line of `manifests/render.txt`, one GPU each, after the shard it names is
   collected. It renders the wrist view as the sibling collection `<shard>-wrist` and
   first checks that the side view re-renders to the recorded pixels. A line whose
   sibling exists is refused; add `--overwrite` to render it again.

One shard per process is a limit of ManiSkill rather than a choice: one process can build
only about 1,100 scenes before Vulkan refuses another.

## Loading

The loader reads the shards as task-prefixed splits of one root. Pass `views` to stack
the wrist view after the side view on the channel axis:

```python
from jepa_agent.data.envs.maniskill import load_maniskill_slice_train_val
from jepa_agent.data.transforms import default_transform

windows, datasets = load_maniskill_slice_train_val(
    default_transform(224),
    "maniskill_pushcube",
    "/path/to/maniskill",
    train_splits=[f"pushcube/officialtf-{k}/train" for k in range(6)],
    val_splits=["pushcube/officialtf-val/val"],
    views=["side", "wrist"],
    num_hist=3,
    num_pred=1,
)
obs, actions, states, *_ = windows["train"][0]  # obs["visual"]: (4, 6, 224, 224)
```

In a training config these are the `dataset` keys, with `+dataset.views=[side,wrist]`
added on the command line.

## Limits

- The collections hold no test episodes. The baseline policies hold PullCube and
  PokeCube at the goal too rarely to fill a test set of successful episodes, so test
  sets are defined with the evaluation.
- The baseline policies were trained with one action per controller step, and the
  collectors run them at two.
