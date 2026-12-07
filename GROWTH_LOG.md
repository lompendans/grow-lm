# Growth log

One entry per stage: what changed, how it was trained, and how it did.

| Stage | Date | Params | Layers | d_model | Growth op | Data | Tokens trained | Final val loss | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-07 | 1.85M | 4 | 128 | (from scratch) | TinyStories | 98.3M | 1.996 | 3000 steps, ~3 min on RTX 4070 (~510k tok/s) |
| 2 | 2026-12-07 | 2.66M | 8 | 128 | depth 4→8 (identity) | TinyStories | 131.1M | 1.820 | 4000 steps, ~6 min (~360k tok/s). Growth output diff: 0. Val loss bumped to 2.08 after growing (fresh optimizer + warmup), passed stage 1 by step 1250 |

## Samples

### Stage 2 (2.66M)

`python sample.py --ckpt checkpoints/stage2 --seed 42 --max-new-tokens 150`

> Once upon a time, there was a little bear named Max. Max loved to eat honey and play in the forest with his friends. One day, Max and his friends were walking in the forest when they saw a big, shiny thing. Max was very happy and thought it was a good friend.
>
> Max and his friends decided to play hide-and-seek. "Ready or not, here we go!" said the other kids. But Max didn't want to wait, he just wanted to have fun. Max knew just what to do, so he ran to his friends and found a big tree with lots of leaves.

Richer vocabulary and scenes (a forest, honey, hide-and-seek with dialogue) and keeps the main character consistent; still drifts logically ("thought it was a good friend").

### Stage 1 (1.85M)

`python sample.py --ckpt checkpoints/stage1 -n 3 --seed 42 --max-new-tokens 150`

> Once upon a time, there was a boy named Timmy. Timmy loved to play with his ball. He would bounce it every day, throw the ball in the air. One day, Timmy's mom made him a big pizza with a big mess. Timmy didn't like it because he wanted to play with the ball.
>
> Later that day, Timmy saw his friend Billy walking his ball. Billy asked him if he could play with the ball for a while. Timmy said yes and they played with the ball together. Timmy was happy because he got to play with his favorite toy.

Grammatical, on-topic stories with simple plots; repeats words ("excited and excited") and loses track of who is who over longer passages.
