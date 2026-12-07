# Growth log

One entry per stage: what changed, how it was trained, and how it did.

| Stage | Date | Params | Layers | d_model | Growth op | Data | Tokens trained | Final val loss | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-07 | 1.85M | 4 | 128 | (from scratch) | TinyStories | 98.3M | 1.996 | 3000 steps, ~3 min on RTX 4070 (~510k tok/s) |

## Samples

### Stage 1 (1.85M)

`python sample.py --ckpt checkpoints/stage1 -n 3 --seed 42 --max-new-tokens 150`

> Once upon a time, there was a boy named Timmy. Timmy loved to play with his ball. He would bounce it every day, throw the ball in the air. One day, Timmy's mom made him a big pizza with a big mess. Timmy didn't like it because he wanted to play with the ball.
>
> Later that day, Timmy saw his friend Billy walking his ball. Billy asked him if he could play with the ball for a while. Timmy said yes and they played with the ball together. Timmy was happy because he got to play with his favorite toy.

Grammatical, on-topic stories with simple plots; repeats words ("excited and excited") and loses track of who is who over longer passages.
