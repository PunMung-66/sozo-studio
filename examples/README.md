# Example data

Only for trying the system. **This is not real training data**, and it is kept apart from your real `workspace/`.
The rooms are drawn by code in `tools/make_example.py`. They are not photos, so they are free to share.

## What is inside

| Part | Details |
|---|---|
| 5 training items, from 2 room images | Bed, nightstand, lamp and sofa are finished. Item 5 (a lamp) is empty so you can try it yourself. |
| 3 folders | `bedroom` and `lounge` for training, `test photos` for testing |
| Dataset `v001` | The 4 finished items |
| Test set `test demo` | 2 items from 1 room image that is not used in training |
| Profile `demo` | A short run of 5 epochs |

The style is called `demo` because these images are not japandi, industrial or glam.

## Try it

```bash
uv run sozo studio --example
```

1. **Dataset › Clean dataset images**: click image `0005`, then click 2 corners around the lamp on the left
2. Choose the furniture `lamp` and type the caption `lamp, white fabric shade` (or let Qwen draft it if Ollama is set up), then approve it
3. **Versions** tab: click New version, choose both folders, mark it Ready to train and save. You get `v002`.
4. **Train**: choose the config `demo`, then click "Check before training"
5. You can start training once a training server is set up. When it ends, see the result in **Report**.

There are only 4 or 5 items, so the score only shows that the system works, not that the model is good.

## Start over

The first time you open it, the system copies `examples/demo` to `workspace-example/`. Delete the `workspace-example/` folder and open it again to go back to the start.
