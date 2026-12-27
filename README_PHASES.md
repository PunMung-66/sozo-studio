# Project plan, phase by phase

How to use the tool is in [README.md](README.md). This file says what to do first, and when each phase is finished.

```
raw photo → crop to 1024 → furniture box → caption → version → train → test → report
repeat: look at the weak points in the report, then collect more images for them
when the score stops going up: run the holdout test once
```

## Phase 0: The tool (done)

- [x] Dataset, Train, Playground, Report and home pages
- [x] Send jobs to the training server over SSH. Change servers in one file. No Slurm.
- [x] Train with OneTrainer, not our own training code
- [x] Word list and scoring moved over from the old autocheck. SSIM and LPIPS outside the box come from the team's `metrics.py`. CLIP is not used.
- [x] Folders, test folders, versions you can edit, named test sets, and training from an old adapter

**Tested:** the whole path from starting a run to the report, using the real OneTrainer with a tiny SDXL model on CPU, both on one computer and over SSH. Qwen was a fake one.

**Not tested yet:** training on a real GPU, the full SDXL model, scoring with the real Qwen, and the command `sozo server setup`

## Phase 1: Connect the real servers

- [ ] Run `uv run sozo server setup`, then make sure every line of `check` passes. Write down the GPU model and VRAM.
- [x] Choose the shared server, and install Ollama and Qwen (`sozo_server`)
- [ ] Train the example data once on a real GPU (see [examples/README.md](examples/README.md))

**Finished when:** the example run has a report, and you know how long 1 epoch and 1 image take.

## Phase 2: Test set and baseline

- [ ] Add photos of rooms that you will **not** train on. Put them in folders of the type Test images, with a box and an approved caption. The old `datasets/testing` rooms work too.
- [ ] Make one test set and one holdout set per style on Dataset › Test images, with different photos in each
- [ ] Read the questions and fix any that are wrong
- [ ] Check Qwen's answers by eye on at least 30 images. If it is often wrong, the score cannot be used yet.
- [ ] Test plain SDXL for every style. After that, **do not change** the test set or the image settings.

**Finished when:** all 3 styles have a baseline score.

## Phase 3: One full round with the first style

Start with one style (japandi is a good choice). Do not collect images for every style yet.

- [ ] Prepare 20-40 images with beds, lamps, cabinets and nightstands, in folders → `v001`
- [ ] Train with `japandi-base` and compare with the baseline

**Finished when:** you know if the score went up or down, and how many minutes it takes to prepare 1 image.

## Phase 4: Repeat until the score stops going up

- [ ] Look at the tables in the HTML report for weak points, collect more images for them → new version → train again
- [ ] Change one thing at a time: the data **or** the training settings. Write it in "What are you trying in this run?"
- [ ] Watch the "Words outside this style" score too. If it drops a lot below the baseline, the model is stuck on the style and no longer follows the prompt.

**Finished when:** the score has not really gone up for 2-3 runs in a row.

## Phase 5: Holdout

- [ ] Choose the single best run and run the holdout test once
- [ ] Run holdout for the baseline too, and see if it improved about as much as the test set did

If the test set improved a lot but holdout hardly did, the model is probably overfitting. Go back and add more variety to the images.

## Phase 6: The other styles

- [ ] Repeat phases 3-5 with industrial and glam, starting from the best japandi profile

---

## Why we chose this

| Topic | Choice | Reason |
|---|---|---|
| Training | [OneTrainer](https://github.com/Nerogar/OneTrainer) | Supports SDXL Inpainting, can use our own boxes, and runs from a config file. The version is fixed in `setup_target.sh`. |
| Web page | [Gradio](https://www.gradio.app/) | All Python, no separate frontend |
| Dataset versions | JSON files that point to images | Switch at once, no image stored twice, no DVC commands to remember |
| Sending jobs | SSH + rsync | Nothing extra to install, and easy to change servers |

## Code layout

```
src/sozo/
├── config.py    where files are, and reading config
├── vocab.py     word list, caption checks, questions
├── wordlist.py  editing the word list
├── images.py    crop, mask, find duplicates
├── dataset.py   images, folders and versions
├── testsets.py  test sets, their questions, seeds
├── qwen.py      talks to Qwen
├── runs.py      profiles, run records, baseline comparison
├── remote.py    sends jobs to the training server
├── jobs.py      job queue and checks before training
├── scoring.py   scores
├── report.py    HTML report
├── ui/          web pages, 1 file per page, and 1 file per tab of the Dataset page
└── worker/      the part that runs on the training server
```

Run the tests (no GPU needed): `uv run pytest`
