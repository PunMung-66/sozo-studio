# Sozo Studio

Prepare images, train LoRAs, test them and see the scores for the Sozo project, all on one web page. No commands to remember.

- This file: **how to use it**
- The project plan, phase by phase, and what is left to do: [README_PHASES.md](README_PHASES.md)
- Example data to try things out: [examples/README.md](examples/README.md)

## 1. Install (once, on WSL or Linux)

```bash
sudo apt update && sudo apt install -y git rsync openssh-client
uv --version        # if not found: curl -LsSf https://astral.sh/uv/install.sh | sh, then open a new terminal
git clone https://github.com/PunMung-66/sozo-studio.git
cd sozo-studio
uv sync
```

Files in `/mnt/c` open more slowly than files in your WSL home. If it feels too slow, move the folder (without `.venv`) to `~/sozo-studio` and run `uv sync` again.
If uv is installed on Windows, you still need to install it in WSL. They are separate systems.

## 2. Open it

```bash
uv run sozo studio --example     # try the example data first
uv run sozo studio               # your real data
```

Open <http://localhost:7860> in Windows. Press Ctrl+C to stop.

## 3. Set up the training server (once per server)

1. Copy [`configs/servers.yaml`](configs/servers.yaml) to `workspace/servers.yaml` and put the IP and user there (`workspace/` is never sent to GitHub)
2. WSL needs an SSH key that can log in to that server. If the key is on the Windows side, copy it over:

   ```bash
   mkdir -p ~/.ssh && cp "/mnt/c/Users/<your user name>/.ssh/id_rsa" ~/.ssh/ && chmod 600 ~/.ssh/id_rsa
   ```
3. Install and check

   ```bash
   uv run sozo server setup     # installs OneTrainer on the training server, no sudo needed
   uv run sozo server check     # shows GPU, VRAM and free space
   ```

**To change servers:** if only the IP changed, edit `host`. For a new server, add an entry to `workspace/servers.yaml` and run `uv run sozo server use <name>`.

## 4. Set up Qwen (on the computer that runs Sozo Studio)

Qwen drafts captions and scores test images. Install [Ollama](https://ollama.com/download/linux), then run

```bash
ollama pull qwen2.5vl:7b
```

If Ollama runs on another computer, change `qwen.host` in [`configs/studio.yaml`](configs/studio.yaml).

## 5. The steps in each round

| Step | Page | What to do |
|---|---|---|
| 1 | Dataset › Clean dataset images | Look at the size check, drop images in, choose the part to keep, drag a box around the furniture (erase what is wrong), let Qwen draft a caption, fix it, then approve. Every image is saved as 1:1 at 1024 × 1024. |
| 2 | Dataset › Folders | Make folders and move images into them. Tick **This folder is for test images** for test and holdout photos. |
| 3 | Dataset › Test images | Make a test set for each style, pick images from the test folders, and check the questions |
| 4 | Dataset › Versions | Make a version, choose its folders, leave out images you do not want, and mark it **Ready to train** |
| 5 | Train › Test a finished run | Test plain SDXL. Once per style. |
| 6 | Train › Train | Choose a config, a version and a test set, then start. It trains, tests, scores and makes the report by itself. |
| 7 | Report | See the scores of every job. Download the adapter, the HTML report (to judge the pictures by eye) or the CSV. |
| 8 | Playground | Try your own images and compare adapters. Type the **Seeds** you want: 1 picture per seed for each adapter. The same seed gives the same starting noise, so adapters are easy to compare. |
| End | Train › Test a finished run | Run the holdout set once, on the best run, to check for overfitting |

The home page always tells you what to do next.

**Can I close it while it trains?** You can close the browser. If you stop the program too, the job on the training server keeps running, and Studio picks it up when you open it again. The next jobs in the queue wait until then.

## Folders, versions and test sets

- An image is in one folder, or in none. New images have no folder until you choose one.
- Every image has an ID, such as `0012`. To see at a glance what an image is for, choose **Letters in front of the ID** when you add images: `T` gives `T0001`, `T0002` and so on. Leave it empty and the numbers run by themselves.
- To change an ID later, click one image on the Folders tab. Its details open on the right. Type the new ID, or only `T` for the next free number, and save. Test sets and versions follow. Reports you already have keep the old ID, and new scores can still be compared with them.
- The letters are only a label. The folder still decides if an image is for training or for testing.
- When you delete an image, the next new image gets its number. Studio skips the number if a version, a training or a test still uses it, so one ID never means two photos there.
- A photo in a test folder cannot be in any other folder, and versions never use it. So the model is never tested on a photo it was trained on.
- Pick test photos **before** the first training. A photo that a run has trained on cannot become a test image.
- You can edit a version until a run uses it. Then it is locked, but you can still copy it, change its status and note, or delete it.
- Deleting a version never deletes original photos. **Delete images** in Folders does delete them, and you cannot undo that.
- **Delete the job** on the Train page only takes it out of the list, with its log. Cancel a running job first.
- **Delete report** on the Report page deletes the scores and pictures of that test. The adapter and config stay, so you can test it again.
- The caption of a test image is its test prompt. Studio makes yes/no questions from it. You can edit them as a list or as JSON. `depends_on` holds the number of the question that must be yes first.

## Captions

The format is `furniture, color material part, color material part, ...`

```
nightstand, dark wood body, gold metal handles
```

The style name is added to the front during training and testing. You get a warning for words outside the word list, but you can still use them.

### Word list

One file, `vocab.yaml`, has every color, material, furniture part and style. Edit it on **Dataset › Word list**. Qwen looks at the picture and chooses only from these words when it drafts a caption. The caption check and the test questions use the same words.

- Studio checks the file before it saves, and shows the words Qwen can choose from.
- Captions and test questions you already have do not change. Studio tells you which captions no longer fit the list.
- You cannot remove a style or a piece of furniture that images, versions or config files still use.
- Your edits are saved in `workspace/vocab.yaml`, so updates never overwrite them. The original stays in [`configs/vocab.yaml`](configs/vocab.yaml). After your first edit, new words in a later version of Studio do not appear by themselves.

## Training profiles

One file in `profiles/` is one set of values (the "Config file" on the Train page). You can edit it there, save it, or save it under a new name. Each run keeps the exact config it used, and the report shows it. Change one value at a time, so you know what made it better.

| Value | Meaning |
|---|---|
| `lora.rank` | Size of the adapter. Higher remembers more but overfits more easily. |
| `train.epochs` | How many times to go through all images |
| `train.learning_rate` | How fast it learns. Too high makes broken images. |
| `train.save_every_epochs` | Keep adapters along the way, to compare in Playground |
| `mask.outside_weight` | How much the area outside the box counts |
| `advanced` | Any other OneTrainer setting |

**Start from:** a run can train an old adapter further. The new run has its own adapter, and the old one does not change. The rank and alpha come from the old adapter.

## How the score works

| Score | What it says | Better |
|---|---|---|
| Prompt match | Share of Qwen's yes/no questions answered with yes. The main score. | Higher |
| SSIM | How much the room outside the box looks the same as the original | Higher |
| LPIPS | How different the room outside the box looks to a person | Lower |

Qwen answers yes/no questions about each image, for example "Are the nightstand handles gold?". The score is the share of yes answers. If the main question is no (for example, there is no nightstand in the image), all its follow-up questions count as no.

- A full test makes 1 picture per seed for each test image (3 seeds: 42, 123, 2024). A quick test uses only the first seed. You can change the seeds on the Train page.
- Only compare jobs with the same **test code** on the Report page. The code changes if you change the test images, questions, seeds, picture settings or Qwen settings.
- SSIM and LPIPS are almost perfect when `keep_room` is on in `configs/studio.yaml`, because the original photo is put back outside the box. Then they only show that nothing went wrong there.
- Scores do not see everything, so look at the pictures in the HTML report too.

## Where files are

```
configs/            all settings: servers, studio, vocab, profiles
examples/           example data (original)
workspace/          your real data. Not in git, so back it up yourself.
├── data/raw        original photos
├── data/versions   each dataset version
├── tests/          each test set
├── vocab.yaml      your word list, after your first edit
└── runs/003-name/  adapter, profile used, scores, pictures
workspace-example/  a copy of the example you have played with. Safe to delete.
```

Back up real data: `rsync -a workspace/ <backup place>/`

## Run it on a shared server for the team

Sozo Studio runs as a systemd service and updates itself from version tags on GitHub. **You do not need a cron job**, because a systemd timer does the same thing. Each check is only a `git fetch` every 5 minutes, so it puts almost no load on the server.

The page has **no password**. Anyone who can reach that IP can run jobs, so only use an IP on a private network such as Tailscale.

### Install (once, on Rocky Linux, as root)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download/linux), then run `ollama pull qwen2.5vl:7b`
2. Get the project and install it

   ```bash
   git clone https://github.com/PunMung-66/sozo-studio.git /opt/sozo-studio
   bash /opt/sozo-studio/deploy/install.sh <this server's Tailscale IP>
   ```
3. Put the training server's IP and user in `/var/lib/sozo/servers.yaml`
4. Give this server an SSH key that can log in to the training server, then check with `cd /opt/sozo-studio && uv run --no-sync sozo server check`
5. If the server uses firewalld, open port 7860 for the Tailscale network only

   ```bash
   firewall-cmd --permanent --add-rich-rule='rule family=ipv4 source address=100.64.0.0/10 port port=7860 protocol=tcp accept'
   firewall-cmd --reload
   ```
6. Back up to Google Drive: run `rclone config` and make a remote named `gdrive`. After that, a backup runs every night at 2 AM.
7. Open `http://<IP>:7860`

### Release a new version

A normal push does not change the server. You need a tag like `v1.2.3`.

```bash
git push
git tag v0.2.0
git push origin v0.2.0
```

Every 5 minutes the server does this ([`deploy/update.sh`](deploy/update.sh)):

1. Find the highest version tag. If it is already in use, stop.
2. Wait for CI to pass on that tag. If CI fails, it does not update.
3. If there are jobs in the queue, wait for them to finish.
4. Get the tag, run `uv sync` and restart Sozo Studio.
5. If it does not open within about 1 minute, go back to the old version.

To go back to a version or stay on it, put `SOZO_VERSION=v0.1.0` in `/opt/sozo-studio/.env`. Delete that line to use the newest again.

Real data, profiles and `servers.yaml` are in `/var/lib/sozo`. Updates never overwrite them. Do not edit files in `/opt/sozo-studio` by hand, or updates will stop.

Anyone who can push a tag to this repo can run code on the server, so only give access to people on the team.

### Check on it

| Question | Command |
|---|---|
| Is Studio running? | `systemctl status sozo-studio` |
| Which version is it? | `git -C /opt/sozo-studio describe --tags` |
| How did the last update go? | `journalctl -u sozo-update -n 20` |
| Update now | `systemctl start sozo-update` |
| Back up now | `systemctl start sozo-backup` |

Discord messages: put a webhook in `.env` (see `.env.example`).

## Commands (you do not need these)

| Command | What it does |
|---|---|
| `uv run sozo studio` | Open the web page |
| `uv run sozo train <profile> [--data v001] [--from <run>] [--quick]` | Train, then test |
| `uv run sozo baseline <style>` | Test plain SDXL |
| `uv run sozo test <run> [--test-set <name>]` | Test a run again, or with another test set |
| `uv run sozo runs` | List all runs |
| `uv run sozo server list / check / setup / use` | Manage training servers |

`train`, `baseline` and `test` also take `--test-set` and `--seeds 42,123,2024`. Add `--example` at the end to use the example data.

## When something goes wrong

| Problem | Fix |
|---|---|
| Cannot connect to the training server | Try `ssh` to it from WSL first. If that fails, check the key, the VPN or the university network. |
| CUDA out of memory | Lower `batch_size` to 1 or use `optimizer: ADAMW_8BIT`, and check if someone else is using the GPU |
| Cannot reach Ollama | Run `ollama serve` |
| "SSIM and LPIPS could not be measured" | Run `uv run sozo server setup` again. It installs the parts that are missing. |
| A job failed | On the Train page, choose the job to see its log. Fix the problem, then click **Run again**. Finished images are kept. |
| Port 7860 is in use | Add `--port 7861` |
