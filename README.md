# Sozo Studio

เตรียมภาพ เทรน LoRA เทส และดูคะแนนของโปรเจกต์ Sozo ในหน้าเว็บเดียว ไม่ต้องจำคำสั่ง

- ไฟล์นี้: **วิธีใช้งาน**
- แผนการทำโปรเจกต์ทีละเฟส และสิ่งที่ยังเหลือ: [README_PHASES.md](README_PHASES.md)
- ข้อมูลตัวอย่างไว้ลองเล่น: [examples/README.md](examples/README.md)

## 1. ติดตั้ง (ทำครั้งเดียว บน WSL หรือ Linux)

```bash
sudo apt update && sudo apt install -y git rsync openssh-client
uv --version        # ถ้าไม่เจอคำสั่ง: curl -LsSf https://astral.sh/uv/install.sh | sh แล้วเปิด terminal ใหม่
git clone https://github.com/PunMung-66/sozo-studio.git
cd sozo-studio
uv sync
```

ไฟล์ใน `/mnt/c` เปิดช้ากว่าใน home ของ WSL ถ้ารู้สึกช้าเกินไป ย้ายทั้งโฟลเดอร์ (ยกเว้น `.venv`) ไป `~/sozo-studio` แล้วสั่ง `uv sync` ใหม่ได้เลย
ถ้าลง uv ไว้ฝั่ง Windows ต้องลงใน WSL อีกครั้ง เพราะแยกกันคนละระบบ

## 2. เปิดใช้

```bash
uv run sozo studio --example     # ลองกับข้อมูลตัวอย่างก่อน
uv run sozo studio               # ข้อมูลจริง
```

เปิด <http://localhost:7860> ใน Windows ได้เลย ปิดด้วย Ctrl+C

## 3. ตั้งเครื่องเทรน (ทำครั้งเดียวต่อเครื่อง)

1. คัดลอก [`configs/servers.yaml`](configs/servers.yaml) ไปที่ `workspace/servers.yaml` แล้วใส่ IP และ user ที่นั่น (`workspace/` ไม่ขึ้น GitHub)
2. ให้ WSL มี SSH key ที่เข้าเครื่องนั้นได้ ถ้า key อยู่ฝั่ง Windows ให้คัดลอกมา

   ```bash
   mkdir -p ~/.ssh && cp "/mnt/c/Users/<ชื่อผู้ใช้>/.ssh/id_rsa" ~/.ssh/ && chmod 600 ~/.ssh/id_rsa
   ```
3. ติดตั้งและตรวจ

   ```bash
   uv run sozo server setup     # ลง OneTrainer บนเครื่องเทรน ไม่ใช้ sudo
   uv run sozo server check     # ดู GPU, VRAM, พื้นที่ว่าง
   ```

**เปลี่ยนเครื่อง:** IP เปลี่ยนให้แก้ `host` ส่วนย้ายไปเครื่องใหม่ให้เพิ่มรายการใน `servers.yaml` แล้วสั่ง `uv run sozo server use <ชื่อ>`

## 4. ตั้ง Qwen (เครื่องที่เปิด Sozo Studio)

ใช้ร่าง caption และให้คะแนนภาพเทส ลง [Ollama](https://ollama.com/download/linux) แล้วสั่ง

```bash
ollama pull qwen2.5vl:7b
```

ถ้า Ollama อยู่เครื่องอื่น แก้ `qwen.host` ใน [`configs/studio.yaml`](configs/studio.yaml)

## 5. ใช้งานแต่ละรอบ

| ขั้น | หน้า | ทำอะไร |
|---|---|---|
| 1 | Dataset › ภาพเทรน | ลากภาพมาวาง (ครอป 1:1 เป็น 1024 ให้เอง) คลิก 2 มุมวาดกรอบ ให้ Qwen ร่าง caption แก้ แล้วกดยืนยัน |
| 2 | Dataset › ภาพเทส | ใส่ภาพห้อง 12 ห้องและวาดกรอบ ทำครั้งเดียว |
| 3 | Dataset › เวอร์ชัน | บันทึกเป็น v001, v002, ... |
| 4 | Train › เทส baseline | เทส SDXL เปล่า ทำครั้งเดียวต่อสไตล์ |
| 5 | Train › เทรน | เลือกโปรไฟล์กับเวอร์ชัน แล้วกดเริ่ม ระบบเทรน เทส ให้คะแนน และออกรีพอร์ตต่อกันเอง |
| 6 | Report | ดูว่ารอบไหนดีสุดและอ่อนตรงไหน แล้วกลับไปเก็บภาพเรื่องนั้นในขั้น 1 |
| 7 | Playground | ลองภาพของตัวเอง เทียบหลาย adapter |
| จบ | Report › เทส holdout | ครั้งเดียว กับรอบที่ดีที่สุด เพื่อเช็ก overfit |

หน้าแรกบอกเสมอว่าควรทำอะไรต่อ

**ปิดระหว่างเทรนได้ไหม** ปิดเบราว์เซอร์ได้ ถ้าปิดตัวโปรแกรมด้วย งานที่กำลังรันบนเครื่องเทรนยังเดินต่อ เปิดใหม่แล้วระบบตามผลให้ แต่งานถัดไปในคิวจะรอจนกว่าจะเปิด

## caption

รูปแบบคือ `เฟอร์นิเจอร์, สี วัสดุ ส่วน, สี วัสดุ ส่วน, ...`

```
nightstand, dark wood body, gold metal handles
```

ชื่อสไตล์เติมหน้าให้เองตอนเทรน คำที่ใช้ได้อยู่ใน [`configs/vocab.yaml`](configs/vocab.yaml) ถ้าใช้คำนอกคลัง ระบบจะเตือนแต่ไม่ห้าม

## โปรไฟล์เทรน

1 ไฟล์ใน `configs/profiles/` คือ 1 ชุดค่า แก้ในหน้า Train แล้วบันทึกเป็นชื่อใหม่ได้ แก้ทีละค่าจะได้รู้ว่าอะไรทำให้ดีขึ้น

| ค่า | ความหมาย |
|---|---|
| `lora.rank` | ขนาดของ adapter มากขึ้นจำได้มากขึ้น แต่ overfit ง่ายขึ้น |
| `train.epochs` | วนครบทุกภาพกี่รอบ |
| `train.learning_rate` | เรียนเร็วแค่ไหน สูงไปภาพจะเพี้ยน |
| `train.save_every_epochs` | เก็บ adapter ระหว่างทาง ไว้เทียบใน Playground |
| `mask.outside_weight` | ให้ความสำคัญพื้นที่นอกกรอบแค่ไหน |
| `advanced` | ค่าอื่นของ OneTrainer ใส่ได้ตรง ๆ |

## คะแนนคิดอย่างไร

Qwen ตอบคำถาม yes/no ต่อภาพ เช่น "Are the nightstand handles gold?" คะแนนคือสัดส่วนที่ตอบ yes ถ้าคำถามหลักตอบ no (เช่น ไม่มีโต๊ะในภาพ) คำถามย่อยนับเป็น no ทั้งหมด

- 1 สไตล์ใช้ 48 prompt (กลาง 40 + เฉพาะสไตล์ 8) × 3 seed = 144 ภาพ ส่วนเทสเร็วใช้ 48 ภาพ
- เทียบกันได้เฉพาะรอบที่รหัส **ชุดเทส** ในหน้า Report ตรงกัน ถ้าแก้ prompt, ภาพห้อง, จำนวน step หรือรุ่น Qwen รหัสจะเปลี่ยน

## ไฟล์อยู่ไหน

```
configs/            ค่าที่แก้ได้ทั้งหมด: servers, studio, vocab, profiles, eval (prompt เทส)
examples/           ข้อมูลตัวอย่าง (ต้นฉบับ)
workspace/          ข้อมูลจริง ไม่อยู่ใน git ต้องสำรองเอง
├── data/raw        ภาพต้นฉบับ
├── data/versions   dataset แต่ละเวอร์ชัน
└── runs/003-ชื่อ/  adapter, โปรไฟล์ที่ใช้, คะแนน, report.html
workspace-example/  สำเนาตัวอย่างที่เล่นไปแล้ว ลบทิ้งได้
```

สำรองข้อมูลจริง: `rsync -a workspace/ <ที่สำรอง>/`

## เปิดบน server กลางให้ทีมใช้

Sozo Studio รันเป็น systemd service และอัปเดตตัวเองจาก tag บน GitHub **ไม่ต้องตั้ง cron** เพราะ systemd timer ทำหน้าที่เดียวกัน การเช็กแต่ละครั้งเป็นแค่ `git fetch` ทุก 5 นาที จึงแทบไม่กินเครื่อง

หน้าเว็บ**ไม่มีรหัสผ่าน** ใครเข้าถึง IP นั้นได้ก็สั่งงานได้ จึงต้องใช้ IP ในวงส่วนตัว เช่น Tailscale เท่านั้น

### ติดตั้ง (ทำครั้งเดียว บน Rocky Linux ด้วย root)

1. ลง [uv](https://docs.astral.sh/uv/getting-started/installation/) และ [Ollama](https://ollama.com/download/linux) แล้วสั่ง `ollama pull qwen2.5vl:7b`
2. ดึงโปรเจกต์และติดตั้ง

   ```bash
   git clone https://github.com/PunMung-66/sozo-studio.git /opt/sozo-studio
   bash /opt/sozo-studio/deploy/install.sh <IP ของเครื่องนี้ในวง Tailscale>
   ```
3. ใส่ IP และ user ของเครื่องเทรนใน `/var/lib/sozo/servers.yaml`
4. ให้เครื่องนี้มี SSH key ที่เข้าเครื่องเทรนได้ แล้วตรวจด้วย `cd /opt/sozo-studio && uv run --no-sync sozo server check`
5. ถ้าเครื่องเปิด firewalld ให้เปิดพอร์ต 7860 เฉพาะวง Tailscale

   ```bash
   firewall-cmd --permanent --add-rich-rule='rule family=ipv4 source address=100.64.0.0/10 port port=7860 protocol=tcp accept'
   firewall-cmd --reload
   ```
6. สำรองข้อมูลขึ้น Google Drive: สั่ง `rclone config` สร้าง remote ชื่อ `gdrive` แล้วระบบจะสำรองทุกคืนตี 2
7. เปิด `http://<IP>:7860`

### ออกเวอร์ชันใหม่

push ธรรมดาไม่มีผลกับ server ต้องติด tag รูปแบบ `v1.2.3`

```bash
git push
git tag v0.2.0
git push origin v0.2.0
```

ทุก 5 นาที server ทำตามนี้ ([`deploy/update.sh`](deploy/update.sh))

1. ดู tag เลขสูงสุด ถ้าใช้อยู่แล้วก็จบ
2. รอจน CI ของ tag นั้นผ่าน ถ้าไม่ผ่านจะไม่อัปเดต
3. ถ้ามีงานในคิว รอจนเสร็จ
4. ดึง tag, สั่ง `uv sync` และเปิด Sozo Studio ใหม่
5. ถ้าเปิดไม่ขึ้นใน 1 นาที ย้อนกลับเวอร์ชันเดิมเอง

ถอยหรือล็อกเวอร์ชัน: ใส่ `SOZO_VERSION=v0.1.0` ใน `/opt/sozo-studio/.env` ลบบรรทัดนั้นเพื่อกลับไปใช้ล่าสุด

ข้อมูลจริง โปรไฟล์ และ `servers.yaml` อยู่ที่ `/var/lib/sozo` การอัปเดตไม่ทับของเดิม อย่าแก้ไฟล์ใน `/opt/sozo-studio` โดยตรง เพราะระบบจะหยุดอัปเดต

ใครที่ push tag เข้า repo นี้ได้ ก็สั่งให้ server รันโค้ดได้ จึงควรให้สิทธิ์เฉพาะคนในทีม

### ดูสถานะ

| อยากรู้ | คำสั่ง |
|---|---|
| Studio รันอยู่ไหม | `systemctl status sozo-studio` |
| ใช้เวอร์ชันไหน | `git -C /opt/sozo-studio describe --tags` |
| อัปเดตครั้งล่าสุดเป็นอย่างไร | `journalctl -u sozo-update -n 20` |
| อัปเดตเดี๋ยวนี้ | `systemctl start sozo-update` |
| สำรองเดี๋ยวนี้ | `systemctl start sozo-backup` |

แจ้งเตือน Discord: ใส่ webhook ใน `.env` (ดู `.env.example`)

## คำสั่ง (ไม่จำเป็นต้องใช้)

| คำสั่ง | ทำอะไร |
|---|---|
| `uv run sozo studio` | เปิดหน้าเว็บ |
| `uv run sozo train <โปรไฟล์> [--data v001] [--quick]` | เทรนแล้วเทสต่อ |
| `uv run sozo baseline <สไตล์>` | เทส SDXL เปล่า |
| `uv run sozo test <รอบ> [--holdout]` | เทสรอบเดิมอีกครั้ง |
| `uv run sozo runs` | ดูทุกรอบ |
| `uv run sozo server list / check / setup / use` | จัดการเครื่องเทรน |

ใส่ `--example` ต่อท้ายเพื่อใช้ข้อมูลตัวอย่าง

## เมื่อมีปัญหา

| อาการ | วิธีแก้ |
|---|---|
| เข้าเครื่องเทรนไม่ได้ | ลอง `ssh` เข้าเครื่องนั้นจาก WSL ก่อน ถ้าไม่ได้ให้เช็ก key, VPN หรือวงเครือข่ายของมหาวิทยาลัย |
| CUDA out of memory | ลด `batch_size` เป็น 1 หรือใช้ `optimizer: ADAMW_8BIT` และเช็กว่ามีคนอื่นใช้ GPU อยู่ไหม |
| ติดต่อ Ollama ไม่ได้ | สั่ง `ollama serve` |
| งานพัง | หน้า Train เลือกงานเพื่อดู log แก้แล้วกด **ทำใหม่** ภาพที่สร้างไปแล้วไม่ทำซ้ำ |
| port 7860 ไม่ว่าง | เติม `--port 7861` |
