# Running the logger 24/7 on an Ubuntu 24.04 server

These steps start on a Windows PC and end with the logger running as a service on a cloud
server, with a health check that warns you on Discord. Do them in order.

Two placeholders appear below. Replace them with your own values every time:

| Placeholder | What it is | Example |
|---|---|---|
| `<SERVER_USER>` | the login user your cloud provider gives you | `ubuntu` (AWS, Oracle), `root` (DigitalOcean) |
| `<SERVER_IP>` | the server's public IP address | `203.0.113.25` |

Commands in **PowerShell** boxes run on Windows. Commands in **bash** boxes run on the server
(after step 1 connects you to it).

---

## 1. Create an SSH key on Windows and connect

Open PowerShell and create a key. Press Enter to accept the default file location. A
passphrase is optional but recommended.

```powershell
ssh-keygen -t ed25519 -C "transit-logger-laptop"
```

Print the **public** key (the `.pub` file; never share the file without `.pub`):

```powershell
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

Paste that line into your cloud provider's "SSH keys" field when you create the Ubuntu 24.04
server. Then connect. Type `yes` the first time it asks about the host fingerprint.

```powershell
ssh <SERVER_USER>@<SERVER_IP>
```

Everything from step 2 to step 9 runs inside this SSH session.

## 2. Install Python, venv and git

Ubuntu 24.04 ships Python 3.12, which meets the 3.11+ requirement. `libgomp1` is needed by
LightGBM; `curl` and `tzdata` are used by the health check.

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-venv python3-pip git curl tzdata libgomp1
python3 --version
```

The last line must print `Python 3.11` or newer.

## 3. Clone the private repo with a read-only deploy key

A deploy key lets this one server read this one repository and nothing else. Create it **on
the server**:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/transit_deploy -N "" -C "transit-logger-server"
cat ~/.ssh/transit_deploy.pub
```

Copy the printed line, then on GitHub:

1. Open the repo, then **Settings > Deploy keys > Add deploy key**.
2. Title: `transit-logger-server`. Key: paste the line.
3. Leave **Allow write access unchecked** (read-only). Click **Add key**.

Tell SSH to use that key for GitHub, then test it:

```bash
cat >> ~/.ssh/config <<'EOF'
Host github.com
  HostName github.com
  User git
  IdentityFile ~/.ssh/transit_deploy
  IdentitiesOnly yes
EOF
chmod 600 ~/.ssh/config
ssh -T git@github.com
```

The first time, check that the fingerprint shown is
`SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU` (GitHub's ED25519 key; also listed in
GitHub's docs under "GitHub's SSH key fingerprints"), then type `yes`. Success looks like
`Hi manavmann/Delay-Aware-Transit-Planner! You've successfully authenticated...`.

Clone into your home folder:

```bash
cd ~
git clone git@github.com:manavmann/Delay-Aware-Transit-Planner.git
cd ~/Delay-Aware-Transit-Planner
```

If the logger code is not merged into `main` yet, switch to the branch that has it, for
example `git checkout manav/scaffold`.

## 4. Create `.env` (the API key) on the server

```bash
cd ~/Delay-Aware-Transit-Planner
nano .env
```

Type these lines, using your real key. The second line is optional (see step 8):

```
TRANSLINK_API_KEY=your_key_here
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
```

Save with `Ctrl+O`, Enter, then exit with `Ctrl+X`. Make it readable only by you:

```bash
chmod 600 .env
ls -l .env
```

`ls` should show `-rw-------`. `.env` is in `.gitignore`. **Never commit it, paste it into
chat, or copy it anywhere else.**

## 5. Create the venv and install the code

```bash
cd ~/Delay-Aware-Transit-Planner
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

## 6. Run the tests and a dry run, then delete the dry-run output

```bash
cd ~/Delay-Aware-Transit-Planner
.venv/bin/python -m pytest -q
.venv/bin/python -m transit.logger.poll --dry-run --max-ticks 3 --interval 2
```

The dry run makes no network calls, but it writes fake files to `data/raw/` and adds fake
requests to the counter in `logs/`. Delete both so they don't pollute real data or the daily
request count:

```bash
rm -rf data/raw logs
ls data
```

`ls data` should now show only `README.md` and `sample`.

## 7. Install and start the systemd service

This fills in the placeholders in `deploy/transit-logger.service` with your user and repo path,
and installs it:

```bash
cd ~/Delay-Aware-Transit-Planner
sed -e "s|__SERVER_USER__|$USER|g" -e "s|__REPO_DIR__|$HOME/Delay-Aware-Transit-Planner|g" \
  deploy/transit-logger.service | sudo tee /etc/systemd/system/transit-logger.service > /dev/null
grep -c "__" /etc/systemd/system/transit-logger.service
```

The `grep` line must print `0` (no placeholders left). Then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now transit-logger
systemctl status transit-logger
```

`status` should say `active (running)`. Press `q` to leave it. Watch the live log:

```bash
journalctl -u transit-logger -f
```

Within a few minutes (outside 01:00-04:59 Vancouver time) you should see lines like
`trip_updates OK trip_updates_183000.pb.gz rows=412 unknown_trips=0 requests_today=2/1000`,
then one pair every 150 seconds. Press `Ctrl+C` to stop *watching*; the service keeps running.

- `ERR HTTP 403 (key rejected, not retried)` means TransLink rejected the key. After 3 such
  ticks the logger logs `AUTH_FAIL` and pauses for an hour. Fix `.env`, then
  `sudo systemctl restart transit-logger`.
- `BLACKOUT sleeping ...` is normal between 01:00 and 04:59 Vancouver time.

Once the first OK lines appear, the static GTFS has been downloaded. Confirm all target routes
map to a route_id:

```bash
.venv/bin/python scripts/check_routes.py
```

## 8. Add the health-check cron job

`deploy/health_check.sh` warns if `logs/logger.log` has no OK line in the last 6 minutes
during 05:00-01:00 Vancouver time (it stays quiet for the first 10 minutes after 05:00 while
the logger wakes up). If `DISCORD_WEBHOOK_URL` is set in `.env`, the warning is also posted to
Discord. To create a webhook: in your Discord server, **Server Settings > Integrations >
Webhooks > New Webhook > Copy Webhook URL**, and put it in `.env` (step 4).

Add the job (runs every 10 minutes and appends any warnings to `logs/health_check.log`):

```bash
(crontab -l 2>/dev/null; echo "*/10 * * * * /bin/bash $HOME/Delay-Aware-Transit-Planner/deploy/health_check.sh >> $HOME/Delay-Aware-Transit-Planner/logs/health_check.log 2>&1") | crontab -
crontab -l
```

Run it once by hand. Exit code `0` means healthy (or outside service hours), `1` means it
printed a warning:

```bash
bash ~/Delay-Aware-Transit-Planner/deploy/health_check.sh; echo "exit code $?"
```

Optional: send a test message to check the webhook works:

```bash
cd ~/Delay-Aware-Transit-Planner
curl -H "Content-Type: application/json" -d '{"content": "test from transit server"}' \
  "$(grep '^DISCORD_WEBHOOK_URL=' .env | cut -d= -f2-)"
```

## 9. Time zone: leave the server on UTC

The code uses `America/Vancouver` internally for the blackout, the daily request counter and
the static GTFS check, and stores every timestamp in UTC. So the server's own clock can stay
on UTC (the cloud default; `timedatectl` shows it). Log lines end in `Z` because they are UTC.
Keep `tzdata` up to date with normal `sudo apt upgrade` runs.

## 10. Stop the Windows logger

> [!WARNING]
> **As soon as the server shows OK lines, stop the logger on your Windows PC** (press `Ctrl+C`
> in its window).
>
> **Never run two loggers with the same key.** Each logger counts only its own requests. Two
> loggers make about 2 × 960 = **~1,920 requests/day**, over TransLink's **1,000/day cap**,
> and neither one knows the other exists.

## 11. Copy the data to Windows every week

`scripts/pull_data.ps1` copies only the date folders you don't have yet. It lists the server's
`data/raw`, `data/parsed` and `data/static` date folders over ssh, compares them with your local
copy, and `scp`s only the missing ones. Today's folder (UTC date) is skipped because the logger
is still writing it; it is picked up next time.

The first time, open `scripts\pull_data.ps1` in your Windows copy of the repo and set
`$SERVER` at the top to `<SERVER_USER>@<SERVER_IP>` with your real values. `$REPO_DIR` is
already right if you cloned into your home folder in step 3. Then, every week, run this in
**PowerShell on Windows** from the repo folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\pull_data.ps1
```

(`-ExecutionPolicy Bypass` applies only to this one run; Windows blocks .ps1 files by default.)

The copies go to `transit-server-data\raw`, `\parsed` and `\static` in your user folder, kept
separate from the repo's `data/raw` (which is for the simulated archive backfill). If a copy is
interrupted, just run the script again: unfinished folders end in `.partial` and are redone.

The logs are small, so copy them whole when you need them (for example for the report):

```powershell
scp -r "<SERVER_USER>@<SERVER_IP>:Delay-Aware-Transit-Planner/logs" "$env:USERPROFILE\transit-server-data\"
```

Use `df -h` on the server now and then to check its free disk space. Upload the copies to the
team Google Drive; data never goes in git.

## 12. Update the code later

On the server:

```bash
cd ~/Delay-Aware-Transit-Planner
git pull
.venv/bin/pip install -r requirements.txt
sudo systemctl restart transit-logger
journalctl -u transit-logger -n 20
```

The `pip install` line only matters if `requirements.txt` changed, but it is safe to run
every time. If `deploy/transit-logger.service` itself changed, repeat the `sed ... | sudo tee`
command from step 7 and run `sudo systemctl daemon-reload` before the restart.

## When the logger pauses by itself

Two situations make the logger pause instead of exiting. Both are logged, posted to Discord if
`DISCORD_WEBHOOK_URL` is set, and the health check also warns while they last (no OK lines):

- `AUTH_FAIL`: every feed got HTTP 401/403 (key rejected) for 3 ticks in a row. A rejected
  request is never retried and counts once. The logger sleeps 60 minutes, then tries again.
  Fix the key in `.env`, then `sudo systemctl restart transit-logger` to resume at once.
- `BUDGET_STOP`: the day's safety cap (990 requests) is reached. The logger sleeps until 00:05
  Vancouver time, when the count has reset, and continues on its own. Nothing to do.

## If the service keeps stopping

The service restarts 30 seconds after any crash, but gives up after 5 failed starts in 10
minutes, so a broken setup cannot loop forever. A restart only downloads the static GTFS
(about 16 MB) if today's version is not saved yet. The health check will warn you. Find the
cause, then start it again:

```bash
journalctl -u transit-logger -n 50
sudo systemctl reset-failed transit-logger
sudo systemctl start transit-logger
```

A common cause is a missing `TRANSLINK_API_KEY` in `.env`.
