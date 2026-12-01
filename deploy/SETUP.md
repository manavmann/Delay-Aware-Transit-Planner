# Running the logger 24/7 on an Ubuntu 24.04 server

`<SERVER_USER>`/`<SERVER_IP>`: your login and IP. PowerShell = Windows, bash = server.

> **Never run two loggers on the same key**: together they exceed the 990/day cap.

## 1. SSH key and connect

```powershell
ssh-keygen -t ed25519 -C "transit-logger-laptop"
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

Paste the `.pub` line into the provider when creating the server, then:

```powershell
ssh <SERVER_USER>@<SERVER_IP>
```

## 2. Packages

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-venv python3-pip git curl tzdata libgomp1
python3 --version
```

Needs 3.11+. 1 GB RAM servers only, add swap:

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

## 3. Deploy key and clone

```bash
ssh-keygen -t ed25519 -f ~/.ssh/transit_deploy -N "" -C "transit-logger-server"
cat ~/.ssh/transit_deploy.pub
```

Add it in GitHub > Settings > Deploy keys, write access off.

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

Fingerprint: `SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU`.

```bash
cd ~
git clone git@github.com:manavmann/Delay-Aware-Transit-Planner.git
cd ~/Delay-Aware-Transit-Planner
```

If needed: `git checkout manav/scaffold`.

## 4. `.env`

```bash
cd ~/Delay-Aware-Transit-Planner
nano .env
```

```
TRANSITLAND_API_KEY=your_key_here
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
```

Webhook optional. Never commit `.env`.

```bash
chmod 600 .env
ls -l .env
```

## 5. venv

```bash
cd ~/Delay-Aware-Transit-Planner
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

## 6. Tests and dry run

```bash
cd ~/Delay-Aware-Transit-Planner
.venv/bin/python -m pytest -q
.venv/bin/python -m transit.logger.poll --dry-run --max-ticks 3 --interval 2
```

Delete the dry-run output:

```bash
rm -rf data/raw logs
ls data
```

## 7. Service

```bash
cd ~/Delay-Aware-Transit-Planner
sed -e "s|__SERVER_USER__|$USER|g" -e "s|__REPO_DIR__|$HOME/Delay-Aware-Transit-Planner|g" \
  deploy/transit-logger.service | sudo tee /etc/systemd/system/transit-logger.service > /dev/null
grep -c "__" /etc/systemd/system/transit-logger.service
```

Must print `0`.

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now transit-logger
systemctl status transit-logger
```

```bash
journalctl -u transit-logger -f
```

Expect `OK ... requests_today=N/990 requests_month=N/48000` every 150 s.
`BLACKOUT sleeping ...` between 01:00 and 04:59 Vancouver time is normal.

```bash
.venv/bin/python scripts/check_routes.py
```

## 8. Health check

```bash
(crontab -l 2>/dev/null; echo "*/10 * * * * /bin/bash $HOME/Delay-Aware-Transit-Planner/deploy/health_check.sh >> $HOME/Delay-Aware-Transit-Planner/logs/health_check.log 2>&1") | crontab -
crontab -l
```

```bash
bash ~/Delay-Aware-Transit-Planner/deploy/health_check.sh; echo "exit code $?"
```

Optional webhook test:

```bash
cd ~/Delay-Aware-Transit-Planner
grep '^DISCORD_WEBHOOK_URL=' .env | cut -d= -f2- | tr -d "\"'\r" | sed 's/.*/url = "&"/' \
  | curl -K - -H "Content-Type: application/json" -d '{"content": "test from transit server"}'
```

## 9. Time zone

Leave the server on UTC.

## 10. Stop the Windows logger

`Ctrl+C` it once the server shows OK lines.

## 11. Weekly copy to Windows

Add `TRANSIT_SERVER=<SERVER_USER>@<SERVER_IP>` to `.env` (not to the script, so the address stays
out of git), then:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\pull_data.ps1
```

Each missing date folder comes over as one `tar` stream through ssh (Windows 10+ ships both
`ssh` and `tar`), which is much faster than copying its ~1,000 small files one at a time.

Logs, when needed:

```powershell
scp -r "<SERVER_USER>@<SERVER_IP>:Delay-Aware-Transit-Planner/logs" "$env:USERPROFILE\transit-server-data\"
```

## 12. Update

```bash
cd ~/Delay-Aware-Transit-Planner
git pull
.venv/bin/pip install -r requirements.txt
sudo systemctl restart transit-logger
journalctl -u transit-logger -n 20
```

Service file changed? Redo step 7 first.

## Pauses

`AUTH_FAIL`: bad key, fix `.env`. `BUDGET_STOP` (990/day) and `MONTHLY_CAP_STOP` (48,000/month) resume on their own.

## Service keeps stopping

```bash
journalctl -u transit-logger -n 50
sudo systemctl reset-failed transit-logger
sudo systemctl start transit-logger
```

Usually a missing `TRANSITLAND_API_KEY`.
