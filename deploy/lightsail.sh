#!/usr/bin/env bash
# Install the OpenWAAM web server on an Ubuntu or Debian machine (written for AWS Lightsail) and run it as a service.
#
#   curl -fsSL https://raw.githubusercontent.com/BaratiLab/openwaam/main/deploy/lightsail.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/BaratiLab/openwaam/main/deploy/lightsail.sh | PORT=8010 bash
#
# What it changes on the machine, and nothing else:
#   - installs the packages python3-venv, python3-dev, build-essential, git (apt)
#   - creates the system user "waam" and the folder /opt/openwaam (code, Python environment, job files)
#   - creates and starts the service "openwaam" (/etc/systemd/system/openwaam.service) on PORT (default 8000)
# It does not open any firewall port, and it does not touch other services. Run it again to update to the latest code.
# To remove everything: sudo systemctl disable --now openwaam; sudo rm -rf /opt/openwaam /etc/systemd/system/openwaam.service; sudo userdel waam
set -euo pipefail

PORT="${PORT:-8000}"
HOME_DIR=/opt/openwaam
REPO=https://github.com/BaratiLab/openwaam.git

cd /                                              # a folder every user can stand in
say() { printf '\n== %s\n' "$*"; }

say "Checking the machine"
. /etc/os-release; echo "$PRETTY_NAME, $(nproc) cores, $(free -m | awk '/^Mem:/{print $2}') MB memory, $(df -m / | awk 'NR==2{print $4}') MB free disk"
python3 -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10 or newer is needed, this is " + sys.version.split()[0]'
if [ "$(free -m | awk '/^Mem:/{print $2}')" -lt 1800 ]; then echo "Less than 2 GB of memory: a build simulation may be stopped by the system. Continuing."; fi
if [ "$(df -m / | awk 'NR==2{print $4}')" -lt 3000 ]; then echo "Less than 3 GB of free disk: stopping."; exit 1; fi
if sudo ss -ltn | awk '{print $4}' | grep -q ":${PORT}\$" && ! systemctl is-active --quiet openwaam; then
  echo "Port ${PORT} is already used by something else. Choose another:  ... | PORT=8010 bash"; exit 1
fi

say "Installing system packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-dev build-essential git

say "Getting the code"
id waam >/dev/null 2>&1 || sudo useradd --system --create-home --home-dir "$HOME_DIR" --shell /usr/sbin/nologin waam
sudo mkdir -p "$HOME_DIR/jobs"; sudo chown -R waam: "$HOME_DIR"
# the folder belongs to "waam" and may not be readable by the user running this script: every test runs as waam
if sudo -u waam test -d "$HOME_DIR/src/.git"; then
  sudo -u waam git -C "$HOME_DIR/src" -c safe.directory="$HOME_DIR/src" pull --ff-only -q
else
  sudo rm -rf "$HOME_DIR/src"                      # an unfinished earlier clone
  sudo -u waam git clone -q "$REPO" "$HOME_DIR/src"
fi

say "Installing OpenWAAM (compiles pybullet: several minutes)"
sudo -u waam test -x "$HOME_DIR/venv/bin/pip" || sudo -u waam python3 -m venv "$HOME_DIR/venv"
sudo -u waam "$HOME_DIR/venv/bin/pip" install -q --upgrade pip
sudo -u waam "$HOME_DIR/venv/bin/pip" install -q "$HOME_DIR/src[server]"

say "Creating the service on port ${PORT}"
sudo tee /etc/systemd/system/openwaam.service >/dev/null <<UNIT
[Unit]
Description=OpenWAAM web server
After=network.target

[Service]
User=waam
WorkingDirectory=$HOME_DIR
Environment=MPLBACKEND=Agg
ExecStart=$HOME_DIR/venv/bin/openwaam serve --host 0.0.0.0 --port $PORT --jobs $HOME_DIR/jobs
Restart=on-failure
MemoryMax=3G

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable -q openwaam
sudo systemctl restart openwaam

say "Checking that it answers"
for i in $(seq 1 20); do
  if curl -fsS "http://127.0.0.1:${PORT}/api/options" >/dev/null 2>&1; then
    echo "OpenWAAM is running: http://127.0.0.1:${PORT}/ on this machine."
    echo "To reach it from outside, open TCP port ${PORT} in the Lightsail console (instance > Networking > IPv4 firewall)."
    exit 0
  fi
  sleep 1
done
echo "The service did not answer. Last lines of its log:"; sudo journalctl -u openwaam -n 30 --no-pager; exit 1
