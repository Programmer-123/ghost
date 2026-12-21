#!/usr/bin/env bash
# Sets up a fresh Raspberry Pi (Raspberry Pi OS Lite, 64-bit) as the coach's speed box. Owner: aryan.
# NOT RUN ON A REAL PI YET. Run it on the Pi, from the folder that holds the coachkit folder:
#     sudo bash coachkit/setup/install.sh
# It installs the few programs the box needs, copies the code to /opt/ghost-kit, makes the box's own Wi-Fi (it asks
# for a password) and starts the box at every power-up. Run it again to update the code.
set -euo pipefail

[ "$(id -u)" -eq 0 ] || { echo "Run this with sudo."; exit 1; }
here="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$here/coachkit/__main__.py" ] || { echo "Can't find the coachkit folder next to this script."; exit 1; }

apt-get update
apt-get install -y python3-numpy python3-scipy alsa-utils network-manager

id ghostkit >/dev/null 2>&1 || useradd --system --create-home --home-dir /var/lib/ghost-kit ghostkit
usermod -aG dialout,audio,gpio ghostkit
install -d -o ghostkit -g ghostkit /var/lib/ghost-kit/sessions
install -d /opt/ghost-kit
rm -rf /opt/ghost-kit/coachkit
cp -r "$here/coachkit" /opt/ghost-kit/coachkit

install -m 644 "$here/coachkit/setup/ghost-kit.service" /etc/systemd/system/ghost-kit.service
install -m 755 "$here/coachkit/setup/start.sh" /opt/ghost-kit/start.sh

if ! nmcli -t -f NAME connection show | grep -qx ghost-kit; then
  read -r -s -p "Choose a Wi-Fi password for the box (8 letters or more): " pass; echo
  [ "${#pass}" -ge 8 ] || { echo "Too short. Run the script again."; exit 1; }
  raspi-config nonint do_wifi_country GB
  nmcli connection add type wifi ifname wlan0 con-name ghost-kit autoconnect yes ssid "Ghost kit" \
    802-11-wireless.mode ap 802-11-wireless.band bg ipv4.method shared ipv4.addresses 10.55.0.1/24 \
    wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$pass"
fi

systemctl daemon-reload
systemctl enable ghost-kit.service
echo "Done. Restart the Pi, join the Wi-Fi called Ghost kit, and open http://10.55.0.1:8080"
