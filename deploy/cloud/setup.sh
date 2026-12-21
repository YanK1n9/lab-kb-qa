#!/usr/bin/env bash
# 在腾讯云轻量应用服务器（Ubuntu 22.04/24.04）上以 root 运行一次：
#   curl -fsSL https://raw.githubusercontent.com/YanK1n9/lab-kb-qa/main/deploy/cloud/setup.sh | bash
# 之后编辑 /opt/lab-kb-qa/.env 填入密钥和账号，再 systemctl restart kbqa
set -euo pipefail
apt-get update -qq && apt-get install -y -qq git python3-venv
id kbqa >/dev/null 2>&1 || useradd --system --home /opt/lab-kb-qa --shell /usr/sbin/nologin kbqa
[ -d /opt/lab-kb-qa/.git ] || git clone -q https://github.com/YanK1n9/lab-kb-qa /opt/lab-kb-qa
cd /opt/lab-kb-qa && git pull -q
python3 -m venv .venv && .venv/bin/pip install -q -i https://mirrors.cloud.tencent.com/pypi/simple numpy openai gradio
mkdir -p index logs
[ -f .env ] || { install -m 600 deploy/cloud/env.example .env; echo "已生成 .env，请填写后重启服务"; }
chown -R kbqa:kbqa /opt/lab-kb-qa && chmod 600 .env
sudo -u kbqa .venv/bin/python ask.py --build
install -m 644 deploy/cloud/kbqa.service /etc/systemd/system/kbqa.service
systemctl daemon-reload && systemctl enable --now kbqa
systemctl --no-pager status kbqa | head -5
