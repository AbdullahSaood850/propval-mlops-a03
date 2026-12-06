#!/usr/bin/env bash
# One-time bootstrap for a fresh Ubuntu 24.04 t3.micro (run as the ubuntu user):
#   curl -fsSL https://raw.githubusercontent.com/AbdullahSaood850/propval-mlops-a03/main/aws/ec2_setup.sh | bash
# Installs Docker from Ubuntu's repo, adds 2 GB swap (t3.micro has 1 GB RAM,
# which is tight for `pip install` of numpy/scipy/sklearn during docker build),
# and clones the repository.
set -euo pipefail

REPO_URL="https://github.com/AbdullahSaood850/propval-mlops-a03.git"

echo ">>> Installing Docker + git"
sudo apt-get update -y
sudo apt-get install -y docker.io git
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"

if ! swapon --show | grep -q /swapfile; then
  echo ">>> Adding 2 GB swap"
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

if [ ! -d "$HOME/propval-mlops-a03" ]; then
  echo ">>> Cloning repository"
  git clone "$REPO_URL" "$HOME/propval-mlops-a03"
fi
mkdir -p "$HOME/propval-mlops-a03/artifacts/champion"

echo
echo "Done. Log out and back in (or run 'newgrp docker') so docker works without sudo."
echo "Next: copy artifacts/champion/ from your laptop with scp, then docker build (see aws/AWS_GUIDE.md)."
docker --version || true
