#!/usr/bin/env bash
set -euo pipefail
umask 077
action=$1
shift
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
base=${KAVACH_HOME:-"$HOME/.local/share/kavach-351-maas"}
py=${KAVACH_PYTHON:-python3.13}
if [[ $base != /* || $base == / || $base == "$HOME" || $base == *:* || "$base" == *$'\n'* ]]; then
  echo 'Choose a dedicated absolute private KAVACH_HOME' >&2; exit 2
fi
if [[ ${1:-} == --help ]]; then
  echo "Usage: deployment/ubuntu/$action.sh [options]. Set KAVACH_HOME and KAVACH_PYTHON as needed."
  echo 'install: --wheelhouse DIR or --online | preflight: [--wheelhouse DIR] | start_*: [--background] (start_all always background)'
  echo 'backup_runtime and restore_runtime: absolute private directory | status: [--probe] | all others: no options'
  exit 0
fi
if [[ $action == preflight || $action == install ]]; then
  [[ $(uname -m) == x86_64 ]] || { echo 'Requires x86_64'; exit 1; }
  source /etc/os-release
  echo "Host: $ID $VERSION_ID | $(getconf GNU_LIBC_VERSION)"
  [[ $ID == ubuntu && ( $VERSION_ID == 22.04 || $VERSION_ID == 24.04 ) ]] || { echo 'Require Ubuntu 22.04 target or Ubuntu 24.04 compatibility host'; exit 1; }
  for bin in "$py" sha256sum flock ss df; do command -v "$bin" >/dev/null || { echo "Missing $bin"; exit 1; }; done
  command -v git >/dev/null || echo "Git absent (optional)"
  "$py" -I -c 'import sys,ssl,sqlite3,venv,ensurepip,platform,signal,os;print(sys.version.split()[0],ssl.OPENSSL_VERSION,sqlite3.sqlite_version,"venv pip",ensurepip.version());assert sys.version_info[:2]==(3,13) and tuple(map(int,platform.libc_ver()[1].split(".")))>=(2,35) ;import ctypes;lib=ctypes.CDLL(None);fd=lib.pidfd_open(os.getpid(),0);assert fd>=0 and lib.pidfd_send_signal(fd,0,None,0)==0;os.close(fd)'
  "$py" -I -m pip --version || echo "Use venv pip from ensurepip"
  parent=$base
  while [[ ! -e $parent ]]; do parent=$(dirname -- "$parent"); done
  [[ -w $parent && -w . && -w /tmp ]] || { echo 'Check release, temporary and state permissions'; exit 1; }
  df -h "$parent" . /tmp
  echo 'Confirm available quota, reset time, private persistent backup and approved gateway before proceeding.'
  if [[ $action == preflight ]]; then
    busy=$(ss -H -ltn '( sport = :8501 or sport = :8502 or sport = :6006 or sport = :4317 )')
    [[ -z $busy ]] || { echo 'Reserved ports in use. Inspect ss and managed status.';exit 1; }
  fi
  ss -H -ltn '( sport = :8501 or sport = :8502 or sport = :6006 or sport = :4317 )'
  if [[ ${1:-} == --wheelhouse && $# == 2 ]]; then
    wheels=$(realpath -e -- "$2")
    (cd "$wheels" && sha256sum --quiet -c SHA256SUMS.txt)
    opts=(--no-index --no-cache-dir)
  elif [[ ${1:-} == --online && $# == 1 ]]; then
    opts=()
  elif [[ $action == preflight && $# == 0 ]]; then
    echo 'Offline dependencies not checked. Supply --wheelhouse DIR or confirm approved repository access at install.'
  else echo 'Specify --wheelhouse DIR or --online'; exit 2; fi
  [[ $action == install ]] || exit 0
fi
mkdir -p -- "$base"
[[ -O $base && ! -L $base && $(stat -c %a "$base") == 700 && $(realpath "$base") == "$base" ]] || { echo "Require owner-only real directory mode 700";exit 2; }
export KAVACH_HOME="$base"
if [[ $action == install ]]; then
  exec 9>"$base/manage.lock"
  flock -n 9 || exit 1
  for name in app phoenix; do
    envdir="$base/$name"
    if [[ $name == app ]]; then
      locks=(requirements/kavach-ubuntu.lock requirements/kavach-observability.lock)
    else locks=(requirements/phoenix-ubuntu.lock); fi
    digest=$(sha256sum "${locks[@]}" | sha256sum | cut -d' ' -f1)
    if [[ -e $envdir/.installed ]]; then
      [[ $(cat "$envdir/.installed") == "$digest" ]] || { echo 'Lock mismatch. Select a fresh KAVACH_HOME.'; exit 1; }
    else
      if [[ ! -e $envdir ]]; then "$py" -I -m venv "$envdir"; touch "$envdir/.installing"; fi
      [[ -f $envdir/.installing && ! -L $envdir ]] || { echo 'Unrecognized environment. Choose fresh KAVACH_HOME.'; exit 1; }
      args=("${opts[@]}")
      if [[ -n ${wheels:-} ]]; then args+=(--find-links "$wheels/$name"); fi
      for lock in "${locks[@]}"; do args+=(-r "$lock"); done
      "$envdir/bin/python" -I -m pip install --no-input --only-binary=:all: --require-hashes "${args[@]}"
    fi
    "$envdir/bin/python" -I -m pip check
    printf '%s\n' "$digest" > "$envdir/.installed"
  done
  exit 0
fi
[[ -f $base/app/.installed ]] || { echo 'Run install.sh first';exit 1; }
exec env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 KAVACH_HOME="$base" "$base/app/bin/python" -I -B deployment/ubuntu/manage.py "$action" "$@"
