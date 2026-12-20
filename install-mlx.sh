#!/usr/bin/env bash
# Install the MLX engine for the Qwen4 35B models: oMLX 0.8.7 in its own Python venv, with
# the local patches, beside the llama.cpp server that install.sh sets up. Safe to run again:
# each step skips what is already in place.
#   ./install-mlx.sh               venv, oMLX, patches, settings, scripts, launch agent
#   ./install-mlx.sh --no-service  everything except the launch agent
# The models themselves are built once from the published weights: see mlx/README.md.
set -euo pipefail
repo=$(cd "$(dirname "$0")" && pwd)
label="com.$(id -un).local-ai-mlx"
agent="$HOME/Library/LaunchAgents/$label.plist"
venv="${LOCAL_AI_MLX_VENV:-$HOME/.local/share/local-ai/mlx-venv}"
home="${LOCAL_AI_MLX_HOME:-$HOME/.local/share/local-ai/omlx-home}"
models="${LOCAL_AI_MLX_MODELS:-$HOME/.cache/local-ai/mlx}"
omlx_version=0.8.7
wheel_name="omlx-$omlx_version-cp313-cp313-macosx_15_0_universal2.whl"
wheel_url="https://github.com/jundot/omlx/releases/download/v$omlx_version/$wheel_name"
wheel_sha256=b5d047d62de54743f689d979b5a2a54abad6b8c50ec8fa30e801b8699c62d3e7
wheel="$HOME/.cache/local-ai/wheels/$wheel_name"
patch_file="$repo/mlx/patches/omlx-$omlx_version-local.diff"
ngram_patch_file="$repo/mlx/patches/omlx-$omlx_version-ngram.diff"
step() { printf '\n== %s\n' "$*"; }
die() { echo "install-mlx.sh: $*" >&2; exit 1; }

[ "$(uname -sm)" = "Darwin arm64" ] || die "needs an Apple Silicon Mac"
[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 15 ] || die "needs macOS 15 or later (the oMLX wheel is built for it)"
command -v uv > /dev/null || die "uv is needed for the Python venv (brew install uv)"

step "Python venv $venv"
if [ -x "$venv/bin/python" ]; then
  echo "keeping $venv"
else
  uv venv --python 3.13 "$venv"
fi

step "oMLX $omlx_version"
if [ ! -f "$wheel" ]; then
  mkdir -p "$(dirname "$wheel")"
  curl -sSL --fail -o "$wheel.part" "$wheel_url"
  mv "$wheel.part" "$wheel"
fi
got=$(shasum -a 256 "$wheel" | cut -d' ' -f1)
[ "$got" = "$wheel_sha256" ] || die "$wheel has sha256 $got, expected $wheel_sha256; delete it and run again"
echo "wheel sha256 ok"
installed=$("$venv/bin/python" -I -c 'import importlib.metadata as m; print(m.version("omlx"))' 2> /dev/null || true)
if [ "$installed" = "$omlx_version" ]; then
  echo "oMLX $omlx_version already installed"
else
  # numpy and safetensors are for the model build scripts in mlx/build.
  VIRTUAL_ENV="$venv" uv pip install "$wheel" numpy safetensors
fi

step "local patches"
# Both in mlx/patches, applied in this order:
# - omlx-*-local.diff: answers keep literal "<s>", "</s>", "<pad>" and similar text (stock oMLX
#   deletes them, which breaks code), and requests from other web sites are refused.
# - omlx-*-ngram.diff: faster edits. Per-model settings for the prompt-lookup copies MTP verifies
#   and for the order a verify window reads its experts in; off unless model_settings.json turns
#   them on, and neither changes an answer.
site=$("$venv/bin/python" -I -c 'import omlx, pathlib; print(pathlib.Path(omlx.__file__).parent.parent)')
applies() { patch -s -f -p1 -d "$site" --dry-run "$@" > /dev/null 2>&1; }
reinstall=no
for file in "$patch_file" "$ngram_patch_file"; do
  applies -R < "$file" && continue
  applies < "$file" || reinstall=yes
done
if [ "$reinstall" = yes ]; then
  # A half-applied or hand-edited install: start again from the pinned wheel's files.
  echo "a patch does not apply as is; reinstalling oMLX $omlx_version from the wheel first"
  VIRTUAL_ENV="$venv" uv pip install --reinstall-package omlx --no-deps "$wheel"
fi
for file in "$patch_file" "$ngram_patch_file"; do
  if applies -R < "$file"; then
    echo "already applied: $(basename "$file")"
    continue
  fi
  if ! applies < "$file"; then
    version=$("$venv/bin/python" -I -c 'import importlib.metadata as m; print(m.version("omlx"))')
    if [ "$file" = "$patch_file" ]; then
      die "$file no longer applies to oMLX $version. Update the patch for this version before serving: without it oMLX strips <s> from answers and is not limited to local requests."
    fi
    die "$file no longer applies to oMLX $version. Update the patch for this version, or drop it from install-mlx.sh: oMLX then ignores its settings (context_copy, verify_expert_order_rows)."
  fi
  patch -s -f -p1 -d "$site" < "$file"
  echo "applied $(basename "$file")"
done

step "settings in $home"
mkdir -p "$home"
if [ -f "$home/model_settings.json" ]; then
  echo "keeping $home/model_settings.json"
else
  cp "$repo/config/mlx-model-settings.json" "$home/model_settings.json"
  echo "wrote $home/model_settings.json"
fi

step "scripts in ~/.local/bin"
mkdir -p "$HOME/.local/bin"
for script in local-ai-mlx-server local-ai-engine local-ai-logs; do
  ln -sfn "$repo/bin/$script" "$HOME/.local/bin/$script"
  echo "linked $script"
done

step "models in $models"
for model in Qwen4-35B-A3B-Fable-5-Coding-Distilled-oQ4e-mtp Qwen4-35B-A3B-Fable-5-Coding-Distilled-abliterated-oQ4e-mtp; do
  if [ -f "$models/$model/config.json" ]; then echo "found $model"; else echo "missing $model: build it, see mlx/README.md"; fi
done

if [ "${1:-}" = "--no-service" ]; then
  step "launch agent skipped (--no-service)"
  exit 0
fi

step "launch agent $label"
mkdir -p "$(dirname "$agent")"
sed "s|__LABEL__|$label|g" "$repo/launchd/local-ai-mlx.plist" > "$agent.new"
if cmp -s "$agent.new" "$agent"; then
  rm "$agent.new"
  echo "unchanged, still running"
else
  mv "$agent.new" "$agent"
  launchctl bootout "gui/$(id -u)/$label" 2> /dev/null && sleep 2 || true
  launchctl bootstrap "gui/$(id -u)" "$agent"
  echo "started; read its logs with local-ai-logs --mlx"
fi

step "opencode"
echo "add the mlx provider in $repo/opencode/provider.json to ~/.config/opencode/opencode.json (see README),"
echo "then run local-ai-engine mlx to make it the local agent's default"
