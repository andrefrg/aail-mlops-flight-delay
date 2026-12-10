#!/usr/bin/env bash
set -euo pipefail

: "${GITHUB_SHA:?GITHUB_SHA is required}"
: "${RUNNER_TEMP:?RUNNER_TEMP is required}"
: "${GITHUB_ENV:?GITHUB_ENV is required}"

scope=full
if [[ "${EVENT_NAME:-}" == "push" ]]; then
  base="${BEFORE_SHA:-}"
  if [[ "$base" =~ ^[0-9a-f]{40}$ ]] && git cat-file -e "$base^{commit}" 2>/dev/null; then
    if changed=$(git diff --name-only "$base" "$GITHUB_SHA"); then
      if [[ -n "$changed" ]]; then
        scope=monitoring-only
        while IFS= read -r path; do
          case "$path" in
            src/flight_delay/monitoring/*|tests/test_monitoring.py|tests/test_quality_monitoring.py)
              ;;
            configs/*.json|configs/feature_policy.csv|dataset/*.dvc|dvc.lock|dvc.yaml|\
            model_promotion/*|pyproject.toml|uv.lock|requirements*.txt|train.py|\
            scripts/app.py|scripts/build_reference_profile.py|\
            scripts/classify_deployment_scope.sh|scripts/download_reference_profile.py|\
            scripts/predict.py|scripts/run_baseline.py|\
            deployment/Dockerfile.train|deployment/Dockerfile.serve|\
            .github/workflows/*|tests/*|src/flight_delay/*)
              scope=full
              break
              ;;
          esac
        done <<< "$changed"
      fi
    else
      echo "::warning::Não foi possível calcular o diff; será usado o deploy completo."
    fi
  else
    echo "::warning::Commit base indisponível; será usado o deploy completo."
  fi
fi

printf '%s\n' "$scope" > "$RUNNER_TEMP/deployment-scope.txt"
printf 'DEPLOY_SCOPE=%s\n' "$scope" >> "$GITHUB_ENV"
echo "Deployment scope: $scope"
