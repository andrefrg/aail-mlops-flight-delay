"""Download the reference artifact associated with a promoted MLflow model."""

import os
import shutil
from pathlib import Path


def main():
    model_name = os.environ.get("MLFLOW_MODEL_NAME")
    alias = os.environ.get("MODEL_ALIAS")
    registry_version = os.environ.get("MLFLOW_MODEL_VERSION")
    target = Path(os.environ.get(
        "REFERENCE_PROFILE_PATH",
        "/app/data/monitoring/reference.json",
    ))
    temporary = target.with_name(target.name + ".tmp")
    try:
        if not model_name or not (alias or registry_version):
            raise RuntimeError("model name or version is missing")
        target.parent.mkdir(parents=True, exist_ok=True)
        import mlflow
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        client = mlflow.MlflowClient()
        if registry_version:
            version = client.get_model_version(model_name, registry_version)
        else:
            version = client.get_model_version_by_alias(model_name, alias)
        artifact = Path(client.download_artifacts(version.run_id, "selection/reference.json"))
        shutil.copyfile(artifact, temporary)
        temporary.replace(target)
        print(f"Downloaded reference profile to {target}")
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            print(f"Unable to remove stale reference profile at {target}; deployment cannot continue.")
            raise
        print(f"Reference profile unavailable; serving and monitoring will continue: {exc}")


if __name__ == "__main__":
    main()
