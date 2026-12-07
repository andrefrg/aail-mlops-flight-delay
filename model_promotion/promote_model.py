import argparse
import math
import os
import re
from pathlib import Path


def promote_model(
    client, model_name, from_alias, to_alias, commit_sha, check_only=False, *, expected_version=None
):
    source = str(client.get_model_version_by_alias(model_name, from_alias).version)
    expected = str(client.get_model_version_by_alias(model_name, commit_sha).version)
    if source != expected:
        raise ValueError(f"O alias {from_alias} já não corresponde ao commit {commit_sha}")
    if expected_version is not None and source != expected_version:
        raise ValueError(f"O alias {from_alias} já não aponta para a versão aprovada {expected_version}")

    if not check_only:
        client.set_registered_model_alias(
            name=model_name, alias=to_alias, version=source
        )
        print(f"Modelo {model_name}, versão {source}: {from_alias} -> {to_alias}")
    else:
        print(f"Alias {from_alias} verificado: modelo {model_name}, versão {source}")
    return source


def required_variable(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Definir a variável {name}")
    return value


def production_version(client, model_name, revision):
    if not revision:
        version = client.get_registered_model(model_name).aliases.get("production")
        return str(version) if version is not None else None
    if re.fullmatch(r"[0-9a-f]{40}", revision):
        return str(client.get_model_version_by_alias(model_name, revision).version)
    if re.fullmatch(r"[1-9][0-9]*", revision):
        return revision
    raise ValueError("Não foi possível identificar o modelo que está a servir na VM.")


def recorded_full_test(client, model):
    from mlflow.artifacts import load_dict

    if not model.run_id:
        return None
    run = client.get_run(model.run_id)
    score = run.data.metrics.get("test_macro_f1")
    manifest = run.data.tags.get("data_manifest_sha256")
    if score is None or not math.isfinite(score) or not manifest:
        return None

    report_path = "selection/holdout.json"
    if not any(item.path == report_path for item in client.list_artifacts(model.run_id, "selection")):
        return None
    report = load_dict(f"runs:/{model.run_id}/{report_path}")
    start, end = report["period_start"], report["period_end_exclusive"]
    result = report["models"]["baseline"]
    if start >= end or result["rows"] <= 0 or not math.isclose(score, result["macro_f1"]):
        return None
    return score, {
        "manifest_sha256": manifest,
        "start": start,
        "end": end,
        "rows": result["rows"],
    }


def compare_production(client, model_name, commit):
    candidate = client.get_model_version_by_alias(model_name, commit)
    candidate_version = str(candidate.version)
    decision = {"approved": "false", "candidate_version": candidate_version}
    candidate_test = recorded_full_test(client, candidate)
    if candidate_test is None:
        print(f"Falta o Macro-F1 do teste completo do candidato v{candidate_version}. Manter produção.")
        return decision

    score, benchmark = candidate_test
    version = production_version(client, model_name, os.environ.get("DEPLOYED_MODEL_REVISION", ""))
    print(f"Candidato v{candidate_version}: Macro-F1 {score:.10f}")
    if version is None:
        print("Primeiro deploy. Candidato aprovado.")
        decision["approved"] = "true"
        return decision

    production_test = candidate_test
    if version != candidate_version:
        production_test = recorded_full_test(client, client.get_model_version(model_name, version))
    if production_test is None or production_test[1] != benchmark:
        print(f"A v{version} em produção não tem uma métrica para o mesmo teste completo. Manter produção.")
        return decision

    production_score, _ = production_test
    print(f"Produção v{version}: Macro-F1 {production_score:.10f}")
    if score > production_score:
        print("Candidato aprovado.")
        decision["approved"] = "true"
    else:
        print("Resultado inferior ou igual. Manter produção.")
    return decision


def main():
    import mlflow

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    mlflow.set_tracking_uri(required_variable("MLFLOW_TRACKING_URI"))
    client = mlflow.MlflowClient()
    model_name = required_variable("MLFLOW_MODEL_NAME")
    commit = required_variable("COMMIT_SHA")
    if args.compare:
        result = compare_production(client, model_name, commit)
        with Path(required_variable("GITHUB_OUTPUT")).open("a") as output:
            for key, value in result.items():
                output.write(f"{key}={value}\n")
        return
    promote_model(
        client,
        model_name,
        required_variable("FROM_ALIAS"),
        required_variable("TO_ALIAS"),
        commit,
        check_only=args.check_only,
        expected_version=os.environ.get("EXPECTED_MODEL_VERSION"),
    )


if __name__ == "__main__":
    main()
