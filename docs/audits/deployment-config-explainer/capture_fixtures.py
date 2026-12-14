"""Run with the backend Python (-B) from its repository root. JSON goes to stdout."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path.cwd()))
from tools import expert_args_resolver as resolver
from tools.config_generator import DeployPlan, USE_PRODUCTION_SECRET, gen_vllm, generate
from tools.engine_args import build_engine_args

DIGEST = "sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1"
VERSION = "v0.29.0"
CARD = "fixture/model-card"
PROPOSALS = {
    "base": [],
    "addition": [("--chat-template-content-format", "string",
                  "The fixture template requires string message content.")],
    "conflict": [("--max-model-len", 8192,
                  "The fixture proposal requests an 8192-token context.")],
}


def capture(case, context, docs):
    plan = DeployPlan(
        config_repo="example/chat", artifact_repo="example/chat",
        config_revision="b" * 40, artifact_revision="b" * 40,
        canonical_served_name="chat", engine="vllm", node="worker-a",
        gpu_mem_util=0.9, profile_overhead=True, gpu_memory_utilization=0.9,
        max_model_len=context, declared_max_model_len=8192, dtype="bfloat16",
        image=f"vllm/vllm-openai:{VERSION}@{DIGEST}", image_digest=DIGEST,
        engine_version=VERSION, api_key_override=USE_PRODUCTION_SECRET,
    )
    current = build_engine_args(plan)
    records = [dict(name=name, value=value, source_path=CARD, source_text=quote,
                    origin="synthetic fixture", applies_to={"model": plan.model},
                    requirement="required")
               for name, value, quote in PROPOSALS[case]]
    # Supply only local text and a matching temporary cache. Cache replay still
    # runs the normal validator, requirement partition and readiness calculation.
    (docs / ".pins.toml").write_bytes(Path("docs/engine/.pins.toml").read_bytes())
    resolver._write_cache(resolver._cache_path(plan, VERSION, docs), plan, VERSION,
                          DIGEST, resolver._docs_pin_sha(docs, "vllm"),
                          resolver._current_args_hash(current), resolver._PROMPT_VERSION, records)
    sources = {CARD: "\n".join(record["source_text"] for record in records)}
    with patch.object(resolver, "_collect_sources", return_value=(sources, {})), \
         patch.object(resolver, "_ask_llm", side_effect=AssertionError("cache miss")) as ask:
        result = resolver.resolve_expert_args(plan, VERSION, docs_root=docs, current_args=current)
    ask.assert_not_called()
    assert result["llm_usage"] is None and result["requires_capacity_recheck"] == []
    snapshot = dict(case=case, context=context, currentArgs=current, proposal=records,
                    inputs=dict(model=plan.artifact_repo, node=plan.node, image=plan.image,
                                ingress=plan.ingress_enabled),
                    resolverStatus=result["status"], unresolved=result["unresolved"],
                    acceptedFlags=result["extra_launch_flags"],
                    capacityChanges=result["requires_capacity_recheck"],
                    finalPlan=None, values=None, yaml=None, fragments=[])
    if case == "conflict":
        assert result["status"] == "needs-review" and not result["deployment_ready"]
        assert [item["code"] for item in result["unresolved"]] == ["plan_conflict"]
        return snapshot

    final = resolver.apply_expert_args(plan, result)
    values = gen_vllm(final)
    document = generate(final)
    assert list(yaml.safe_load_all(document)) == [values]
    assert final.extra_launch_flags == (["--chat-template-content-format=string"] if records else [])
    # Use YAML scalar marks to retain exact writer coordinates, including the
    # value within each list entry. The UI never parses or serializes YAML.
    fragments = []
    def scalar(node, path, owner):
        fragments.append(dict(id=path, item=owner, line=node.start_mark.line + 1,
                              start=node.start_mark.column, end=node.end_mark.column))
    def fields(node):
        return {key.value: value for key, value in node.value}
    root = fields(yaml.compose(document))
    config = fields(root["config"])
    scalar(config["MODEL"], "config.MODEL", "model")
    for i, node in enumerate(config["EXTRA_ARGS"].value):
        flag = node.value.split("=", 1)[0]
        owner = "expert-format" if flag == "--chat-template-content-format" else flag
        scalar(node, f"config.EXTRA_ARGS[{i}]", owner)
    scalar(root["nodeName"], "nodeName", "node")
    scalar(fields(root["ingress"])["enabled"], "ingress.enabled", "ingress")
    for key, node in fields(root["image"]).items():
        scalar(node, f"image.{key}", "image")
    snapshot.update(fragments=fragments, finalPlan=dict(artifact_repo=final.artifact_repo, node=final.node,
                                   max_model_len=final.max_model_len, ingress_enabled=final.ingress_enabled,
                                   image=final.image, extra_launch_flags=final.extra_launch_flags),
                    values=values, yaml=document)
    return snapshot


def main():
    snapshots = []
    for case, contexts in [("base", [4096, 8192]), ("addition", [4096, 8192]), ("conflict", [4096])]:
        for context in contexts:
            with TemporaryDirectory() as docs:
                snapshots.append(capture(case, context, Path(docs)))
    print(json.dumps(snapshots, indent=2))


if __name__ == "__main__":
    main()
