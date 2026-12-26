"""Deploy the app to a Hugging Face Docker Space.

    python scripts/deploy_hf_space.py                  # create/update the Space
    python scripts/deploy_hf_space.py --push-secrets   # also copy LLM keys from .env

Uploads only what the Dockerfile copies (app/, scripts/, frontend/,
requirements.txt) plus the Space card in deploy/hf-space/README.md, so data/,
evals/, tests/ and .env never leave this machine. Requires `hf auth login`.

Secrets: SESSION_SECRET is generated once, when the Space is created. The LLM
keys (GOOGLE_API_KEY, OPENROUTER_API_KEY) are set from .env only with
--push-secrets, or by hand in the Space's Settings → Variables and secrets.
Values are never printed.
"""

import argparse
import secrets
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("GOOGLE_API_KEY", "OPENROUTER_API_KEY")

# Non-secret runtime settings (Space "variables").
VARIABLES = {
    "PORT": "8000",  # must match app_port in the Space card
    "SESSION_COOKIE_SECURE": "true",  # *.hf.space is HTTPS
    "TRUST_PROXY_HEADERS": "true",  # behind HF's proxy: rate-limit per client
    "RETRIEVAL_SPARSE": "false",  # benchmark-tuned defaults (the earlier benchmark (git history, commit 840571d))
    "RERANK_MODE": "none",
    "OMP_NUM_THREADS": "2",  # free CPU basic = 2 vCPU
    "TOKENIZERS_PARALLELISM": "false",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--space", default="devdocs-ai", help="Space name under your account")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--push-secrets", action="store_true", help="Copy LLM keys from .env")
    args = parser.parse_args()

    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{args.space}"
    is_new = not api.repo_exists(repo_id, repo_type="space")
    api.create_repo(
        repo_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True
    )

    api.upload_file(
        path_or_fileobj=ROOT / "deploy" / "hf-space" / "README.md",
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="space",
        commit_message="Update Space card",
    )
    api.upload_folder(
        folder_path=ROOT,
        repo_id=repo_id,
        repo_type="space",
        allow_patterns=[
            "Dockerfile",
            "requirements.txt",
            "app/**",
            "scripts/**",
            "frontend/**",
        ],
        ignore_patterns=["**/__pycache__/**", "**/*.pyc", "scripts/azure-setup.sh"],
        commit_message="Deploy app",
    )

    for key, value in VARIABLES.items():
        api.add_space_variable(repo_id, key, value)
    if is_new:
        api.add_space_secret(repo_id, "SESSION_SECRET", secrets.token_urlsafe(48))
    if args.push_secrets:
        from dotenv import dotenv_values

        env = dotenv_values(ROOT / ".env")
        for key in KEYS:
            if env.get(key):
                api.add_space_secret(repo_id, key, env[key])
                print(f"set secret {key}")

    host = repo_id.replace("/", "-").lower()
    print(f"Space: https://huggingface.co/spaces/{repo_id}")
    print(f"App:   https://{host}.hf.space   (open this URL directly)")
    if not args.push_secrets:
        print("Add GOOGLE_API_KEY (and OPENROUTER_API_KEY) in the Space settings → Secrets;")
        print("the app refuses to start in production without GOOGLE_API_KEY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
