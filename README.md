# Plutus

Central wealth ledger, balance sheet, statement pipeline, and financial runway API for the Yggdrasil homelab.
Serves the Midas PWA (`/api/*`), iOS/webhook integrations (`/integrations/*`), and Hermes/Antigravity MCP clients (`/mcp`) on Docker Swarm.

## Services

| Service | Port / Ingress | Purpose |
| :--- | :--- | :--- |
| `plutus-api` | `8000` (`midas.${DOMAIN_NAME}/api`, `plutus.${DOMAIN_NAME}/mcp`, `/integrations/*`) | FastAPI ledger, runway engine, sync scheduler, and MCP server |
| `plutus-db` | `5432` (`aether-net` internal) | PostgreSQL 16 database for accounts, transactions, and receipts |

## Deploy & Test

- **Deploy**: Automated on push to `main` via `.github/workflows/deploy.yml` (`deploy.sh "plutus" docker-compose.yml`).
- **Unit tests**: Run `python3 .agents/plugins/court-of-odin/skills/forge-pr-workflow/scripts/run_plutus_unit_tests.py` from the vault root.

## Prerequisites & Companion Repos

- **Network & Secrets**: External Swarm overlay `aether-net` and secrets `plutus_db_password`, `plutus_mcp_token`, `plutus_webhook_secret`.
- **Auth**: Authentik forward-auth (`authentik@docker`) on `midas.${DOMAIN_NAME}/api/*`.
- **Companion**: `yggdrasil-lab/midas` (PWA frontend consuming `plutus-api` under `/api`).

## Documentation

Full architecture, env-var references, migrations, and operational runbooks live in the Obsidian Vault:

- Vault Stack Reference: `Areas/90-Infrastructure/Plutus/Plutus Stack.md`
