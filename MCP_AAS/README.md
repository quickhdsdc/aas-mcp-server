# mcp-aas — Asset Administration Shell MCP server

A standalone [Model Context Protocol](https://modelcontextprotocol.io) server that
exposes a set of **Asset Administration Shell (AAS)** tools so any MCP-capable
agent system (Claude Desktop, Claude Code, custom Agent SDK apps, …) can explore,
read, write, parse, and operate on AAS instances hosted on a
[BaSyx](https://www.eclipse.org/basyx/) (or any AAS-API-compliant) server.

It is a self-contained extraction of the AAS tool-set from the EmbodiedTwin
agent — no `app.*` dependencies, installable on its own.

## Tools

**Core (always available, BaSyx REST only):**

| Tool | Purpose |
|------|---------|
| `aas_explore` | List AAS shells + their submodels on a server (filter by assetKind) |
| `aas_read_property` | Read a property value from a submodel |
| `aas_write_property` | Write/patch a property value |
| `aas_describe_property` | Describe a property (type, semantics, metadata) |
| `aas_parse` | Parse an AAS into a cached knowledge graph (`<idShort>_graph.json`) |
| `aas_from_smt` | Instantiate a new AAS from a Submodel Template |
| `aas_populate_inputs` | Populate an AAS from matched input entities |
| `aas_operation_delegation` | Invoke a delegated Operation on a submodel |
| `lookup_resource_manifest` | Overview of crawled AAS instances (needs crawler, see below) |
| `lookup_service_manifest` | Overview of delegated services/operations (needs crawler) |

**Semantic (optional `[semantic]` extra — Azure/OpenAI embeddings + exact cosine ranking):**

| Tool | Purpose |
|------|---------|
| `aas_search_property` | Semantic property search within a parsed AAS graph |
| `aas_match_inputs` | Match extracted input entities to AAS entities (embeddings + LLM ranking) |

## Install

```bash
# Core install
uv sync                  # or: pip install .

# With the semantic tools
uv sync --extra semantic # or: pip install ".[semantic]"
```

## Run

```bash
mcp-aas                              # stdio (default) — for local agent embedding
mcp-aas --transport sse --port 8077  # networked SSE/HTTP
```

Point it at your AAS server via the environment (see below). Inspect it with the
MCP Inspector:

```bash
npx @modelcontextprotocol/inspector uv run mcp-aas
```

### Use from Claude Desktop / Claude Code

Add to your MCP client config (e.g. `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "aas": {
      "command": "uv",
      "args": ["run", "mcp-aas"],
      "env": {
        "AAS_SERVER_ENDPOINT": "http://localhost:8081"
      }
    }
  }
}
```

## Configuration (environment)

All configuration is environment-driven — no hardcoded hosts or ports.

| Variable | Purpose | Default |
|----------|---------|---------|
| `AAS_SERVER_ENDPOINT` | Target BaSyx/AAS server base URL | `http://localhost:8081` |
| `AAS_ALLOWED_ENDPOINTS` | Extra servers a tool's `endpoint` argument may name (comma-separated); `*` allows any — see [Security](#security) | *(empty)* |
| `INTERNAL_SERVICE_HOST` | Host used to rewrite delegated-operation endpoints | `127.0.0.1` |
| `AAS_SSL_VERIFY` | Verify TLS certs on AAS calls (`true`/`false`) | `false` |
| `MCP_AAS_DATA_DIR` | Root for cache/log dirs | `<cwd>/.mcp_aas` |
| `MCP_AAS_TEMP_DIR` | Parsed-graph cache; `aas_parse` stores File-element downloads in `attachments/<idShort>/` below it | `<DATA_DIR>/temp` |
| `MCP_AAS_ATTACHMENTS_DIR` | Extracted-entity / attachment cache | `<DATA_DIR>/attachments` |
| `MCP_AAS_MANIFEST_DIR` | Persisted manifest JSONs | `<DATA_DIR>/manifests` |
| `MCP_AAS_LOG_DIR` | Logfile directory | `<DATA_DIR>/logs` |
| `MCP_AAS_CONFIG_FILE` | LLM profile TOML (semantic tools) | `config/config.toml` |
| `MCP_AAS_MANIFEST_POLL_INTERVAL` | Manifest crawler interval (s); `0` = off | `0` |
| `MCP_HOST` / `MCP_PORT` | Bind for the SSE/HTTP transport | `127.0.0.1` / `8000` |

### Manifest tools

`lookup_resource_manifest` and `lookup_service_manifest` read manifests built by
a background crawler that periodically scans the AAS server. Enable it by setting
`MCP_AAS_MANIFEST_POLL_INTERVAL` to a positive number of seconds (e.g. `15`) or
passing `--manifest-poll 15`. With the crawler off, these two tools report an
empty manifest.

### Semantic tools

`aas_search_property` and `aas_match_inputs` require the `[semantic]` extra **and**
an Azure or OpenAI-compatible LLM profile. Copy `config/config.example.toml` to
`config/config.toml` and fill in credentials (or point `MCP_AAS_CONFIG_FILE` at
your own file).

## Security

The model decides tool arguments, and text it reads (AAS descriptions,
documents, web pages) can steer those decisions. Data returned by the AAS
server is likewise untrusted. The server therefore:

- accepts an `endpoint` argument only if it matches `AAS_SERVER_ENDPOINT` or an
  entry of `AAS_ALLOWED_ENDPOINTS` (after normalizing case, trailing `/` and a
  trailing `/shells` or `/submodels`). Setting `AAS_ALLOWED_ENDPOINTS=*` turns
  this check off; do that only when everything the model reads is trusted.
- never uses a server-supplied name (attachment `Content-Disposition` file
  name, `idShort`) as a path: only the last path component is kept, and every
  write is checked to stay inside its work directory.
- reads `aas_populate_inputs` match files only from `MCP_AAS_TEMP_DIR`.

Please report vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/quickhdsdc/aas-mcp-server/security/advisories/new),
not in public issues.

## License

**Non-commercial research use only. Commercial use is prohibited.**

Original contributions controlled by the project licensors are offered under
the [Dachuan Shi Non-Commercial Research License 1.0](LICENSE)
(`LicenseRef-Dachuan-Shi-NC-1.0`). This includes a prohibition on commercial products,
paid services, customer projects, internal business use, commercial R&D and
commercial model training. A separate prior written authorization is required
for commercial use; this license grants none.

Third-party software, assets, datasets and previously granted rights retain
their applicable terms. See the repository's `LICENSING.md` for scope and
licensing history. This is source-available software, not OSI-approved
open-source software.

## Search, match and populate

The MCP server keeps its 12 tool names. Search and matching share a corpus cache,
invalidated when descriptors or the embedding deployment change. Retrieval uses
normalized vectors and exact cosine ranking; returned hits include scores,
addressable paths, parent boundaries and actual siblings. Descriptors include
split idShort words and ConceptDescription definitions, preferred names and units.
List members remain addressable by position.

`aas_match_inputs` accepts extracted entity JSON in the attachments directory:

```json
[{"entity": "Rated capacity", "description": "Nominal battery capacity", "value": "68", "unit": "Ah", "source": "datasheet.pdf p.3"}]
```

Writable candidates and candidate containers are ranked separately. The defaults
are `theta_high=0.8`, `theta_low=0.5`, `top_k=5`: scores at or above the upper
threshold are accepted, scores below the lower threshold are rejected as direct
matches, and the middle band is arbitrated with the parent boundary in context.
The hosting decision may reject all containers. There is no hardcoded destination
collection. `create_in` supplies an explicit fallback collection/list when needed;
`no_arbitration=true` disables chat calls while retaining embedding retrieval.

Matching always reads the current entities file and produces a reviewable plan.
The result remains a JSON list with `query` and `chosen_candidate`, with additional
`decision`, `warnings`, target identity and threshold fields. Decisions explicitly
record `write`, `create` or `skip`, the target path, type, reason and source.
Unit mismatches are warnings; values are not automatically converted.

Review the plan before calling `aas_populate_inputs`. `dry_run=true` validates the
plan without applying it; `skip_warnings=true` omits warned decisions. Population
checks the live target belongs to the requested AAS, enforces list child types,
and reports individual HTTP failures. It supports Property, Range,
MultiLanguageProperty, File and ReferenceElement creation and type-specific
ValueOnly writes. Legacy matching files are also accepted and checked against the
live target. After successful population the cached AAS snapshot and graph refresh.

Set `embedding_model` to your actual embedding model or Azure deployment name.
An optional `[llm.embedding]` profile can use a different provider from chat;
chat resolves `[llm]` or `[llm.azure]`. OpenAI-compatible endpoints use `base_url`.
Only property descriptors and query data needed for retrieval/arbitration are sent
to the configured model services. Core BaSyx tools need no model credentials.

## Validation

```bash
python -m pytest -q
# Optional live test: creates/deletes a unique synthetic AAS and uses a local
# deterministic model endpoint, without external model calls.
MCP_AAS_TEST_ENDPOINT=http://localhost:8081 python -m pytest tests/test_mcp_live.py -q
```
