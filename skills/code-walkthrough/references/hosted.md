# Hosted mode: one shared instance for a team

Read this to run code-walkthrough as a server that several reviewers sign in to, with a CI job that
builds a walkthrough for each pull request. Localhost mode (`references/live.md`) is unchanged and
needs none of this.

## What hosted mode is

One daemon on one machine, behind a TLS reverse proxy. Reviewers sign in with GitHub.

- Every GitHub write (post a review, publish one comment, resolve a thread) runs as the signed-in
  reviewer with their own token. The server never writes to GitHub with a credential of its own.
- Generation and sync use a read-only bot PAT, one per repo owner. It reads the PR, clones, and
  pulls existing comments. It is never used to write.
- Each reviewer's drafts and in-review notes live in their own folder, so reviewers on the same PR
  see only their own. Posted comments are shared.
- Routes are deny by default. Hosted mode serves only the page, the index, the event stream, notes,
  posting, threads, the CI build endpoint and the sign-in routes. Everything else answers 404.
- The daemon never exits on idle. Full access (a thread that edits files) is off.

Google or any other login provider is not supported. GitHub is the only one.

## Config

Hosted mode is switched on by a `hosted` block in `~/.code-walkthrough/config.json` (or under
`CODE_WALKTHROUGH_HOME`) plus an integer `port`:

```json
{
  "port": 27183,
  "hosted": {
    "public_url": "https://cw.example.com",
    "github_client_id": "Iv1.0123456789abcdef",
    "github_client_secret_file": "/etc/cw/oauth-secret",
    "pat_dir": "/etc/cw/pats",
    "ci_secret_file": "/etc/cw/ci-secret",
    "ci_owner_secret_files": {"acme": "/etc/cw/ci-secret-acme"}
  },
  "trust": {"orgs": ["acme"]}
}
```

The first four keys are required. `public_url` must be `https://host[:port]` with no path. All file
paths must be absolute. `ci_secret_file` and `ci_owner_secret_files` are optional but needed for CI.
The daemon listens on `127.0.0.1:<port>` only, has no port fallback, and refuses to start if the
port is taken.

To give the agents your own instructions, add the optional `instructions` object to `hosted`:

```json
"instructions": {"*": "Write notes in plain English.", "acme/widgets": "Flag missing migrations."}
```

`*` applies to every repo and `owner/name` (any case) to that repo; when both match, `*` comes first.
The text is appended to the system prompt of every model call that writes what reviewers read: build
analysis, prose, visuals, glossary, PR thread resolutions, Ask and comment threads. It is read only
from this file, at daemon start, so restart after editing. A rebuild redoes the notes, prose,
pictures and glossary whose instructions changed; PR thread resolutions carried over from earlier
builds stay as they were written.

Also set `CW_HOSTED=1` in the daemon's environment, for example in `<home>/env`, which the user
service loads. With that marker set, a missing or broken `hosted` block stops the daemon instead of
silently starting a localhost daemon. The daemon also refuses to start when `GH_TOKEN` or
`GITHUB_TOKEN` is set in its environment.

Run the daemon as a service (`cw_mcp.py service install` on a systemd host, see
`references/setup.md`) so it restarts after a crash or reboot. Sessions are held in memory, so a
restart signs everyone out.

## TLS reverse proxy

Put a TLS terminating proxy in front. The daemon speaks plain HTTP on loopback. The `Host` header
must reach it as the host of `public_url` (it is checked exactly), and the session cookie is
`Secure`, so plain HTTP in front does not work.

Two settings matter beyond the basics. The event stream (SSE) must not be buffered. And the read
timeout must be at least 300 s (see "Known limit"). The stream itself sends a comment line every 15 s.

Caddy:

```
cw.example.com {
    reverse_proxy 127.0.0.1:27183 {
        flush_interval -1
        transport http {
            read_timeout 300s
        }
    }
}
```

nginx:

```
server {
    listen 443 ssl;
    server_name cw.example.com;
    # ssl_certificate and ssl_certificate_key here

    location / {
        proxy_pass http://127.0.0.1:27183;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_read_timeout 300s;
    }
}
```

If `public_url` carries a non-standard port, send `Host: host:port` instead (`$http_host` in nginx).
Request bodies are capped at 1,000,000 bytes by the daemon; keep the proxy's limit at or above that
(nginx defaults to 1 MB).

## GitHub OAuth App

Create a classic OAuth App, not a GitHub App (GitHub, Settings, Developer settings, OAuth Apps).

- Homepage URL: the `public_url`.
- Authorization callback URL: `<public_url>/auth/callback`.
- Generate a client secret. Write it to the file named by `github_client_secret_file` and chmod it
  to 600. Put the client id in `github_client_id`.

The sign-in asks for the `repo` scope, which GitHub requires to post reviews on private repos. The
cookie is `__Host-cw_s`, set with `Path=/; HttpOnly; Secure; SameSite=Lax` and a 24 hour `Max-Age`.

For private repos in an organization, GitHub applies the org's third-party application policy. An
owner of the org must approve the OAuth App (Organization settings, Third-party access) before
members' tokens can see the org's private repos. Until then those reviewers get 404 on the
org's walkthroughs, as if they had no access. GitHub enforces this, not the daemon.

## Read-only PATs, one per owner

The bot reads with a PAT per repo owner. `read_env` looks for `<pat_dir>/<owner>`, with the owner
lowercased (`/etc/cw/pats/acme` for `acme/widgets`). The file must be a regular file (not a
symlink), mode 0600, owned by the user running the daemon, with the token as its content. A missing
or wrong-mode file stops the build with a one-line remedy.

Grant read access only: for a fine-grained token, read-only Contents, Pull requests and Metadata on
the repos to review. The server only uses it to fetch, read the PR head, and sync existing
comments and review threads. The PAT reaches only the subprocesses that read, through
`GIT_ASKPASS` and a per-process `GH_TOKEN`. It is never in the daemon's own environment.

## CI secret and the Action

The Action asks the server to build a walkthrough for each PR and links it in a sticky PR comment.

On the server:

- Put a shared secret in `ci_secret_file`. To use a different secret per owner, list them in
  `ci_owner_secret_files` (`owner` to path). A per-owner entry replaces the global one for that
  owner, even if its file is unreadable. Files are read on every request, so rotating needs no
  restart. With no secret configured for an owner, every CI call for it answers 401.
- The repo must be allowed in `trust.repos` or its owner in `trust.orgs`, else the endpoint
  answers 403.
- At most 30 builds per repo per hour, counted in memory. More answers 429 with `Retry-After`.

In the repo to review, add `.github/workflows/code-walkthrough.yml` from
`action/example-workflow.yml`, set the repository secret `CW_CI_SECRET` and the repository
variable `CW_SERVER_URL` (the `public_url`), and pin the `uses:` line to a release tag or a full
commit SHA. The workflow runs on `pull_request_target` for authors who are owners, members or
collaborators, never checks out PR code, and needs only `pull-requests: write` for the comment.

The Action calls `POST /api/ci/build` with `{"repo": "owner/name", "pr": <number>, "head_sha":
"<40 hex>"}` and `Authorization: Bearer <secret>`. It retries 502, 503, 504 and 524 up to four
times. A 409 (the PR head moved) or 429 only warns, and the step succeeds. Auth and trust errors
fail the step. The example uses `wait: "false"` so CI publishes the link as soon as the
server accepts the build. A successful submission says nothing about completion.
With `wait: "true"` it polls `GET /api/ci/build/<owner>/<name>` until the build is
done, failed, superseded or the wait ends (`wait-minutes`, default 30), then publishes the final status.
A timeout adds a warning and a job summary. Set `fail-on-timeout: "true"` to fail
the step after publishing the link and outputs. In either mode the server continues
building. A failed build emits a warning. Once recorded, the status endpoint includes
`elapsed_ms` for the background build, excluding initial queueing and preparation.
Use `build_id` to match the active build to its [local history](live.md).
For builds started by CI, `total_ms` measures server receipt through completion,
including preparation and any recorded queue wait. It excludes GitHub runner
startup and polling. A request joining an existing build shares its ID and timing.
History includes `resolve_ms` for the PR lookup, `start_lock_ms` for the start
lock and `prepare_ms` for preparation, which already includes `repo_ms`.
The worker records the head checkout separately inside `elapsed_ms`.

When a verified newer head arrives, queued model calls stop and active Claude processes
are cancelled. In-flight HTTP requests can finish. The server rechecks the PR head and
trust before starting the follow-up, including after a restart. Matching validated batches
can be reused when the diff bytes and generation settings match.
The Action's outputs are `url`, `status` and `head-sha`.

With `link-in: description` (default `comment`) the Action posts no comment and keeps one line at
the top of the PR description instead. With `wait`, the line shows the link alone when done, adds
`(latest build failed)` after a failed or interrupted build, and `(updating)` while the build is
unfinished. Without `wait` it is the plain link. If the server takes no build for a new push (rate
limit, unreachable, error), an existing line gets `(latest build failed)`. `comment: "false"` turns off writing in both modes.

`server-url` must be `https://` (plain `http` only for `localhost` and `127.0.0.1`), and the Action
does not follow redirects on calls to the server, so the secret only goes to the server named.

## Builds do not run PR code

Symbol analysis is off in every language, because the language tools can run code from the repo or
read files outside its checkout. Pages built in hosted mode have no symbol graph.

## Access rules

Each request that touches a walkthrough checks the reviewer's access to its repo with their own
token, one `GET /repos/<owner>/<name>`, cached for 5 minutes per reviewer and repo.

- Read access shows the page, the event stream and the notes. The index and list show only repos
  the reviewer can read. Without read access every walkthrough route answers 404, so private repo
  names do not leak. A GitHub rate limit or outage is not cached, and that request also answers 404.
- Starting a thread (Ask, comment) or a model resolution of a PR thread needs push or triage
  permission from the same response. A reviewer with read only gets 403, and public repos stay
  read-only to strangers.
- A reviewer's threads are tagged with them. Another reviewer gets 404 on the thread routes for
  them, and their thread list, stream and snapshot omit them.
- Each reviewer has a daily thread budget, `CW_DAILY_THREAD_TOKENS`, default 2,000,000 input plus
  output tokens, summed over today's threads (server local midnight) across all walkthroughs. Over
  it, a new thread or resolution answers 429. Set it in the daemon's environment and restart. A
  value that is 0, negative or not a plain integer falls back to the default.
- At most 2 threads per reviewer run at once. A third answers 429.
- Resolving a PR thread is gated like a new thread: over the budget it answers 429, and it needs
  push or triage (403). Its turns do not add to the budget or count toward the 2-thread cap. Each
  runs once per PR thread and is cached, so their cost is bounded by the PR's thread count.
  Because the result is shared, its worker runs with its own `users/_resolve` folder and no
  reviewer's drafts, and everyone waiting on the same thread gets the result.

## Where reviewer state lives

`w/<repo-key>/<id>/users/<GitHub user id>/` holds that reviewer's `state.json` (drafts and in-review
notes), `page-notes.json` and `claude/` (their thread sessions). The shared `state.json` holds
posted and GitHub notes. A rebuild re-anchors every reviewer's drafts to the new diff. Browser
`localStorage` keys include the user id.

## Metrics

Set `CW_METRICS_TOKEN` in the daemon's environment and restart. `GET /metrics` then answers in the
Prometheus text format to `Authorization: Bearer <token>`, and 404 while the variable is unset.

```yaml
scrape_configs:
  - job_name: code-walkthrough
    scheme: https
    authorization: {credentials_file: /etc/prometheus/cw-metrics-token}
    static_configs: [{targets: ["<host of public_url>"]}]
```

Counters, each labelled `repo`, `pr` (empty without a PR) and `walkthrough`:

- `cw_cost_usd_total`
- `cw_tokens_total`, `type="input|output|cache_read|cache_write"`
- `cw_builds_total`, `kind="full|incremental"`

Two walkthroughs can share a PR, so aggregate with `sum by (repo, pr)`. Limits:

- Counters start at the upgrade to 1.10.0.
- A walkthrough's series disappear when it is pruned (30 days by default).
- `increase()` misses spend from before the first scrape of a new PR.
- An openai profile without `price_per_mtok` reports tokens but no cost.

## Thread isolation

Threads run `claude -p` and need a claude-code backend. Hosted, each worker runs under bubblewrap
(`bwrap`) built from an empty root. It sees only:

- read-only: `/usr` and the system libraries, a minimal `/etc` (resolver, certificates, passwd),
  the `claude` and `node` binaries, the Python prefix and scripts, and this walkthrough's `head/`,
  `ctx/` and `raw.diff`, plus the reviewer's own `state.json` and `page-notes.json`;
- read-write: the reviewer's config dir `users/<id>/claude` for this walkthrough and the one
  turn's outcomes file;
- a tmpfs `/tmp`, which is also `HOME`.

The environment is cleared, so no GitHub token reaches the worker. The store, the PAT and OAuth
secret files, app sessions, other walkthroughs and other reviewers' folders do not exist inside.

Hosted mode needs its own AI credential: set `ANTHROPIC_API_KEY`, or run `claude setup-token` and
set `CLAUDE_CODE_OAUTH_TOKEN`, in the daemon's environment. The host's personal Claude login is
never used, by threads or by builds (builds run with the config dir `<home>/claude-hosted`). With
neither variable set, no claude-code work starts: all thread routes, including history, answer 503
naming the variables, and a build fails its model step with the same message. Builds drop other auth
sources (`ANTHROPIC_AUTH_TOKEN`, `CLAUDE_CODE_USE_*` providers, `ant` profiles and federation). The page, notes and posting keep working,
and openai profiles are not affected. Besides those two variables, only `PATH`, the locale
variables (`LANG`, `LC_ALL`, `LC_CTYPE`), `TERM`, `ANTHROPIC_BASE_URL` (for an LLM gateway) and the
proxy variables (`HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, `ALL_PROXY` and their lowercase forms)
pass through, so keep credentials out of the gateway and proxy URLs.

Requirements: `bwrap` on the daemon's PATH with user namespaces enabled, and a claude-code profile
for both the `thread` and `analysis` roles. Without them, thread routes answer 503 (`threads need
bwrap on this host`, or `hosted threads need a claude-code profile`) and everything else keeps
working. The check retries after a minute. The probe does not check `claude` and `node`: both must
also be on the daemon's PATH, otherwise threads start and then fail.

### Residual risks

- Workers share the host's network namespace. A worker can reach services on localhost and the
  internet.
- A worker can read its own model credential from the environment. A
  prompt-injected PR could make a worker leak it. Use a scoped, low-limit key for hosted mode, not
  your own account's key.

### Known limit

One in-process lock per walkthrough serializes notes saves, posts, publishes, rebuilds and the
stale-page render. A reviewer's draft autosave waits behind another reviewer's post or a CI
rebuild. Hence the proxy read timeout must be 300 s or more, because a notes save can wait that long. The lock is not shared between processes,
so run one daemon per store.

## End-to-end smoke test (not run)

This has not been run against a real deployment. Run it before relying on the instance. You need
two GitHub accounts that can push or triage on a test repo (call them alice and bob), and a third
with no access to it (carol).

1. Deploy behind TLS as above. Check `https://<public_url>/health` returns `{"ok": true, "version": "<plugin version>"}`. Check
   `cw_mcp.py check` passes for the daemon user.
   `check` needs the variables from `<home>/env` loaded in the shell.
2. Add the repo's owner to `trust.orgs` or the repo to `trust.repos`, put the PAT in `pat_dir`, add
   the workflow, the secret and the variable, then open a PR with at least two changed files.
3. Watch the workflow job: it should end green and the PR should get one sticky comment with a link.
   Push another commit and check the same comment updates and the link still opens.
4. As alice, open the link in a browser. You are sent to GitHub, then back to the page. Add two
   line comments and leave them as drafts.
5. In another browser profile, sign in as bob, open the same link and add one draft. Check bob sees
   only his own draft and alice sees only hers.
6. Push a commit that moves lines the drafts sit on. Wait for the Action to rebuild. Reload both
   profiles. Each reviewer still has only their own drafts, now anchored to the moved lines.
7. Have alice and bob each click Post to GitHub, close together. On the PR, check each comment
   shows its own author and that nothing is missing or duplicated. Neither comment may show the bot
   account as author.
8. Open the walkthrough as carol, signed in to an account with no access to the repo. The page
   answers 404, and the repo is absent from the index.
9. Make a fourth account (dave) with read access only (a public repo works). He can open the page
   and save drafts. When he selects text and clicks Ask, it answers 403 and no thread starts.
10. As alice, start a thread. While it runs, on the host run `pgrep -af bwrap` and check the
    `claude` process sits under `bwrap --unshare-all --share-net`. Take its pid and run
    `sudo nsenter --target <pid> --mount ls <pat_dir>`. It must fail with no such directory. Run the same
    for `<home>/w`. Check bob's page shows none of alice's threads.
11. Stop the daemon's access to `bwrap` (rename it, or run on a host without user namespaces) and
    restart. Check Ask answers 503 and the page, notes and posting still work. Put it back.
